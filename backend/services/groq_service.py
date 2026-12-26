
import logging
import os
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from dotenv import load_dotenv
from groq import Groq

from backend.research.cancellation import ResearchCancelled
from .rate_limiter import RateLimiter

load_dotenv()

logger = logging.getLogger(__name__)


class GroqLLMService:
    """
    Provider-specific implementation for Groq.

    Application code should use AIService rather than calling
    this class directly.
    """

    DEFAULT_TIMEOUT_SECONDS = 45.0
    DEFAULT_MAX_RETRIES = 3
    MAX_RETRY_DELAY_SECONDS = 30.0

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_requests_per_minute: int = 28,
        reasoning_effort: str = "low",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        rate_limiter: RateLimiter | None = None,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b",
        )

        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. "
                "Add it to the .env file."
            )

        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")

        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")

        self.timeout = timeout
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort

        # Disable SDK-level retries. This service owns retry handling.
        self.client = Groq(
            api_key=self.api_key,
            max_retries=0,
            timeout=self.timeout,
        )

        self.rate_limiter = rate_limiter or RateLimiter(
            max_requests=max_requests_per_minute,
            window_seconds=60,
        )

    @staticmethod
    def _check_cancelled(cancellation_event=None) -> None:
        if (
            cancellation_event is not None
            and cancellation_event.is_set()
        ):
            raise ResearchCancelled(
                "Research session was cancelled."
            )

    @staticmethod
    def _get_status_code(exc: Exception):
        return getattr(exc, "status_code", None)

    @staticmethod
    def _get_retry_after(exc: Exception):
        """
        Read Retry-After when the provider supplies it.

        Supports numeric seconds and HTTP-date values.
        """

        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", {}) or {}

        retry_after = headers.get("retry-after")

        if retry_after is None:
            return None

        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            pass

        try:
            retry_date = parsedate_to_datetime(retry_after)

            if retry_date.tzinfo is None:
                retry_date = retry_date.replace(
                    tzinfo=timezone.utc
                )

            return max(
                0.0,
                (
                    retry_date - datetime.now(timezone.utc)
                ).total_seconds(),
            )
        except (TypeError, ValueError, OverflowError):
            return None

    def _retry_delay(self, exc: Exception, attempt: int):
        status_code = self._get_status_code(exc)

        if status_code == 429:
            provider_delay = self._get_retry_after(exc)

            if provider_delay is not None:
                return min(
                    provider_delay,
                    self.MAX_RETRY_DELAY_SECONDS,
                )

            return min(
                2 ** attempt * 2,
                self.MAX_RETRY_DELAY_SECONDS,
            )

        return min(2 ** attempt, 10)

    def complete(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.2,
        max_retries: int | None = None,
        cancellation_event: threading.Event | None = None,
    ) -> str:
        """
        Send a prompt with bounded retries and explicit timeouts.

        max_retries is the total number of attempts.

        cancellation_event is optional to preserve compatibility
        with existing callers.
        """

        attempts = (
            self.max_retries
            if max_retries is None
            else max_retries
        )

        if attempts < 1:
            raise ValueError("max_retries must be at least 1")

        last_error = None

        for attempt in range(attempts):
            self._check_cancelled(cancellation_event)

            # Rate-limit waiting is interruptible.
            self.rate_limiter.acquire(
                cancellation_event=cancellation_event
            )

            self._check_cancelled(cancellation_event)

            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    reasoning_effort=self.reasoning_effort,
                )

                self._check_cancelled(cancellation_event)

                if not response.choices:
                    raise RuntimeError(
                        "Groq returned no completion choices."
                    )

                choice = response.choices[0]
                content = choice.message.content

                if not content or not content.strip():
                    raise RuntimeError(
                        "Groq returned empty content "
                        f"(finish_reason={choice.finish_reason!r}). "
                        "The reasoning model may have consumed "
                        "its token budget."
                    )

                self._check_cancelled(cancellation_event)

                return content.strip()

            except ResearchCancelled:
                raise

            except Exception as exc:
                self._check_cancelled(cancellation_event)

                last_error = exc
                status_code = self._get_status_code(exc)
                error_text = str(exc).lower()

                retryable = (
                    status_code == 429
                    or status_code in (500, 502, 503, 504)
                    or "timeout" in error_text
                    or "connection" in error_text
                    or "temporarily unavailable" in error_text
                )

                # Empty model output gets at most one retry.
                empty_content = "empty content" in error_text

                if empty_content:
                    retryable = True

                if not retryable or attempt >= attempts - 1:
                    raise

                delay = self._retry_delay(exc, attempt)

                logger.warning(
                    "Groq request failed (status=%s, attempt=%s/%s). "
                    "Retrying in %.1f seconds.",
                    status_code,
                    attempt + 1,
                    attempts,
                    delay,
                )

                # Event.wait() exits immediately when cancelled.
                if cancellation_event is not None:
                    if cancellation_event.wait(delay):
                        raise ResearchCancelled(
                            "Research session was cancelled "
                            "during Groq retry wait."
                        )
                else:
                    time.sleep(delay)

        raise RuntimeError(
            f"Groq request failed after {attempts} attempts."
        ) from last_error
