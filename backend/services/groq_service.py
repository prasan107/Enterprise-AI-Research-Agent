import logging
import os
import time

from dotenv import load_dotenv
from groq import Groq

from .rate_limiter import RateLimiter

load_dotenv()

logger = logging.getLogger(__name__)


class GroqLLMService:
    """
    Provider-specific implementation for Groq.

    The rest of the application should use AIService rather than
    calling this class directly.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_requests_per_minute: int = 28,
        reasoning_effort: str = "low",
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

        self.client = Groq(api_key=self.api_key)

        # openai/gpt-oss-20b is a reasoning model - it spends some of its
        # max_tokens budget on invisible "reasoning" tokens before writing
        # the actual answer. "low" minimizes (but doesn't eliminate) that
        # overhead. Without this, the default is "medium", which was
        # silently eating enough of the token budget on short-max_tokens
        # calls to produce empty responses with finish_reason="length".
        self.reasoning_effort = reasoning_effort

        # Keep a small safety margin below the provider limit.
        self.rate_limiter = RateLimiter(
            max_requests=max_requests_per_minute,
            window_seconds=60,
        )

    def complete(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.2,
        max_retries: int = 4,
    ) -> str:
        """
        Send a prompt to Groq with rate limiting and retry handling.
        """

        for attempt in range(max_retries):
            self.rate_limiter.acquire()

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

                choice = response.choices[0]
                content = choice.message.content

                # IMPORTANT: content can be a non-None EMPTY STRING when
                # the model hits max_tokens before finishing its reasoning
                # and never gets to write an actual answer
                # (finish_reason == "length"). The old check here only
                # caught `content is None`, which never actually happens -
                # it let this case through silently, returning ''.
                if not content or not content.strip():
                    raise RuntimeError(
                        f"Groq returned empty content "
                        f"(finish_reason={choice.finish_reason!r}, "
                        f"completion_tokens={response.usage.completion_tokens if response.usage else '?'}). "
                        f"This usually means the reasoning model consumed its "
                        f"max_tokens budget on internal reasoning before "
                        f"writing an answer - raise max_tokens or lower "
                        f"reasoning_effort."
                    )

                return content.strip()

            except Exception as exc:
                status_code = getattr(exc, "status_code", None)

                # Rate-limit response.
                if status_code == 429:
                    delay = min(2 ** attempt * 2, 30)

                    logger.warning(
                        "Groq rate limit reached. "
                        "Retrying in %s seconds.",
                        delay,
                    )

                    time.sleep(delay)
                    continue

                # Temporary provider/network errors.
                if status_code in (500, 502, 503, 504):
                    delay = min(2 ** attempt, 10)

                    logger.warning(
                        "Temporary Groq error (%s). "
                        "Retrying in %s seconds.",
                        status_code,
                        delay,
                    )

                    time.sleep(delay)
                    continue

                # Network/timeout-style errors.
                error_text = str(exc).lower()

                if (
                    "timeout" in error_text
                    or "connection" in error_text
                    or "temporarily unavailable" in error_text
                ):
                    delay = min(2 ** attempt, 10)

                    logger.warning(
                        "Temporary network error. "
                        "Retrying in %s seconds.",
                        delay,
                    )

                    time.sleep(delay)
                    continue

                # Empty-content-due-to-length is worth ONE retry (the
                # model might reason less on a retry), but don't loop
                # forever on it since it's often deterministic - fall
                # through to raise after logging, rather than silently
                # retrying max_retries times for a likely-persistent issue.
                if "empty content" in error_text and attempt < max_retries - 1:
                    logger.warning(
                        "Groq returned empty content (reasoning consumed "
                        "the token budget). Retrying once (%s/%s)...",
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(1)
                    continue

                # Authentication, invalid request, genuinely empty after
                # retries, etc.
                raise

        raise RuntimeError(
            f"Groq request failed after {max_retries} attempts."
        )