
import json
import logging
import threading
import time

from backend.research.cancellation import ResearchCancelled
from .groq_service import GroqLLMService

logger = logging.getLogger(__name__)


class AIService:
    """
    Application-level AI interface.

    LangGraph calls this class instead of calling the Groq provider
    directly. This keeps the research workflow independent of the
    specific LLM provider.
    """

    MAX_JSON_RETRIES = 2

    def __init__(self, llm: GroqLLMService | None = None):
        self.llm = llm or GroqLLMService()

    @staticmethod
    def _check_cancelled(cancellation_event=None) -> None:
        if (
            cancellation_event is not None
            and cancellation_event.is_set()
        ):
            raise ResearchCancelled(
                "Research session was cancelled."
            )

    def _parse_json(self, response: str):
        """
        Parse a JSON response.

        Supports:
        - Plain JSON
        - JSON wrapped in ```json ... ```
        - Extra text before or after a JSON object

        Raises ValueError if valid JSON cannot be parsed.
        """

        if not response or not response.strip():
            raise ValueError("LLM returned an empty response.")

        text = response.strip()

        # Remove markdown code fences.
        if text.startswith("```"):
            lines = text.splitlines()

            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            text = "\n".join(lines).strip()

        # First try: parse the complete response.
        try:
            return json.loads(text)

        except json.JSONDecodeError:
            pass

        # Second try: extract the JSON object from surrounding text.
        start = text.find("{")
        end = text.rfind("}")

        if start != -1 and end != -1 and end > start:
            possible_json = text[start:end + 1]

            try:
                return json.loads(possible_json)

            except json.JSONDecodeError:
                pass

        logger.error(
            "LLM returned invalid JSON: %s",
            response,
        )

        raise ValueError("LLM returned invalid JSON.")

    def _complete_json(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        cancellation_event: threading.Event | None = None,
    ):
        """
        Call the LLM and parse the response as JSON.

        Retries malformed or empty JSON responses a limited number
        of times. Cancellation interrupts retry waiting.
        """

        last_error = None

        for attempt in range(self.MAX_JSON_RETRIES + 1):
            self._check_cancelled(cancellation_event)

            try:
                # Preserve compatibility with existing callers and
                # test doubles when cancellation is not being used.
                if cancellation_event is None:
                    response = self.llm.complete(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                else:
                    response = self.llm.complete(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        cancellation_event=cancellation_event,
                    )

                self._check_cancelled(cancellation_event)

                result = self._parse_json(response)

                self._check_cancelled(cancellation_event)

                return result

            except ResearchCancelled:
                raise

            except ValueError as exc:
                last_error = exc

                if attempt < self.MAX_JSON_RETRIES:
                    logger.warning(
                        "Invalid JSON from LLM. Retrying (%s/%s)...",
                        attempt + 1,
                        self.MAX_JSON_RETRIES,
                    )

                    if cancellation_event is not None:
                        if cancellation_event.wait(1):
                            raise ResearchCancelled(
                                "Research session was cancelled "
                                "during JSON retry wait."
                            )
                    else:
                        time.sleep(1)

            except Exception:
                # Provider/network/rate-limit failures should not
                # be incorrectly converted into JSON parsing errors.
                raise

        raise ValueError(
            "LLM failed to return valid JSON after "
            f"{self.MAX_JSON_RETRIES + 1} attempts."
        ) from last_error

    def plan_research(
        self,
        question: str,
        cancellation_event: threading.Event | None = None,
    ) -> dict:
        """
        Break a research question into distinct researchable
        sub-questions.
        """

        self._check_cancelled(cancellation_event)

        prompt = f"""
You are an enterprise research planning assistant.

Break the following research question into 4 to 6 distinct,
researchable sub-questions.

Each sub-question must have:
- sub_question: a specific question that can be answered using evidence
- dimension: a short topic label such as productivity, security,
  adoption, cost, workforce, quality, or technology

Return ONLY valid JSON in this exact structure:

{{
  "sub_questions": [
    {{
      "sub_question": "...",
      "dimension": "..."
    }}
  ]
}}

Rules:
- Do not include markdown.
- Do not include explanations outside the JSON.
- Return between 4 and 6 sub-questions.
- Each sub-question must focus on a different research dimension.

Research question:
{question}
"""

        result = self._complete_json(
            prompt,
            max_tokens=2000,
            temperature=0.2,
            cancellation_event=cancellation_event,
        )

        self._check_cancelled(cancellation_event)

        if not isinstance(result, dict):
            raise ValueError(
                "Research plan must be a JSON object."
            )

        sub_questions = result.get("sub_questions")

        if not isinstance(sub_questions, list):
            raise ValueError(
                "Research plan must contain a sub_questions list."
            )

        if not sub_questions:
            raise ValueError(
                "Research plan returned no sub-questions."
            )

        return result

    def extract_findings(
        self,
        source_content: str,
        sub_question: str,
        cancellation_event: threading.Event | None = None,
    ) -> list[dict]:
        """
        Extract atomic evidence-based findings from a source.
        """

        self._check_cancelled(cancellation_event)

        prompt = f"""
You are an evidence extraction assistant.

Extract 2 to 4 atomic factual findings from the source that directly
help answer the research sub-question.

Rules:
- Do not invent information.
- Only use information explicitly supported by the source.
- Each finding must be independently understandable.
- Do not combine multiple unrelated facts into one finding.

For each finding provide:
- claim
- category
- confidence

Confidence must be exactly one of:
High
Medium
Low

Return ONLY valid JSON:

{{
  "findings": [
    {{
      "claim": "...",
      "category": "...",
      "confidence": "High"
    }}
  ]
}}

Do not include markdown.
Do not include explanations outside the JSON.

Research sub-question:
{sub_question}

Source content:
{source_content[:12000]}
"""

        result = self._complete_json(
            prompt,
            max_tokens=2800,
            temperature=0.1,
            cancellation_event=cancellation_event,
        )

        self._check_cancelled(cancellation_event)

        if not isinstance(result, dict):
            raise ValueError(
                "Finding extraction must return a JSON object."
            )

        findings = result.get("findings")

        if not isinstance(findings, list):
            raise ValueError(
                "Finding extraction must contain a findings list."
            )

        return findings

    def generate_search_queries(
        self,
        sub_question: str,
        cancellation_event: threading.Event | None = None,
    ) -> list[str]:
        """
        Generate focused web-search queries for a research sub-question.
        """

        self._check_cancelled(cancellation_event)

        prompt = f"""
You are an enterprise research search assistant.

Generate 1 to 2 focused web search queries that will find credible
evidence for the following research sub-question.

Rules:
- Keep each query concise.
- Target measurable evidence, studies, reports, statistics,
  enterprise case studies, or credible expert analysis.
- Do not answer the research question.
- Avoid unnecessary conversational words.

Return ONLY valid JSON in this exact format:

{{
  "queries": [
    "search query 1",
    "search query 2"
  ]
}}

Do not include markdown.
Do not include explanations outside the JSON.

Research sub-question:
{sub_question}
"""

        result = self._complete_json(
            prompt,
            max_tokens=1000,
            temperature=0.1,
            cancellation_event=cancellation_event,
        )

        self._check_cancelled(cancellation_event)

        if not isinstance(result, dict):
            raise ValueError(
                "Search query generation must return a JSON object."
            )

        queries = result.get("queries")

        if not isinstance(queries, list):
            raise ValueError(
                "Search query generation must contain a queries list."
            )

        queries = [
            str(query).strip()
            for query in queries
            if str(query).strip()
        ]

        if not queries:
            raise ValueError(
                "LLM returned no search queries."
            )

        return queries[:2]

    def compare_findings(
        self,
        finding_a: str,
        finding_b: str,
        cancellation_event: threading.Event | None = None,
    ) -> dict:
        """
        Compare two findings and determine their relationship.
        """

        self._check_cancelled(cancellation_event)

        prompt = f"""
Compare these two research findings.

Determine whether Finding B:

- supports Finding A
- contradicts Finding A
- partially overlaps with Finding A
- is unclear

Do not decide which finding or source is correct.

Return ONLY valid JSON:

{{
  "relationship": "supports",
  "explanation": "Brief explanation."
}}

Allowed relationship values:

supports
contradicts
partial_overlap
unclear

Rules:
- Do not include markdown.
- Do not include explanations outside the JSON.
- Keep the explanation under 40 words.
- Choose exactly one allowed relationship value.

Finding A:
{finding_a}

Finding B:
{finding_b}
"""

        result = self._complete_json(
            prompt,
            max_tokens=1200,
            temperature=0.0,
            cancellation_event=cancellation_event,
        )

        self._check_cancelled(cancellation_event)

        if not isinstance(result, dict):
            raise ValueError(
                "Finding comparison must return a JSON object."
            )

        relationship = result.get("relationship")

        allowed = {
            "supports",
            "contradicts",
            "partial_overlap",
            "unclear",
        }

        if relationship not in allowed:
            raise ValueError(
                f"Invalid relationship: {relationship}"
            )

        explanation = result.get("explanation")

        if not isinstance(explanation, str):
            result["explanation"] = ""

        return result

    def generate_conclusion(
        self,
        findings: list[dict],
        relationships: list[dict] | None = None,
        cancellation_event: threading.Event | None = None,
    ) -> str:
        """
        Generate an evidence-based conclusion from findings and
        their relationships.
        """

        self._check_cancelled(cancellation_event)

        prompt = f"""
You are an enterprise research synthesis assistant.

Write a concise evidence-based conclusion from the supplied findings.

Rules:
- Do not invent facts.
- Do not claim certainty beyond the evidence.
- Answer the research question using the available evidence.
- Mention meaningful disagreement or contradiction when present.
- Do not list every finding individually.
- Synthesize the evidence into a coherent conclusion.
- Keep the conclusion concise but complete.

Findings:
{json.dumps(findings, indent=2)}

Evidence relationships:
{json.dumps(relationships or [], indent=2)}

Return ONLY the conclusion text.
"""

        if cancellation_event is None:
            response = self.llm.complete(
                prompt,
                max_tokens=1800,
                temperature=0.2,
            )
        else:
            response = self.llm.complete(
                prompt,
                max_tokens=1800,
                temperature=0.2,
                cancellation_event=cancellation_event,
            )

        self._check_cancelled(cancellation_event)

        if not response or not response.strip():
            raise ValueError(
                "LLM returned an empty conclusion."
            )

        return response.strip()


_ai_service: AIService | None = None


def get_ai_service() -> AIService:
    """
    Return the shared application-level AI service.
    """

    global _ai_service

    if _ai_service is None:
        _ai_service = AIService()

    return _ai_service
