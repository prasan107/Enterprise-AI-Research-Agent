
import logging
import time
from threading import Event
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from backend.research.cancellation import ResearchCancelled
from backend.services.ai_service import AIService
from backend.services.chroma_service import get_chroma_service
from backend.services.search_service import get_search_provider

logger = logging.getLogger(__name__)

MAX_SOURCE_CONTENT_CHARS = 4000
MAX_COMPARISONS_PER_QUESTION = 6

MAX_SEARCH_RETRIES = 3
MAX_COMPARISON_RETRIES = 2
RETRY_BASE_DELAY_SECONDS = 2


class ResearchState(TypedDict, total=False):
    session_id: int
    original_question: str
    research_questions: list[dict]
    current_question_index: int

    existing_findings: list[dict]
    coverage_sufficient: bool

    search_queries: list[str]
    discovered_sources: list[dict]
    stored_source_ids: list[int]

    extracted_findings: list[dict]
    relationships: list[dict]
    conclusions: list[dict]

    contradictions: list[dict]
    contradictions_flagged: bool

    errors: list[dict]
    cancellation_event: Event


def _get_cancellation_event(state: ResearchState) -> Event | None:
    return state.get("cancellation_event")


def _check_cancelled(state: ResearchState) -> None:
    """Raise ResearchCancelled when the current research session is cancelled."""
    event = _get_cancellation_event(state)

    if event is not None and event.is_set():
        raise ResearchCancelled("Research session was cancelled.")


def _wait_or_cancel(event: Event | None, delay: float) -> None:
    """Wait for a retry delay, but wake immediately when cancellation is requested."""
    if event is not None:
        if event.wait(delay):
            raise ResearchCancelled("Research session was cancelled.")
    else:
        time.sleep(delay)


def plan_research_node(state: ResearchState) -> dict:
    """Generate and persist research sub-questions using AIService."""
    from backend.db.database import SessionLocal
    from backend.db import repositories

    _check_cancelled(state)

    question = state["original_question"]
    event = _get_cancellation_event(state)

    try:
        ai_service = AIService()

        if event is not None:
            result = ai_service.plan_research(
                question,
                cancellation_event=event,
            )
        else:
            result = ai_service.plan_research(question)

        _check_cancelled(state)

        db = SessionLocal()

        try:
            session_id = state.get("session_id")

            if not session_id:
                raise ValueError(
                    "session_id is required to persist research questions."
                )

            research_questions = []

            for item in result["sub_questions"]:
                _check_cancelled(state)

                rq = repositories.create_research_question(
                    db,
                    session_id=session_id,
                    sub_question=item["sub_question"],
                    dimension=item.get("dimension"),
                )

                research_questions.append(
                    {
                        "id": rq.id,
                        "sub_question": rq.sub_question,
                        "dimension": rq.dimension,
                    }
                )

            _check_cancelled(state)

            return {
                "research_questions": research_questions,
                "current_question_index": 0,
            }

        finally:
            db.close()

    except ResearchCancelled:
        raise

    except Exception as exc:
        return {
            "errors": [
                {
                    "node": "plan_research",
                    "message": str(exc),
                }
            ]
        }


def check_existing_knowledge_node(state: ResearchState) -> dict:
    """
    Check ChromaDB for semantically relevant findings.

    Coverage requires at least 3 relevant findings from
    at least 2 distinct sources in the same research dimension.
    """
    _check_cancelled(state)

    try:
        questions = state["research_questions"]
        index = state.get("current_question_index", 0)

        if index >= len(questions):
            return {
                "existing_findings": [],
                "coverage_sufficient": False,
                "errors": [
                    {
                        "node": "check_existing_knowledge",
                        "message": "Research question index is out of range.",
                    }
                ],
            }

        current_question = questions[index]
        sub_question = current_question["sub_question"]
        current_dimension = current_question.get("dimension")

        current_dimension_norm = (
            (current_dimension or "").strip().lower()
        )

        chroma = get_chroma_service()

        _check_cancelled(state)

        findings = chroma.search_similar_findings(
            query_text=sub_question,
            n_results=5,
            similarity_threshold=0.68,
        )

        _check_cancelled(state)

        dimension_matched_findings = []

        for finding in findings:
            _check_cancelled(state)

            finding_dimension = (
                (finding.get("dimension") or "").strip().lower()
            )

            if finding_dimension == current_dimension_norm:
                dimension_matched_findings.append(finding)

        distinct_sources = {
            finding.get("source_id")
            for finding in dimension_matched_findings
            if finding.get("source_id") is not None
        }

        coverage_sufficient = (
            len(dimension_matched_findings) >= 3
            and len(distinct_sources) >= 2
        )

        print("\n--- Existing Knowledge Check ---")
        print(f"Question: {sub_question}")
        print(f"Dimension: {current_dimension}")
        print(f"Semantic matches found: {len(findings)}")
        print(
            "Dimension-matched findings: "
            f"{len(dimension_matched_findings)}"
        )

        for finding in findings:
            _check_cancelled(state)

            finding_dimension = (
                (finding.get("dimension") or "").strip().lower()
            )

            dimension_match = (
                finding_dimension == current_dimension_norm
            )

            print(
                f"  similarity={finding.get('similarity')} "
                f"| dimension={finding.get('dimension')} "
                f"| dimension_match={dimension_match} "
                f"| claim={finding.get('claim')}"
            )

        print(f"Coverage sufficient: {coverage_sufficient}")

        _check_cancelled(state)

        return {
            "existing_findings": dimension_matched_findings,
            "coverage_sufficient": coverage_sufficient,
        }

    except ResearchCancelled:
        raise

    except Exception as exc:
        return {
            "existing_findings": [],
            "coverage_sufficient": False,
            "errors": [
                {
                    "node": "check_existing_knowledge",
                    "message": str(exc),
                }
            ],
        }


def reuse_existing_findings_node(state: ResearchState) -> dict:
    """
    Materialize ChromaDB knowledge-reuse matches as Finding rows
    under the current research question.
    """
    from backend.db.database import SessionLocal
    from backend.db import repositories

    _check_cancelled(state)

    questions = state.get("research_questions", [])
    index = state.get("current_question_index", 0)
    errors = list(state.get("errors", []))

    if index >= len(questions):
        return {
            "errors": errors + [{
                "node": "reuse_existing_findings",
                "message": "Research question index is out of range.",
            }],
        }

    current_research_question_id = questions[index]["id"]
    matches = state.get("existing_findings", [])

    db = SessionLocal()
    reused = []

    try:
        for match in matches:
            _check_cancelled(state)

            if match.get("research_question_id") == current_research_question_id:
                continue

            original = repositories.get_finding(db, match["finding_id"])

            _check_cancelled(state)

            if original is None:
                errors.append({
                    "node": "reuse_existing_findings",
                    "message": (
                        f"ChromaDB referenced finding_id "
                        f"{match['finding_id']} which no longer exists "
                        "in SQLite; skipped."
                    ),
                })
                continue

            try:
                _check_cancelled(state)

                copied = repositories.create_finding(
                    db,
                    research_question_id=current_research_question_id,
                    source_id=original.source_id,
                    claim=original.claim,
                    category=original.category,
                    confidence=original.confidence,
                )

                reused.append({
                    "id": copied.id,
                    "claim": copied.claim,
                    "source_id": copied.source_id,
                    "reused_from_finding_id": original.id,
                })

            except ResearchCancelled:
                raise

            except Exception as exc:
                errors.append({
                    "node": "reuse_existing_findings",
                    "message": f"Failed to copy finding {original.id}: {exc}",
                })

        _check_cancelled(state)

        return {
            "existing_findings": reused,
            "errors": errors,
        }

    finally:
        db.close()


def _search_with_retry(
    provider,
    query: str,
    max_results: int = 3,
    cancellation_event: Event | None = None,
):
    """Execute a search with cancellation-aware retry protection."""
    last_error = None

    for attempt in range(MAX_SEARCH_RETRIES):
        if cancellation_event is not None and cancellation_event.is_set():
            raise ResearchCancelled("Research session was cancelled.")

        try:
            result = provider.search(
                query=query,
                max_results=max_results,
            )

            if cancellation_event is not None and cancellation_event.is_set():
                raise ResearchCancelled("Research session was cancelled.")

            return result

        except ResearchCancelled:
            raise

        except Exception as exc:
            last_error = exc

            if attempt >= MAX_SEARCH_RETRIES - 1:
                break

            delay = RETRY_BASE_DELAY_SECONDS * (2 ** attempt)

            logger.warning(
                "Search failed for '%s'. Retrying in %s seconds "
                "(attempt %s/%s): %s",
                query,
                delay,
                attempt + 1,
                MAX_SEARCH_RETRIES,
                exc,
            )

            _wait_or_cancel(cancellation_event, delay)

    raise last_error


def _compare_with_retry(
    ai_service: AIService,
    claim_a: str,
    claim_b: str,
    cancellation_event: Event | None = None,
):
    """Compare two findings with cancellation-aware retry protection."""
    last_error = None

    for attempt in range(MAX_COMPARISON_RETRIES):
        if cancellation_event is not None and cancellation_event.is_set():
            raise ResearchCancelled("Research session was cancelled.")

        try:
            if cancellation_event is not None:
                result = ai_service.compare_findings(
                    claim_a,
                    claim_b,
                    cancellation_event=cancellation_event,
                )
            else:
                result = ai_service.compare_findings(
                    claim_a,
                    claim_b,
                )

            if cancellation_event is not None and cancellation_event.is_set():
                raise ResearchCancelled("Research session was cancelled.")

            return result

        except ResearchCancelled:
            raise

        except Exception as exc:
            last_error = exc

            if attempt >= MAX_COMPARISON_RETRIES - 1:
                break

            delay = RETRY_BASE_DELAY_SECONDS * (2 ** attempt)

            logger.warning(
                "Finding comparison failed. Retrying in %s seconds "
                "(attempt %s/%s): %s",
                delay,
                attempt + 1,
                MAX_COMPARISON_RETRIES,
                exc,
            )

            _wait_or_cancel(cancellation_event, delay)

    raise last_error


def search_sources_node(state: ResearchState) -> dict:
    """Search for new evidence when existing knowledge is insufficient."""
    _check_cancelled(state)

    try:
        questions = state["research_questions"]
        index = state.get("current_question_index", 0)

        if index >= len(questions):
            return {
                "search_queries": [],
                "discovered_sources": [],
                "errors": [
                    {
                        "node": "search_sources",
                        "message": "Research question index is out of range.",
                    }
                ],
            }

        sub_question = questions[index]["sub_question"]
        event = _get_cancellation_event(state)

        ai_service = AIService()

        if event is not None:
            queries = ai_service.generate_search_queries(
                sub_question,
                cancellation_event=event,
            )
        else:
            queries = ai_service.generate_search_queries(sub_question)

        _check_cancelled(state)

        provider = get_search_provider()

        discovered_sources = []
        errors = list(state.get("errors", []))

        for query in queries[:2]:
            _check_cancelled(state)

            try:
                results = _search_with_retry(
                    provider,
                    query=query,
                    max_results=3,
                    cancellation_event=event,
                )

                _check_cancelled(state)
                discovered_sources.extend(results)

            except ResearchCancelled:
                raise

            except Exception as exc:
                errors.append({
                    "node": "search_sources",
                    "message": (
                        f"Search failed for '{query}' "
                        f"after {MAX_SEARCH_RETRIES} attempts: {exc}"
                    ),
                })

        unique_sources = []
        seen_urls = set()

        for source in discovered_sources:
            _check_cancelled(state)

            url = source.get("url", "").strip()

            if url and url not in seen_urls:
                seen_urls.add(url)
                unique_sources.append(source)

        _check_cancelled(state)

        return {
            "search_queries": queries[:2],
            "discovered_sources": unique_sources,
            "errors": errors,
        }

    except ResearchCancelled:
        raise

    except Exception as exc:
        return {
            "search_queries": [],
            "discovered_sources": [],
            "errors": [
                {
                    "node": "search_sources",
                    "message": str(exc),
                }
            ],
        }


def collect_sources_node(state: ResearchState) -> dict:
    """Persist discovered web sources in SQLite, reusing existing URLs."""
    from backend.db.database import SessionLocal
    from backend.db import repositories

    _check_cancelled(state)

    discovered_sources = state.get("discovered_sources", [])
    stored_source_ids = []
    errors = list(state.get("errors", []))

    db = SessionLocal()

    try:
        for source in discovered_sources:
            _check_cancelled(state)

            try:
                url = (source.get("url") or "").strip()

                if not url:
                    errors.append({
                        "node": "collect_sources",
                        "message": "Skipped source with missing URL.",
                    })
                    continue

                existing = repositories.get_source_by_url(db, url)

                _check_cancelled(state)

                if existing:
                    stored_source_ids.append(existing.id)
                    continue

                content = source.get("content") or ""

                source_data = {
                    "url": url,
                    "title": source.get("title") or "",
                    "publisher": source.get("publisher"),
                    "published_date": source.get("published_date"),
                    "raw_content": content,
                    "content_hash": source.get("content_hash"),
                }

                _check_cancelled(state)

                new_source = repositories.create_source(
                    db,
                    **source_data,
                )

                stored_source_ids.append(new_source.id)

            except ResearchCancelled:
                raise

            except Exception as exc:
                errors.append({
                    "node": "collect_sources",
                    "message": f"Failed to store source: {exc}",
                })

        _check_cancelled(state)

        return {
            "stored_source_ids": stored_source_ids,
            "errors": errors,
        }

    finally:
        db.close()


def extract_findings_node(state: ResearchState) -> dict:
    """
    Extract structured findings from collected sources.
    Findings are stored in SQLite and embedded into ChromaDB.
    """
    from backend.db.database import SessionLocal
    from backend.db import repositories

    _check_cancelled(state)

    questions = state.get("research_questions", [])
    index = state.get("current_question_index", 0)
    errors = list(state.get("errors", []))

    if index >= len(questions):
        return {
            "extracted_findings": [],
            "errors": errors + [{
                "node": "extract_findings",
                "message": "Research question index is out of range.",
            }],
        }

    current_question = questions[index]
    research_question_id = current_question["id"]
    sub_question = current_question["sub_question"]
    dimension = current_question.get("dimension")

    stored_source_ids = state.get("stored_source_ids", [])
    extracted_findings = []

    event = _get_cancellation_event(state)

    db = SessionLocal()
    ai_service = AIService()
    chroma = get_chroma_service()

    try:
        for source_id in stored_source_ids:
            _check_cancelled(state)

            try:
                source = repositories.get_source(db, source_id)

                _check_cancelled(state)

                if source is None:
                    errors.append({
                        "node": "extract_findings",
                        "message": f"Source id {source_id} not found in database.",
                    })
                    continue

                raw_content = source.raw_content or ""

                if not raw_content.strip():
                    errors.append({
                        "node": "extract_findings",
                        "message": (
                            f"Source id {source_id} has no content "
                            "to extract from."
                        ),
                    })
                    continue

                content_for_llm = raw_content[:MAX_SOURCE_CONTENT_CHARS]

                _check_cancelled(state)

                if event is not None:
                    raw_findings = ai_service.extract_findings(
                        content_for_llm,
                        sub_question,
                        cancellation_event=event,
                    )
                else:
                    raw_findings = ai_service.extract_findings(
                        content_for_llm,
                        sub_question,
                    )

                _check_cancelled(state)

                if not raw_findings:
                    continue

                for finding_data in raw_findings:
                    _check_cancelled(state)

                    claim = (finding_data.get("claim") or "").strip()

                    if not claim:
                        errors.append({
                            "node": "extract_findings",
                            "message": (
                                f"Skipped empty claim from source id {source_id}."
                            ),
                        })
                        continue

                    category = (
                        finding_data.get("category") or ""
                    ).strip()

                    if not category:
                        errors.append({
                            "node": "extract_findings",
                            "message": (
                                f"Skipped finding without category "
                                f"from source id {source_id}."
                            ),
                        })
                        continue

                    confidence = (
                        finding_data.get("confidence") or ""
                    ).strip()

                    if confidence not in {"High", "Medium", "Low"}:
                        errors.append({
                            "node": "extract_findings",
                            "message": (
                                f"Skipped finding with invalid confidence "
                                f"'{confidence}' from source id {source_id}."
                            ),
                        })
                        continue

                    _check_cancelled(state)

                    finding = repositories.create_finding(
                        db,
                        research_question_id=research_question_id,
                        source_id=source_id,
                        claim=claim,
                        category=category,
                        confidence=confidence,
                    )

                    _check_cancelled(state)

                    try:
                        chroma.add_finding(
                            finding_id=finding.id,
                            claim=claim,
                            research_question_id=research_question_id,
                            source_id=source_id,
                            dimension=dimension,
                        )

                    except ResearchCancelled:
                        raise

                    except Exception as embed_exc:
                        errors.append({
                            "node": "extract_findings",
                            "message": (
                                f"Finding {finding.id} stored in SQLite "
                                "but ChromaDB embedding failed: "
                                f"{embed_exc}"
                            ),
                        })

                    extracted_findings.append({
                        "id": finding.id,
                        "claim": claim,
                        "category": category,
                        "confidence": confidence,
                        "source_id": source_id,
                    })

            except ResearchCancelled:
                raise

            except Exception as exc:
                errors.append({
                    "node": "extract_findings",
                    "message": (
                        f"Failed to extract findings from source "
                        f"id {source_id}: {exc}"
                    ),
                })

        _check_cancelled(state)

        return {
            "extracted_findings": extracted_findings,
            "errors": errors,
        }

    finally:
        db.close()


def compare_findings_node(state: ResearchState) -> dict:
    """
    Compare findings pairwise, prioritizing cross-source pairs.

    Existing relationships are reused. Only new LLM comparisons
    count toward MAX_COMPARISONS_PER_QUESTION.
    """
    from backend.db.database import SessionLocal
    from backend.db import repositories

    _check_cancelled(state)

    questions = state.get("research_questions", [])
    index = state.get("current_question_index", 0)
    errors = list(state.get("errors", []))

    if index >= len(questions):
        return {
            "relationships": [],
            "errors": errors + [
                {
                    "node": "compare_findings",
                    "message": "Research question index is out of range.",
                }
            ],
        }

    research_question_id = questions[index]["id"]
    event = _get_cancellation_event(state)

    db = SessionLocal()
    ai_service = AIService()

    relationships_result = []
    new_comparisons = 0

    try:
        findings = repositories.get_findings_for_question(
            db,
            research_question_id,
        )

        _check_cancelled(state)

        if len(findings) < 2:
            return {
                "relationships": [],
                "errors": errors,
            }

        cross_source_pairs = []
        same_source_pairs = []

        for i in range(len(findings)):
            _check_cancelled(state)

            for j in range(i + 1, len(findings)):
                _check_cancelled(state)

                a = findings[i]
                b = findings[j]

                if a.source_id != b.source_id:
                    cross_source_pairs.append((a, b))
                else:
                    same_source_pairs.append((a, b))

        candidate_pairs = cross_source_pairs + same_source_pairs

        for a, b in candidate_pairs:
            _check_cancelled(state)

            id_lo, id_hi = (
                (a.id, b.id)
                if a.id < b.id
                else (b.id, a.id)
            )

            existing = repositories.get_relationship_between(
                db,
                id_lo,
                id_hi,
            )

            _check_cancelled(state)

            if existing:
                relationships_result.append({
                    "finding_a_id": existing.finding_a_id,
                    "finding_b_id": existing.finding_b_id,
                    "relationship": existing.relationship_type,
                    "explanation": existing.explanation,
                    "reused": True,
                })
                continue

            if new_comparisons >= MAX_COMPARISONS_PER_QUESTION:
                break

            try:
                claim_a = a.claim if a.id == id_lo else b.claim
                claim_b = b.claim if a.id == id_lo else a.claim

                comparison = _compare_with_retry(
                    ai_service,
                    claim_a,
                    claim_b,
                    cancellation_event=event,
                )

                _check_cancelled(state)

                relationship_type = comparison["relationship"]
                explanation = comparison.get("explanation", "")

                rel = repositories.create_finding_relationship(
                    db,
                    finding_a_id=id_lo,
                    finding_b_id=id_hi,
                    relationship_type=relationship_type,
                    explanation=explanation,
                )

                new_comparisons += 1

                relationships_result.append({
                    "finding_a_id": rel.finding_a_id,
                    "finding_b_id": rel.finding_b_id,
                    "relationship": rel.relationship_type,
                    "explanation": rel.explanation,
                    "reused": False,
                })

            except ResearchCancelled:
                raise

            except Exception as exc:
                errors.append({
                    "node": "compare_findings",
                    "message": (
                        f"Failed comparing findings "
                        f"{a.id} and {b.id}: {exc}"
                    ),
                })

        _check_cancelled(state)

        return {
            "relationships": relationships_result,
            "errors": errors,
        }

    finally:
        db.close()


def detect_contradictions_node(state: ResearchState) -> dict:
    """
    Read stored 'contradicts' relationships from SQLite and
    shape them into a report-ready structure.
    """
    from backend.db.database import SessionLocal
    from backend.db import repositories

    _check_cancelled(state)

    questions = state.get("research_questions", [])
    index = state.get("current_question_index", 0)
    errors = list(state.get("errors", []))

    if index >= len(questions):
        return {
            "contradictions": [],
            "contradictions_flagged": False,
            "errors": errors + [{
                "node": "detect_contradictions",
                "message": "Research question index is out of range.",
            }],
        }

    research_question_id = questions[index]["id"]
    db = SessionLocal()

    try:
        contradiction_relationships = (
            repositories.get_contradictions_for_question(
                db,
                research_question_id,
            )
        )

        _check_cancelled(state)

        findings = repositories.get_findings_for_question(
            db,
            research_question_id,
        )

        _check_cancelled(state)

        findings_by_id = {
            finding.id: finding
            for finding in findings
        }

        contradictions = []

        for rel in contradiction_relationships:
            _check_cancelled(state)

            try:
                finding_a = findings_by_id.get(rel.finding_a_id)
                finding_b = findings_by_id.get(rel.finding_b_id)

                if finding_a is None or finding_b is None:
                    errors.append({
                        "node": "detect_contradictions",
                        "message": (
                            f"Could not resolve findings for "
                            f"relationship {rel.id}."
                        ),
                    })
                    continue

                contradictions.append({
                    "relationship_id": rel.id,
                    "finding_a_id": finding_a.id,
                    "finding_a_claim": finding_a.claim,
                    "finding_a_source_id": finding_a.source_id,
                    "finding_b_id": finding_b.id,
                    "finding_b_claim": finding_b.claim,
                    "finding_b_source_id": finding_b.source_id,
                    "explanation": rel.explanation,
                })

            except ResearchCancelled:
                raise

            except Exception as exc:
                errors.append({
                    "node": "detect_contradictions",
                    "message": (
                        f"Failed to process relationship "
                        f"{rel.id}: {exc}"
                    ),
                })

        _check_cancelled(state)

        return {
            "contradictions": contradictions,
            "contradictions_flagged": len(contradictions) > 0,
            "errors": errors,
        }

    finally:
        db.close()


def generate_conclusion_node(state: ResearchState) -> dict:
    """
    Generate and persist a traceable conclusion for the current
    research question.
    """
    from backend.db.database import SessionLocal
    from backend.db import repositories

    _check_cancelled(state)

    questions = state.get("research_questions", [])
    index = state.get("current_question_index", 0)
    errors = list(state.get("errors", []))
    session_id = state.get("session_id")

    if index >= len(questions):
        return {
            "conclusions": [],
            "errors": errors + [{
                "node": "generate_conclusion",
                "message": "Research question index is out of range.",
            }],
        }

    research_question_id = questions[index]["id"]
    event = _get_cancellation_event(state)

    db = SessionLocal()
    ai_service = AIService()

    try:
        findings = repositories.get_findings_for_question(
            db,
            research_question_id,
        )

        _check_cancelled(state)

        if not findings:
            errors.append({
                "node": "generate_conclusion",
                "message": (
                    f"No findings yet for research_question_id "
                    f"{research_question_id}; skipping conclusion "
                    "rather than fabricating one."
                ),
            })

            return {
                "conclusions": [],
                "errors": errors,
            }

        finding_ids = [finding.id for finding in findings]

        relationships = repositories.get_relationships_for_findings(
            db,
            finding_ids,
        )

        _check_cancelled(state)

        findings_payload = [
            {
                "claim": finding.claim,
                "category": finding.category,
                "confidence": finding.confidence,
                "source_id": finding.source_id,
            }
            for finding in findings
        ]

        relationships_payload = [
            {
                "finding_a_id": relationship.finding_a_id,
                "finding_b_id": relationship.finding_b_id,
                "relationship": relationship.relationship_type,
                "explanation": relationship.explanation,
            }
            for relationship in relationships
        ]

        contradictions_flagged = any(
            relationship.relationship_type == "contradicts"
            for relationship in relationships
        )

        try:
            _check_cancelled(state)

            if event is not None:
                summary = ai_service.generate_conclusion(
                    findings_payload,
                    relationships_payload,
                    cancellation_event=event,
                )
            else:
                summary = ai_service.generate_conclusion(
                    findings_payload,
                    relationships_payload,
                )

            _check_cancelled(state)

        except ResearchCancelled:
            raise

        except Exception as exc:
            errors.append({
                "node": "generate_conclusion",
                "message": f"LLM conclusion generation failed: {exc}",
            })

            return {
                "conclusions": [],
                "errors": errors,
            }

        summary = (summary or "").strip()

        if not summary:
            errors.append({
                "node": "generate_conclusion",
                "message": (
                    "LLM returned an empty conclusion; nothing stored."
                ),
            })

            return {
                "conclusions": [],
                "errors": errors,
            }

        _check_cancelled(state)

        conclusion = repositories.create_conclusion(
            db,
            session_id=session_id,
            research_question_id=research_question_id,
            summary=summary,
            contradictions_flagged=contradictions_flagged,
            finding_ids=finding_ids,
        )

        _check_cancelled(state)

        return {
            "conclusions": [
                {
                    "id": conclusion.id,
                    "research_question_id": research_question_id,
                    "summary": conclusion.summary,
                    "contradictions_flagged": (
                        conclusion.contradictions_flagged
                    ),
                    "finding_ids": finding_ids,
                }
            ],
            "errors": errors,
        }

    except ResearchCancelled:
        raise

    except Exception as exc:
        errors.append({
            "node": "generate_conclusion",
            "message": f"Unexpected error: {exc}",
        })

        return {
            "conclusions": [],
            "errors": errors,
        }

    finally:
        db.close()


def advance_to_next_question_node(state: ResearchState) -> dict:
    """Move the pipeline to the next research question."""
    _check_cancelled(state)

    current_index = state.get("current_question_index", 0)

    return {
        "current_question_index": current_index + 1
    }


def has_more_questions(state: ResearchState) -> str:
    """Decide whether another research question remains."""
    _check_cancelled(state)

    current_index = state.get("current_question_index", 0)
    questions = state.get("research_questions", [])

    if current_index + 1 < len(questions):
        return "advance_to_next_question"

    return "end"


def route_after_knowledge_check(state: ResearchState) -> str:
    """Route to knowledge reuse or new source discovery."""
    _check_cancelled(state)

    if state.get("coverage_sufficient"):
        return "reuse_existing_findings"

    return "search_sources"


def build_research_graph():
    """Build and compile the nine-stage research workflow."""
    graph = StateGraph(ResearchState)

    graph.add_node("plan_research", plan_research_node)

    graph.add_node(
        "check_existing_knowledge",
        check_existing_knowledge_node,
    )

    graph.add_node(
        "reuse_existing_findings",
        reuse_existing_findings_node,
    )

    graph.add_node(
        "search_sources",
        search_sources_node,
    )

    graph.add_node(
        "collect_sources",
        collect_sources_node,
    )

    graph.add_node(
        "extract_findings",
        extract_findings_node,
    )

    graph.add_node(
        "compare_findings",
        compare_findings_node,
    )

    graph.add_node(
        "detect_contradictions",
        detect_contradictions_node,
    )

    graph.add_node(
        "generate_conclusion",
        generate_conclusion_node,
    )

    graph.add_node(
        "advance_to_next_question",
        advance_to_next_question_node,
    )

    graph.add_edge(START, "plan_research")

    graph.add_edge(
        "plan_research",
        "check_existing_knowledge",
    )

    graph.add_conditional_edges(
        "check_existing_knowledge",
        route_after_knowledge_check,
        {
            "reuse_existing_findings": "reuse_existing_findings",
            "search_sources": "search_sources",
        },
    )

    graph.add_edge(
        "reuse_existing_findings",
        "compare_findings",
    )

    graph.add_edge(
        "search_sources",
        "collect_sources",
    )

    graph.add_edge(
        "collect_sources",
        "extract_findings",
    )

    graph.add_edge(
        "extract_findings",
        "compare_findings",
    )

    graph.add_edge(
        "compare_findings",
        "detect_contradictions",
    )

    graph.add_edge(
        "detect_contradictions",
        "generate_conclusion",
    )

    graph.add_conditional_edges(
        "generate_conclusion",
        has_more_questions,
        {
            "advance_to_next_question": "advance_to_next_question",
            "end": END,
        },
    )

    graph.add_edge(
        "advance_to_next_question",
        "check_existing_knowledge",
    )

    return graph.compile()
