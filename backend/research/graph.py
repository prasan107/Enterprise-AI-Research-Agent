import logging
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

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


def plan_research_node(state: ResearchState) -> dict:
    """Generate and persist research sub-questions using AIService."""

    from backend.db.database import SessionLocal
    from backend.db import repositories

    question = state["original_question"]

    try:
        result = AIService().plan_research(question)

        db = SessionLocal()

        try:
            session_id = state.get("session_id")

            if not session_id:
                raise ValueError(
                    "session_id is required to persist research questions."
                )

            research_questions = []

            for item in result["sub_questions"]:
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

            return {
                "research_questions": research_questions,
                "current_question_index": 0,
            }

        finally:
            db.close()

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
    Check ChromaDB for findings that are semantically relevant
    to the current research sub-question.

    Coverage is considered sufficient when we have:
    - at least 3 relevant findings
    - from at least 2 distinct sources
    - matching research dimensions
    """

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

        # Normalize dimensions so "Cost", "cost", and " cost "
        # are treated as the same value.
        current_dimension_norm = (
            (current_dimension or "")
            .strip()
            .lower()
        )

        chroma = get_chroma_service()

        findings = chroma.search_similar_findings(
            query_text=sub_question,
            n_results=5,
            similarity_threshold=0.68,
        )

        # Only findings from the same research dimension can be
        # reused as sufficient coverage for this sub-question.
        dimension_matched_findings = [
            finding
            for finding in findings
            if (
                (finding.get("dimension") or "")
                .strip()
                .lower()
                == current_dimension_norm
            )
        ]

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
            finding_dimension = (
                (finding.get("dimension") or "")
                .strip()
                .lower()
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

        return {
            "existing_findings": dimension_matched_findings,
            "coverage_sufficient": coverage_sufficient,
        }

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
    Materializes ChromaDB knowledge-reuse matches as real Finding rows
    under the CURRENT research question. Without this, coverage_sufficient
    is just a flag with no effect - compare_findings/generate_conclusion
    query SQLite by research_question_id, and reused findings from
    ChromaDB belong to a DIFFERENT question's id until copied here.
    """
    from backend.db.database import SessionLocal
    from backend.db import repositories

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
            if match.get("research_question_id") == current_research_question_id:
                continue  # already belongs to this question - nothing to copy

            original = repositories.get_finding(db, match["finding_id"])
            if original is None:
                errors.append({
                    "node": "reuse_existing_findings",
                    "message": f"ChromaDB referenced finding_id {match['finding_id']} which no longer exists in SQLite; skipped.",
                })
                continue

            try:
                copied = repositories.create_finding(
                    db,
                    research_question_id=current_research_question_id,
                    source_id=original.source_id,   # preserves REAL traceability to the original source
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
            except Exception as exc:
                errors.append({
                    "node": "reuse_existing_findings",
                    "message": f"Failed to copy finding {original.id}: {exc}",
                })

        return {
            "existing_findings": reused,
            "errors": errors,
        }
    finally:
        db.close()

def _search_with_retry(provider, query: str, max_results: int = 3):
    """
    Execute a search with limited retries for temporary failures.

    Raises the final exception if every attempt fails.
    """
    last_error = None

    for attempt in range(MAX_SEARCH_RETRIES):
        try:
            return provider.search(
                query=query,
                max_results=max_results,
            )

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

            time.sleep(delay)

    raise last_error


def _compare_with_retry(
    ai_service: AIService,
    claim_a: str,
    claim_b: str,
):
    """
    Compare two findings with limited retries.

    This is useful for temporary provider timeouts or connection
    failures without repeating successful comparisons.
    """
    last_error = None

    for attempt in range(MAX_COMPARISON_RETRIES):
        try:
            return ai_service.compare_findings(
                claim_a,
                claim_b,
            )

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

            time.sleep(delay)

    raise last_error

def search_sources_node(state: ResearchState) -> dict:
    """Search for new evidence when existing knowledge is insufficient."""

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

        # Generate targeted queries.
        queries = AIService().generate_search_queries(sub_question)

        provider = get_search_provider()

        discovered_sources = []
        errors = list(state.get("errors", []))

        # Search each generated query with retry protection.
        for query in queries[:2]:
            try:
                results = _search_with_retry(
                    provider,
                    query=query,
                    max_results=3,
                )

                discovered_sources.extend(results)

            except Exception as exc:
                errors.append(
                    {
                        "node": "search_sources",
                        "message": (
                            f"Search failed for '{query}' "
                            f"after {MAX_SEARCH_RETRIES} attempts: {exc}"
                        ),
                    }
                )

        # Remove duplicate URLs.
        unique_sources = []
        seen_urls = set()

        for source in discovered_sources:
            url = source.get("url", "").strip()

            if url and url not in seen_urls:
                seen_urls.add(url)
                unique_sources.append(source)

        return {
            "search_queries": queries[:2],
            "discovered_sources": unique_sources,
            "errors": errors,
        }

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
    """
    Persist discovered web sources in SQLite.

    Existing URLs are reused instead of inserted again.
    A failure for one source is recorded without stopping the pipeline.
    """

    from backend.db.database import SessionLocal
    from backend.db import repositories

    discovered_sources = state.get("discovered_sources", [])

    stored_source_ids = []
    errors = list(state.get("errors", []))

    db = SessionLocal()

    try:
        for source in discovered_sources:
            try:
                url = (source.get("url") or "").strip()

                if not url:
                    errors.append(
                        {
                            "node": "collect_sources",
                            "message": "Skipped source with missing URL.",
                        }
                    )
                    continue

                # Reuse an existing source if this URL is already stored.
                existing = repositories.get_source_by_url(db, url)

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

                new_source = repositories.create_source(
                    db,
                    **source_data,
                )

                stored_source_ids.append(new_source.id)

            except Exception as exc:
                errors.append(
                    {
                        "node": "collect_sources",
                        "message": f"Failed to store source: {exc}",
                    }
                )

        return {
            "stored_source_ids": stored_source_ids,
            "errors": errors,
        }

    finally:
        db.close()

def extract_findings_node(state: ResearchState) -> dict:
    """
    For the current sub-question, take its newly-collected sources
    (stored_source_ids) and extract structured findings from each,
    via AIService. Findings are stored in SQLite and embedded into
    ChromaDB so future sub-questions can reuse them.

    A failure extracting from one source does not stop the node -
    it's logged to errors and the remaining sources are still processed.
    """
    from backend.db.database import SessionLocal
    from backend.db import repositories
    from backend.services.ai_service import AIService
    from backend.services.chroma_service import get_chroma_service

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

    db = SessionLocal()
    ai_service = AIService()
    chroma = get_chroma_service()

    try:
        for source_id in stored_source_ids:
            try:
                source = repositories.get_source(db, source_id)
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
                        "message": f"Source id {source_id} has no content to extract from.",
                    })
                    continue

                content_for_llm = raw_content[:MAX_SOURCE_CONTENT_CHARS]

                raw_findings = ai_service.extract_findings(content_for_llm, sub_question)

                if not raw_findings:
                    continue

                for f in raw_findings:
                    claim = (f.get("claim") or "").strip()
                    if not claim:
                        errors.append({
                            "node": "extract_findings",
                            "message": f"Skipped empty claim from source id {source_id}.",
                        })
                        continue

                    category = (f.get("category") or "").strip()
                    if not category:
                        errors.append({
                            "node": "extract_findings",
                            "message": f"Skipped finding without category from source id {source_id}.",
                        })
                        continue

                    confidence = (f.get("confidence") or "").strip()
                    if confidence not in {"High", "Medium", "Low"}:
                        errors.append({
                            "node": "extract_findings",
                            "message": (
                                f"Skipped finding with invalid confidence "
                                f"'{confidence}' from source id {source_id}."
                            ),
                        })
                        continue

                    finding = repositories.create_finding(
                        db,
                        research_question_id=research_question_id,
                        source_id=source_id,
                        claim=claim,
                        category=category,
                        confidence=confidence,
                    )

                    try:
                        chroma.add_finding(
                            finding_id=finding.id,
                            claim=claim,
                            research_question_id=research_question_id,
                            source_id=source_id,
                            dimension=dimension,
                        )
                    except Exception as embed_exc:
                        errors.append({
                            "node": "extract_findings",
                            "message": f"Finding {finding.id} stored in SQLite but ChromaDB embedding failed: {embed_exc}",
                        })

                    extracted_findings.append({
                        "id": finding.id,
                        "claim": claim,
                        "category": category,
                        "confidence": confidence,
                        "source_id": source_id,
                    })

            except Exception as exc:
                errors.append({
                    "node": "extract_findings",
                    "message": f"Failed to extract findings from source id {source_id}: {exc}",
                })

        return {
            "extracted_findings": extracted_findings,
            "errors": errors,
        }

    finally:
        db.close()

def compare_findings_node(state: ResearchState) -> dict:
    """
    Compare findings for the current sub-question pairwise.

    Cross-source pairs are prioritized because comparisons between
    independent sources are generally more useful for detecting
    agreement or contradiction.

    Existing relationships are reused without making another LLM call.
    Only new LLM comparisons count toward the comparison limit.
    """

    from backend.db.database import SessionLocal
    from backend.db import repositories
    from backend.services.ai_service import AIService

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

    db = SessionLocal()
    ai_service = AIService()

    relationships_result = []
    new_comparisons = 0

    try:
        findings = repositories.get_findings_for_question(
            db,
            research_question_id,
        )

        if len(findings) < 2:
            return {
                "relationships": [],
                "errors": errors,
            }

        # Build candidate pairs.
        # Cross-source pairs are prioritized over same-source pairs.
        cross_source_pairs = []
        same_source_pairs = []

        for i in range(len(findings)):
            for j in range(i + 1, len(findings)):
                a = findings[i]
                b = findings[j]

                if a.source_id != b.source_id:
                    cross_source_pairs.append((a, b))
                else:
                    same_source_pairs.append((a, b))

        candidate_pairs = (
            cross_source_pairs + same_source_pairs
        )

        for a, b in candidate_pairs:

            # Canonical ordering ensures each pair has one
            # consistent database representation.
            id_lo, id_hi = (
                (a.id, b.id)
                if a.id < b.id
                else (b.id, a.id)
            )

            # Reuse an existing comparison without another LLM call.
            existing = repositories.get_relationship_between(
                db,
                id_lo,
                id_hi,
            )

            if existing:
                relationships_result.append(
                    {
                        "finding_a_id": existing.finding_a_id,
                        "finding_b_id": existing.finding_b_id,
                        "relationship": existing.relationship_type,
                        "explanation": existing.explanation,
                        "reused": True,
                    }
                )
                continue

            # The cap applies only to NEW LLM calls.
            if new_comparisons >= MAX_COMPARISONS_PER_QUESTION:
                break

            try:
                claim_a = (
                    a.claim
                    if a.id == id_lo
                    else b.claim
                )

                claim_b = (
                    b.claim
                    if a.id == id_lo
                    else a.claim
                )

                comparison = _compare_with_retry(
                    ai_service,
                    claim_a,
                    claim_b,
                )

                relationship_type = comparison["relationship"]

                explanation = comparison.get(
                    "explanation",
                    "",
                )

                rel = repositories.create_finding_relationship(
                    db,
                    finding_a_id=id_lo,
                    finding_b_id=id_hi,
                    relationship_type=relationship_type,
                    explanation=explanation,
                )

                new_comparisons += 1

                relationships_result.append(
                    {
                        "finding_a_id": rel.finding_a_id,
                        "finding_b_id": rel.finding_b_id,
                        "relationship": rel.relationship_type,
                        "explanation": rel.explanation,
                        "reused": False,
                    }
                )

            except Exception as exc:

                errors.append(
                    {
                        "node": "compare_findings",
                        "message": (
                            f"Failed comparing findings "
                            f"{a.id} and {b.id}: {exc}"
                        ),
                    }
                )

        return {
            "relationships": relationships_result,
            "errors": errors,
        }

    finally:
        db.close()

def detect_contradictions_node(state: ResearchState) -> dict:
    """
    Deterministic filter/shaping step - NOT an LLM call.

    compare_findings_node already performs the interpretive classification
    (supports / contradicts / partial_overlap / unclear). This node reads
    only the stored 'contradicts' relationships from SQLite and shapes them
    into a report-ready structure.

    SQLite is treated as the authoritative source rather than relying only
    on in-memory LangGraph state, so this node can also work after a resumed
    or restarted run.
    """
    from backend.db.database import SessionLocal
    from backend.db import repositories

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

        # Fetch findings once and build an ID lookup.
        findings = repositories.get_findings_for_question(
            db,
            research_question_id,
        )

        findings_by_id = {
            finding.id: finding
            for finding in findings
        }

        contradictions = []

        for rel in contradiction_relationships:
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

            except Exception as exc:
                errors.append({
                    "node": "detect_contradictions",
                    "message": (
                        f"Failed to process relationship "
                        f"{rel.id}: {exc}"
                    ),
                })

        return {
            "contradictions": contradictions,
            "contradictions_flagged": len(contradictions) > 0,
            "errors": errors,
        }

    finally:
        db.close()

def generate_conclusion_node(state: ResearchState) -> dict:
    """
    Synthesizes a conclusion for the current sub-question from all its
    findings and relationships.

    Stores the result in SQLite with the traceability chain:

        Conclusion
            -> ConclusionFinding
                -> Finding
                    -> Source

    If there are no findings, no conclusion is fabricated.
    """
    from backend.db.database import SessionLocal
    from backend.db import repositories
    from backend.services.ai_service import AIService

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

    db = SessionLocal()
    ai_service = AIService()

    try:
        findings = repositories.get_findings_for_question(
            db,
            research_question_id
        )

        if not findings:
            errors.append({
                "node": "generate_conclusion",
                "message": (
                    f"No findings yet for research_question_id "
                    f"{research_question_id}; skipping conclusion rather "
                    f"than fabricating one."
                ),
            })

            return {
                "conclusions": [],
                "errors": errors,
            }

        finding_ids = [finding.id for finding in findings]

        relationships = repositories.get_relationships_for_findings(
            db,
            finding_ids
        )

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
            summary = ai_service.generate_conclusion(
                findings_payload,
                relationships_payload,
            )

        except Exception as exc:
            errors.append({
                "node": "generate_conclusion",
                "message": (
                    f"LLM conclusion generation failed: {exc}"
                ),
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

        conclusion = repositories.create_conclusion(
            db,
            session_id=session_id,
            research_question_id=research_question_id,
            summary=summary,
            contradictions_flagged=contradictions_flagged,
            finding_ids=finding_ids,
        )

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
    """
    Move the pipeline to the next research question after the current
    question has completed all research stages.
    """
    current_index = state.get("current_question_index", 0)

    return {
        "current_question_index": current_index + 1
    }

def has_more_questions(state: ResearchState) -> str:
    """
    Decide whether another research question remains to be processed.
    """
    current_index = state.get("current_question_index", 0)
    questions = state.get("research_questions", [])

    if current_index + 1 < len(questions):
        return "advance_to_next_question"

    return "end"

def route_after_knowledge_check(state: ResearchState) -> str:
    if state.get("coverage_sufficient"):
        return "reuse_existing_findings"
    return "search_sources"

def build_research_graph():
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