"""
Enterprise AI Research Agent - Streamlit UI

Run:
    streamlit run frontend/app.py

Architecture:
    USER INTERFACE -> FASTAPI -> LANGGRAPH -> AI / DATA / KNOWLEDGE

The frontend is a thin client. All orchestration, database
operations, and AI processing remain in the backend.
"""

import os
from datetime import datetime

import requests
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

API_KEY = os.getenv("API_KEY", "").strip()

REQUEST_TIMEOUT = 20
REFRESH_INTERVAL = 4

st.set_page_config(
    page_title="Enterprise AI Research Agent",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,0.2);
    }

    .hero {
        padding: 1.7rem;
        border-radius: 14px;
        background: linear-gradient(
            120deg,
            rgba(55,90,160,0.17),
            rgba(70,130,180,0.06)
        );
        border: 1px solid rgba(128,128,128,0.2);
        margin-bottom: 1.5rem;
    }

    .hero-title {
        font-size: 2.1rem;
        font-weight: 750;
        margin-bottom: 0.4rem;
    }

    .hero-description {
        font-size: 0.95rem;
        opacity: 0.8;
    }

    .section-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.65;
        font-weight: 600;
    }

    div[data-testid="stMetric"] {
        padding: 0.8rem;
        border: 1px solid rgba(128,128,128,0.2);
        border-radius: 12px;
    }

    div[data-testid="stExpander"] {
        border-radius: 10px;
    }

    .footer {
        text-align: center;
        opacity: 0.55;
        font-size: 0.8rem;
        padding-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# API HELPERS
# ============================================================

def request_headers():
    """Return optional API authentication headers."""
    if API_KEY:
        return {"X-API-Key": API_KEY}
    return {}


def unwrap(data):
    """Handle ordinary JSON and wrapped list responses."""
    if isinstance(data, dict) and "value" in data and "Count" in data:
        return data["value"]
    return data


def api_get(path):
    response = requests.get(
        f"{API_BASE_URL}{path}",
        headers=request_headers(),
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return unwrap(response.json())


def api_post(path, payload=None):
    response = requests.post(
        f"{API_BASE_URL}{path}",
        json=payload,
        headers=request_headers(),
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def start_research(question):
    return api_post(
        "/research",
        {"question": question},
    )


def cancel_research(session_id):
    return api_post(
        f"/research/{session_id}/cancel",
    )


def get_session(session_id):
    return api_get(f"/research/{session_id}")


def get_sessions():
    return api_get("/research")


def get_findings(session_id):
    return api_get(f"/research/{session_id}/findings")


def get_conclusions(session_id):
    return api_get(f"/research/{session_id}/conclusions")


def get_contradictions(session_id):
    return api_get(f"/research/{session_id}/contradictions")


# ============================================================
# SESSION STATE
# ============================================================

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "auto_refresh" not in st.session_state:
    st.session_state.auto_refresh = True


# ============================================================
# GENERAL HELPERS
# ============================================================

def show_api_error(action, exc):
    """Display useful API errors, including missing sessions."""
    status_code = getattr(
        getattr(exc, "response", None),
        "status_code",
        None,
    )

    if status_code == 404:
        st.warning(
            f"{action}: the requested session or resource was not found (404)."
        )
        return

    if status_code == 401 or status_code == 403:
        st.error(
            f"{action}: API authentication failed. Check the API key configuration."
        )
        return

    st.error(
        f"{action} failed. Check the backend at {API_BASE_URL}."
    )

    with st.expander("Technical details"):
        st.code(str(exc))


def format_timestamp(value):
    if not value:
        return "Not available"

    return str(value).replace("T", " ")[:19]


def get_status_color(status):
    return {
        "complete": "green",
        "failed": "red",
        "planning": "blue",
        "researching": "orange",
        "cancelling": "orange",
        "cancelled": "gray",
    }.get(str(status).lower(), "gray")


def confidence_label(value):
    """Normalize text and numeric confidence values."""
    if value is None:
        return "Unknown"

    if isinstance(value, (int, float)):
        if 0 <= value <= 1:
            if value >= 0.75:
                return "High"
            if value >= 0.45:
                return "Medium"
            return "Low"

        if 0 <= value <= 100:
            if value >= 75:
                return "High"
            if value >= 45:
                return "Medium"
            return "Low"

    normalized = str(value).strip().lower()

    if normalized in ("high", "medium", "low"):
        return normalized.title()

    return str(value)


# ============================================================
# SIDEBAR — NAVIGATION AND SESSION HISTORY
# ============================================================

with st.sidebar:

    st.title("🔎 Research Agent")
    st.caption("Enterprise Research Intelligence")

    st.divider()

    st.subheader("Session History")

    if st.button(
        "↻ Refresh History",
        use_container_width=True,
    ):
        st.rerun()

    try:
        sessions = get_sessions()

        if not isinstance(sessions, list):
            sessions = []

        if not sessions:
            st.caption("No research sessions available.")

        for item in sessions:
            sid = item.get("session_id")

            if sid is None:
                continue

            question_text = item.get(
                "question",
                "Untitled research",
            )

            status = str(
                item.get("status", "unknown")
            ).upper()

            short_question = (
                question_text[:42] + "..."
                if len(question_text) > 42
                else question_text
            )

            is_active = sid == st.session_state.session_id

            if st.button(
                f"#{sid}  {short_question}",
                key=f"history_{sid}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.session_id = sid
                st.rerun()

            st.caption(
                f"{status} · {format_timestamp(item.get('created_at'))}"
            )

    except requests.exceptions.RequestException as exc:
        st.warning("Session history is currently unavailable.")

    st.divider()

    st.subheader("Load Session by ID")

    with st.form("load_session_form"):
        session_id_input = st.number_input(
            "Session ID",
            min_value=1,
            step=1,
            value=max(
                1,
                int(st.session_state.session_id or 1),
            ),
        )

        load_button = st.form_submit_button(
            "Load Session",
            use_container_width=True,
        )

        if load_button:
            try:
                get_session(int(session_id_input))
                st.session_state.session_id = int(session_id_input)
                st.rerun()

            except requests.exceptions.RequestException as exc:
                show_api_error("Loading session", exc)

    st.divider()

    st.subheader("Settings")

    st.session_state.auto_refresh = st.checkbox(
        "Auto-refresh active research",
        value=st.session_state.auto_refresh,
        help="Automatically check active research every few seconds.",
    )

    st.divider()

    st.caption("Backend connection")
    st.caption(API_BASE_URL)


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">
            Enterprise AI Research Agent
        </div>
        <div class="hero-description">
            Transform complex questions into structured,
            evidence-backed research with intelligent analysis.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MAIN WORKSPACE — NEW RESEARCH
# ============================================================

st.markdown("### Start New Research")

st.caption(
    "Enter a research question. The agent will plan the investigation, "
    "collect evidence, compare findings, and generate conclusions."
)

with st.form("main_research_form", clear_on_submit=True):

    research_question = st.text_area(
        "What would you like to research?",
        placeholder=(
            "Example: What are the major applications of "
            "retrieval-augmented generation in enterprise knowledge management?"
        ),
        height=115,
        max_chars=2000,
    )

    submit_col, info_col = st.columns([1, 3])

    with submit_col:
        start_button = st.form_submit_button(
            "🚀 Start Research",
            type="primary",
            use_container_width=True,
        )

    with info_col:
        st.caption(
            "The research pipeline runs in the backend. "
            "You can monitor its status below."
        )

    if start_button:

        if not research_question.strip():
            st.warning("Please enter a research question.")

        else:
            try:
                with st.spinner("Creating research session..."):
                    result = start_research(
                        research_question.strip()
                    )

                st.session_state.session_id = result["session_id"]
                st.session_state.auto_refresh = True

                st.success(
                    f"Research started successfully. "
                    f"Session ID: {result['session_id']}"
                )

                st.rerun()

            except requests.exceptions.RequestException as exc:
                show_api_error("Starting research", exc)

            except (KeyError, ValueError) as exc:
                st.error(f"Unexpected backend response: {exc}")


# ============================================================
# HOW IT WORKS
# ============================================================

with st.expander("How the research agent works"):

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 1. Plan")
        st.write(
            "Break the main research question into "
            "focused sub-questions across different dimensions."
        )

    with col2:
        st.markdown("#### 2. Investigate")
        st.write(
            "Search sources, reuse existing knowledge, "
            "and extract relevant findings."
        )

    with col3:
        st.markdown("#### 3. Analyze")
        st.write(
            "Compare evidence, detect contradictions, "
            "and generate traceable conclusions."
        )


st.divider()


# ============================================================
# RESEARCH RESULTS
# ============================================================

if not st.session_state.session_id:

    st.info(
        "Your research results will appear here. "
        "Start a new research session or select a previous session "
        "from the sidebar."
    )

else:

    session_id = st.session_state.session_id

    # Fetch the current status to decide whether automatic
    # fragment refresh should be enabled.
    try:
        initial_session = get_session(session_id)

    except requests.exceptions.RequestException as exc:
        show_api_error(f"Loading session {session_id}", exc)
        initial_session = None

    if initial_session:

        initial_status = str(
            initial_session.get("status", "unknown")
        ).lower()

        is_running = initial_status in (
            "planning",
            "researching",
            "cancelling",
        )

        refresh_enabled = (
            is_running and st.session_state.auto_refresh
        )

        # ----------------------------------------------------
        # FRAGMENT — non-blocking automatic status refresh
        # ----------------------------------------------------

        @st.fragment(
            run_every=REFRESH_INTERVAL if refresh_enabled else None
        )
        def render_research_session():

            try:
                session = get_session(session_id)

            except requests.exceptions.RequestException as exc:
                show_api_error("Refreshing research session", exc)
                return

            status = str(
                session.get("status", "unknown")
            ).lower()

            st.markdown(f"### Research Session #{session_id}")

            st.markdown(
                f"**Research question:** {session.get('question', '')}"
            )

            details_col1, details_col2 = st.columns(2)

            with details_col1:
                color = get_status_color(status)

                st.markdown("**Current status**")
                st.markdown(
                    f":{color}[**{status.upper()}**]"
                )

            with details_col2:
                st.markdown("**Created**")
                st.write(
                    format_timestamp(session.get("created_at"))
                )

            # Allow cancellation while the pipeline is active.
            if status in ("planning", "researching"):
                if st.button(
                    "Cancel Research",
                    key=f"cancel_research_{session_id}",
                    type="secondary",
                    use_container_width=True,
                ):
                    try:
                        result = cancel_research(session_id)
                        st.info(
                            result.get(
                                "message",
                                "Cancellation requested.",
                            )
                        )
                        st.rerun(scope="app")

                    except requests.exceptions.RequestException as exc:
                        show_api_error("Cancelling research", exc)

            elif status == "cancelling":
                st.warning(
                    "Cancellation requested. Waiting for the "
                    "research pipeline to stop safely..."
                )

            # Stop polling after reaching a terminal status.
            if status not in (
                "planning",
                "researching",
                "cancelling",
            ) and refresh_enabled:
                st.rerun(scope="app")

            if status == "complete":
                st.success("Research completed successfully.")

            elif status == "cancelled":
                st.warning(
                    "Research was cancelled. Any findings and "
                    "conclusions saved before cancellation are shown below."
                )

            elif status == "failed":
                st.error(
                    "Research failed. Check backend logs for details."
                )

            elif status in ("planning", "researching"):
                if st.session_state.auto_refresh:
                    st.info(
                        f"Research is running. Status refreshes "
                        f"automatically every {REFRESH_INTERVAL} seconds."
                    )
                else:
                    st.info("Research is running.")

                    if st.button(
                        "Refresh Research Status",
                        key=f"refresh_{session_id}",
                    ):
                        st.rerun()

            elif status == "cancelling":

                pass

            else:
                st.warning(
                    f"Unrecognized research status: {status}"
                )

            # Fetch results when available.
            if status not in (
                "complete",
                "failed",
                "researching",
                "cancelling",
                "cancelled",
            ):
                return

            try:
                findings_groups = get_findings(session_id)
                if not isinstance(findings_groups, list):
                    findings_groups = []

            except requests.exceptions.RequestException as exc:
                show_api_error("Loading findings", exc)
                findings_groups = []

            try:
                conclusions = get_conclusions(session_id)
                if not isinstance(conclusions, list):
                    conclusions = []

            except requests.exceptions.RequestException as exc:
                show_api_error("Loading conclusions", exc)
                conclusions = []

            try:
                contradictions = get_contradictions(session_id)
                if not isinstance(contradictions, list):
                    contradictions = []

            except requests.exceptions.RequestException as exc:
                show_api_error("Loading contradictions", exc)
                contradictions = []

            # ------------------------------------------------
            # BUILD LOOKUPS AND METRICS
            # ------------------------------------------------

            finding_lookup = {}
            confidence_counts = {
                "High": 0,
                "Medium": 0,
                "Low": 0,
                "Unknown": 0,
            }

            total_findings = 0

            for group in findings_groups:

                for finding in group.get("findings", []):

                    finding_id = finding.get("id")

                    if finding_id is not None:
                        finding_lookup[finding_id] = finding.get(
                            "claim",
                            "Claim unavailable",
                        )

                    total_findings += 1

                    confidence = confidence_label(
                        finding.get("confidence")
                    )

                    confidence_counts.setdefault(confidence, 0)
                    confidence_counts[confidence] += 1

            total_dimensions = len(findings_groups)
            total_conclusions = len(conclusions)
            total_contradictions = len(contradictions)

            # ------------------------------------------------
            # RESEARCH OVERVIEW
            # ------------------------------------------------

            st.divider()
            st.markdown("### Research Overview")

            metric1, metric2, metric3, metric4 = st.columns(4)

            metric1.metric(
                "Dimensions",
                total_dimensions,
            )

            metric2.metric(
                "Findings",
                total_findings,
            )

            metric3.metric(
                "Conclusions",
                total_conclusions,
            )

            metric4.metric(
                "Contradictions",
                total_contradictions,
            )

            with st.expander("Finding Confidence Summary"):

                confidence_col1, confidence_col2, confidence_col3 = (
                    st.columns(3)
                )

                confidence_col1.metric(
                    "High",
                    confidence_counts["High"],
                )

                confidence_col2.metric(
                    "Medium",
                    confidence_counts["Medium"],
                )

                confidence_col3.metric(
                    "Low",
                    confidence_counts["Low"],
                )

            # ------------------------------------------------
            # RESULT TABS
            # ------------------------------------------------

            tab_findings, tab_conclusions, tab_contradictions = (
                st.tabs(
                    [
                        f"Findings ({total_findings})",
                        f"Conclusions ({total_conclusions})",
                        f"Contradictions ({total_contradictions})",
                    ]
                )
            )

            # =================================================
            # FINDINGS TAB
            # =================================================

            with tab_findings:

                st.markdown("### Research Findings")

                st.caption(
                    "Evidence extracted and grouped by research dimension."
                )

                if not findings_groups:
                    st.info("No findings are available yet.")

                for index, group in enumerate(findings_groups):

                    dimension = group.get("dimension") or "General"

                    sub_question = group.get(
                        "sub_question",
                        "No sub-question available",
                    )

                    findings = group.get("findings", [])

                    with st.expander(
                        f"{dimension.title()} · {len(findings)} findings",
                        expanded=(index == 0),
                    ):

                        st.markdown(
                            f"**Research question:** {sub_question}"
                        )

                        if not findings:
                            st.caption(
                                "No findings in this dimension."
                            )
                            continue

                        for finding_index, finding in enumerate(findings):

                            confidence = confidence_label(
                                finding.get("confidence")
                            )

                            st.markdown(
                                f"**{finding.get('category') or 'Uncategorized'}**"
                            )

                            st.write(
                                finding.get(
                                    "claim",
                                    "Claim unavailable",
                                )
                            )

                            info_col1, info_col2 = st.columns(2)

                            with info_col1:
                                st.caption(
                                    f"Confidence: {confidence}"
                                )

                            with info_col2:
                                st.caption(
                                    f"Source ID: "
                                    f"{finding.get('source_id', 'N/A')}"
                                )

                            if finding_index < len(findings) - 1:
                                st.divider()

            # =================================================
            # CONCLUSIONS TAB
            # =================================================

            with tab_conclusions:

                st.markdown("### Research Conclusions")

                st.caption(
                    "Summaries generated from collected research evidence."
                )

                conclusion_lookup = {
                    item.get("research_question_id"): item
                    for item in conclusions
                }

                matched_ids = set()

                if not conclusions:
                    st.info("No conclusions are available yet.")

                for index, group in enumerate(findings_groups):

                    rq_id = group.get("research_question_id")

                    dimension = group.get("dimension") or "General"

                    conclusion = conclusion_lookup.get(rq_id)

                    with st.expander(
                        dimension.title(),
                        expanded=(index == 0),
                    ):

                        if not conclusion:
                            st.caption(
                                "No conclusion generated for this dimension."
                            )
                            continue

                        matched_ids.add(rq_id)

                        if conclusion.get("contradictions_flagged"):
                            st.warning(
                                "Conflicting evidence was flagged "
                                "for this research dimension."
                            )

                        st.write(
                            conclusion.get(
                                "summary",
                                "No summary available.",
                            )
                        )

                # Display conclusions that do not match a
                # currently returned research question.
                unmatched = [
                    item
                    for item in conclusions
                    if item.get("research_question_id") not in matched_ids
                ]

                if unmatched:

                    with st.expander(
                        f"Other / Unmapped Conclusions ({len(unmatched)})"
                    ):

                        for item in unmatched:

                            st.markdown(
                                "**Research question ID:** "
                                f"{item.get('research_question_id', 'N/A')}"
                            )

                            if item.get("contradictions_flagged"):
                                st.warning(
                                    "Conflicting evidence was flagged."
                                )

                            st.write(
                                item.get(
                                    "summary",
                                    "No summary available.",
                                )
                            )

                            st.divider()

            # =================================================
            # CONTRADICTIONS TAB
            # =================================================

            with tab_contradictions:

                st.markdown("### Contradiction Analysis")

                st.caption(
                    "Conflicting claims identified during evidence comparison."
                )

                if not contradictions:

                    st.success(
                        "No contradictions detected in this session."
                    )

                for contradiction in contradictions:

                    finding_a_id = contradiction.get("finding_a_id")
                    finding_b_id = contradiction.get("finding_b_id")

                    claim_a = finding_lookup.get(
                        finding_a_id,
                        f"Finding {finding_a_id}",
                    )

                    claim_b = finding_lookup.get(
                        finding_b_id,
                        f"Finding {finding_b_id}",
                    )

                    with st.container(border=True):

                        st.markdown(
                            f"**Finding {finding_a_id}**"
                        )

                        st.write(claim_a)

                        st.markdown("**Contradicts**")

                        st.markdown(
                            f"**Finding {finding_b_id}**"
                        )

                        st.write(claim_b)

                        explanation = contradiction.get("explanation")

                        if explanation:
                            st.info(explanation)

                        st.caption(
                            "Relationship ID: "
                            f"{contradiction.get('relationship_id', 'N/A')}"
                        )

        # ----------------------------------------------------
        # RENDER THE SESSION FRAGMENT
        # ----------------------------------------------------

        render_research_session()


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        Enterprise AI Research Agent |
        Powered by FastAPI, LangGraph, and Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
