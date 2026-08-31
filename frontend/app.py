"""
Enterprise AI Research Agent - Streamlit UI

Run with:
    streamlit run frontend/app.py

Assumes the FastAPI backend is already running (default: http://127.0.0.1:8000).
Set API_BASE_URL as an environment variable to point elsewhere.

This UI satisfies the brief's mandatory architecture requirement:
    USER INTERFACE -> APPLICATION/API LAYER -> AI INTELLIGENCE -> DATA/KNOWLEDGE

It is a thin client: all state, orchestration, and AI logic live in the
FastAPI backend. This app only calls HTTP endpoints and renders results -
it does not talk to the database, ChromaDB, or Groq directly.
"""
import os
import time

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Enterprise AI Research Agent", layout="wide")


# ---------------------------------------------------------------------
# API helper functions - thin wrappers, no business logic here
# ---------------------------------------------------------------------

def _unwrap(data):
    """
    Defensive helper: if a response ever comes back wrapped as
    {"value": [...], "Count": N} (a PowerShell serialization artifact
    seen during manual testing, not expected from a Python client),
    unwrap it. Otherwise return as-is.
    """
    if isinstance(data, dict) and "value" in data and "Count" in data:
        return data["value"]
    return data


def start_research(question: str) -> dict:
    resp = requests.post(f"{API_BASE_URL}/research", json={"question": question}, timeout=15)
    resp.raise_for_status()
    return resp.json()


def get_session(session_id: int) -> dict:
    resp = requests.get(f"{API_BASE_URL}/research/{session_id}", timeout=15)
    resp.raise_for_status()
    return resp.json()


def get_findings(session_id: int) -> list:
    resp = requests.get(f"{API_BASE_URL}/research/{session_id}/findings", timeout=15)
    resp.raise_for_status()
    return _unwrap(resp.json())


def get_conclusions(session_id: int) -> list:
    resp = requests.get(f"{API_BASE_URL}/research/{session_id}/conclusions", timeout=15)
    resp.raise_for_status()
    return _unwrap(resp.json())


def get_contradictions(session_id: int) -> list:
    resp = requests.get(f"{API_BASE_URL}/research/{session_id}/contradictions", timeout=15)
    resp.raise_for_status()
    return _unwrap(resp.json())


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "auto_refresh" not in st.session_state:
    st.session_state.auto_refresh = False


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------

st.title("Enterprise AI Research Agent")
st.caption(
    "Enter a research question. The agent plans sub-questions, checks existing "
    "knowledge, searches the web when needed, extracts findings, compares "
    "evidence, detects contradictions, and generates traceable conclusions."
)

# ---------------------------------------------------------------------
# Start a new research session
# ---------------------------------------------------------------------

with st.form("start_research_form"):
    question = st.text_input(
        "Research question",
        placeholder="e.g. How is Generative AI transforming enterprise software development?",
    )
    submitted = st.form_submit_button("Start Research")

    if submitted:
        if not question.strip():
            st.error("Please enter a research question.")
        else:
            try:
                result = start_research(question.strip())
                st.session_state.session_id = result["session_id"]
                st.session_state.auto_refresh = True
                st.success(f"Research started. Session ID: {result['session_id']} (status: {result['status']})")
                st.rerun()
            except requests.exceptions.RequestException as exc:
                st.error(f"Could not reach the backend at {API_BASE_URL}. Is FastAPI running? ({exc})")

st.divider()

# ---------------------------------------------------------------------
# View an existing session (e.g. a completed run - no new Groq calls)
# ---------------------------------------------------------------------

col1, col2 = st.columns([3, 1])
with col1:
    existing_id_input = st.number_input(
        "Or view an existing session by ID",
        min_value=1,
        step=1,
        value=st.session_state.session_id or 1,
        label_visibility="visible",
    )
with col2:
    st.write("")  # spacing
    st.write("")
    if st.button("Load session"):
        st.session_state.session_id = int(existing_id_input)
        st.session_state.auto_refresh = False
        st.rerun()

st.divider()

# ---------------------------------------------------------------------
# Display current session
# ---------------------------------------------------------------------

if st.session_state.session_id:
    session_id = st.session_state.session_id

    try:
        session = get_session(session_id)
    except requests.exceptions.RequestException as exc:
        st.error(f"Could not load session {session_id}: {exc}")
        session = None

    if session:
        status = session.get("status", "unknown")

        status_color = {
            "planning": "blue",
            "researching": "orange",
            "complete": "green",
            "failed": "red",
        }.get(status, "gray")

        st.subheader(f"Session {session_id}")
        st.markdown(f"**Question:** {session.get('question', '')}")
        st.markdown(f"**Status:** :{status_color}[{status.upper()}]")
        st.caption(f"Created: {session.get('created_at', '')}")

        # Auto-refresh while the pipeline is still running
        if status in ("planning", "researching") and st.session_state.auto_refresh:
            st.info("Research in progress - this page refreshes automatically every few seconds.")
            time.sleep(4)
            st.rerun()
        elif status in ("planning", "researching"):
            if st.button("Refresh status"):
                st.rerun()

        # -----------------------------------------------------------
        # Results: only fetch once the pipeline has actually finished
        # (or partially finished) - fetching mid-run just shows
        # whatever's been written to SQLite so far, which is fine.
        # -----------------------------------------------------------
        if status in ("complete", "failed", "researching"):
            try:
                findings_by_question = get_findings(session_id)
            except requests.exceptions.RequestException:
                findings_by_question = []

            try:
                conclusions = get_conclusions(session_id)
            except requests.exceptions.RequestException:
                conclusions = []

            try:
                contradictions = get_contradictions(session_id)
            except requests.exceptions.RequestException:
                contradictions = []

            # Build a lookup so contradictions can show the actual claim
            # text, not just finding IDs.
            finding_text_by_id = {}
            for group in findings_by_question:
                for f in group.get("findings", []):
                    finding_text_by_id[f["id"]] = f["claim"]

            conclusions_by_question_id = {c["research_question_id"]: c for c in conclusions}

            tab_findings, tab_conclusions, tab_contradictions = st.tabs(
                ["Findings", "Conclusions", "Contradictions"]
            )

            # --- FINDINGS TAB ---
            with tab_findings:
                if not findings_by_question:
                    st.write("No findings yet.")
                for group in findings_by_question:
                    dimension = group.get("dimension") or "general"
                    with st.expander(f"**{dimension.title()}** - {group.get('sub_question', '')}", expanded=True):
                        for f in group.get("findings", []):
                            confidence_badge = {
                                "High": "🟢", "Medium": "🟡", "Low": "🔴",
                            }.get(f.get("confidence"), "⚪")
                            st.markdown(
                                f"{confidence_badge} **[{f.get('category', 'Uncategorized')}]** "
                                f"{f['claim']} \n\n"
                                f"<small>source_id={f.get('source_id')} · confidence={f.get('confidence')}</small>",
                                unsafe_allow_html=True,
                            )
                            st.markdown("---")

            # --- CONCLUSIONS TAB ---
            with tab_conclusions:
                if not conclusions:
                    st.write("No conclusions yet.")
                for group in findings_by_question:
                    rq_id = group.get("research_question_id")
                    conclusion = conclusions_by_question_id.get(rq_id)
                    dimension = group.get("dimension") or "general"

                    st.markdown(f"### {dimension.title()}")
                    if conclusion:
                        if conclusion.get("contradictions_flagged"):
                            st.warning("⚠️ Conflicting evidence detected for this question.")
                        st.write(conclusion["summary"])
                    else:
                        st.caption("No conclusion generated yet for this question.")
                    st.divider()

            # --- CONTRADICTIONS TAB ---
            with tab_contradictions:
                if not contradictions:
                    st.write("No contradictions detected.")
                for c in contradictions:
                    claim_a = finding_text_by_id.get(c["finding_a_id"], f"(finding {c['finding_a_id']})")
                    claim_b = finding_text_by_id.get(c["finding_b_id"], f"(finding {c['finding_b_id']})")
                    st.markdown(
                        f"**Finding {c['finding_a_id']}:** {claim_a}\n\n"
                        f"**⚡ contradicts Finding {c['finding_b_id']}:** {claim_b}\n\n"
                        f"*{c.get('explanation', '')}*"
                    )
                    st.divider()
else:
    st.info("Enter a research question above to get started, or load an existing session ID.")