"""Streamlit interface for AI Research Paper Explorer."""
import pandas as pd
import streamlit as st

import analysis
import config
from store import PaperStore

st.set_page_config(page_title="AI Research Paper Explorer", page_icon="📚", layout="wide")

if "store" not in st.session_state:
    st.session_state.store = PaperStore()
store: PaperStore = st.session_state.store

st.title("📚 AI Research Paper Explorer")
st.caption("Upload papers → extract insights → compare methods → explore research gaps")

if not config.GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing. Add it to your local .env file.")
    st.stop()


def as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [line.strip(" •-") for line in value.splitlines() if line.strip()]
    return [str(value)]


def bullets(items):
    for item in as_list(items):
        st.markdown(f"- {item}")


with st.sidebar:
    st.header("1. Upload papers")
    uploaded_files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True)
    if uploaded_files and st.button("Process uploads", type="primary"):
        batch_names = set()
        for uploaded in uploaded_files:
            try:
                if uploaded.name in batch_names:
                    st.warning(f"Skipped repeated filename in this batch: {uploaded.name}")
                    continue
                batch_names.add(uploaded.name)
                existing = next(
                    (pid for pid, paper in store.papers.items()
                     if paper["filename"] == uploaded.name),
                    None,
                )
                if existing:
                    if not store.papers[existing].get("info"):
                        with st.spinner(f"Retrying extraction for {uploaded.name}…"):
                            analysis.extract_paper_info(store, existing)
                    else:
                        st.info(f"Already loaded: {uploaded.name}")
                    continue
                with st.spinner(f"Indexing {uploaded.name}…"):
                    pid = store.add_paper(uploaded.name, uploaded)
                if not store.papers[pid].get("info"):
                    with st.spinner(f"Extracting insights from {uploaded.name}…"):
                        analysis.extract_paper_info(store, pid)
            except Exception as exc:
                st.error(f"{uploaded.name}: {exc}")
        st.rerun()

    if store.papers:
        st.divider()
        st.subheader("Loaded papers")
        for pid in list(store.papers):
            col1, col2 = st.columns([4, 1])
            col1.write(store.label(pid))
            if col2.button("✕", key=f"remove_{pid}"):
                store.remove(pid)
                for state_key in ("mdiff", "cmp", "gaps"):
                    st.session_state.pop(state_key, None)
                st.rerun()

if not store.papers:
    st.info("Upload one or more text-based research PDFs from the sidebar to begin.")
    st.stop()

ids = list(store.papers)
labels = {pid: store.label(pid) for pid in ids}
tab_extract, tab_method, tab_compare, tab_gaps, tab_qa = st.tabs(
    ["🔍 Extract", "⚔️ Methodology Diff", "📊 Compare", "💡 Research Gaps", "💬 Ask"]
)

with tab_extract:
    for pid in ids:
        info = store.papers[pid].get("info") or {}
        with st.expander(f"{labels[pid]} ({info.get('year', '?')})", expanded=len(ids) == 1):
            st.caption(f"Authors: {info.get('authors', 'Unknown')}")
            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("🎯 Objectives")
                bullets(info.get("objectives"))
                st.subheader("🧪 Methodology")
                method = info.get("methodology") or {}
                if isinstance(method, dict):
                    st.markdown(f"**Approach:** {method.get('approach', '-')}")
                    st.markdown(f"**Data:** {method.get('data', '-')}")
                    models = as_list(method.get("tools_or_models"))
                    st.markdown(f"**Tools/Models:** {', '.join(models) if models else '-'}")
                    st.markdown(f"**Evaluation:** {method.get('evaluation', '-')}")
                else:
                    st.write(method)
            with col_b:
                st.subheader("📈 Findings")
                bullets(info.get("findings"))
                st.subheader("⚠️ Limitations")
                bullets(info.get("limitations"))
                st.subheader("🔭 Future work")
                bullets(info.get("future_work"))
            if st.button("Re-run extraction", key=f"extract_{pid}"):
                try:
                    with st.spinner("Re-extracting…"):
                        analysis.extract_paper_info(store, pid)
                    st.success("Extraction updated.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

with tab_method:
    st.write("Select two different papers to compare their research methods.")
    if len(ids) < 2:
        st.warning("Upload at least two papers.")
    else:
        col_a, col_b = st.columns(2)
        paper_a = col_a.selectbox("Paper A", ids, format_func=labels.get, key="method_a")
        paper_b = col_b.selectbox("Paper B", ids, index=1, format_func=labels.get, key="method_b")
        if paper_a == paper_b:
            st.warning("Choose two different papers.")
        elif st.button("Identify methodology differences", type="primary"):
            try:
                with st.spinner("Comparing methodologies…"):
                    st.session_state["mdiff"] = analysis.methodology_diff(store, paper_a, paper_b)
                    st.session_state["mdiff_pair"] = (paper_a, paper_b)
            except Exception as exc:
                st.error(str(exc))
        result = st.session_state.get("mdiff")
        if result and st.session_state.get("mdiff_pair") == (paper_a, paper_b):
            st.info(result.get("summary", ""))
            differences = result.get("differences", [])
            if differences:
                st.dataframe(pd.DataFrame(differences), hide_index=True, width="stretch")
            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Similarities")
                bullets(result.get("similarities"))
                st.subheader("Strengths of A")
                bullets(result.get("strengths_a"))
            with col_b:
                st.subheader("Comparability")
                st.write(result.get("comparability_note", ""))
                st.subheader("Strengths of B")
                bullets(result.get("strengths_b"))

with tab_compare:
    selected = st.multiselect("Papers to compare", ids, default=ids, format_func=labels.get, key="compare_selected")
    if len(selected) < 2:
        st.warning("Select at least two papers.")
    elif st.button("Compare papers", type="primary"):
        try:
            with st.spinner("Comparing…"):
                st.session_state["cmp"] = analysis.compare_papers(store, selected)
                st.session_state["cmp_ids"] = tuple(selected)
        except Exception as exc:
            st.error(str(exc))
    result = st.session_state.get("cmp")
    if result and st.session_state.get("cmp_ids") == tuple(selected):
        rows = [{"Dimension": row.get("dimension", ""), **(row.get("values") or {})}
                for row in result.get("table", [])]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.subheader("Synthesis")
        st.write(result.get("overall", ""))

with tab_gaps:
    selected_gaps = st.multiselect("Papers to analyse", ids, default=ids, format_func=labels.get, key="gap_selected")
    if selected_gaps and st.button("Generate research gap suggestions", type="primary"):
        try:
            with st.spinner("Retrieving content and analysing…"):
                st.session_state["gaps"] = analysis.research_gaps(store, selected_gaps)
                st.session_state["gap_ids"] = tuple(selected_gaps)
        except Exception as exc:
            st.error(str(exc))
    result = st.session_state.get("gaps")
    if result and st.session_state.get("gap_ids") == tuple(selected_gaps):
        for index, gap in enumerate(result.get("gaps", []), 1):
            with st.expander(f"Gap {index}: {gap.get('gap', '')} [{gap.get('difficulty', '?')}]", expanded=index <= 2):
                st.markdown(f"**Evidence:** {gap.get('evidence', '')}")
                st.markdown(f"**Suggested direction:** {gap.get('suggested_direction', '')}")
        opportunities = result.get("cross_paper_opportunities", [])
        if opportunities:
            st.subheader("Cross-paper opportunities")
            bullets(opportunities)

with tab_qa:
    selected_qa = st.multiselect("Search in", ids, default=ids, format_func=labels.get, key="qa_selected")
    chat_key = "chat_" + "_".join(sorted(selected_qa))
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []
    for role, message in st.session_state[chat_key]:
        st.chat_message(role).write(message)
    question = st.chat_input("Ask a question about the selected papers…")
    if question and selected_qa:
        st.session_state[chat_key].append(("user", question))
        with st.spinner("Searching the papers and generating an answer…"):
            try:
                answer = analysis.ask(store, selected_qa, question)
                st.session_state[chat_key].append(("assistant", answer))
            except Exception as exc:
                st.session_state[chat_key].append(("assistant", f"Request failed: {exc}"))
        st.rerun()
    elif question:
        st.warning("Select at least one paper before asking.")
