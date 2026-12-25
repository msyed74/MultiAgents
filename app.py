import os
import re
import time
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


REQUIRED_API_KEYS = ("GROQ_API_KEY", "TAVILY_API_KEY")


def sync_streamlit_secrets() -> None:
    """Copy required API keys from st.secrets into os.environ on Streamlit Cloud."""
    for key in REQUIRED_API_KEYS:
        if os.getenv(key):
            continue
        try:
            value = st.secrets.get(key)
            if value:
                os.environ[key] = str(value)
        except Exception:
            # No secrets.toml locally or secrets not configured yet.
            pass


sync_streamlit_secrets()

MAX_SCRAPER_CONTEXT_CHARS = 1800
MAX_WRITER_SEARCH_CHARS = 2000
MAX_WRITER_SCRAPED_CHARS = 2000
MAX_CRITIC_REPORT_CHARS = 3500


def truncate_text(text: str, max_chars: int) -> str:
    """Trim text to stay within Groq's per-request token limit."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n...[truncated to fit token limit]"


def extract_critic_score(feedback: str) -> str | None:
    """Parse 'Score: X/10' from the critic chain output."""
    match = re.search(r"Score:\s*(\d+(?:\.\d+)?)\s*/\s*10", feedback, re.IGNORECASE)
    return f"{match.group(1)}/10" if match else None


def extract_verdict(feedback: str) -> str | None:
    """Parse the line following 'One line verdict:' from critic output."""
    match = re.search(
        r"One line verdict:\s*\n?\s*(.+)", feedback, re.IGNORECASE
    )
    return match.group(1).strip() if match else None


def slugify_filename(topic: str) -> str:
    """Create a filesystem-safe filename stem from a topic string."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", topic.strip().lower()).strip("_")
    return slug[:60] if slug else "research_report"


def build_full_bundle_markdown(result: dict) -> str:
    """Combine all pipeline outputs into a single downloadable Markdown file."""
    score = result.get("score") or "N/A"
    return (
        f"# Research Report: {result['topic']}\n\n"
        f"- **Generated:** {result['timestamp']}\n"
        f"- **Critic Score:** {score}\n"
        f"- **Total Runtime:** {result['elapsed_seconds']:.1f}s\n\n"
        f"---\n\n"
        f"## Final Report\n\n{result['report']}\n\n"
        f"---\n\n"
        f"## Critic Review\n\n{result['feedback']}\n\n"
        f"---\n\n"
        f"## Search Results (Step 1)\n\n{result['search_result']}\n\n"
        f"---\n\n"
        f"## Scraped Content (Step 2)\n\n{result['scraped_content']}\n"
    )


def get_missing_api_keys() -> list[str]:
    """Return names of required environment variables that are not set."""
    return [key for key in REQUIRED_API_KEYS if not os.getenv(key)]


def run_pipeline_with_ui(topic: str, use_full_search_results: bool) -> dict | None:
    """Execute the 4-step pipeline from agents.py with live Streamlit progress."""
    try:
        from agents import (
            build_scraper_agents,
            build_search_agent,
            critic_chain,
            writer_Chain,
        )
    except Exception as exc:
        st.error(f"Failed to import pipeline components from `agents.py`: {exc}")
        return None

    state: dict = {
        "topic": topic,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "timings": {},
    }
    total_start = time.perf_counter()

    with st.status("Running multi-agent research pipeline...", expanded=True) as status:
        try:
            # Step 1: Search Agent
            step_start = time.perf_counter()
            st.write("**Step 1/4** — Search agent is gathering information...")
            search_agent = build_search_agent()
            search_output = search_agent.invoke(
                {
                    "messages": [
                        (
                            "user",
                            f"Find recent, reliable and detailed information about: {topic}",
                        )
                    ]
                },
                config={"recursion_limit": 6},
            )
            state["search_result"] = search_output["messages"][-1].content
            state["timings"]["Step 1: Search"] = time.perf_counter() - step_start
            st.write(
                f"Step 1 complete ({state['timings']['Step 1: Search']:.1f}s)"
            )

            # Step 2: Scraper Agent
            step_start = time.perf_counter()
            st.write("**Step 2/4** — Scraper agent is reading the top source...")
            search_context = (
                truncate_text(state["search_result"], MAX_SCRAPER_CONTEXT_CHARS)
                if use_full_search_results
                else state["search_result"][:800]
            )
            reader_agent = build_scraper_agents()
            reader_output = reader_agent.invoke(
                {
                    "messages": [
                        (
                            "user",
                            f"based on the following search result about '{topic}', "
                            "pick the most relevant URL and scrape it for deeper content.\n\n"
                            f"Search Results:\n{search_context}",
                        )
                    ]
                },
                config={"recursion_limit": 8},
            )
            state["scraped_content"] = reader_output["messages"][-1].content
            state["timings"]["Step 2: Scrape"] = time.perf_counter() - step_start
            st.write(
                f"Step 2 complete ({state['timings']['Step 2: Scrape']:.1f}s)"
            )

            # Step 3: Writer Chain
            step_start = time.perf_counter()
            st.write("**Step 3/4** — Writer agent is drafting the report...")
            research_combined = (
                f"SEARCH RESULTS:\n{truncate_text(state['search_result'], MAX_WRITER_SEARCH_CHARS)}\n\n"
                f"DETAILED SCRAPED CONTENT:\n{truncate_text(state['scraped_content'], MAX_WRITER_SCRAPED_CHARS)}"
            )
            state["report"] = writer_Chain.invoke(
                {
                    "topic": topic,
                    "research": research_combined,
                }
            )
            state["timings"]["Step 3: Write"] = time.perf_counter() - step_start
            st.write(
                f"Step 3 complete ({state['timings']['Step 3: Write']:.1f}s)"
            )

            # Step 4: Critic Chain
            step_start = time.perf_counter()
            st.write("**Step 4/4** — Critic agent is reviewing the report...")
            state["feedback"] = critic_chain.invoke(
                {"report": truncate_text(state["report"], MAX_CRITIC_REPORT_CHARS)}
            )
            state["timings"]["Step 4: Critique"] = time.perf_counter() - step_start
            st.write(
                f"Step 4 complete ({state['timings']['Step 4: Critique']:.1f}s)"
            )

            state["elapsed_seconds"] = time.perf_counter() - total_start
            state["score"] = extract_critic_score(state["feedback"])
            state["verdict"] = extract_verdict(state["feedback"])

            status.update(
                label=f"Research complete in {state['elapsed_seconds']:.1f}s",
                state="complete",
                expanded=False,
            )
            return state

        except Exception as exc:
            status.update(label="Pipeline failed", state="error", expanded=True)
            st.error(f"An error occurred while running the pipeline: {exc}")
            return None


def render_results(result: dict) -> None:
    """Display the report, critic review, and intermediate agent outputs."""
    st.divider()
    st.subheader(f"Results: {result['topic']}")
    st.caption(f"Completed at {result['timestamp']}")

    word_count = len(result["report"].split())
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Critic Score", result.get("score") or "N/A")
    col2.metric("Report Words", f"{word_count:,}")
    col3.metric("Total Time", f"{result['elapsed_seconds']:.1f}s")
    col4.metric("Pipeline Steps", "4 / 4")

    if result.get("verdict"):
        st.info(f"**Critic Verdict:** {result['verdict']}")

    tab_report, tab_critic, tab_search, tab_scraped = st.tabs(
        [
            "📄 Final Report",
            "🧐 Critic Review",
            "🔍 Search Results",
            "🌐 Scraped Content",
        ]
    )

    file_stem = slugify_filename(result["topic"])

    with tab_report:
        dl_col1, dl_col2, _ = st.columns([1.2, 1.4, 3.4])
        with dl_col1:
            st.download_button(
                label="Download Report (.md)",
                data=result["report"],
                file_name=f"{file_stem}_report.md",
                mime="text/markdown",
            )
        with dl_col2:
            st.download_button(
                label="Download Full Bundle (.md)",
                data=build_full_bundle_markdown(result),
                file_name=f"{file_stem}_full.md",
                mime="text/markdown",
            )
        st.markdown(result["report"])

    with tab_critic:
        st.markdown(result["feedback"])

    with tab_search:
        st.markdown(result["search_result"])

    with tab_scraped:
        st.markdown(result["scraped_content"])

    if result.get("timings"):
        with st.expander("Step Timings"):
            for step_name, duration in result["timings"].items():
                st.write(f"- **{step_name}:** {duration:.2f}s")


def init_session_state() -> None:
    if "results" not in st.session_state:
        st.session_state["results"] = None
    if "history" not in st.session_state:
        st.session_state["history"] = []


def render_sidebar() -> bool:
    """Render sidebar info, API key checks, settings, and session history."""
    with st.sidebar:
        st.header("Agent Workflow")
        st.markdown(
            "1. **Search Agent** — Web search via Tavily\n"
            "2. **Scraper Agent** — Extracts deeper page content\n"
            "3. **Writer Chain** — Drafts structured report\n"
            "4. **Critic Chain** — Scores and critiques output"
        )

        st.divider()
        st.subheader("Environment Keys")
        for key in ("GROQ_API_KEY", "TAVILY_API_KEY"):
            is_set = bool(os.getenv(key))
            indicator = "🟢" if is_set else "🔴"
            label = "Loaded" if is_set else "Missing"
            st.write(f"{indicator} `{key}` — {label}")

        st.divider()
        st.subheader("Settings")
        use_full_search = st.checkbox(
            "Send extended search results to scraper",
            value=True,
            help=(
                "Sends up to 1,800 characters to avoid cutting off URLs while "
                "staying under Groq's 8,000 TPM limit. Uncheck for pipeline.py's 800-char slice."
            ),
        )

        if st.session_state["history"]:
            st.divider()
            st.subheader("Session History")
            for idx, entry in enumerate(st.session_state["history"]):
                score_tag = f" ({entry['score']})" if entry.get("score") else ""
                short_topic = entry["topic"]
                if len(short_topic) > 32:
                    short_topic = short_topic[:29] + "..."
                if st.button(
                    f"{short_topic}{score_tag}",
                    key=f"history_{idx}",
                ):
                    st.session_state["results"] = entry

            if st.button("Clear History", key="clear_history"):
                st.session_state["history"] = []
                st.session_state["results"] = None
                st.rerun()

        return use_full_search


def main() -> None:
    init_session_state()
    use_full_search = render_sidebar()

    st.title("🔎 Multi-Agent Research System")
    st.write(
        "Enter a topic below to run the 4-step LangChain research pipeline "
        "(Search → Scrape → Write → Critique)."
    )

    missing_keys = get_missing_api_keys()
    if missing_keys:
        st.warning(
            "Missing environment variable(s) in `.env`: "
            + ", ".join(f"`{key}`" for key in missing_keys)
            + ". Add them before running the pipeline."
        )

    with st.form("research_form", clear_on_submit=False):
        topic = st.text_input(
            "Research Topic",
            placeholder="e.g., Recent advances in solid-state batteries",
        )
        submitted = st.form_submit_button(
            "Run Research Pipeline",
            type="primary",
        )

    if submitted:
        cleaned_topic = topic.strip()
        if not cleaned_topic:
            st.warning("Please enter a research topic before running.")
        elif missing_keys:
            st.error(
                "Cannot run pipeline — missing API key(s): "
                + ", ".join(f"`{key}`" for key in missing_keys)
            )
        else:
            result = run_pipeline_with_ui(cleaned_topic, use_full_search)
            if result is not None:
                st.session_state["results"] = result
                st.session_state["history"].insert(0, result)
                st.session_state["history"] = st.session_state["history"][:10]

    if st.session_state["results"] is not None:
        render_results(st.session_state["results"])


if __name__ == "__main__":
    main()

