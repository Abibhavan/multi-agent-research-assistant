import sys
from pathlib import Path

import streamlit as st


# ============================================================
# Project path
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔎",
    layout="wide",
)


# ============================================================
# Title
# ============================================================

st.title("🔎 Multi-Agent Research Assistant")

st.write(
    "Ask a research question and let multiple AI agents "
    "plan, research, evaluate, and write the answer."
)


# ============================================================
# User input
# ============================================================

user_query = st.text_area(
    "What would you like to research?",
    placeholder=(
        "Example: How does a Mars rover work?"
    ),
    height=120,
)


# ============================================================
# Research button
# ============================================================

if st.button(
    "Research",
    type="primary",
    use_container_width=True,
):

    if not user_query.strip():

        st.warning(
            "Please enter a research question."
        )

        st.stop()

    # --------------------------------------------------------
    # Load models and agents
    # --------------------------------------------------------

    with st.spinner(
        "Initializing research system..."
    ):

        from app.llm.local_llm import LocalLLM

        from app.agents.planner import PlannerAgent
        from app.agents.researcher import ResearcherAgent
        from app.agents.critic import CriticAgent
        from app.agents.writer import WriterAgent

        from app.graph.workflow import ResearchWorkflow

        # ----------------------------------------------------
        # Load local LLM
        # ----------------------------------------------------

        llm = LocalLLM()

        # ----------------------------------------------------
        # Create agents
        # ----------------------------------------------------

        planner = PlannerAgent(
            llm=llm
        )

        researcher = ResearcherAgent(
            llm=llm
        )

        critic = CriticAgent(
            llm=llm
        )

        writer = WriterAgent(
            llm=llm
        )

        # ----------------------------------------------------
        # Create workflow
        # ----------------------------------------------------

        workflow = ResearchWorkflow(
            planner=planner,
            researcher=researcher,
            critic=critic,
            writer=writer,
        )

    # ========================================================
    # Run research
    # ========================================================

    with st.status(
        "Researching...",
        expanded=True,
    ) as status:

        st.write("Planning research tasks...")

        try:

            result = workflow.invoke(
                user_query
            )

            status.update(
                label="Research completed!",
                state="complete",
            )

        except Exception as e:

            status.update(
                label="Research failed",
                state="error",
            )

            st.error(
                f"Error: {str(e)}"
            )

            st.stop()

    # ========================================================
    # Research Plan
    # ========================================================

    st.header("📋 Research Plan")

    plan = result.get(
        "research_plan"
    )

    if plan:

        st.write(
            f"**Research Goal:** "
            f"{plan.research_goal}"
        )

        for task in plan.tasks:

            with st.expander(
                f"Task {task.id}: {task.title}"
            ):

                st.write(
                    task.objective
                )

    # ========================================================
    # Research Findings
    # ========================================================

    st.header("🔬 Research Findings")

    findings = result.get(
        "research_findings",
        []
    )

    for finding in findings:

        with st.expander(
            f"Task {finding.task_id}"
        ):

            st.write(
                finding.summary
            )

            if finding.key_points:

                st.markdown(
                    "**Key Points**"
                )

                for point in finding.key_points:

                    st.markdown(
                        f"- {point}"
                    )

    # ========================================================
    # Critic
    # ========================================================

    st.header("🧐 Research Evaluation")

    critic = result.get(
        "critic_evaluation"
    )

    if critic:

        st.metric(
            "Research Quality",
            f"{critic.quality_score}/10"
        )

        if critic.strengths:

            st.markdown(
                "**Strengths**"
            )

            for item in critic.strengths:

                st.markdown(
                    f"- {item}"
                )

        if critic.weaknesses:

            st.markdown(
                "**Weaknesses**"
            )

            for item in critic.weaknesses:

                st.markdown(
                    f"- {item}"
                )

    # ========================================================
    # Final Report
    # ========================================================

    st.header("📄 Final Report")

    report = result.get(
        "final_report"
    )

    if report:

        st.subheader(
            report.title
        )

        st.markdown(
            report.executive_summary
        )

        st.markdown(
            report.report
        )

        # ----------------------------------------------------
        # Sources
        # ----------------------------------------------------

        st.subheader(
            "Sources"
        )

        for source in report.sources:

            st.markdown(
                f"**{source.title}**"
            )

            st.markdown(
                source.url
            )

            if source.snippet:

                st.caption(
                    source.snippet
                )