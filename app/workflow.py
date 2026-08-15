from langgraph.graph import StateGraph, START, END

from app.graph.state import ResearchState
from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearcherAgent
from app.agents.critic import CriticAgent
from app.agents.writer import WriterAgent


class ResearchWorkflow:

    def __init__(
        self,
        planner: PlannerAgent,
        researcher: ResearcherAgent,
        critic: CriticAgent,
        writer: WriterAgent,
    ):
        self.planner = planner
        self.researcher = researcher
        self.critic = critic
        self.writer = writer

        self.graph = self._build_graph()

    def _build_graph(self):

        graph = StateGraph(ResearchState)

        # =====================================================
        # Nodes
        # =====================================================

        graph.add_node(
            "planner",
            self._planner_node
        )

        graph.add_node(
            "researcher",
            self._researcher_node
        )

        graph.add_node(
            "prepare_next_task",
            self._prepare_next_task_node
        )

        graph.add_node(
            "critic",
            self._critic_node
        )

        graph.add_node(
            "writer",
            self._writer_node
        )

        # =====================================================
        # Initial flow
        # =====================================================

        graph.add_edge(
            START,
            "planner"
        )

        graph.add_edge(
            "planner",
            "researcher"
        )

        # =====================================================
        # Research loop
        # =====================================================

        graph.add_edge(
            "researcher",
            "prepare_next_task"
        )

        graph.add_conditional_edges(
            "prepare_next_task",
            self._route_next_task,
            {
                "researcher": "researcher",
                "critic": "critic",
            }
        )

        # =====================================================
        # Critic -> Writer
        # =====================================================

        graph.add_edge(
            "critic",
            "writer"
        )

        # =====================================================
        # Writer -> END
        # =====================================================

        graph.add_edge(
            "writer",
            END
        )

        return graph.compile()

    # =========================================================
    # Planner
    # =========================================================

    def _planner_node(
        self,
        state: ResearchState,
    ) -> dict:

        print("\n==============================")
        print("PLANNER")
        print("==============================")

        plan = self.planner.plan(
            state["user_query"]
        )

        print(
            f"Research goal: {plan.research_goal}"
        )

        print(
            f"Number of tasks: {len(plan.tasks)}"
        )

        for task in plan.tasks:
            print(
                f"  Task {task.id}: {task.title}"
            )

        return {
            "research_plan": plan,
            "current_task_id": plan.tasks[0].id,
            "completed_task_ids": [],
            "research_findings": [],
        }

    # =========================================================
    # Researcher
    # =========================================================

    def _researcher_node(
        self,
        state: ResearchState,
    ) -> dict:

        print("\n==============================")
        print("RESEARCHER")
        print("==============================")

        plan = state["research_plan"]

        if plan is None:
            raise RuntimeError(
                "Research plan is missing."
            )

        task_id = state["current_task_id"]

        if task_id is None:
            raise RuntimeError(
                "Current task ID is missing."
            )

        task = next(
            (
                task
                for task in plan.tasks
                if task.id == task_id
            ),
            None,
        )

        if task is None:
            raise RuntimeError(
                f"Task {task_id} not found."
            )

        print(
            f"Researching Task {task.id}: "
            f"{task.title}"
        )

        finding = self.researcher.research(
            task
        )

        completed_task_ids = [
            *state["completed_task_ids"],
            task.id,
        ]

        research_findings = [
            *state["research_findings"],
            finding,
        ]

        return {
            "completed_task_ids": completed_task_ids,
            "research_findings": research_findings,
        }

    # =========================================================
    # Prepare next research task
    # =========================================================

    def _prepare_next_task_node(
        self,
        state: ResearchState,
    ) -> dict:

        plan = state["research_plan"]

        if plan is None:
            raise RuntimeError(
                "Research plan is missing."
            )

        completed = set(
            state["completed_task_ids"]
        )

        remaining_tasks = [
            task
            for task in plan.tasks
            if task.id not in completed
        ]

        # -----------------------------------------
        # No tasks remaining
        # -----------------------------------------

        if not remaining_tasks:

            print(
                "\nAll research tasks completed."
            )

            return {
                "current_task_id": None
            }

        # -----------------------------------------
        # Select next task
        # -----------------------------------------

        next_task = remaining_tasks[0]

        print(
            f"\nPreparing next task: "
            f"{next_task.id} - "
            f"{next_task.title}"
        )

        return {
            "current_task_id": next_task.id
        }

    # =========================================================
    # Research routing
    # =========================================================

    def _route_next_task(
        self,
        state: ResearchState,
    ) -> str:

        # All research tasks completed
        if state["current_task_id"] is None:
            return "critic"

        # More research remains
        return "researcher"

    # =========================================================
    # Critic
    # =========================================================

    def _critic_node(
        self,
        state: ResearchState,
    ) -> dict:

        print("\n==============================")
        print("CRITIC")
        print("==============================")

        plan = state["research_plan"]

        if plan is None:
            raise RuntimeError(
                "Research plan is missing."
            )

        findings = state["research_findings"]

        if not findings:
            raise RuntimeError(
                "No research findings available."
            )

        print(
            f"Evaluating {len(findings)} "
            f"research findings."
        )

        evaluation = self.critic.evaluate(
            user_query=state["user_query"],
            research_plan=plan,
            research_findings=findings,
        )

        print(
            f"Research quality score: "
            f"{evaluation.quality_score}/10"
        )

        return {
            "critic_evaluation": evaluation
        }

    # =========================================================
    # Writer
    # =========================================================

    def _writer_node(
        self,
        state: ResearchState,
    ) -> dict:

        print("\n==============================")
        print("WRITER")
        print("==============================")

        plan = state["research_plan"]

        if plan is None:
            raise RuntimeError(
                "Research plan is missing."
            )

        findings = state["research_findings"]

        if not findings:
            raise RuntimeError(
                "No research findings available."
            )

        critic_evaluation = state[
            "critic_evaluation"
        ]

        if critic_evaluation is None:
            raise RuntimeError(
                "Critic evaluation is missing."
            )

        report = self.writer.write_report(
            user_query=state["user_query"],
            research_plan=plan,
            research_findings=findings,
            critic_evaluation=critic_evaluation,
        )

        print(
            "Final report generated successfully."
        )

        return {
            "final_report": report
        }

    # =========================================================
    # Invoke
    # =========================================================

    def invoke(
        self,
        user_query: str,
    ) -> ResearchState:

        if not user_query or not user_query.strip():
            raise ValueError(
                "User query cannot be empty."
            )

        initial_state: ResearchState = {
            "user_query": user_query,
            "research_plan": None,
            "current_task_id": None,
            "completed_task_ids": [],
            "research_findings": [],
            "critic_evaluation": None,
            "final_report": None,
        }

        return self.graph.invoke(
            initial_state
        )