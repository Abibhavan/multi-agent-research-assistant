
from typing import List, Optional
from typing_extensions import TypedDict

from app.models.schemas import (
    ResearchPlan,
    ResearchFinding,
    CriticEvaluation,
    FinalReport,
)


class ResearchState(TypedDict):
    # Original request from the user
    user_query: str

    # Planner output
    research_plan: Optional[ResearchPlan]

    # ID of the task currently being researched
    current_task_id: Optional[int]

    # IDs of tasks that have already been completed
    completed_task_ids: List[int]

    # Research findings collected by the Researcher
    research_findings: List[ResearchFinding]

    # Critic evaluation
    critic_evaluation: Optional[CriticEvaluation]

    # Final report
    final_report: Optional[FinalReport]
