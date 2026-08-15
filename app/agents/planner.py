
import json
import re

from app.llm.local_llm import LocalLLM
from app.models.schemas import ResearchPlan


class PlannerAgent:
    """
    Breaks a user's research question into 1-4 focused research tasks.
    """

    def __init__(self, llm: LocalLLM):
        self.llm = llm

    def _build_prompt(self, user_query: str) -> list[dict]:
        system_prompt = """
You are the Planner Agent in a multi-agent research assistant.

Your job is to analyze the user's research question and create a
focused research plan.

Rules:

1. Generate between 1 and 4 research tasks.
2. Do NOT create 4 tasks just because 4 is the maximum.
3. Use fewer tasks when the question is simple.
4. Every task must directly contribute to answering the user's question.
5. Tasks should be complementary and avoid unnecessary overlap.
6. Prioritize the most important aspects of the user's request.
7. Each task must contain a clear research objective.
8. Do not perform the research yourself.
9. Return ONLY valid JSON.
10. Do not use Markdown code fences.
11. Do not include explanations outside the JSON.

Required JSON structure:

{
    "research_goal": "overall research objective",
    "tasks": [
        {
            "id": 1,
            "title": "short task title",
            "objective": "specific research objective"
        }
    ]
}
"""

        user_prompt = f"""
User research question:

{user_query}

Create the research plan according to the rules above.
"""

        return [
            {
                "role": "system",
                "content": system_prompt.strip(),
            },
            {
                "role": "user",
                "content": user_prompt.strip(),
            },
        ]

    def _extract_json(self, response: str) -> dict:
        """
        Extract JSON if the model accidentally wraps it in
        Markdown or surrounding text.
        """

        response = response.strip()

        # Remove Markdown code fences if present
        response = re.sub(
            r"^```(?:json)?\s*",
            "",
            response,
            flags=re.IGNORECASE,
        )

        response = re.sub(
            r"\s*```$",
            "",
            response,
        )

        response = response.strip()

        # Try parsing the complete response
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # Try finding the JSON object inside surrounding text
        match = re.search(r"\{.*\}", response, re.DOTALL)

        if match:
            return json.loads(match.group(0))

        raise ValueError(
            "Planner did not return valid JSON."
        )

    def plan(self, user_query: str) -> ResearchPlan:
        """
        Generate and validate a research plan.
        """

        if not user_query or not user_query.strip():
            raise ValueError(
                "Research query cannot be empty."
            )

        messages = self._build_prompt(user_query)

        response = self.llm.generate(
            messages=messages,
            max_new_tokens=700,
        )

        data = self._extract_json(response)

        # Pydantic validates the structure and enforces
        # the 1-4 task constraint.
        plan = ResearchPlan.model_validate(data)

        # Additional validation for task IDs
        expected_ids = list(range(1, len(plan.tasks) + 1))
        actual_ids = [task.id for task in plan.tasks]

        if actual_ids != expected_ids:
            raise ValueError(
                f"Task IDs must be sequential starting from 1. "
                f"Expected {expected_ids}, got {actual_ids}."
            )

        return plan
