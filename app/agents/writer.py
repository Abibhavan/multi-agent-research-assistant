
import json
import re

from app.llm.local_llm import LocalLLM
from app.models.schemas import (
    FinalReport,
    ResearchPlan,
    ResearchFinding,
    CriticEvaluation,
)


class WriterAgent:
    """
    Converts research findings and critic feedback
    into the final research report.
    """

    def __init__(self, llm: LocalLLM):
        self.llm = llm

    def _build_prompt(
        self,
        user_query: str,
        research_plan: ResearchPlan,
        research_findings: list[ResearchFinding],
        critic_evaluation: CriticEvaluation,
    ) -> list[dict]:

        findings_text = []

        for finding in research_findings:

            key_points = "\n".join(
                f"- {point}"
                for point in finding.key_points
            )

            sources_text = "\n".join(
                f"- {source.title}: {source.url}\n"
                f"  Evidence: {source.snippet}"
                for source in finding.sources[:2]
            )

            findings_text.append(
                f"""
TASK {finding.task_id}

Summary:
{finding.summary}

Key Points:
{key_points}

Sources:
{sources_text}
"""
            )

        findings_text = "\n".join(findings_text)

        critic_text = f"""
Quality Score: {critic_evaluation.quality_score}/10

Strengths:
{chr(10).join("- " + x for x in critic_evaluation.strengths[:3])}

Weaknesses:
{chr(10).join("- " + x for x in critic_evaluation.weaknesses[:3])}

Missing Information:
{chr(10).join("- " + x for x in critic_evaluation.missing_information[:3])}

Unsupported Claims:
{chr(10).join("- " + x for x in critic_evaluation.unsupported_claims[:3])}

Writer Guidance:
{chr(10).join("- " + x for x in critic_evaluation.guidance_for_writer[:3])}
"""

        system_prompt = """
You are the Writer Agent in a multi-agent research assistant.

Create a detailed report answering the user's question.

Use ONLY the supplied research.

Do not invent facts.
Do not introduce unsupported claims.
Use the Critic feedback to improve the report.

Return ONLY valid JSON.

IMPORTANT:

- Use double quotes for JSON keys and strings.
- Do not use Markdown code fences.
- Do not put unescaped double quotes inside strings.
- Create exactly 3 sections.
- Create exactly 3 key takeaways.
- Include at most 4 sources.
- Finish the JSON completely.

Return exactly:

{
  "title": "Report title",
  "executive_summary": "Short summary",
  "sections": [
    {
      "heading": "Section heading",
      "content": "Section content"
    }
  ],
  "key_takeaways": [
    "Takeaway 1",
    "Takeaway 2",
    "Takeaway 3"
  ],
  "sources": [
    {
      "title": "Source title",
      "url": "Source URL"
    }
  ]
}
"""

        plan_text = "\n".join(
            f"Task {task.id}: {task.title} - {task.objective}"
            for task in research_plan.tasks
        )

        user_prompt = f"""
USER QUESTION:

{user_query}

RESEARCH PLAN:

{plan_text}

RESEARCH FINDINGS:

{findings_text}

CRITIC EVALUATION:

{critic_text}

Write the final report.

Remember:
- exactly 3 sections
- exactly 3 key takeaways
- maximum 4 sources
- finish the JSON completely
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

    def _extract_json(
        self,
        response: str,
    ) -> dict:

        response = response.strip()

        response = re.sub(
            r"^```json\s*",
            "",
            response,
            flags=re.IGNORECASE,
        )

        response = re.sub(
            r"^```\s*",
            "",
            response,
        )

        response = re.sub(
            r"\s*```$",
            "",
            response,
        )

        response = response.strip()

        try:
            return json.loads(response)

        except json.JSONDecodeError:
            pass

        start = response.find("{")
        end = response.rfind("}")

        if start != -1 and end != -1 and end > start:

            candidate = response[start:end + 1]

            try:
                return json.loads(candidate)

            except json.JSONDecodeError as exc:

                print("\nWriter returned invalid JSON.")
                print("\nJSON error:")
                print(exc)

        print("\n==============================")
        print("RAW WRITER OUTPUT")
        print("==============================")
        print(response)

        raise ValueError(
            "Writer generated incomplete or malformed JSON."
        )

    def _convert_to_final_report(
        self,
        data: dict,
        research_findings: list[ResearchFinding],
    ) -> FinalReport:
        """
        Convert the Writer's structured JSON into the
        FinalReport schema used by the application.
        """

        # -----------------------------------------
        # Build the final report text
        # -----------------------------------------

        report_parts = []

        title = data.get(
            "title",
            "Research Report"
        )

        report_parts.append(
            f"# {title}"
        )

        executive_summary = data.get(
            "executive_summary",
            ""
        )

        if executive_summary:
            report_parts.append(
                "\n## Executive Summary\n"
                + executive_summary
            )

        sections = data.get(
            "sections",
            []
        )

        for section in sections:

            heading = section.get(
                "heading",
                ""
            )

            content = section.get(
                "content",
                ""
            )

            if heading and content:

                report_parts.append(
                    f"\n## {heading}\n"
                    f"{content}"
                )

        key_takeaways = data.get(
            "key_takeaways",
            []
        )

        if key_takeaways:

            report_parts.append(
                "\n## Key Takeaways"
            )

            for takeaway in key_takeaways:

                report_parts.append(
                    f"- {takeaway}"
                )

        report_text = "\n".join(
            report_parts
        )

        # -----------------------------------------
        # Build sources according to our schema
        # -----------------------------------------

        generated_sources = data.get(
            "sources",
            []
        )

        # Create a lookup of the original research
        # sources so we can preserve their snippets.
        original_sources = {}

        for finding in research_findings:

            for source in finding.sources:

                original_sources[
                    source.url
                ] = source.snippet

        final_sources = []

        for source in generated_sources[:4]:

            url = source.get(
                "url",
                ""
            )

            title = source.get(
                "title",
                "Research Source"
            )

            snippet = original_sources.get(
                url,
                ""
            )

            final_sources.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                }
            )

        # If the Writer didn't return sources,
        # preserve the original research sources.
        if not final_sources:

            seen_urls = set()

            for finding in research_findings:

                for source in finding.sources:

                    if source.url in seen_urls:
                        continue

                    seen_urls.add(source.url)

                    final_sources.append(
                        {
                            "title": source.title,
                            "url": source.url,
                            "snippet": source.snippet,
                        }
                    )

                    if len(final_sources) >= 4:
                        break

                if len(final_sources) >= 4:
                    break

        # -----------------------------------------
        # Validate against existing Pydantic model
        # -----------------------------------------

        return FinalReport.model_validate(
            {
                "title": title,

                "executive_summary": executive_summary,

                "report": report_text,

                "sources": final_sources,
            }
        )

    def write_report(
        self,
        user_query: str,
        research_plan: ResearchPlan,
        research_findings: list[ResearchFinding],
        critic_evaluation: CriticEvaluation,
    ) -> FinalReport:

        if not research_findings:
            raise ValueError(
                "Cannot write report without research."
            )

        print("\n==============================")
        print("WRITER")
        print("==============================")

        messages = self._build_prompt(
            user_query=user_query,
            research_plan=research_plan,
            research_findings=research_findings,
            critic_evaluation=critic_evaluation,
        )

        response = self.llm.generate(
            messages=messages,
            max_new_tokens=900,
            max_input_tokens=4096,
        )

        data = self._extract_json(
            response
        )

        report = self._convert_to_final_report(
            data=data,
            research_findings=research_findings,
        )

        print(
            "Report generated successfully."
        )

        return report
