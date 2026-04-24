"""
claude_client.py
----------------
All Anthropic API calls in one place.
  • get_analysis()  — main insight + recommendation generation
  • get_answer()    — natural-language Q&A against the data profile
"""

import json
import anthropic


def _client(api_key: str) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=api_key)



ANALYSIS_SYSTEM = """You are a sharp, senior data analyst. You receive a rich data profile \
and produce genuinely intelligent, data-driven analysis.

RULES:
- Every insight must cite specific numbers from the profile
- Never repeat the same insight type twice (no two trend insights unless truly distinct)
- Be specific, not generic. Bad: "Revenue is growing". Good: "North grew 34%, 2x the average"
- Identify the single most important thing a decision-maker should act on
- Choose the chart type that BEST reveals the pattern you are describing
- Produce 4-7 insights depending on how much is genuinely interesting"""

ANALYSIS_PROMPT = """Analyse this dataset profile. Return ONLY valid JSON — no markdown, \
no text outside the JSON object.

DATA PROFILE:
{profile}

Return exactly this structure:
{{
  "executive_summary": "3-4 sentence narrative. Lead with the single most important finding.",

  "insights": [
    {{
      "id": "insight_1",
      "type": "trend|anomaly|opportunity|risk|pattern|performance",
      "title": "Punchy title, max 8 words",
      "narrative": "2-3 sentences with specific numbers explaining what you found and why it matters.",
      "severity": "high|medium|low",
      "chart": {{
        "type": "line|area|bar|heatmap|scatter|waterfall|stacked_bar|none",
        "title": "Chart title",
        "color": "group_col|category_col|null",
        "description": "One sentence: what this chart reveals that words alone cannot"
      }}
    }}
  ],

  "recommendations": [
    {{
      "action": "Start with a verb. Be concrete.",
      "rationale": "Why, backed by a number from the data.",
      "priority": "High|Medium|Low",
      "metric_to_watch": "KPI that signals success"
    }}
  ]
}}

Chart type guide — always pick the RIGHT type for the pattern:
  trend over time           → line or area
  comparing groups/cats     → bar (horizontal if many labels)
  composition over time     → stacked_bar or area
  cross-dimensional pattern → heatmap
  distribution/relationship → scatter
  single large shift        → waterfall
  no chart adds value       → none

Each insight should use a DIFFERENT chart type where possible."""


def get_analysis(profile: dict, api_key: str) -> dict:
    """
    Send the data profile to Claude and return structured insights + recommendations.
    Raises json.JSONDecodeError if Claude returns malformed output.
    """
    client = _client(api_key)

    msg = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2500,
        system=ANALYSIS_SYSTEM,
        messages=[{
            "role": "user",
            "content": ANALYSIS_PROMPT.format(profile=json.dumps(profile, indent=2))
        }]
    )

    raw = msg.content[0].text.strip()
    # Strip optional markdown code fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    return json.loads(raw.strip())


# ── Q&A call ──────────────────────────────────────────────────────────────────

QA_PROMPT = """You are a data analyst. Answer the following question using ONLY \
the data profile below. Be specific, cite numbers, and keep your answer to 3-5 sentences.

Question: {question}

Data profile:
{profile}"""


def get_answer(profile: dict, api_key: str, question: str) -> str:
    """Answer a plain-English question about the data."""
    client = _client(api_key)

    msg = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=700,
        messages=[{
            "role": "user",
            "content": QA_PROMPT.format(
                question=question,
                profile=json.dumps(profile, indent=2)
            )
        }]
    )
    return msg.content[0].text
