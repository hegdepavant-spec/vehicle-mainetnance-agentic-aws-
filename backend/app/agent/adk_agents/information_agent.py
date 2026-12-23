"""
InformationAgent — ADK LlmAgent responsible for explicit-fact extraction,
contextual answer resolution, and state updates across all 19 model features.

Responsibilities:
1. Parse explicit facts belonging to the loaded 19-feature dataset schema.
2. Resolve contextual short answers against current_question_feature
   (e.g. "3" -> Reported_Issues: 3 when that was the active question).
3. Distinguish uncertainty states:
   - "I don't know" / "not sure" -> unknown_features
   - "I can't remember" -> unavailable_features
   - "I don't want to share" / "prefer not to say" -> declined_features
   - "I'll check and tell you" -> pending_features
   - "Maybe around 3 years" -> approximate_features
4. Distinguish symptoms (spongy pedal, squeaking, dying battery) from confirmed conditions.
5. Distinguish component replacement history from current physical component wear.
6. Support numerical units (kmpl, mpg, L/100km, cc, litres, k, thousand, lakh) and dates.
7. Reject unsupported categories (4th owner, hybrid, CNG, LPG, clean title) into raw_observations.
8. NEVER assume or hallucinate categorical values.
9. NEVER diagnose, calculate risk, or invent questions.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.tools import FunctionTool
from google.genai import types as genai_types

from backend.app.agent.adk_agents.model_bridge import get_fast_model
from backend.app.agent.adk_agents.tools import (
    get_model_features,
    validate_feature,
    update_feature_state,
    mark_feature_unavailable,
    get_next_feature_to_ask,
    get_current_state_summary,
)
from backend.app.ml.preprocessing import CATEGORICAL_VALUES
from backend.app.ml.feature_schema import MODEL_FEATURE_SCHEMA, DATE_FEATURES

SCHEMA_DESCRIPTION = "\n".join(
    f"- {name}: " + (
        f"one of {CATEGORICAL_VALUES[name]}" if name in CATEGORICAL_VALUES else
        "ISO date (YYYY-MM-DD)" if name in DATE_FEATURES else "non-negative number"
    )
    for name in MODEL_FEATURE_SCHEMA
)

_TOOL_WORKFLOW_BLOCK = """
## TOOL WORKFLOW
- If `state_json` is provided: call `get_current_state_summary(state_json)` then `validate_feature` / `update_feature_state` / `mark_feature_unavailable` / `get_next_feature_to_ask`.
- If `known_features` and `current_question_feature` are provided without `state_json`: do NOT call state tools; extract facts directly and return JSON with `"state_json": null`.
"""

INFORMATION_AGENT_INSTRUCTION = f"""You are InformationAgent for AutoCare AI. Understand user natural language (including typos, informal English, multi-fact sentences, and context from `current_question_feature` / `recent_history`), extract explicit facts strictly matching the 19-feature schema, and return ONLY valid JSON.

## 19-FEATURE SCHEMA (EXACT NAMES & ALLOWED VALUES ONLY):
{SCHEMA_DESCRIPTION}
Notes: Engine_Size in cc (1.5L->1500); Vehicle_Age 0-30 ("2021 model"->5 in 2026); Fuel_Efficiency km/L (keep unit info in raw/unverified if mpg/L per 100km/kmpl); Mileage/Odometer/Insurance_Premium non-negative numbers (50k->50000); Reported_Issues/Service_History/Accident_History non-negative integers.

## CORE RULES:
1. **Global & Semantic Extraction**: Extract ALL supported facts in the message regardless of `current_question_feature`. Map positive component health to `"Good"` without needing exact words (e.g. "battery has no problem", "nothing wrong with brakes", "tyres are fine", "working properly" -> `Good`; do NOT set `Reported_Issues=0` for component health). "Serviced regularly"/"well maintained" -> `Maintenance_History="Good"`. "Battery performance poor"/"getting weaker" -> `Battery_Status="Weak"`.
2. **Negation & Context**: Resolve pronouns ("it","that") from `recent_history`; if ambiguous across components, add to `ambiguities` without guessing. Evaluate negation carefully: "not weak" negates Weak but does NOT prove New vs Good (leave unconfirmed); "not good"/"not functioning properly" -> `"Weak"`. Resolve direct short answers against `current_question_feature` ("5"->Vehicle_Age, "no accidents"->Accident_History=0, "approximately 5"->extract + mark `approximate_features`).
3. **Relative Dates vs Maintenance_History**: If active question is `Last_Service_Date` or explicit service date is given, normalize ISO date (`YYYY-MM-DD` using context date) into `temporal_candidates` and `approximate_features`. If active question is `Maintenance_History` and user only gives timing ("done a year ago", "recently"), record `entity_observations.service_recency` and leave `Maintenance_History` unresolved (do NOT mark Good/Average/Poor or unknown).
4. **Symptoms vs Conditions**: Squeaking/spongy brakes, battery dying/slow crank, low tire pressure/vibration, engine noise/stalling -> `symptoms` (`brakes`/`battery`/`tires`/`engine`) ONLY. Never infer `Worn Out` or `Weak` from symptoms alone.
5. **Replacement History vs Condition/Age**: "Changed battery 2 months ago", "replaced tyres last year" -> `replacement_history` ONLY. Never map replacement to `New` or `Vehicle_Age`.
6. **Unsupported Values**: "4th owner", "Hybrid/CNG/LPG", "clean title", cosmetic details -> `raw_observations` only (never force into schema). Standalone unitless number with no `current_question_feature` -> `ambiguities`.
7. **Uncertainty**: Only mark `current_question_feature` (not off-target mentions) in `unknown_features` ("don't know"/"not sure"), `unavailable_features` ("can't remember"), `declined_features` ("prefer not to say"/"skip"), `pending_features` ("I'll check"), or `approximate_features` ("around 50k").
8. **Corrections & Hypotheses**: Set `is_correction=true` on user corrections ("actually", "meant"). Put possible causes in `hypotheses`, never in `extracted_features`.
9. Never calculate risk, invent features, or write user-facing replies. Intents: `inform|decline|pending|question|greeting|off_topic`.

## OUTPUT JSON ONLY:
{{"state_json":null,"extracted_features":[{{"name":"Feature_Name","value":"<val>"}}],"unavailable_features":[],"declined_features":[],"unknown_features":[],"pending_features":[],"approximate_features":{{}},"temporal_candidates":{{}},"entity_observations":{{}},"symptoms":{{}},"replacement_history":{{}},"ambiguities":[],"raw_observations":[],"hypotheses":[{{"hypothesis":"...","status":"plausible"}}],"is_correction":false,"user_intent":"inform","summary":"brief summary"}}
"""


def build_information_agent(include_tools: bool = True) -> LlmAgent:
    """Build and return the InformationAgent ADK LlmAgent."""
    instruction = INFORMATION_AGENT_INSTRUCTION + (_TOOL_WORKFLOW_BLOCK if include_tools else "")
    tools = [
        FunctionTool(get_model_features),
        FunctionTool(validate_feature),
        FunctionTool(update_feature_state),
        FunctionTool(mark_feature_unavailable),
        FunctionTool(get_next_feature_to_ask),
        FunctionTool(get_current_state_summary),
    ] if include_tools else []

    kwargs = {}
    if not include_tools:
        kwargs["generate_content_config"] = genai_types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=800,
        )

    return LlmAgent(
        name="InformationAgent",
        description=(
            "Extracts explicit user-provided vehicle facts strictly matching the loaded trained-model schema. "
            "Resolves contextual answers against current_question_feature. Normalizes spelling mistakes and "
            "extracts multiple facts per message without assuming, diagnosing, or calculating risk."
        ),
        model=get_fast_model(),
        instruction=instruction,
        tools=tools,
        output_key="information_result",
        **kwargs,
    )
