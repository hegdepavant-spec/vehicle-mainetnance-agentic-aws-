"""
Tests for LLM Performance, Prompt Efficiency, Failover, and Execution Integrity.
Verifies latency optimizations never weaken NLP accuracy, guardrails, JudgeAgent, or state integrity.
"""

import pytest
from unittest.mock import AsyncMock

from backend.app.agent.adk_agents.information_agent import (
    INFORMATION_AGENT_INSTRUCTION,
    build_information_agent,
)
from backend.app.agent.adk_agents.response_agent import (
    RESPONSE_AGENT_INSTRUCTION,
    build_response_agent,
)
from backend.app.agent.adk_agents.judge_agent import (
    JUDGE_AGENT_INSTRUCTION,
    build_judge_agent,
)
from backend.app.agent.adk_agents.runner import (
    ADKAgentRunner,
    _compact_prediction_for_prompt,
    _compact_explanation_for_prompt,
    _compact_hypotheses_for_prompt,
    _format_recent_history,
    _strip_unsolicited_optional_disclaimers,
)
from backend.app.agent.state.state import AgentState
from backend.app.llm.base import LLMMessage, LLMProvider, LLMResponse
from backend.app.llm.router import LLMRouter, ProviderHealth
from backend.app.ml.feature_schema import MODEL_FEATURE_SCHEMA


class TestPromptAndPayloadCompaction:
    def test_instructions_retain_all_features_with_compact_footprint(self):
        for feat in MODEL_FEATURE_SCHEMA:
            assert feat in INFORMATION_AGENT_INSTRUCTION
        assert len(INFORMATION_AGENT_INSTRUCTION) < 6000
        assert len(RESPONSE_AGENT_INSTRUCTION) < 5500
        assert len(JUDGE_AGENT_INSTRUCTION) < 2200

    def test_runner_agents_disable_redundant_tools_while_preserving_default_compatibility(self):
        assert len(build_information_agent(include_tools=True).tools) == 6
        assert len(build_response_agent(include_tools=True).tools) == 3
        assert len(build_judge_agent(include_tools=True).tools) == 1

        info_fast = build_information_agent(include_tools=False)
        resp_fast = build_response_agent(include_tools=False)
        judge_fast = build_judge_agent(include_tools=False)
        assert info_fast.tools == []
        assert resp_fast.tools == []
        assert judge_fast.tools == []
        assert info_fast.generate_content_config.max_output_tokens == 800
        assert resp_fast.generate_content_config.max_output_tokens == 800
        assert judge_fast.generate_content_config.max_output_tokens == 800
        # Avoid forcing strict json_object mode that fails on reasoning models
        assert getattr(info_fast.generate_content_config, "response_mime_type", None) is None
        assert "NEVER append \"feel free to say I don't know\"" in RESPONSE_AGENT_INSTRUCTION

    def test_strip_unsolicited_optional_disclaimers_preserves_question_and_dont_know_nlp(self):
        from backend.app.agent.tools.feature_tools import extract_explicit_facts

        raw = (
            "Thanks for sharing that your car is 5 years old and you’ve noticed three issues. "
            "Based on what you’ve told me, the model assesses a low maintenance risk at this time. "
            "To refine the assessment, could you tell me how the overall maintenance history has been – Good, Average, or Poor? "
            "If you’re unsure, feel free to say \"I don't know\" or skip."
        )
        cleaned = _strip_unsolicited_optional_disclaimers(raw)
        assert "feel free" not in cleaned.lower()
        assert "skip" not in cleaned.lower()
        assert cleaned.endswith("Good, Average, or Poor?")

        for extra in (
            "Could you share your mileage? You can skip this question if you want.",
            "How is your battery condition? Feel free to let me know if you're uncertain.",
            "What is the service history? Please provide whatever information you have.",
        ):
            res = _strip_unsolicited_optional_disclaimers(extra)
            assert res.endswith("?")
            assert "skip" not in res.lower()
            assert "uncertain" not in res.lower()
            assert "whatever information" not in res.lower()

        # Confirm "I don't know" and "skip" NLP handling remain fully intact
        assert "Maintenance_History" in extract_explicit_facts("I don't know", "Maintenance_History")["unknown_features"]
        assert "Maintenance_History" in extract_explicit_facts("skip", "Maintenance_History")["declined_features"]

        stiff = (
            "I see your car is 5 years old and you’ve reported three recent problems. "
            "Based on what you’ve shared, the model assesses a low maintenance-risk outlook. "
            "To refine the assessment, could you tell me how the overall maintenance history has been? "
            "Please choose Good, Average, or Poor."
        )
        polished = _strip_unsolicited_optional_disclaimers(stiff)
        assert "please choose" not in polished.lower()
        assert polished.endswith("— is it Good, Average, or Poor?")
        assert polished.count("?") == 1

    def test_prediction_and_explanation_prompt_compaction_strips_bloat(self):
        bloat_pred = {
            "prediction": "maintenance_required",
            "risk_level": "HIGH",
            "model_score": 0.81,
            "known_features_count": 3,
            "preprocessed_feature_vector": {"col_" + str(i): float(i) for i in range(40)},
            "feature_values_used": {"Vehicle_Age": 5, "Battery_Status": "Weak"},
            "missing_features": ["Mileage", "Odometer_Reading"],
        }
        compact_p = _compact_prediction_for_prompt(bloat_pred)
        assert compact_p == {
            "prediction": "maintenance_required",
            "risk_level": "HIGH",
            "model_score": 0.81,
            "known_features_count": 3,
        }
        assert "preprocessed_feature_vector" not in compact_p

        bloat_expl = {
            "available": True,
            "main_factor": {"feature": "Battery_Status", "display_name": "battery condition", "direction": "higher_risk"},
            "top_contributors": [{"feature": f"F{i}"} for i in range(5)],
            "top_factors": [{"feature": f"F{i}"} for i in range(5)],
            "positive_contributors": [{"feature": "Battery_Status"}],
            "negative_contributors": [],
            "summary_explanation": "Battery pushed risk up.",
        }
        assert _compact_explanation_for_prompt(bloat_expl, needed=False) is None
        compact_e = _compact_explanation_for_prompt(bloat_expl, needed=True)
        assert len(compact_e["top_contributors"]) == 3
        assert "top_factors" not in compact_e

        bloat_hyps = [{"hypothesis": "battery wear", "status": "plausible", "candidate_features": ["Battery_Status"], "huge_blob": "x" * 1000}]
        compact_h = _compact_hypotheses_for_prompt(bloat_hyps)
        assert compact_h == [{"hypothesis": "battery wear", "status": "plausible"}]

    def test_recent_history_trimmed_to_budget(self):
        history = [{"role": "user", "content": "x" * 500} for _ in range(15)]
        trimmed = _format_recent_history(history, max_messages=4, max_chars=240)
        assert len(trimmed) == 4
        assert all(len(m["content"]) <= 243 for m in trimmed)


class TestSafeCallEliminationAndJudgePreservation:
    def test_fast_path_only_handles_trivial_unambiguous_replies(self):
        runner = ADKAgentRunner()
        assert runner._try_fast_deterministic_extraction("hello", None, [])["user_intent"] == "greeting"
        res_good = runner._try_fast_deterministic_extraction("Good", "Battery_Status", [])
        assert res_good is not None and res_good["extracted_features"] == [{"name": "Battery_Status", "value": "Good"}]

        # Complex, symptom, negation, or multi-fact inputs MUST still invoke InformationAgent
        assert runner._try_fast_deterministic_extraction("battry is not wek", "Battery_Status", []) is None
        assert runner._try_fast_deterministic_extraction("engin makin noize", None, []) is None
        assert runner._try_fast_deterministic_extraction("My car is 5 years old and battery has no problem", None, []) is None

    @pytest.mark.asyncio
    async def test_judge_runs_on_llm_response_and_skips_when_response_already_deterministic_fallback(self, monkeypatch):
        runner = ADKAgentRunner()
        runner._initialized = True
        state = AgentState()
        state.update_feature("Vehicle_Age", 5)

        monkeypatch.setattr(
            runner,
            "_run_input_agent",
            AsyncMock(return_value={"extracted_features": [{"name": "Reported_Issues", "value": 2}], "user_intent": "inform"}),
        )

        # Case 1: ResponseAgent fails/empty -> deterministic fallback -> JudgeAgent NOT called redundantly
        monkeypatch.setattr(runner, "_run_response_agent", AsyncMock(return_value=""))
        judge_spy = AsyncMock(return_value={"score": 5, "passed": True, "reason": "ok"})
        monkeypatch.setattr(runner, "_run_judge_agent", judge_spy)

        res_fallback = await runner.run_turn("2 issues", "c1", state, [])
        assert judge_spy.await_count == 0
        assert res_fallback["judge_result"]["passed"] is True

        # Case 2: ResponseAgent succeeds -> JudgeAgent ALWAYS validates
        monkeypatch.setattr(
            runner,
            "_run_response_agent",
            AsyncMock(return_value="I recorded your reported issues. Based on your state, low risk applies. Could you share your battery status — New, Good, or Weak?"),
        )
        res_llm = await runner.run_turn("3 issues", "c1", state, [])
        assert judge_spy.await_count == 1
        assert res_llm["judge_result"]["passed"] is True


class _DummyProvider(LLMProvider):
    def __init__(self, name: str, behavior):
        super().__init__(name=name, model=f"model-{name}", api_key="k", base_url="http://localhost")
        self.behavior = behavior
        self.calls = 0

    async def generate(self, messages, temperature=0.3, max_tokens=1000, response_format=None, tools=None):
        self.calls += 1
        res = self.behavior(self.calls)
        if isinstance(res, Exception):
            raise res
        return res

    async def generate_stream(self, messages, temperature=0.3, max_tokens=1000):
        yield "ok"

    async def health_check(self) -> bool:
        return True


class TestRouterFailoverEfficiency:
    def test_extract_retry_after_parses_groq_delay_and_caps_cooldown(self):
        err = RuntimeError("Rate limit reached... Please try again in 17.79s.")
        retry_after = LLMRouter._extract_retry_after(err)
        assert retry_after == pytest.approx(17.79, rel=1e-3)

        health = ProviderHealth("primary")
        health.record_failure("rate_limit", retry_after=retry_after)
        assert 15.0 < (health.cooldown_until - health.last_failure_time) <= 20.0

    @pytest.mark.asyncio
    async def test_timeout_fails_over_immediately_without_wasting_retry_on_same_provider(self):
        router = LLMRouter()
        p1 = _DummyProvider("primary", lambda _: TimeoutError("Request timed out"))
        p2 = _DummyProvider(
            "secondary",
            lambda _: LLMResponse(content="ok", model="m2", provider="secondary", usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}),
        )
        router.add_provider(p1)
        router.add_provider(p2)

        resp = await router.generate([LLMMessage(role="user", content="hi")])
        assert resp.provider == "secondary"
        assert p1.calls == 1
        assert p2.calls == 1
