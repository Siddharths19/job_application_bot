"""Tests for LLMPlanner DeepSeek / OpenAI-compatible parsing and validation."""

from types import SimpleNamespace

import pytest

from job_bot.config import AppSettings, LLMProvider
from job_bot.llm import LLMPlanner, _strip_json_fences


def test_strip_json_fences() -> None:
    fenced = '```json\n{"page_state": "confirmation", "summary": "Done"}\n```'
    assert _strip_json_fences(fenced) == '{"page_state": "confirmation", "summary": "Done"}'


def test_deepseek_requires_api_key() -> None:
    settings = AppSettings(_env_file=None, llm_provider=LLMProvider.DEEPSEEK, deepseek_api_key="")
    planner = LLMPlanner(settings)
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        planner.plan_page({}, {"url": "https://example.com"}, [])


def test_deepseek_plans_using_openai_compatible_client() -> None:
    captured: dict = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            content = '```json\n{"page_state": "job_description", "summary": "Click apply", "next_element_id": 1}\n```'
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    settings = AppSettings(
        _env_file=None,
        llm_provider=LLMProvider.DEEPSEEK,
        deepseek_api_key="test-key",
        deepseek_model="deepseek-chat",
    )
    planner = LLMPlanner(settings)
    planner._openai_clients["deepseek"] = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )

    plan = planner.plan_page({"personal": {"first_name": "Alex"}}, {"url": "https://example.com"}, [])
    assert plan.page_state == "job_description"
    assert plan.next_element_id == 1
    assert captured["model"] == "deepseek-chat"
    assert captured["temperature"] == 0.1


def test_deepseek_reasoner_omits_temperature() -> None:
    captured: dict = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"page_state": "confirmation"}'))]
            )

    settings = AppSettings(
        _env_file=None,
        llm_provider=LLMProvider.DEEPSEEK,
        deepseek_api_key="test-key",
        deepseek_model="deepseek-reasoner",
    )
    planner = LLMPlanner(settings)
    planner._openai_clients["deepseek"] = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )

    plan = planner.plan_page({}, {"url": "https://example.com"}, [])
    assert plan.page_state == "confirmation"
    assert "temperature" not in captured
