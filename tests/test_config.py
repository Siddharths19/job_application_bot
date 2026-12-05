"""Tests for candidate profile loading and configuration."""

from pathlib import Path

import pytest

from job_bot.config import AppSettings, LLMProvider, SubmitMode, load_profile


def test_load_example_profile() -> None:
    example_path = Path("config/profile.example.yaml")
    profile = load_profile(example_path)
    assert profile.personal.first_name == "Alex"
    assert profile.personal.email == "alex.rivera@example.com"
    assert profile.work_authorization.authorized_to_work_in_us is True
    prompt_dict = profile.to_prompt_dict(base_dir=Path.cwd())
    assert prompt_dict["personal"]["full_name"] == "Alex Rivera"


def test_load_missing_profile_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_profile(tmp_path / "missing.yaml")


def test_default_settings() -> None:
    settings = AppSettings(_env_file=None)
    assert settings.llm_provider == LLMProvider.DEEPSEEK
    assert settings.deepseek_model == "deepseek-chat"
    assert settings.deepseek_base_url == "https://api.deepseek.com"
    assert settings.submit_mode == SubmitMode.CONFIRM
    assert settings.max_steps_per_job == 12
