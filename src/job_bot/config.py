"""Configuration and candidate profile loading."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from pypdf import PdfReader


class LLMProvider(StrEnum):
    DEEPSEEK = "deepseek"
    GEMINI = "gemini"
    OPENAI = "openai"


class SubmitMode(StrEnum):
    DRY_RUN = "dry_run"
    CONFIRM = "confirm"
    AUTO = "auto"


class AppSettings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = LLMProvider.DEEPSEEK
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-chat"
    deepseek_base_url: str = "https://api.deepseek.com"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = ""

    google_sheet_url: str = ""
    sheet_url_column: str = "url"
    sheet_status_column: str = "status"
    google_service_account_file: str = ""

    naukri_email: str = ""
    naukri_password: str = ""

    workday_email: str = ""
    workday_password: str = ""
    workday_accounts_path: Path = Path("data/workday_accounts.json")

    profile_path: Path = Path("config/profile.yaml")
    state_path: Path = Path("data/applied_jobs.json")
    screenshots_dir: Path = Path("screenshots")

    headless: bool = False
    slow_mo_ms: int = 100
    max_steps_per_job: int = 12
    submit_mode: SubmitMode = SubmitMode.CONFIRM


class PersonalInfo(BaseModel):
    first_name: str = ""
    last_name: str = ""
    full_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    city: str = ""
    state: str = ""
    country: str = ""
    postal_code: str = ""
    address_line_1: str = ""


class LinksInfo(BaseModel):
    linkedin: str = ""
    github: str = ""
    portfolio: str = ""
    website: str = ""


class WorkAuthorization(BaseModel):
    authorized_to_work_in_us: bool | None = None
    requires_sponsorship: bool | None = None
    visa_status: str = ""
    willing_to_relocate: bool | None = None
    notice_period: str = ""
    earliest_start_date: str = ""


class PreferencesInfo(BaseModel):
    desired_salary: str = ""
    currency: str = "USD"
    work_mode: str = ""
    years_of_experience: int | float | None = None


class DocumentsInfo(BaseModel):
    resume_path: str = ""
    cover_letter_path: str = ""


class CandidateProfile(BaseModel):
    """Structured candidate information loaded from YAML."""

    personal: PersonalInfo = Field(default_factory=PersonalInfo)
    links: LinksInfo = Field(default_factory=LinksInfo)
    work_authorization: WorkAuthorization = Field(default_factory=WorkAuthorization)
    preferences: PreferencesInfo = Field(default_factory=PreferencesInfo)
    documents: DocumentsInfo = Field(default_factory=DocumentsInfo)
    # An explicit, complete list, including contingent engagements. None means unknown.
    prior_employers: list[str] | None = None
    work_experience: list[dict[str, Any]] = Field(default_factory=list)
    education: list[dict[str, Any]] = Field(default_factory=list)
    certifications: list[dict[str, Any]] = Field(default_factory=list)
    languages: list[dict[str, Any]] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    summary: str = ""
    eeo: dict[str, str] = Field(default_factory=dict)
    custom_answers: dict[str, str] = Field(default_factory=dict)
    manual_review_fields: dict[str, list[str]] = Field(default_factory=dict)
    site_answers: dict[str, dict[str, str]] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)

    def resolve_resume_path(self, base_dir: Path | None = None) -> Path | None:
        if not self.documents.resume_path:
            return None
        path = Path(self.documents.resume_path)
        if not path.is_absolute() and base_dir is not None:
            path = (base_dir / path).resolve()
        return path

    def resolve_cover_letter_path(self, base_dir: Path | None = None) -> Path | None:
        if not self.documents.cover_letter_path:
            return None
        path = Path(self.documents.cover_letter_path)
        if not path.is_absolute() and base_dir is not None:
            path = (base_dir / path).resolve()
        return path

    def extract_resume_text(self, base_dir: Path | None = None, max_chars: int = 8000) -> str:
        """Read plain text from the configured PDF/text resume if present."""
        resume_path = self.resolve_resume_path(base_dir=base_dir)
        if resume_path is None or not resume_path.exists():
            return ""
        if resume_path.suffix.lower() == ".pdf":
            reader = PdfReader(str(resume_path))
            chunks = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(chunks).strip()[:max_chars]
        if resume_path.suffix.lower() in {".txt", ".md"}:
            return resume_path.read_text(encoding="utf-8", errors="ignore")[:max_chars]
        return ""

    def to_prompt_dict(self, base_dir: Path | None = None) -> dict[str, Any]:
        """Serialize profile and optional extracted resume text for LLM context."""
        data = self.model_dump(mode="json", exclude_none=True)
        resume_text = self.extract_resume_text(base_dir=base_dir)
        if resume_text:
            data["resume_text"] = resume_text
        return data


def load_profile(path: Path) -> CandidateProfile:
    """Load and validate a candidate profile YAML file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Profile file not found at '{path}'. "
            "Copy 'config/profile.example.yaml' to 'config/profile.yaml' and fill in your details."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return CandidateProfile.model_validate(raw)
