"""LLM planner for mapping candidate profile data onto web application forms."""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from job_bot.config import AppSettings, LLMProvider


class ActionType(StrEnum):
    FILL = "fill"
    SELECT = "select"
    CHECK = "check"
    CLICK = "click"
    UPLOAD_RESUME = "upload_resume"
    UPLOAD_COVER_LETTER = "upload_cover_letter"
    WAIT = "wait"
    DONE = "done"
    NEEDS_HUMAN = "needs_human"


class FieldAction(BaseModel):
    """Single browser interaction planned by the LLM."""

    element_id: int | None = None
    action: ActionType
    value: str = ""
    reason: str = ""


class PagePlan(BaseModel):
    """Structured plan for the current browser page state."""

    page_state: Literal[
        "job_description",
        "application_form",
        "confirmation",
        "login_required",
        "captcha_or_verification",
        "other",
    ]
    summary: str = ""
    actions: list[FieldAction] = Field(default_factory=list)
    next_element_id: int | None = Field(
        default=None,
        description="Element ID of Apply / Next / Continue button to click after filling actions.",
    )
    submit_element_id: int | None = Field(
        default=None,
        description="Element ID of the final Submit Application button (only when ready to submit).",
    )


SYSTEM_PROMPT = """\
You are an expert job-application form-filling assistant.
You receive:
1. Candidate profile information (including optional extracted resume text).
2. A snapshot of the current web page: URL, title, visible page text excerpt, and indexed interactive elements.

Your job is to return a valid JSON object matching the PagePlan schema to advance the job application safely and accurately.

Rules:
- Only use facts present in the candidate profile or resume_text. Never invent employers, degrees, certifications, or legal statuses.
- IMPORTANT: If the page shows a final application confirmation ("Thank you for applying", "Application received", etc.) OR indicates the candidate has already applied (e.g. an "Applied" badge/status with no Apply button, "Already applied", "You have already applied"), ALWAYS set `page_state="confirmation"` and return an empty `actions` list (do NOT set `page_state="job_description"` or `"other"`).
- IMPORTANT: A portal redirect/handoff notice (for example, Naukri `myapply/showAcp` or a message saying "redirecting you to the company website to complete your application") is NOT a confirmation! If there is a link/button to continue to the company site, set `page_state="job_description"` and `next_element_id` to that link/button; otherwise set `page_state="other"` and `actions=[{"action": "wait", "reason": "Waiting for external redirect"}]`.
- If the page is a job description / landing page with an active "Apply" / "Apply Now" / "Apply for this job" button or link, set `page_state="job_description"` and set `next_element_id` to that button/link's `element_id`.
- If a "Start Your Application" modal or choice screen appears (e.g., offering "Autofill with Resume", "Apply Manually", "Use My Last Application"), set `page_state="job_description"` and set `next_element_id` to "Autofill with Resume" (or fall back to "Apply Manually" if "Autofill with Resume" is not available).
- If the page is an application form:
  - Fill all visible, unfilled fields that match candidate info (`action="fill"` for text/email/phone/url/number/textarea, `action="select"` for `<select>` or dropdowns using the closest matching option text, `action="check"` for radio/checkbox selections, `action="upload_resume"` for resume `<input type="file">`, `action="upload_cover_letter"` for cover letter `<input type="file">`).
  - On an experience page compare each displayed work, education, certification, and language record to the candidate profile and resume_text. Complete existing rows first. Use the Add or Add Another control in the matching section once per missing record, including optional sections when evidence exists. Use the section heading to distinguish identical Add buttons. Include role description, GPA, language proficiency, and certificate details when provided. Memberships are not certifications. Leave incomplete optional dates blank when the portal requires finer precision. Reinspect after each edit. Do not duplicate autofilled records. Fill dates at the precision the candidate supplied. For skills, select one supported skill at a time and check existing chips before adding another. Advance when all supported entries have been handled.
  - Skip fields that already contain the right value.
  - For screening questions, including prior employment, government affiliation, and work authorization, require explicit matching evidence in the profile. If the answer is unknown, leave optional questions blank and use needs_human for required questions.
  - Plan only the next field interaction. Use exact option labels. Use next_element_id for navigation and submit_element_id for final submission. Never use click to submit a form.
  - For open-ended questions (e.g., "Why do you want to work here?"), write a concise, truthful 2-4 sentence response grounded in the candidate's summary/resume and the job posting text.
  - If there are no form fields or Next/Continue/Submit buttons visible yet (the form is still loading), return `actions=[{"action": "wait", "reason": "Waiting for form fields to finish rendering"}]` and leave `next_element_id` null.
  - If there is a multi-step "Next" / "Continue" / "Save & Continue" button, set `next_element_id` to its `element_id` and leave `submit_element_id` null.
  - Only set `submit_element_id` to the final "Submit" / "Submit Application" button when all required visible fields are filled (or included in `actions`). Never set both `next_element_id` and `submit_element_id`.
- If the page requires signing in / creating an account / 2FA, set `page_state="login_required"` and add a `needs_human` action explaining why.
- If the page has a CAPTCHA, human verification, or anti-bot gate, set `page_state="captcha_or_verification"` and add a `needs_human` action. Never attempt to solve or bypass CAPTCHAs.
- Always respond with valid JSON matching the PagePlan schema and nothing else.
"""


def build_user_prompt(
    profile_data: dict[str, Any],
    page_snapshot: dict[str, Any],
    history: list[str],
) -> str:
    """Build the per-step prompt sent to the LLM."""
    payload = {
        "candidate_profile": profile_data,
        "recent_steps": history[-6:],
        "current_page": page_snapshot,
    }
    return (
        "Analyze the current page and produce the next PagePlan JSON.\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _strip_json_fences(raw_text: str) -> str:
    """Strip optional markdown code fences around a JSON response."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class LLMPlanner:
    """Calls DeepSeek, Gemini, or OpenAI to produce structured PagePlan decisions."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._gemini_client: Any = None
        self._openai_clients: dict[str, Any] = {}

    def plan_page(
        self,
        profile_data: dict[str, Any],
        page_snapshot: dict[str, Any],
        history: list[str],
    ) -> PagePlan:
        user_prompt = build_user_prompt(profile_data, page_snapshot, history)
        if self.settings.llm_provider == LLMProvider.DEEPSEEK:
            if not self.settings.deepseek_api_key:
                raise ValueError("DEEPSEEK_API_KEY is not set in .env.")
            return self._plan_with_openai_compatible(
                provider_key="deepseek",
                api_key=self.settings.deepseek_api_key,
                model=self.settings.deepseek_model,
                base_url=self.settings.deepseek_base_url,
                user_prompt=user_prompt,
            )
        if self.settings.llm_provider == LLMProvider.GEMINI:
            return self._plan_with_gemini(user_prompt)
        if not self.settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set in .env.")
        return self._plan_with_openai_compatible(
            provider_key="openai",
            api_key=self.settings.openai_api_key,
            model=self.settings.openai_model,
            base_url=self.settings.openai_base_url,
            user_prompt=user_prompt,
        )

    def _plan_with_gemini(self, user_prompt: str) -> PagePlan:
        if not self.settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env.")

        if self._gemini_client is None:
            from google import genai

            self._gemini_client = genai.Client(api_key=self.settings.gemini_api_key)

        from google.genai import types

        response = self._gemini_client.models.generate_content(
            model=self.settings.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=PagePlan,
                temperature=0.1,
            ),
        )
        raw_text = _strip_json_fences(response.text or "")
        return PagePlan.model_validate_json(raw_text)

    def _plan_with_openai_compatible(
        self,
        provider_key: str,
        api_key: str,
        model: str,
        base_url: str,
        user_prompt: str,
    ) -> PagePlan:
        if provider_key not in self._openai_clients:
            from openai import OpenAI

            kwargs: dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self._openai_clients[provider_key] = OpenAI(**kwargs)

        client = self._openai_clients[provider_key]
        request_kwargs: dict[str, Any] = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        SYSTEM_PROMPT
                        + "\nJSON schema:\n"
                        + json.dumps(PagePlan.model_json_schema())
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
        }
        # deepseek-reasoner ignores/rejects temperature; pass temperature for standard chat models
        if "reasoner" not in model.lower():
            request_kwargs["temperature"] = 0.1

        completion = client.chat.completions.create(**request_kwargs)
        raw_text = _strip_json_fences(completion.choices[0].message.content or "")
        return PagePlan.model_validate_json(raw_text)
