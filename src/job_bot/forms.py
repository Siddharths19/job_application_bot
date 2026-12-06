"""Resolve recognizable application questions and inspect navigation prerequisites."""

import re

from job_bot.browser import DOMElement, PageSnapshot, option_key
from job_bot.config import CandidateProfile
from job_bot.llm import ActionType, FieldAction

_CONTACT_FIELDS = {
    "first name": "first_name",
    "given name": "first_name",
    "given-name": "first_name",
    "last name": "last_name",
    "family name": "last_name",
    "family-name": "last_name",
    "full name": "full_name",
    "email": "email",
    "email address": "email",
    "country": "country",
    "country-name": "country",
    "state": "state",
    "city": "city",
    "address line 1": "address_line_1",
    "address-line1": "address_line_1",
    "postal code": "postal_code",
    "postal-code": "postal_code",
    "phone number": "phone",
    "telephone": "phone",
    "tel": "phone",
}

_CONFIRMATION = re.compile(
    r"\b(thank you for applying|you have (?:successfully |already )?applied|"
    r"application (?:has been |was )?(?:received|submitted)(?: successfully)?|already applied)\b",
    re.IGNORECASE,
)


def confirmed(snapshot: PageSnapshot) -> bool:
    text = snapshot.body_text.strip()
    if text.casefold() == "applied":
        return True
    # Help links and conditional instructions often mention "already applied".
    if any(
        re.search(r"\bsubmit\b", f.text or f.label, re.IGNORECASE)
        for f in snapshot.elements
        if f.tag in {"button", "input", "a"}
    ):
        return False
    for match in _CONFIRMATION.finditer(text):
        prefix = text[max(0, match.start() - 40) : match.start()]
        if not re.search(r"\b(if|whether|when)\b[^.!?]*$", prefix, re.IGNORECASE):
            if not text[match.end() :].lstrip().startswith("?"):
                return True
    return False


def known_answer(field: DOMElement, profile: CandidateProfile, snapshot: PageSnapshot) -> str:
    label = field.label.strip(" *:").casefold()
    if field.widget_type in {"selectinput", "listbox"} or field.tag == "select":
        questions = {label, field.section.rsplit(" / ", 1)[-1].strip(" *:").casefold()}
        for question, answer in profile.custom_answers.items():
            if question.strip(" *:").casefold() in questions:
                return answer
    if re.search(
        r"employ|experience|reference|education|emergency|school|manager|supervisor",
        field.section + " " + field.label,
        re.IGNORECASE,
    ):
        return ""
    key = _CONTACT_FIELDS.get(label) or _CONTACT_FIELDS.get(field.autocomplete)
    value = getattr(profile.personal, key, "") if key else ""
    if key == "phone" and value.startswith("+"):
        codes = {code for other in snapshot.elements
                 if other.frame_url == field.frame_url and other.section == field.section
                 and "country phone code" in other.label.casefold()
                 for code in re.findall(r"\+(\d{1,3})\b", other.current_value)}
        digits = re.sub(r"[^0-9]", "", value)
        if len(codes) == 1:
            code = codes.pop()
            if digits.startswith(code):
                return digits[len(code):]
    return value


def next_known_field(snapshot: PageSnapshot, profile: CandidateProfile) -> FieldAction | None:
    for field in snapshot.elements:
        if (
            field.tag not in {"input", "select", "textarea"} and not field.widget_type
        ) or field.input_type in {"radio", "checkbox", "file", "password", "submit"}:
            continue
        answer = known_answer(field, profile, snapshot)
        if answer and option_key(field.current_value) != option_key(answer.split(" > ")[-1]):
            return FieldAction(
                element_id=field.element_id,
                value=answer,
                action=ActionType.SELECT
                if field.tag == "select" or field.widget_type in {"listbox", "selectinput"}
                else ActionType.FILL,
                reason="Candidate profile",
            )
    return None


def navigation_blocker(snapshot: PageSnapshot) -> str:
    for field in snapshot.elements:
        if (
            field.required
            and field.input_type == "radio"
            and field.name
            and any(
                other.checked
                and other.name == field.name
                and other.frame_url == field.frame_url
                and other.section == field.section
                for other in snapshot.elements
            )
        ):
            continue
        missing = field.required and (
            field.checked is False if field.checked is not None else field.empty
        )
        if missing or field.invalid:
            return f"{field.label or field.name or field.element_id}: {field.validation_message or 'required answer missing'}"
    return ""


def answer_conflict(field: DOMElement, action: FieldAction, profile: CandidateProfile, snapshot: PageSnapshot) -> str:
    """Reject a proposed answer that conflicts with a known fact or lacks a screening answer."""
    factual = known_answer(field, profile, snapshot)
    if (
        factual
        and action.action in {ActionType.FILL, ActionType.SELECT}
        and action.value.strip().casefold() != factual.strip().casefold()
    ):
        return f"{field.label}: proposed answer conflicts with candidate profile"
    address_line = _CONTACT_FIELDS.get(field.label.strip(" *:").casefold()) == "address_line_1"
    if (address_line or field.autocomplete == "address-line1") and not factual:
        city_or_state = {profile.personal.city.casefold(), profile.personal.state.casefold()}
        if action.action == ActionType.FILL and action.value.strip().casefold() in city_or_state:
            return f"{field.label}: candidate street address required"
    question, _, option = field.label.partition(" -> ")
    if re.search(
        r"previously (?:been )?employed|previously worked|former employee|"
        r"government affiliation|government official",
        question,
        re.IGNORECASE,
    ):
        explicit = next(
            (
                v
                for k, v in profile.custom_answers.items()
                if k.strip(" *:").casefold() == question.strip(" *:").casefold()
            ),
            "",
        )
        proposed = option if action.action == ActionType.CHECK else action.value
        if not explicit or proposed.strip().casefold() != explicit.strip().casefold():
            return f"{question}: explicit matching candidate answer required"
    return ""


def field_identity(field: DOMElement) -> tuple[str, ...]:
    return (
        field.frame_url,
        field.section,
        field.html_id,
        field.name,
        field.label,
        field.tag,
        field.input_type,
    )


def changed_answer(snapshot: PageSnapshot, verified: dict[tuple[str, ...], str]) -> str:
    """Compare earlier edits with the displayed answers before leaving this step."""
    for field in snapshot.elements:
        intended = verified.get(field_identity(field))
        if intended is None:
            continue
        observed = field.current_value
        if field.checked is not None:
            observed = "checked" if field.checked else "unchecked"
        if intended != observed:
            return f"{field.label or field.name}: answer changed after verification"
    return ""
