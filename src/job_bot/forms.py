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


def _question(label: str) -> str:
    return " ".join(label.split()).strip(" *:?")


def _screening_answer(question: str, profile: CandidateProfile) -> str:
    question = _question(question)
    for label, answer in profile.custom_answers.items():
        if _question(label).casefold() == question.casefold():
            return answer
    if profile.prior_employers is None:
        return ""
    # Only infer a yes/no for one named employer. Compound or unnamed questions
    # can cover subsidiaries, relatives, or other facts outside employment history.
    match = re.fullmatch(
        r"(?i:have you (?:ever |previously )?(?:been employed by|worked (?:for|at))) "
        r"([A-Z][\w.&'-]*(?: [A-Z][\w.&'-]*)*)"
        r"(?i: or engaged as a contingent resource)?", question,
    )
    if not match or match[1].casefold() in {"us", "this company", "our company"}:
        return ""

    def company_key(name: str) -> str:
        name = name.casefold().strip(" ,.")
        return re.sub(r"[, ]+(?:inc|incorporated|corp|corporation|ltd|limited|llc)$", "", name)

    previous = {company_key(company) for company in profile.prior_employers}
    return "Yes" if company_key(match[1]) in previous else "No"


def question_label(field: DOMElement) -> str:
    label = field.label.strip(" *:")
    if field.widget_type == "listbox":
        # Workday includes the selected value and required state in its aria-label.
        selected = field.current_value or "Select One"
        label = re.sub(
            r"\s+" + re.escape(selected) + r"(?: required)?$", "", label, flags=re.IGNORECASE
        )
    return label


# Workday repeats these section headings for each row, e.g. "Education 1".
_RECORD_SECTIONS = {
    "Work Experience": ("work_experience", "Work Experience"),
    "Education": ("education", "Education"),
    "Certifications": ("certifications", "Certification"),
    "Languages": ("languages", "Language"),
}
_RECORD_FIELDS = {
    "job title": "job_title", "company": "company", "location": "location",
    "role description": "description", "overall result (gpa)": "gpa",
    "credential id": "credential_id", "certification number": "credential_id",
}


def _record_for_field(field: DOMElement, profile: CandidateProfile, snapshot: PageSnapshot) -> dict:
    headings = field.section.split(" / ")
    for attr, row_label in _RECORD_SECTIONS.values():
        row = next((h for h in headings if re.fullmatch(row_label + r"s? \d+", h)), None)
        if not row:
            continue
        records = getattr(profile, attr)
        if attr == "languages":
            by_name = {option_key(r["language"]): r for r in records if r.get("language")}
            identities = [f for f in snapshot.elements if f.frame_url == field.frame_url
                          and question_label(f).casefold() == "language"
                          and any(re.fullmatch(r"Language \d+", h) for h in f.section.split(" / "))]
            anchor = next((f for f in identities if row in f.section.split(" / ")), None)
            if not anchor:
                return {}
            if anchor.current_value and not anchor.empty:
                return by_name.get(option_key(anchor.current_value), {})
            used = {option_key(f.current_value) for f in identities if not f.empty}
            missing = [r for key, r in by_name.items() if key not in used]
            blanks = [f for f in identities if f.empty or not f.current_value]
            return dict(zip((f.element_id for f in blanks), missing)).get(anchor.element_id, {})
        if len(records) == 1 and row.endswith(" 1"):
            # Avoid assigning the first record to an unrelated existing job.
            if attr == "work_experience":
                company = next((f.current_value for f in snapshot.elements
                                if f.frame_url == field.frame_url and row in f.section.split(" / ")
                                and question_label(f).casefold() == "company"), "")
                expected = str(records[0].get("company", ""))
                if company and expected and option_key(company).rstrip(".") != option_key(expected).rstrip("."):
                    return {}
            return records[0]
    # Multiple entries can be displayed in a different order from the resume.
    # The planner matches those rows using their contents.
    return {}


def _missing_record_row(snapshot: PageSnapshot, profile: CandidateProfile) -> FieldAction | None:
    for section, (attr, row_label) in _RECORD_SECTIONS.items():
        records = getattr(profile, attr)
        if not records:
            continue
        buttons = [f for f in snapshot.elements if f.section.split(" / ")[-1] == section
                   and f.tag == "button" and f.text.casefold() in {"add", "add another"}]
        if len(buttons) != 1:
            continue
        button = buttons[0]
        row_pattern = re.compile(row_label + r"s? \d+")
        rows = {heading for f in snapshot.elements if f.frame_url == button.frame_url
                for heading in f.section.split(" / ") if row_pattern.fullmatch(heading)}
        if not rows and button.text.casefold() == "add another":
            continue  # Row headings may be absent or still loading.
        if len(rows) < len(records):
            return FieldAction(action=ActionType.CLICK, element_id=button.element_id,
                               reason=f"Add missing record in {section}")
    return None


def known_answer(field: DOMElement, profile: CandidateProfile, snapshot: PageSnapshot) -> str:
    label = question_label(field)
    if field.widget_type in {"selectinput", "listbox"} or field.tag == "select":
        section = field.section.rsplit(" / ", 1)[-1]
        for question in (f"{section} / {label}", label, section):
            answer = _screening_answer(question, profile)
            if answer:
                return answer
    label_key = label.casefold()
    if label_key in {"language", "reading", "speaking", "writing"}:
        record = _record_for_field(field, profile, snapshot)
        if record.get(label_key) and (field.empty or not field.current_value):
            value = str(record[label_key])
            if label_key != "language":
                matches = [option for option in field.options if
                           option_key(re.sub(r"^\d+\s*[-–:]\s*", "", option)) == option_key(value)]
                if len(matches) == 1:
                    return matches[0]
            return value
    if label_key in {"month", "day", "year"}:
        date_key = {"issued date": "issued", "expiration date": "expires",
                    "from": "from", "to": "to"}.get(field.section.split(" / ")[-1].strip(" *").casefold())
        if date_key:
            record = _record_for_field(field, profile, snapshot)
            parts = str(record.get(date_key, "")).split("-")
            index = {"year": 0, "month": 1, "day": 2}[label_key]
            if len(parts) > index and parts[index].isdecimal() and not field.current_value:
                return str(int(parts[index]))
    key = _RECORD_FIELDS.get(label_key)
    if key and field.tag in {"input", "textarea"} and not field.widget_type:
        record = _record_for_field(field, profile, snapshot)
        if field.empty or not field.current_value or (key == "location" and record.get("company")):
            return str(record[key]) if record.get(key) is not None else ""
    if re.search(
        r"employ|experience|reference|education|emergency|school|manager|supervisor",
        field.section + " " + field.label,
        re.IGNORECASE,
    ):
        return ""
    key = _CONTACT_FIELDS.get(label.casefold()) or _CONTACT_FIELDS.get(field.autocomplete)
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


def is_skill_picker(field: DOMElement) -> bool:
    return (field.widget_type == "selectinput" or field.role == "combobox") and (
        question_label(field).casefold() in {"skills", "type to add skills"}
    )


def _skill_names(option: str) -> set[str]:
    name = option_key(option).removesuffix(" (suggested)")
    # Workday displays both "Python (Programming Language)" and "Structured Query Language (SQL)".
    base, _, qualifier = name.partition(" (")
    return {name, base, qualifier.removesuffix(")")}


def next_known_field(
    snapshot: PageSnapshot, profile: CandidateProfile, unavailable_skills: set[str] | None = None,
) -> FieldAction | None:
    for field in snapshot.elements:
        if field.input_type == "checkbox" and not field.checked:
            key = {"i currently work here": "current", "i am fluent in this language": "fluent"}.get(
                question_label(field).rstrip(".").casefold()
            )
            if key and _record_for_field(field, profile, snapshot).get(key) is True:
                return FieldAction(action=ActionType.CHECK, element_id=field.element_id,
                                   reason="Candidate profile")
        if field.input_type == "radio" or field.role == "radio":
            question, _, option = field.label.partition(" -> ")
            answer = _screening_answer(question, profile)
            if answer and not field.checked and option_key(option) == option_key(answer):
                return FieldAction(element_id=field.element_id, action=ActionType.CHECK,
                                   value=option, reason="Candidate profile")
            continue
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
    missing_row = _missing_record_row(snapshot, profile)
    if missing_row:
        return missing_row
    for field in snapshot.elements:
        if not is_skill_picker(field):
            continue
        existing = {name for item in field.current_value.split(", ") for name in _skill_names(item)}
        for skill in profile.skills:
            if option_key(skill) in existing:
                continue
            options = [item for item in field.options if option_key(skill) in _skill_names(item)]
            value = options[0] if len(options) == 1 else skill
            if unavailable_skills and value in unavailable_skills:
                continue
            return FieldAction(element_id=field.element_id, action=ActionType.SELECT,
                               value=value, reason="Candidate skill")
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
    if (action.action == ActionType.CHECK and option
            and option_key(action.value) in {"yes", "no"}
            and option_key(option) != option_key(action.value)):
        return f"{question}: proposed option does not match the targeted control"
    if re.search(
        r"previously (?:been )?employed|previously worked|ever (?:been employed|worked)|former employee|"
        r"government affiliation|government official",
        question,
        re.IGNORECASE,
    ):
        explicit = factual or _screening_answer(question, profile)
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
