"""End-to-end job application orchestration across Google Sheet rows."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from playwright.async_api import Error as PlaywrightError
from pydantic import BaseModel
from rich.console import Console

from job_bot.browser import ActionResult, BrowserController, PageSnapshot, option_key
from job_bot.config import AppSettings, CandidateProfile, SubmitMode
from job_bot.forms import (
    answer_conflict,
    changed_answer,
    confirmed,
    field_identity,
    is_skill_picker,
    known_answer,
    navigation_blocker,
    next_known_field,
    question_label,
)
from job_bot.llm import ActionType, FieldAction, PagePlan
from job_bot.sheets import GoogleSheetClient, JobRow, LocalStateStore
from job_bot.workday import WorkdayAccountStore, extract_workday_tenant_key, is_workday_url

console = Console()


class PlannerProtocol(Protocol):
    def plan_page(
        self,
        profile_data: dict,
        page_snapshot: dict,
        history: list[str],
    ) -> PagePlan: ...


class BrowserProtocol(Protocol):
    async def navigate(self, url: str) -> None: ...
    async def login_naukri(self, email: str, password: str) -> bool: ...
    async def authenticate_workday(
        self,
        email: str,
        password: str,
        create_if_missing: bool = False,
    ) -> str: ...
    async def capture_snapshot(self) -> PageSnapshot: ...
    async def execute_action(
        self,
        action: FieldAction,
        resume_path: Path | None = None,
        cover_letter_path: Path | None = None,
    ) -> ActionResult: ...
    async def click_element_by_id(self, element_id: int) -> None: ...
    async def highlight_element(self, element_id: int) -> None: ...
    async def save_screenshot(self, path: Path) -> None: ...


class JobRunResult(BaseModel):
    row_number: int
    url: str
    status: str
    note: str = ""
    final_url: str = ""
    steps_taken: int = 0


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-")
    return cleaned[:48] or "job"


def is_naukri_url(url: str) -> bool:
    """Return True if the URL belongs to naukri.com."""
    host = (urlparse(url).hostname or "").lower()
    return host == "naukri.com" or host.endswith(".naukri.com")


def _describe_element(snapshot: PageSnapshot, element_id: int | None) -> str:
    """Return a readable description of an indexed DOM element."""
    if element_id is None:
        return "none"
    for el in snapshot.elements:
        if el.element_id == element_id:
            label = el.label or el.text or el.name or el.input_type or el.tag
            question, separator, option = label.replace("\n", " ").strip().partition(" -> ")
            label = question[:60] + separator + option
            return f'[{element_id}] {el.tag} "{label}"'
    return f"[{element_id}]"


def _log_step_plan(step: int, snapshot: PageSnapshot, plan: PagePlan) -> None:
    """Print a readable summary of the page snapshot and LLM decision."""
    title = (snapshot.title or "Untitled").strip()[:70]
    console.print(f"\n  [bold cyan]Step {step}[/bold cyan] | [dim]{snapshot.url}[/dim]")
    console.print(
        f'    [dim]Page:[/dim] "{title}" ({len(snapshot.elements)} interactive elements, '
        f"captcha={snapshot.has_captcha})"
    )
    console.print(
        f"    [bold]Decision:[/bold] state=[magenta]{plan.page_state}[/magenta] | "
        f"{plan.summary or 'No summary'}"
    )
    if plan.actions:
        console.print(f"    [dim]Planned actions ({len(plan.actions)}):[/dim]")
        for action in plan.actions:
            target = _describe_element(snapshot, action.element_id)
            detail = f" -> '{action.value[:50]}'" if action.value else ""
            reason = f" ({action.reason})" if action.reason else ""
            console.print(f"      - {action.action.value} {target}{detail}{reason}")
    if plan.next_element_id is not None:
        console.print(f"    [cyan]Next click:[/cyan] {_describe_element(snapshot, plan.next_element_id)}")
    if plan.submit_element_id is not None:
        console.print(
            f"    [yellow]Submit target:[/yellow] {_describe_element(snapshot, plan.submit_element_id)}"
        )


class ApplicationRunner:
    """Iterates through Google Sheet job links and drives the LLM + Browser loop."""

    def __init__(
        self,
        settings: AppSettings,
        profile: CandidateProfile,
        sheet_client: GoogleSheetClient | None,
        state_store: LocalStateStore,
        planner: PlannerProtocol,
        base_dir: Path | None = None,
        prompt_fn: Callable[[str], str] = input,
        workday_store: WorkdayAccountStore | None = None,
    ) -> None:
        self.settings = settings
        self.profile = profile
        self.sheet_client = sheet_client
        self.state_store = state_store
        self.planner = planner
        self.base_dir = base_dir or Path.cwd()
        self.prompt_fn = prompt_fn
        self.workday_store = workday_store or WorkdayAccountStore(settings.workday_accounts_path)
        self._naukri_logged_in = False

    def filter_pending_jobs(self, jobs: list[JobRow]) -> list[JobRow]:
        pending: list[JobRow] = []
        for job in jobs:
            if job.is_completed or self.state_store.is_done(job.url):
                continue
            pending.append(job)
        return pending

    async def run_all(
        self,
        browser: BrowserProtocol | None = None,
        limit: int | None = None,
        keep_open: bool = False,
    ) -> list[JobRunResult]:
        if self.sheet_client is None:
            raise ValueError("sheet_client is required for run_all()")
        jobs = self.sheet_client.fetch_jobs()
        pending = self.filter_pending_jobs(jobs)
        skipped_count = len(jobs) - len(pending)
        if limit is not None:
            pending = pending[:limit]

        console.print(
            f"[dim]Config: provider={self.settings.llm_provider.value} | "
            f"mode={self.settings.submit_mode.value} | "
            f"max_steps={self.settings.max_steps_per_job} | "
            f"headless={self.settings.headless}[/dim]"
        )
        console.print(
            f"[cyan]Sheet:[/cyan] {len(jobs)} total | {skipped_count} already done | "
            f"{len(pending)} queued for this run"
        )

        if not pending:
            console.print("[yellow]No pending job links found to process.[/yellow]")
            return []

        results: list[JobRunResult] = []

        if browser is not None:
            for job in pending:
                if self.state_store.is_done(job.url):
                    continue
                result = await self._process_single_job(browser, job)
                results.append(result)
            return results

        async with BrowserController(
            headless=self.settings.headless,
            slow_mo_ms=self.settings.slow_mo_ms,
        ) as managed_browser:
            for job in pending:
                if self.state_store.is_done(job.url):
                    continue
                result = await self._process_single_job(managed_browser, job)
                results.append(result)
            if keep_open and not self.settings.headless:
                self.prompt_fn("\nPress Enter to close the browser...")
        return results

    async def run_url(
        self,
        url: str,
        browser: BrowserProtocol | None = None,
        keep_open: bool = False,
    ) -> list[JobRunResult]:
        """Run the application flow for a single direct URL without reading/writing Sheets."""
        job = JobRow(row_number=1, url=url)
        console.print(
            f"[dim]Config: provider={self.settings.llm_provider.value} | "
            f"mode={self.settings.submit_mode.value} | "
            f"max_steps={self.settings.max_steps_per_job} | "
            f"headless={self.settings.headless}[/dim]"
        )
        console.rule(f"[bold]Direct URL: {url}[/bold]")

        if browser is not None:
            result = await self.apply_to_job(browser, job)
            console.print(f"[bold]Outcome:[/bold] {result.status} ({result.note})")
            return [result]

        async with BrowserController(
            headless=self.settings.headless,
            slow_mo_ms=self.settings.slow_mo_ms,
        ) as managed_browser:
            result = await self.apply_to_job(managed_browser, job)
            console.print(f"[bold]Outcome:[/bold] {result.status} ({result.note})")
            if keep_open and not self.settings.headless:
                self.prompt_fn("\nPress Enter to close the browser...")
        return [result]

    async def _process_single_job(self, browser: BrowserProtocol, job: JobRow) -> JobRunResult:
        label = " | ".join(part for part in (job.company, job.title) if part) or job.url
        console.rule(f"[bold]Row {job.row_number}: {label}[/bold]")
        result = await self.apply_to_job(browser, job)

        self.state_store.record(
            url=job.url,
            status=result.status,
            note=result.note,
            final_url=result.final_url,
        )
        if self.sheet_client and self.sheet_client.can_write_back:
            try:
                if self.sheet_client.update_row_status(job.row_number, result.status):
                    console.print(
                        f"  [dim]Sheet updated: row {job.row_number} status -> '{result.status}'[/dim]"
                    )
            except Exception as exc:
                console.print(f"[yellow]Warning: could not update Google Sheet row: {exc}[/yellow]")

        console.print(f"[bold]Outcome:[/bold] {result.status} ({result.note})")
        return result

    async def _ensure_naukri_login(self, browser: BrowserProtocol) -> bool:
        """Log into Naukri.com once per session when credentials are configured."""
        if self._naukri_logged_in:
            return True
        if not self.settings.naukri_email or not self.settings.naukri_password:
            return False

        console.print("  [cyan]Logging into Naukri.com with configured credentials...[/cyan]")
        try:
            logged_in = await browser.login_naukri(
                self.settings.naukri_email,
                self.settings.naukri_password,
            )
        except Exception as exc:
            console.print(f"  [yellow]Naukri login attempt failed: {exc}[/yellow]")
            return False

        if logged_in:
            self._naukri_logged_in = True
            console.print("  [green]Naukri.com login succeeded.[/green]")
        return logged_in

    async def _handle_workday_auth(self, browser: BrowserProtocol, page_url: str) -> str:
        """Sign into or create a Workday account for the page's company tenant."""
        tenant_key = extract_workday_tenant_key(page_url)
        if not tenant_key:
            return "human"

        existing = self.workday_store.get(tenant_key)
        if existing and existing.get("email") and existing.get("password"):
            email = str(existing["email"])
            password = str(existing["password"])
            console.print(
                f"    [cyan]Workday auth:[/cyan] Found saved account for '{tenant_key}' ({email}) — signing in..."
            )
            status = await browser.authenticate_workday(email, password, create_if_missing=False)
            if status == "signed_in":
                console.print(f"    [green]Workday sign-in succeeded for '{tenant_key}'.[/green]")
                return "continue"
            console.print(
                f"    [yellow]Workday sign-in returned '{status}' for '{tenant_key}'.[/yellow]"
            )
            return "human"

        email = self.settings.workday_email or self.profile.personal.email
        password = self.settings.workday_password
        if not email or not password:
            return "human"

        console.print(
            f"    [cyan]Workday auth:[/cyan] No saved account for '{tenant_key}' — creating account ({email})..."
        )
        status = await browser.authenticate_workday(email, password, create_if_missing=True)
        if status in {"created", "signed_in"}:
            self.workday_store.save_account(tenant_key, email, password, verified=True)
            console.print(
                f"    [green]Workday account ready ({status}); saved to {self.workday_store.path}.[/green]"
            )
            return "continue"

        if status == "needs_human":
            decision = self._handle_human_checkpoint(
                f"Complete Workday verification/sign-in for '{tenant_key}' in the browser."
            )
            if decision == "skip":
                return "skip"
            self.workday_store.save_account(tenant_key, email, password, verified=True)
            console.print(
                f"    [green]Saved Workday account for '{tenant_key}' to {self.workday_store.path}.[/green]"
            )
            return "continue"

        console.print(
            f"    [yellow]Workday account creation returned '{status}' for '{tenant_key}'.[/yellow]"
        )
        return "human"

    async def apply_to_job(self, browser: BrowserProtocol, job: JobRow) -> JobRunResult:
        profile_data = self.profile.to_prompt_dict(base_dir=self.base_dir)
        site_answers = profile_data.pop("site_answers", {})
        review_by_url = profile_data.pop("manual_review_fields", {})
        manual_labels: set[str] = set()
        reviewed: set[tuple[str, ...]] = set()
        resume_path = self.profile.resolve_resume_path(base_dir=self.base_dir)
        cover_letter_path = self.profile.resolve_cover_letter_path(base_dir=self.base_dir)
        history: list[str] = []
        submitted = False
        receipt_retries = 0
        last_url = job.url
        naukri_login_retried = False
        stalled_retries = 0

        if (
            is_naukri_url(job.url)
            and not self._naukri_logged_in
            and self.settings.naukri_email
            and self.settings.naukri_password
        ):
            if not await self._ensure_naukri_login(browser):
                decision = self._handle_human_checkpoint(
                    "Automatic Naukri.com login did not complete (check credentials, OTP, or CAPTCHA)."
                )
                if decision == "skip":
                    return JobRunResult(
                        row_number=job.row_number,
                        url=job.url,
                        status="needs_human",
                        note="Naukri.com login requires manual intervention",
                        final_url=last_url,
                        steps_taken=0,
                    )
                self._naukri_logged_in = True

        console.print(f"  [dim]Navigating to:[/dim] {job.url}")
        try:
            await browser.navigate(job.url)
        except Exception as exc:
            return JobRunResult(
                row_number=job.row_number,
                url=job.url,
                status="failed",
                note=f"Navigation error: {exc}",
                final_url=last_url,
                steps_taken=0,
            )

        step = 0
        field_actions = 0
        verified_fields: dict[tuple[str, ...], str] = {}
        missing_control_retry = False
        retried_workday_entry = False
        retried_options: set[tuple[str, ...]] = set()
        awaiting_step = False
        unavailable_skills: set[str] = set()
        satisfied_fields: set[tuple[str, ...]] = set()
        previous_operation = None
        form_url = None

        def outcome(status: str, note: str) -> JobRunResult:
            return JobRunResult(
                row_number=job.row_number,
                url=job.url,
                status=status,
                note=note,
                final_url=last_url,
                steps_taken=step,
            )

        while step < self.settings.max_steps_per_job or submitted:
            step += 1
            try:
                snapshot = await browser.capture_snapshot()
            except (PlaywrightError, OSError, ValueError) as exc:
                if submitted and isinstance(exc, PlaywrightError) and "context was destroyed" in str(exc).lower() and receipt_retries < 3:
                    receipt_retries += 1
                    await asyncio.sleep(1)
                    continue
                status = "submission_unconfirmed" if submitted else "needs_review"
                return outcome(status, f"Could not inspect the active form: {exc}")
            last_url = snapshot.url

            if snapshot.title.strip().casefold() in {"access denied", "403 forbidden"}:
                status = "submission_unconfirmed" if submitted else "needs_human"
                return outcome(status, "Portal denied access to this browser session")
            if snapshot.has_captcha and submitted:
                return outcome("submission_unconfirmed", "Verification challenge after submit")
            if snapshot.has_captcha:
                console.print(f"\n  [bold cyan]Step {step}[/bold cyan] | [dim]{snapshot.url}[/dim]")
                decision = self._handle_human_checkpoint(
                    "CAPTCHA or human verification detected on the page."
                )
                if decision == "skip":
                    return JobRunResult(
                        row_number=job.row_number,
                        url=job.url,
                        status="needs_human",
                        note="Paused at CAPTCHA / verification challenge",
                        final_url=last_url,
                        steps_taken=step,
                    )
                continue

            if submitted and not confirmed(snapshot):
                # Some portals acknowledge the submission asynchronously without a URL change.
                if not stalled_retries:
                    stalled_retries += 1
                    await asyncio.sleep(1)
                    continue
                return outcome(
                    "submission_unconfirmed", "Submit clicked without a receipt on the page"
                )

            answers = self.profile.custom_answers | site_answers.get(
                urlparse(snapshot.url).hostname or "", {}
            )
            tenant = extract_workday_tenant_key(snapshot.url)
            if tenant:
                answers.update(site_answers.get(tenant, {}))
            answers.update(site_answers.get(job.url, {}))
            answers.update(site_answers.get(snapshot.url, {}))
            active_profile = self.profile.model_copy(update={"custom_answers": answers})
            profile_data["custom_answers"] = answers
            for url, labels in review_by_url.items():
                prefix = url.rstrip("/") + "/"
                if any((u.rstrip("/") + "/").startswith(prefix) for u in (job.url, snapshot.url)):
                    manual_labels.update(label.casefold() for label in labels)
            manual_ids = set()
            prompted = False
            if manual_labels and not submitted:
                for field in snapshot.elements:
                    label = question_label(field)
                    if label.casefold() not in manual_labels:
                        continue
                    manual_ids.add(field.element_id)
                    key = (field.frame_url, field.section, field.html_id, label)
                    if key in reviewed:
                        continue
                    shown = field.current_value or "blank"
                    reason = f"{label} is reserved for your review on this application (currently {shown})"
                    if self._handle_human_checkpoint(reason) == "skip":
                        return outcome("needs_human", reason)
                    reviewed.add(key)
                    prompted = True
                    break
            if prompted:
                continue  # Manual edits may have remounted the form.
            editable = snapshot
            if manual_ids:
                editable = snapshot.model_copy(update={
                    "elements": [f for f in snapshot.elements if f.element_id not in manual_ids]
                })
            can_fill = not any(field.input_type == "password" for field in editable.elements)
            known = next_known_field(editable, active_profile, unavailable_skills) if can_fill and snapshot.url == form_url else None
            if submitted:
                plan = PagePlan(page_state="confirmation", summary="Visible application receipt")
            elif known:
                plan = PagePlan(page_state="application_form", actions=[known])
            else:
                planner_view = editable.model_copy(update={
                    "elements": [f for f in editable.elements if field_identity(f) not in satisfied_fields]
                }) if satisfied_fields else editable
                plan = self.planner.plan_page(profile_data, planner_view.to_llm_dict(), history)
                if can_fill and plan.page_state == "application_form":
                    known = next_known_field(editable, active_profile, unavailable_skills)
                    if known:
                        plan = PagePlan(page_state="application_form", actions=[known])
            form_url = snapshot.url if plan.page_state == "application_form" else None
            _log_step_plan(step, snapshot, plan)
            history.append(f"step {step} ({plan.page_state}): {plan.summary}")

            if confirmed(snapshot) and (
                submitted
                or plan.page_state == "confirmation"
                or "already applied" in plan.summary.lower()
            ):
                screenshot_path = (
                    self.settings.screenshots_dir
                    / f"row_{job.row_number}_{_slugify(job.company or 'job')}_confirmed.png"
                )
                await browser.save_screenshot(screenshot_path)
                console.print(
                    f"    [green]Saved confirmation screenshot:[/green] {screenshot_path}"
                )
                return JobRunResult(
                    row_number=job.row_number,
                    url=job.url,
                    status="applied",
                    note=plan.summary or "Application confirmation detected",
                    final_url=last_url,
                    steps_taken=step,
                )

            if plan.page_state == "confirmation":
                return outcome(
                    "needs_review",
                    "Planner reported completion without a visible application receipt",
                )

            if plan.page_state in {"login_required", "captcha_or_verification"} or any(
                a.action == ActionType.NEEDS_HUMAN for a in plan.actions
            ):
                if (
                    plan.page_state == "login_required"
                    and is_naukri_url(last_url)
                    and not naukri_login_retried
                    and self.settings.naukri_email
                    and self.settings.naukri_password
                ):
                    naukri_login_retried = True
                    self._naukri_logged_in = False
                    if await self._ensure_naukri_login(browser):
                        await browser.navigate(job.url)
                        history.append("re-authenticated on naukri.com")
                        continue

                if plan.page_state == "login_required" and is_workday_url(last_url):
                    wd_outcome = await self._handle_workday_auth(browser, last_url)
                    if wd_outcome == "continue":
                        history.append(f"authenticated on Workday ({last_url})")
                        continue
                    if wd_outcome == "skip":
                        return JobRunResult(
                            row_number=job.row_number,
                            url=job.url,
                            status="needs_human",
                            note="Workday authentication requires manual intervention",
                            final_url=last_url,
                            steps_taken=step,
                        )

                reason = next(
                    (
                        a.reason or a.value
                        for a in plan.actions
                        if a.action == ActionType.NEEDS_HUMAN
                    ),
                    plan.summary or f"Manual step required ({plan.page_state})",
                )
                decision = self._handle_human_checkpoint(reason)
                if decision == "skip":
                    return JobRunResult(
                        row_number=job.row_number,
                        url=job.url,
                        status="needs_human",
                        note=reason,
                        final_url=last_url,
                        steps_taken=step,
                    )
                continue

            action = plan.actions[0] if plan.actions else None
            target_id = (
                plan.submit_element_id
                if plan.submit_element_id is not None
                else plan.next_element_id
            )
            if target_id in manual_ids or (action and action.element_id in manual_ids):
                return outcome("needs_review", "Planner targeted a field reserved for manual review")
            if action and action.action == ActionType.CLICK:
                if target_id is not None and target_id != action.element_id:
                    return outcome("needs_review", "Ambiguous click and navigation targets")
                target_id = action.element_id
                if target_id is None:
                    return outcome("needs_review", "Click has no target")
                action = None

            if action and action.action == ActionType.WAIT:
                if (
                    not retried_workday_entry
                    and not field_actions
                    and is_workday_url(snapshot.url)
                    and urlparse(snapshot.url).path.rstrip("/").endswith("/apply")
                    and snapshot.elements
                    and all(
                        e.tag in {"button", "a"} and e.text in {"Sign In", "English", "Search for Jobs"}
                        for e in snapshot.elements
                    )
                ):
                    # A cross-site handoff can render only Workday's header and footer.
                    retried_workday_entry = True
                    try:
                        await browser.navigate(snapshot.url)
                    except (PlaywrightError, OSError) as exc:
                        return outcome("needs_review", f"Could not reopen Workday application: {exc}")
                # Rendering can take multiple snapshots. The overall step limit still applies.
                await asyncio.sleep(1)
                continue

            if action or target_id is not None:
                operation = (
                    snapshot.model_dump_json(),
                    action.action if action else "navigate",
                    action.element_id if action else target_id,
                    action.value if action else "",
                )
                if operation == previous_operation:
                    return outcome("needs_review", "Repeated operation with no visible change")
                previous_operation = operation

            if action:
                if action.action == ActionType.DONE:
                    await asyncio.sleep(1)
                    continue
                field = next(
                    (f for f in snapshot.elements if f.element_id == action.element_id), None
                )
                if field is None:
                    return outcome("needs_review", "Field is absent from the current snapshot")
                if (is_skill_picker(field) and action.action in {ActionType.FILL, ActionType.SELECT}
                        and (action.value in unavailable_skills or option_key(action.value) in
                             {option_key(v) for v in field.current_value.split(", ")})):
                    satisfied_fields.add(field_identity(field))
                    history.append("Skills reviewed. Continue with the remaining fields or navigation.")
                    continue
                conflict = answer_conflict(field, action, active_profile, snapshot)
                if conflict:
                    intended = known_answer(field, active_profile, snapshot)
                    if intended and option_key(field.current_value) == option_key(intended.split(" > ")[-1]):
                        satisfied_fields.add(field_identity(field))
                        history.append(f"{field.label} already matches the configured answer. Continue with other fields.")
                        continue
                    if self._resume_after_field_issue(conflict):
                        history.append(f"User reviewed {field.label}. Reinspect the form.")
                        continue
                    return outcome("needs_review", conflict)
                result = await browser.execute_action(
                    action, resume_path=resume_path, cover_letter_path=cover_letter_path
                )
                target = _describe_element(snapshot, action.element_id)
                if not result.verified:
                    key = field_identity(field)
                    retry_key = (*key, action.value) if is_skill_picker(field) else key
                    if (action.action == ActionType.SELECT or field.widget_type == "selectinput") and retry_key not in retried_options:
                        refreshed = await browser.capture_snapshot()
                        same_field = next(
                            (f for f in refreshed.elements if field_identity(f) == key), None
                        )
                        if (same_field and same_field.current_value == field.current_value
                                and (same_field.options != field.options or field.widget_type == "selectinput")):
                            retried_options.add(retry_key)
                            previous_operation = None
                            history.append(
                                f"{target}: {action.value!r} was not committed. Check the available options and field instructions before retrying."
                            )
                            continue
                    if known and is_skill_picker(field) and not field.required:
                        refreshed = await browser.capture_snapshot()
                        same = next((f for f in refreshed.elements if field_identity(f) == key), None)
                        if same and same.current_value == field.current_value:
                            skill = action.value
                            unavailable_skills.add(skill)
                            history.append(f"No verified menu match for optional skill {skill!r}. Keep the existing skills.")
                            console.print(f"    Optional skill left out: {skill}")
                            continue
                    detail = result.reason
                    if result.reason == "Value mismatch":
                        detail = f"expected {result.intended!r}, observed {result.observed!r}"
                    reason = f"{target}: {detail}"
                    if self._resume_after_field_issue(reason):
                        history.append(f"User reviewed {target}. Read its current value.")
                        continue
                    return outcome("needs_review", reason)
                # Upload-launch buttons do not display filenames. The file chooser
                # verifies their backing input directly.
                if field.tag != "button" or action.action == ActionType.SELECT:
                    verified_fields[field_identity(field)] = result.observed
                console.print(f"    [green]Verified:[/green] {target}")
                history.append(f"Verified {target}")
                awaiting_step = False
                stalled_retries = 0
                field_actions += 1
                if field_actions >= 200:
                    return outcome("needs_review", "Field interaction limit reached")
                # Verified edits have their own budget. Reinspect before using any further IDs.
                step -= 1
                continue

            if target_id is not None:
                target = next((e for e in snapshot.elements if e.element_id == target_id), None)
                if target is None:
                    if not missing_control_retry:
                        missing_control_retry = True
                        history.append("Navigation target absent. Reinspect the current step and its IDs.")
                        await asyncio.sleep(1)
                        continue
                    return outcome("needs_review", "Navigation control is absent from the snapshot")
                missing_control_retry = False
                label = target.text or target.label
                final_control = re.search(
                    r"\bsubmit\b|send application|finish application", label, re.IGNORECASE
                )
                if final_control:
                    plan.submit_element_id = target_id
                elif re.fullmatch(r"save (?:and|&) continue", label.strip(), re.IGNORECASE):
                    plan.next_element_id = target_id
                    plan.submit_element_id = None
                opening_menu = (
                    plan.page_state == "application_form" and not plan.submit_element_id
                    and target.widget_type in {"listbox", "selectinput"}
                )
                if plan.submit_element_id is None and plan.next_element_id is None:
                    if opening_menu or re.match(
                        r"^(add|edit|open|autofill|apply manually|save (?:and|&) continue|continue|next)\b",
                        label,
                        re.IGNORECASE,
                    ):
                        plan.next_element_id = target_id
                    else:
                        return outcome("needs_review", f"Unclassified browser click: {label}")
                field_navigation = opening_menu or re.match(r"^(add|edit|open)\b", label, re.IGNORECASE)
                if plan.page_state == "application_form" and not (
                    plan.submit_element_id or field_navigation
                ):
                    if not re.search(
                        r"\b(next|continue|review|back|previous|save and continue)\b",
                        label,
                        re.IGNORECASE,
                    ):
                        return outcome("needs_review", f"Unknown form navigation control: {label}")
                if (
                    plan.page_state == "application_form" and not field_navigation
                ) or plan.submit_element_id is not None:
                    blocker = navigation_blocker(snapshot) or changed_answer(snapshot, verified_fields)
                    if blocker and self._resume_after_field_issue(blocker):
                        history.append(f"User reviewed {blocker}. Reinspect the form.")
                        continue
                    if blocker:
                        return outcome("needs_review", blocker)

            if plan.submit_element_id is not None:
                await browser.highlight_element(plan.submit_element_id)
                screenshot_path = (
                    self.settings.screenshots_dir
                    / f"row_{job.row_number}_{_slugify(job.company or 'job')}_pre_submit.png"
                )
                await browser.save_screenshot(screenshot_path)
                console.print(f"    [dim]Saved pre-submit screenshot:[/dim] {screenshot_path}")

                if self.settings.submit_mode == SubmitMode.DRY_RUN:
                    return JobRunResult(
                        row_number=job.row_number,
                        url=job.url,
                        status="dry_run_ready",
                        note=f"Form filled; stopped before submit (screenshot: {screenshot_path})",
                        final_url=last_url,
                        steps_taken=step,
                    )

                if self.settings.submit_mode == SubmitMode.CONFIRM:
                    answer = (
                        self.prompt_fn(
                            f"  [Confirm] Submit application for row {job.row_number} ({last_url})? [y/N]: "
                        )
                        .strip()
                        .lower()
                    )
                    if answer not in {"y", "yes"}:
                        return JobRunResult(
                            row_number=job.row_number,
                            url=job.url,
                            status="skipped",
                            note="User declined submission at confirmation prompt",
                            final_url=last_url,
                            steps_taken=step,
                        )

                try:
                    await browser.click_element_by_id(plan.submit_element_id)
                    submitted = True
                    stalled_retries = 0
                    history.append(f"clicked submit [{plan.submit_element_id}]")
                except Exception as exc:
                    msg = f"click submit [{plan.submit_element_id}] failed: {exc}"
                    console.print(f"    [yellow]• {msg}[/yellow]")
                    return outcome("submission_unconfirmed", msg)
                continue

            if plan.next_element_id is not None:
                try:
                    await browser.click_element_by_id(plan.next_element_id)
                    form_url = None
                    awaiting_step = not field_navigation
                    stalled_retries = 0
                    if not field_navigation:
                        verified_fields.clear()
                        satisfied_fields.clear()
                    history.append(f"clicked next [{plan.next_element_id}]")
                except Exception as exc:
                    msg = f"click next [{plan.next_element_id}] failed: {exc}"
                    console.print(f"    [yellow]• {msg}[/yellow]")
                    history.append(msg)
                continue

            # Workday can leave only its header visible between wizard steps.
            if stalled_retries < (5 if awaiting_step else 1):
                stalled_retries += 1
                await asyncio.sleep(1)
                continue
            return outcome("needs_review", plan.summary or "No actionable control found")

        return JobRunResult(
            row_number=job.row_number,
            url=job.url,
            status="submission_unconfirmed" if submitted else "incomplete",
            note=(
                "Submit clicked; reached max steps before confirmation"
                if submitted
                else f"Reached max_steps_per_job ({self.settings.max_steps_per_job})"
            ),
            final_url=last_url,
            steps_taken=self.settings.max_steps_per_job,
        )

    def _resume_after_field_issue(self, reason: str) -> bool:
        return not self.settings.headless and self._handle_human_checkpoint(
            f"Complete or correct this field on the current page: {reason}"
        ) == "continue"

    def _handle_human_checkpoint(self, reason: str) -> str:
        if self.settings.headless:
            return "skip"
        console.print(f"\n[bold yellow]Human input needed:[/bold yellow] {reason}")
        try:
            response = self.prompt_fn(
                "  Complete this step in the browser and press Enter to continue, or type 'skip' to move on: "
            ).strip().lower()
        except EOFError:
            return "skip"
        return "skip" if response == "skip" else "continue"
