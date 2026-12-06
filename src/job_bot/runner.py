"""End-to-end job application orchestration across Google Sheet rows."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from pydantic import BaseModel
from rich.console import Console

from job_bot.browser import BrowserController, PageSnapshot
from job_bot.config import AppSettings, CandidateProfile, SubmitMode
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
    ) -> str: ...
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
            label = label.replace("\n", " ").strip()[:60]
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
                result = await self._process_single_job(browser, job)
                results.append(result)
            return results

        async with BrowserController(
            headless=self.settings.headless,
            slow_mo_ms=self.settings.slow_mo_ms,
        ) as managed_browser:
            for job in pending:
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
        resume_path = self.profile.resolve_resume_path(base_dir=self.base_dir)
        cover_letter_path = self.profile.resolve_cover_letter_path(base_dir=self.base_dir)
        history: list[str] = []
        submitted = False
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

        for step in range(1, self.settings.max_steps_per_job + 1):
            snapshot = await browser.capture_snapshot()
            last_url = snapshot.url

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
                snapshot = await browser.capture_snapshot()

            plan = self.planner.plan_page(profile_data, snapshot.to_llm_dict(), history)
            _log_step_plan(step, snapshot, plan)
            history.append(f"step {step} ({plan.page_state}): {plan.summary}")

            if plan.page_state == "confirmation":
                screenshot_path = (
                    self.settings.screenshots_dir
                    / f"row_{job.row_number}_{_slugify(job.company or 'job')}_confirmed.png"
                )
                await browser.save_screenshot(screenshot_path)
                console.print(f"    [green]Saved confirmation screenshot:[/green] {screenshot_path}")
                return JobRunResult(
                    row_number=job.row_number,
                    url=job.url,
                    status="applied",
                    note=plan.summary or "Application confirmation detected",
                    final_url=last_url,
                    steps_taken=step,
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
                    (a.reason or a.value for a in plan.actions if a.action == ActionType.NEEDS_HUMAN),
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

            made_progress = False
            for action in plan.actions:
                try:
                    log_msg = await browser.execute_action(
                        action,
                        resume_path=resume_path,
                        cover_letter_path=cover_letter_path,
                    )
                except Exception as exc:
                    log_msg = f"action failed ({action.action} [{action.element_id}]): {exc}"
                    console.print(f"    [yellow]• {log_msg}[/yellow]")
                else:
                    console.print(f"    • {log_msg}")
                    made_progress = True
                history.append(log_msg)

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
                    answer = self.prompt_fn(
                        f"  [Confirm] Submit application for row {job.row_number} ({last_url})? [y/N]: "
                    ).strip().lower()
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
                    history.append(f"clicked submit [{plan.submit_element_id}]")
                except Exception as exc:
                    msg = f"click submit [{plan.submit_element_id}] failed: {exc}"
                    console.print(f"    [yellow]• {msg}[/yellow]")
                    history.append(msg)
                continue

            if plan.next_element_id is not None:
                try:
                    await browser.click_element_by_id(plan.next_element_id)
                    history.append(f"clicked next [{plan.next_element_id}]")
                    made_progress = True
                except Exception as exc:
                    msg = f"click next [{plan.next_element_id}] failed: {exc}"
                    console.print(f"    [yellow]• {msg}[/yellow]")
                    history.append(msg)
                continue

            if submitted:
                return JobRunResult(
                    row_number=job.row_number,
                    url=job.url,
                    status="applied",
                    note="Submit clicked; no further actions",
                    final_url=last_url,
                    steps_taken=step,
                )

            if not made_progress:
                if "already applied" in (plan.summary or "").lower():
                    return JobRunResult(
                        row_number=job.row_number,
                        url=job.url,
                        status="applied",
                        note=plan.summary,
                        final_url=last_url,
                        steps_taken=step,
                    )
                if stalled_retries < 1:
                    stalled_retries += 1
                    console.print(
                        "    [dim]No actionable elements yet; waiting briefly and re-snapshotting...[/dim]"
                    )
                    await asyncio.sleep(2.0)
                    continue
                return JobRunResult(
                    row_number=job.row_number,
                    url=job.url,
                    status="needs_review",
                    note=plan.summary or "Bot could not determine next action on this page",
                    final_url=last_url,
                    steps_taken=step,
                )

        return JobRunResult(
            row_number=job.row_number,
            url=job.url,
            status="applied" if submitted else "incomplete",
            note=(
                "Submit clicked; reached max steps before confirmation"
                if submitted
                else f"Reached max_steps_per_job ({self.settings.max_steps_per_job})"
            ),
            final_url=last_url,
            steps_taken=self.settings.max_steps_per_job,
        )

    def _handle_human_checkpoint(self, reason: str) -> str:
        if self.settings.headless:
            return "skip"
        console.print(f"\n[bold yellow]Human input needed:[/bold yellow] {reason}")
        response = self.prompt_fn(
            "  Complete this step in the browser and press Enter to continue, or type 'skip' to move on: "
        ).strip().lower()
        return "skip" if response == "skip" else "continue"
