"""End-to-end job application orchestration across Google Sheet rows."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel
from rich.console import Console

from job_bot.browser import BrowserController, PageSnapshot
from job_bot.config import AppSettings, CandidateProfile, SubmitMode
from job_bot.llm import ActionType, FieldAction, PagePlan
from job_bot.sheets import GoogleSheetClient, JobRow, LocalStateStore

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


class ApplicationRunner:
    """Iterates through Google Sheet job links and drives the LLM + Browser loop."""

    def __init__(
        self,
        settings: AppSettings,
        profile: CandidateProfile,
        sheet_client: GoogleSheetClient,
        state_store: LocalStateStore,
        planner: PlannerProtocol,
        base_dir: Path | None = None,
        prompt_fn: Callable[[str], str] = input,
    ) -> None:
        self.settings = settings
        self.profile = profile
        self.sheet_client = sheet_client
        self.state_store = state_store
        self.planner = planner
        self.base_dir = base_dir or Path.cwd()
        self.prompt_fn = prompt_fn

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
    ) -> list[JobRunResult]:
        jobs = self.sheet_client.fetch_jobs()
        pending = self.filter_pending_jobs(jobs)
        if limit is not None:
            pending = pending[:limit]

        if not pending:
            console.print("[yellow]No pending job links found to process.[/yellow]")
            return []

        console.print(f"[bold cyan]Found {len(pending)} pending job(s) to process.[/bold cyan]")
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
        return results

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
        if self.sheet_client.can_write_back:
            try:
                self.sheet_client.update_row_status(job.row_number, result.status)
            except Exception as exc:
                console.print(f"[yellow]Warning: could not update Google Sheet row: {exc}[/yellow]")

        console.print(f"[bold]Outcome:[/bold] {result.status} ({result.note})")
        return result

    async def apply_to_job(self, browser: BrowserProtocol, job: JobRow) -> JobRunResult:
        profile_data = self.profile.to_prompt_dict(base_dir=self.base_dir)
        resume_path = self.profile.resolve_resume_path(base_dir=self.base_dir)
        cover_letter_path = self.profile.resolve_cover_letter_path(base_dir=self.base_dir)
        history: list[str] = []
        submitted = False
        last_url = job.url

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
            console.print(f"  [dim]Step {step}: {snapshot.url}[/dim]")

            if snapshot.has_captcha:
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
            history.append(f"step {step} ({plan.page_state}): {plan.summary}")

            if plan.page_state == "confirmation":
                screenshot_path = (
                    self.settings.screenshots_dir
                    / f"row_{job.row_number}_{_slugify(job.company or 'job')}_confirmed.png"
                )
                await browser.save_screenshot(screenshot_path)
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
                log_msg = await browser.execute_action(
                    action,
                    resume_path=resume_path,
                    cover_letter_path=cover_letter_path,
                )
                console.print(f"    • {log_msg}")
                history.append(log_msg)
                made_progress = True

            if plan.submit_element_id is not None:
                await browser.highlight_element(plan.submit_element_id)
                screenshot_path = (
                    self.settings.screenshots_dir
                    / f"row_{job.row_number}_{_slugify(job.company or 'job')}_pre_submit.png"
                )
                await browser.save_screenshot(screenshot_path)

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

                await browser.click_element_by_id(plan.submit_element_id)
                submitted = True
                history.append(f"clicked submit [{plan.submit_element_id}]")
                continue

            if plan.next_element_id is not None:
                await browser.click_element_by_id(plan.next_element_id)
                history.append(f"clicked next [{plan.next_element_id}]")
                made_progress = True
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
