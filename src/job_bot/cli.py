"""CLI entrypoint for the job application bot."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from job_bot.config import AppSettings, LLMProvider, SubmitMode, load_profile
from job_bot.llm import LLMPlanner
from job_bot.runner import ApplicationRunner
from job_bot.sheets import GoogleSheetClient, LocalStateStore

app = typer.Typer(
    name="job-bot",
    help="LLM-powered job application bot driven by Google Sheets and Playwright.",
    no_args_is_help=True,
)
console = Console()


@app.command("preview-sheet")
def preview_sheet(
    sheet_url: Optional[str] = typer.Option(None, help="Google Sheet URL (overrides .env)"),
    url_column: Optional[str] = typer.Option(None, help="Column containing job URLs"),
    service_account: Optional[str] = typer.Option(
        None, help="Path to Google Service Account JSON"
    ),
) -> None:
    """Fetch and display job links from the configured Google Sheet."""
    settings = AppSettings()
    resolved_url = sheet_url or settings.google_sheet_url
    if not resolved_url:
        raise typer.BadParameter("Provide --sheet-url or set GOOGLE_SHEET_URL in .env")

    client = GoogleSheetClient(
        sheet_url=resolved_url,
        url_column=url_column or settings.sheet_url_column,
        status_column=settings.sheet_status_column,
        service_account_file=service_account or settings.google_service_account_file,
    )
    jobs = client.fetch_jobs()

    table = Table(title=f"Google Sheet Jobs ({len(jobs)} found)")
    table.add_column("Row", justify="right", style="cyan")
    table.add_column("Company")
    table.add_column("Title")
    table.add_column("Status", style="magenta")
    table.add_column("URL", overflow="fold")

    for job in jobs:
        table.add_row(str(job.row_number), job.company, job.title, job.status or "-", job.url)
    console.print(table)


@app.command("check-profile")
def check_profile(
    profile: Optional[Path] = typer.Option(None, help="Path to profile YAML"),
) -> None:
    """Validate your candidate profile YAML and check resume readability."""
    settings = AppSettings()
    profile_path = profile or settings.profile_path
    loaded = load_profile(profile_path)
    base_dir = Path.cwd()
    resume_path = loaded.resolve_resume_path(base_dir=base_dir)
    resume_text = loaded.extract_resume_text(base_dir=base_dir)

    console.print(f"[green]Loaded profile:[/green] {profile_path}")
    console.print(f"  Candidate: {loaded.personal.full_name or loaded.personal.first_name} ({loaded.personal.email})")
    if resume_path:
        exists_label = "[green]found[/green]" if resume_path.exists() else "[red]missing[/red]"
        console.print(f"  Resume: {resume_path} ({exists_label}, {len(resume_text)} chars extracted)")
    else:
        console.print("  Resume: [yellow]not configured[/yellow]")


@app.command("run")
def run(
    url: Optional[str] = typer.Option(
        None, "--url", help="Apply directly to a single job URL (skips Google Sheets)"
    ),
    sheet_url: Optional[str] = typer.Option(None, help="Google Sheet URL (overrides .env)"),
    profile: Optional[Path] = typer.Option(None, help="Path to profile YAML"),
    mode: Optional[SubmitMode] = typer.Option(
        None, help="Submission mode: dry_run, confirm, or auto"
    ),
    provider: Optional[LLMProvider] = typer.Option(
        None, help="LLM provider: deepseek, gemini, or openai"
    ),
    limit: Optional[int] = typer.Option(None, min=1, help="Max number of pending jobs to process"),
    headless: Optional[bool] = typer.Option(None, help="Run browser headless (default from .env)"),
    keep_open: bool = typer.Option(
        False, "--keep-open", help="Wait for Enter before closing the browser after finishing"
    ),
) -> None:
    """Pick job links from Google Sheets one by one and fill out applications."""
    settings = AppSettings()
    if sheet_url:
        settings.google_sheet_url = sheet_url
    if profile:
        settings.profile_path = profile
    if mode:
        settings.submit_mode = mode
    if provider:
        settings.llm_provider = provider
    if headless is not None:
        settings.headless = headless

    if not url and not settings.google_sheet_url:
        raise typer.BadParameter("Provide --url, --sheet-url, or set GOOGLE_SHEET_URL in .env")

    loaded_profile = load_profile(settings.profile_path)
    sheet_client = (
        None
        if url
        else GoogleSheetClient(
            sheet_url=settings.google_sheet_url,
            url_column=settings.sheet_url_column,
            status_column=settings.sheet_status_column,
            service_account_file=settings.google_service_account_file,
        )
    )
    state_store = LocalStateStore(settings.state_path)
    planner = LLMPlanner(settings)

    runner = ApplicationRunner(
        settings=settings,
        profile=loaded_profile,
        sheet_client=sheet_client,
        state_store=state_store,
        planner=planner,
        base_dir=Path.cwd(),
    )
    results = asyncio.run(
        runner.run_url(url, keep_open=keep_open)
        if url
        else runner.run_all(limit=limit, keep_open=keep_open)
    )

    if results:
        summary = Table(title="Run Summary")
        summary.add_column("Row", justify="right")
        summary.add_column("Status")
        summary.add_column("Steps", justify="right")
        summary.add_column("Note", overflow="fold")
        for res in results:
            summary.add_row(str(res.row_number), res.status, str(res.steps_taken), res.note)
        console.print(summary)


if __name__ == "__main__":
    app()
