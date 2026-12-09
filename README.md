# LLM Job Application Bot

An LLM-powered Python automation bot that reads external job posting URLs from a Google Sheet one by one, navigates to each job application page in Playwright, maps your personal info and resume onto the form using an LLM (DeepSeek, Gemini, or OpenAI), and submits (or pauses for confirmation / dry-run inspection).

## Project Structure

```text
├── config/
│   └── profile.example.yaml   # Copy to config/profile.yaml with your info
├── resumes/                   # Place your resume.pdf here (git-ignored)
├── src/job_bot/
│   ├── cli.py                 # Typer CLI (preview-sheet, check-profile, run)
│   ├── config.py              # .env settings & YAML candidate profile loader
│   ├── sheets.py              # Google Sheets reader/writer + local state tracking
│   ├── llm.py                 # DeepSeek / Gemini / OpenAI structured PagePlan planner
│   ├── browser.py             # Playwright DOM extractor & form interaction engine
│   └── runner.py              # Multi-step loop, human checkpoints, & submit modes
└── tests/                     # Unit tests
```

## Setup

### 1. Create virtual environment & install dependencies

Using [`uv`](https://docs.astral.sh/uv/):

```powershell
uv sync --extra dev
uv run playwright install chromium
```

Or using `pip`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
playwright install chromium
```

### 2. Configure your environment

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Set your LLM provider and API key (`DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY`), plus `GOOGLE_SHEET_URL`.

### 3. Fill in your candidate profile

Copy `config/profile.example.yaml` to `config/profile.yaml` and update your personal details, links, work authorization, and resume path (for example, place your PDF at `resumes/resume.pdf`).

### 4. Prepare your Google Sheet

Create a Google Sheet with at least a `url` column (optional columns: `company`, `title`, `status`):

| company | title | url | status |
| :--- | :--- | :--- | :--- |
| Acme Corp | Backend Engineer | https://boards.greenhouse.io/... | |

- **Quickest option (Read-only Sheet + local tracking):** Share your sheet as *"Anyone with the link → Viewer"*. The bot reads it via CSV export and tracks applied URLs locally in `data/applied_jobs.json` so it never double-applies.
- **Read + Write-back option:** Create a Google Cloud Service Account JSON, share the sheet with that service account email as *Editor*, and set `GOOGLE_SERVICE_ACCOUNT_FILE` in `.env`. The bot will update the `status` column directly in your Google Sheet.

## Usage

Verify your Google Sheet and profile first:

```powershell
uv run job-bot preview-sheet
uv run job-bot check-profile
```

Run in **dry-run mode** first (fills forms and saves a pre-submit screenshot without clicking Submit):

```powershell
uv run job-bot run --mode dry_run --limit 1
```

Run in **confirm mode** (prompts `[y/N]` in your terminal before submitting each application):

```powershell
uv run job-bot run --mode confirm
```

Run in **auto mode** (clicks Submit automatically when ready):

```powershell
uv run job-bot run --mode auto
```

> **Note on logins & CAPTCHAs:** When a job portal requires login/2FA or presents a CAPTCHA / human-verification challenge, the bot will pause and ask you to complete it manually in the open browser window (or skip the job).

## Form verification and tests

The runner inspects the active form after each field edit. It uses the candidate profile for recognized contact and address fields, and the configured planner for other questions. A visible browser session can pause on an unresolved dropdown or validation error so you can correct the field and resume on the same page. Headless runs report the blocking field. For a Workday hierarchical prompt, an explicit path such as `Job Board > Indeed` selects the named parent and leaf.

After a submit click, the runner looks for a visible receipt. A `submission_unconfirmed` row is held out of subsequent sheet runs. Check the employer portal before clearing that status in the sheet and the local state store. Direct URL runs bypass sheet and local application history.

To run the offline regression suite after installing dependencies and Chromium:

~~~powershell
uv run pytest -q
~~~

The browser tests use real Chromium, synthetic profiles, and locally fulfilled pages. They exercise dependent dropdowns, iframe menus, Workday-style dialogs and hierarchical prompts, uploads, and submission gates.
