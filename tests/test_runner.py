"""Tests for ApplicationRunner orchestration using fake browser and LLM planner."""

from pathlib import Path

from job_bot.browser import ActionResult, DOMElement, PageSnapshot
from job_bot.config import AppSettings, CandidateProfile, SubmitMode
from job_bot.llm import ActionType, FieldAction, PagePlan
from job_bot.runner import ApplicationRunner, is_naukri_url
from job_bot.sheets import JobRow, LocalStateStore
from job_bot.workday import WorkdayAccountStore


class FakeSheetClient:
    def __init__(self, jobs: list[JobRow]) -> None:
        self._jobs = jobs
        self.can_write_back = True
        self.updated: list[tuple[int, str]] = []

    def fetch_jobs(self) -> list[JobRow]:
        return self._jobs

    def update_row_status(self, row_number: int, status: str) -> bool:
        self.updated.append((row_number, status))
        return True


class FakeBrowser:
    def __init__(
        self,
        snapshots: list[PageSnapshot],
        naukri_login_ok: bool = True,
        workday_auth_result: str = "created",
    ) -> None:
        self.snapshots = list(snapshots)
        self.index = 0
        self.navigated: list[str] = []
        self.executed: list[FieldAction] = []
        self.clicked: list[int] = []
        self.screenshots: list[Path] = []
        self.naukri_logins: list[tuple[str, str]] = []
        self.naukri_login_ok = naukri_login_ok
        self.workday_auth_calls: list[tuple[str, str, bool]] = []
        self.workday_auth_result = workday_auth_result

    async def navigate(self, url: str) -> None:
        self.navigated.append(url)

    async def login_naukri(self, email: str, password: str) -> bool:
        self.naukri_logins.append((email, password))
        return self.naukri_login_ok

    async def authenticate_workday(
        self,
        email: str,
        password: str,
        create_if_missing: bool = False,
    ) -> str:
        self.workday_auth_calls.append((email, password, create_if_missing))
        return self.workday_auth_result

    async def capture_snapshot(self) -> PageSnapshot:
        snap = self.snapshots[min(self.index, len(self.snapshots) - 1)]
        self.index += 1
        return snap

    async def execute_action(
        self,
        action: FieldAction,
        resume_path: Path | None = None,
        cover_letter_path: Path | None = None,
    ) -> ActionResult:
        self.executed.append(action)
        return ActionResult(action.value, action.value, True)

    async def click_element_by_id(self, element_id: int) -> None:
        self.clicked.append(element_id)

    async def highlight_element(self, element_id: int) -> None:
        return None

    async def save_screenshot(self, path: Path) -> None:
        self.screenshots.append(path)


class SequencePlanner:
    def __init__(self, plans: list[PagePlan]) -> None:
        self.plans = list(plans)
        self.calls = 0

    def plan_page(self, profile_data: dict, page_snapshot: dict, history: list[str]) -> PagePlan:
        plan = self.plans[min(self.calls, len(self.plans) - 1)]
        self.calls += 1
        return plan


async def test_runner_auto_submits_multi_step_and_skips_completed(tmp_path: Path) -> None:
    jobs = [
        JobRow(row_number=2, url="https://jobs.example.com/done", status="applied"),
        JobRow(row_number=3, url="https://jobs.example.com/1", company="Acme", title="SWE"),
    ]
    sheet = FakeSheetClient(jobs)
    state = LocalStateStore(tmp_path / "state.json")
    settings = AppSettings(
        _env_file=None,
        submit_mode=SubmitMode.AUTO,
        screenshots_dir=tmp_path / "shots",
        headless=True,
    )
    profile = CandidateProfile()

    browser = FakeBrowser(
        [
            PageSnapshot(
                url="https://jobs.example.com/1",
                title="SWE at Acme",
                body_text="Apply for SWE",
                elements=[DOMElement(element_id=1, tag="a", text="Apply Now")],
            ),
            PageSnapshot(
                url="https://jobs.example.com/1/apply",
                title="Apply",
                body_text="Application Form",
                elements=[
                    DOMElement(element_id=2, tag="input", input_type="email", label="Email"),
                    DOMElement(element_id=3, tag="button", text="Submit Application"),
                ],
            ),
            PageSnapshot(
                url="https://jobs.example.com/1/apply", title="Apply", body_text="Application Form",
                elements=[DOMElement(element_id=3, tag="button", text="Submit Application")],
            ),
            PageSnapshot(
                url="https://jobs.example.com/1/thanks",
                title="Thank you",
                body_text="Application received!",
                elements=[],
            ),
        ]
    )
    planner = SequencePlanner(
        [
            PagePlan(page_state="job_description", summary="Click apply", next_element_id=1),
            PagePlan(
                page_state="application_form",
                summary="Fill email and submit",
                actions=[FieldAction(element_id=2, action=ActionType.FILL, value="a@b.com")],
                submit_element_id=3,
            ),
            PagePlan(page_state="application_form", submit_element_id=3),
            PagePlan(page_state="confirmation", summary="Thank you page"),
        ]
    )

    runner = ApplicationRunner(
        settings=settings,
        profile=profile,
        sheet_client=sheet,  # type: ignore[arg-type]
        state_store=state,
        planner=planner,
        base_dir=tmp_path,
    )
    results = await runner.run_all(browser=browser)

    assert len(results) == 1
    assert results[0].status == "applied"
    assert browser.navigated == ["https://jobs.example.com/1"]
    assert browser.clicked == [1, 3]
    assert sheet.updated == [(3, "applied")]
    assert state.is_done("https://jobs.example.com/1")


async def test_runner_dry_run_stops_before_submit(tmp_path: Path) -> None:
    jobs = [JobRow(row_number=2, url="https://jobs.example.com/2", company="Beta")]
    sheet = FakeSheetClient(jobs)
    state = LocalStateStore(tmp_path / "state.json")
    settings = AppSettings(
        _env_file=None,
        submit_mode=SubmitMode.DRY_RUN,
        screenshots_dir=tmp_path / "shots",
        headless=True,
    )
    browser = FakeBrowser(
        [
            PageSnapshot(
                url="https://jobs.example.com/2",
                title="Apply",
                body_text="Form",
                elements=[DOMElement(element_id=5, tag="button", text="Submit")],
            )
        ]
    )
    planner = SequencePlanner(
        [
            PagePlan(
                page_state="application_form",
                summary="Ready to submit",
                submit_element_id=5,
            )
        ]
    )

    runner = ApplicationRunner(
        settings=settings,
        profile=CandidateProfile(),
        sheet_client=sheet,  # type: ignore[arg-type]
        state_store=state,
        planner=planner,
        base_dir=tmp_path,
    )
    results = await runner.run_all(browser=browser)

    assert results[0].status == "dry_run_ready"
    assert browser.clicked == []
    assert len(browser.screenshots) == 1


async def test_runner_pauses_cleanly_on_captcha_in_headless_mode(tmp_path: Path) -> None:
    jobs = [JobRow(row_number=2, url="https://jobs.example.com/3")]
    sheet = FakeSheetClient(jobs)
    state = LocalStateStore(tmp_path / "state.json")
    settings = AppSettings(_env_file=None, headless=True)
    browser = FakeBrowser(
        [
            PageSnapshot(
                url="https://jobs.example.com/3",
                title="Verify",
                body_text="Please verify you are human",
                has_captcha=True,
            )
        ]
    )
    planner = SequencePlanner([])

    runner = ApplicationRunner(
        settings=settings,
        profile=CandidateProfile(),
        sheet_client=sheet,  # type: ignore[arg-type]
        state_store=state,
        planner=planner,
        base_dir=tmp_path,
    )
    results = await runner.run_all(browser=browser)

    assert results[0].status == "needs_human"
    assert planner.calls == 0


def test_is_naukri_url_matches_naukri_domains() -> None:
    assert is_naukri_url("https://www.naukri.com/job-listings-291126002468")
    assert is_naukri_url("https://naukri.com/nlogin/login")
    assert not is_naukri_url("https://example.com/?next=naukri.com")


async def test_runner_logs_into_naukri_once_before_applying(tmp_path: Path) -> None:
    jobs = [
        JobRow(row_number=2, url="https://www.naukri.com/job-listings-291126002468"),
        JobRow(row_number=3, url="https://www.naukri.com/job-listings-291126002469"),
    ]
    sheet = FakeSheetClient(jobs)
    state = LocalStateStore(tmp_path / "state.json")
    settings = AppSettings(
        _env_file=None,
        submit_mode=SubmitMode.AUTO,
        screenshots_dir=tmp_path / "shots",
        headless=True,
        naukri_email="user@example.com",
        naukri_password="secret",
    )
    browser = FakeBrowser(
        [
            PageSnapshot(
                url="https://www.naukri.com/job-listings-291126002468",
                title="Naukri Job",
                body_text="Apply on Naukri",
                elements=[DOMElement(element_id=1, tag="button", text="Apply")],
            ),
            PageSnapshot(
                url="https://www.naukri.com/job-listings-291126002468",
                title="Applied",
                body_text="You have successfully applied",
                elements=[],
            ),
        ]
    )
    planner = SequencePlanner(
        [
            PagePlan(page_state="job_description", submit_element_id=1),
            PagePlan(page_state="confirmation", summary="Applied"),
        ]
    )

    runner = ApplicationRunner(
        settings=settings,
        profile=CandidateProfile(),
        sheet_client=sheet,  # type: ignore[arg-type]
        state_store=state,
        planner=planner,
        base_dir=tmp_path,
    )
    results = await runner.run_all(browser=browser)

    assert browser.naukri_logins == [("user@example.com", "secret")]
    assert browser.navigated == [
        "https://www.naukri.com/job-listings-291126002468",
        "https://www.naukri.com/job-listings-291126002469",
    ]
    assert [r.status for r in results] == ["applied", "applied"]


async def test_runner_marks_already_applied_summary_as_applied(tmp_path: Path) -> None:
    jobs = [JobRow(row_number=2, url="https://www.naukri.com/job-listings-291126002468")]
    sheet = FakeSheetClient(jobs)
    state = LocalStateStore(tmp_path / "state.json")
    settings = AppSettings(_env_file=None, headless=True)
    browser = FakeBrowser(
        [
            PageSnapshot(
                url="https://www.naukri.com/job-listings-291126002468",
                title="Naukri Job",
                body_text="Applied",
                elements=[],
            )
        ]
    )
    planner = SequencePlanner(
        [
            PagePlan(
                page_state="job_description",
                summary="The page indicates the candidate has already applied.",
            )
        ]
    )

    runner = ApplicationRunner(
        settings=settings,
        profile=CandidateProfile(),
        sheet_client=sheet,  # type: ignore[arg-type]
        state_store=state,
        planner=planner,
        base_dir=tmp_path,
    )
    results = await runner.run_all(browser=browser)

    assert results[0].status == "applied"
    assert sheet.updated == [(2, "applied")]
    assert state.is_done("https://www.naukri.com/job-listings-291126002468")


async def test_runner_run_url_skips_sheets_and_state_store(tmp_path: Path) -> None:
    state = LocalStateStore(tmp_path / "state.json")
    settings = AppSettings(_env_file=None, submit_mode=SubmitMode.AUTO, headless=True)
    browser = FakeBrowser(
        [
            PageSnapshot(
                url="https://www.wellsfargojobs.com/en/jobs/r-576870/senior-software-engineer/",
                title="Senior Software Engineer",
                body_text="Apply",
                elements=[DOMElement(element_id=1, tag="button", text="Apply")],
            ),
            PageSnapshot(
                url="https://www.wellsfargojobs.com/apply/done",
                title="Done",
                body_text="Thank you for applying",
                elements=[],
            ),
        ]
    )
    planner = SequencePlanner(
        [
            PagePlan(page_state="job_description", submit_element_id=1),
            PagePlan(page_state="confirmation", summary="Submitted"),
        ]
    )

    runner = ApplicationRunner(
        settings=settings,
        profile=CandidateProfile(),
        sheet_client=None,
        state_store=state,
        planner=planner,
        base_dir=tmp_path,
    )
    results = await runner.run_url(
        "https://www.wellsfargojobs.com/en/jobs/r-576870/senior-software-engineer/",
        browser=browser,
    )

    assert len(results) == 1
    assert results[0].status == "applied"
    assert not state.is_done(
        "https://www.wellsfargojobs.com/en/jobs/r-576870/senior-software-engineer/"
    )


async def test_runner_workday_creates_then_reuses_saved_account(tmp_path: Path) -> None:
    wd_url = "https://wd1.myworkdaysite.com/recruiting/wf/WellsFargoJobs/job/Bengaluru-India/SWE_R-1"
    tenant = "wd1.myworkdaysite.com/recruiting/wf/WellsFargoJobs"
    state = LocalStateStore(tmp_path / "state.json")
    wd_store = WorkdayAccountStore(tmp_path / "workday_accounts.json")
    settings = AppSettings(
        _env_file=None,
        submit_mode=SubmitMode.AUTO,
        headless=True,
        workday_email="aasif@example.com",
        workday_password="Secret#123",
    )

    # First run: no saved account -> creates account and saves it
    browser1 = FakeBrowser(
        [
            PageSnapshot(url=wd_url, title="Sign In", body_text="Sign In", elements=[]),
            PageSnapshot(url=wd_url, title="Done", body_text="Thank you for applying", elements=[]),
        ],
        workday_auth_result="created",
    )
    planner1 = SequencePlanner(
        [
            PagePlan(page_state="login_required", summary="Workday sign in"),
            PagePlan(page_state="confirmation", summary="Submitted"),
        ]
    )
    runner1 = ApplicationRunner(
        settings=settings,
        profile=CandidateProfile(),
        sheet_client=None,
        state_store=state,
        planner=planner1,
        base_dir=tmp_path,
        workday_store=wd_store,
    )
    res1 = await runner1.run_url(wd_url, browser=browser1)
    assert res1[0].status == "applied"
    assert browser1.workday_auth_calls == [("aasif@example.com", "Secret#123", True)]
    assert wd_store.get(tenant) is not None

    # Second run: saved account exists -> signs in without create_if_missing
    browser2 = FakeBrowser(
        [
            PageSnapshot(url=wd_url, title="Sign In", body_text="Sign In", elements=[]),
            PageSnapshot(url=wd_url, title="Done", body_text="Thank you for applying", elements=[]),
        ],
        workday_auth_result="signed_in",
    )
    planner2 = SequencePlanner(
        [
            PagePlan(page_state="login_required", summary="Workday sign in"),
            PagePlan(page_state="confirmation", summary="Submitted"),
        ]
    )
    runner2 = ApplicationRunner(
        settings=settings,
        profile=CandidateProfile(),
        sheet_client=None,
        state_store=state,
        planner=planner2,
        base_dir=tmp_path,
        workday_store=wd_store,
    )
    res2 = await runner2.run_url(wd_url, browser=browser2)
    assert res2[0].status == "applied"
    assert browser2.workday_auth_calls == [("aasif@example.com", "Secret#123", False)]


async def test_manual_degree_review_resumes_same_application(tmp_path: Path) -> None:
    url = "https://jobs.example.com/posting/123"
    degree = DOMElement(element_id=1, tag="button", widget_type="listbox", required=True,
                        empty=True, label="Degree Select One Required")
    next_button = DOMElement(element_id=2, tag="button", text="Save and Continue")
    form = PageSnapshot(url=url, title="Education", body_text="", elements=[degree, next_button])
    selected = degree.model_copy(update={
        "label": "Degree B.Tech Required", "empty": False, "current_value": "B.Tech",
    })
    browser = FakeBrowser([
        form,
        form.model_copy(update={"elements": [selected, next_button]}),
        PageSnapshot(url=url, title="Review", body_text="",
                     elements=[DOMElement(element_id=3, tag="button", text="Submit")]),
    ])
    prompts = []
    runner = ApplicationRunner(
        AppSettings(_env_file=None, headless=False, submit_mode="dry_run", screenshots_dir=tmp_path),
        CandidateProfile(manual_review_fields={url: ["Degree"]}),
        None, LocalStateStore(tmp_path / "state.json"),
        SequencePlanner([
            PagePlan(page_state="application_form", next_element_id=2),
            PagePlan(page_state="application_form", submit_element_id=3),
        ]),
        prompt_fn=lambda message: prompts.append(message) or "",
    )
    result = (await runner.run_url(url, browser=browser))[0]
    assert result.status == "dry_run_ready"
    assert len(prompts) == 1 and not browser.executed
    assert browser.clicked == [2]
