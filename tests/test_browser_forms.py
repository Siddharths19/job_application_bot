"""Exercise real Chromium controls and the runner on local, synthetic job forms."""

import pytest
import pytest_asyncio

from job_bot.browser import BrowserController
from job_bot.config import AppSettings, CandidateProfile, SubmitMode
from job_bot.llm import ActionType, FieldAction, PagePlan
from job_bot.runner import ApplicationRunner
from job_bot.sheets import LocalStateStore


@pytest_asyncio.fixture
async def browser():
    async with BrowserController(headless=True, slow_mo_ms=0) as controller:
        yield controller


class FixturePlanner:
    def __init__(self, decide):
        self.decide = decide

    def plan_page(self, profile, snapshot, history):
        return self.decide(snapshot["interactive_elements"])


def make_runner(tmp_path, decide, **personal):
    return ApplicationRunner(
        AppSettings(
            _env_file=None,
            headless=True,
            submit_mode="dry_run",
            screenshots_dir=tmp_path,
            workday_accounts_path=tmp_path / "accounts.json",
        ),
        CandidateProfile(personal=personal),
        None,
        LocalStateStore(tmp_path / "state.json"),
        FixturePlanner(decide),
    )


async def run_fixture(browser, runner, html):
    url = "https://fixture.invalid/job"
    await browser.page.route(url, lambda route: route.fulfill(content_type="text/html", body=html))
    return (await runner.run_url(url, browser=browser))[0]


def submit_plan(fields):
    submit = next(f for f in fields if f["text"] == "Submit Application")
    return PagePlan(page_state="application_form", submit_element_id=submit["element_id"])


async def test_country_rerenders_state_and_runner_verifies_before_review(browser, tmp_path):
    runner = make_runner(
        tmp_path, submit_plan, country="India", state="Telangana", email="test@example.org"
    )
    html = """
    <form onsubmit="window.submitted=true;return false">
      <label>Country<select required onchange="stateField.outerHTML=stateTemplate.innerHTML">
        <option value="">Choose</option><option>India</option></select></label>
      <label>State<select id="stateField" required><option value="">Choose country</option></select></label>
      <template id="stateTemplate"><select id="newState" required><option value="">Choose</option>
        <option>Kerala</option><option>Telangana</option></select></template>
      <label>Email<input type="email" required></label>
      <button>Submit Application</button>
    </form>"""
    result = await run_fixture(browser, runner, html)
    assert result.status == "dry_run_ready", result
    assert await browser.page.locator("#newState").input_value() == "Telangana"
    assert await browser.page.locator("input").input_value() == "test@example.org"
    assert not await browser.page.evaluate("Boolean(window.submitted)")
    assert list(tmp_path.glob("*pre_submit.png"))


async def test_workday_popup_hides_covered_button_and_background_frame(browser):
    await browser.page.set_content("""
        <button>Apply</button><iframe srcdoc="<button>Background</button>"></iframe>
        <div data-automation-id="wd-popup-glass"><button>Autofill with Resume</button></div>
    """)
    snapshot = await browser.capture_snapshot()
    assert [field.text for field in snapshot.elements] == ["Autofill with Resume"]


async def test_iframe_combobox_selects_only_owned_menu(browser):
    await browser.page.set_content("""
      <div role="option" onclick="window.wrong=true">India</div><iframe></iframe>""")
    frame = browser.page.frames[1]
    await frame.set_content("""
      <input role="combobox" aria-label="Country" aria-controls="options"
        onclick="options.hidden=false">
      <div id="options" hidden><button role="option"
        onclick="document.querySelector('input').value=this.textContent;options.hidden=true">India</button></div>
    """)
    field = next(f for f in (await browser.capture_snapshot()).elements if f.label == "Country")
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.SELECT, value="India")
    )
    assert result.verified, result
    assert await frame.locator("input").input_value() == "India"
    assert not await browser.page.evaluate("Boolean(window.wrong)")


@pytest.mark.parametrize("options", ["India", "Indiana|Indiana"])
async def test_missing_or_ambiguous_option_never_picks_a_fallback(browser, options):
    items = "".join(f"<button role=option>{o}</button>" for o in options.split("|"))
    await browser.page.set_content(f"""
      <button aria-haspopup="listbox" aria-controls="choices">Select one</button>
      <div id="choices" onclick="window.choice=true">{items}</div>""")
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.SELECT, value="Indiana")
    )
    assert not result.verified
    assert not await browser.page.evaluate("Boolean(window.choice)")


async def test_field_rejected_on_blur_returns_observed_value(browser):
    await browser.page.set_content('<input aria-label="City" onblur="this.value=\'\'">')
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.FILL, value="Pune")
    )
    assert not result.verified
    assert result.intended == "Pune" and result.observed == ""


async def test_missing_upload_blocks_next_and_reports_field(browser, tmp_path):
    def decide(fields):
        return PagePlan(
            page_state="application_form",
            actions=[
                FieldAction(element_id=fields[0]["element_id"], action=ActionType.UPLOAD_RESUME)
            ],
            next_element_id=fields[1]["element_id"],
        )

    runner = make_runner(tmp_path, decide)
    result = await run_fixture(
        browser,
        runner,
        """
        <label>Resume<input type=file required></label>
        <button onclick="window.advanced=true">Next</button>""",
    )
    assert result.status == "needs_review" and "Resume" in result.note
    assert not await browser.page.evaluate("Boolean(window.advanced)")


async def test_upload_readback_and_validation_gate(browser, tmp_path):
    await browser.page.set_content('<input type="file" required>')
    field = (await browser.capture_snapshot()).elements[0]
    path = tmp_path / "resume.txt"
    path.write_text("Synthetic resume")
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.UPLOAD_RESUME), resume_path=path
    )
    assert result.verified and result.observed == path.name
    assert (await browser.capture_snapshot()).elements[0].current_value == path.name


async def test_unknown_required_field_blocks_submit_even_if_planner_requests_it(browser, tmp_path):
    runner = make_runner(tmp_path, submit_plan)
    result = await run_fixture(
        browser,
        runner,
        """
      <label>Prior employment here?<input required></label><button>Submit Application</button>""",
    )
    assert result.status == "needs_review" and "Prior employment" in result.note
    assert not list(tmp_path.glob("*pre_submit.png"))


async def test_submit_without_receipt_is_held_for_review(browser, tmp_path):
    runner = make_runner(tmp_path, submit_plan)
    runner.settings.submit_mode = SubmitMode.AUTO
    result = await run_fixture(
        browser,
        runner,
        """
        <button onclick="window.submits=(window.submits||0)+1">Submit Application</button>""",
    )
    assert result.status == "submission_unconfirmed"
    assert await browser.page.evaluate("window.submits") == 1
    runner.state_store.record(result.url, result.status)
    assert runner.state_store.is_done(result.url)


async def test_workday_hierarchical_prompt_reaches_review_with_exact_chip(browser, tmp_path):
    def decide(fields):
        source = next(f for f in fields if f["label"] == "Source")
        if source["current_value"] == "Indeed":
            return submit_plan(fields)
        return PagePlan(
            page_state="application_form",
            actions=[
                FieldAction(
                    action=ActionType.SELECT,
                    element_id=source["element_id"],
                    value="Job Board > Indeed",
                )
            ],
        )

    result = await run_fixture(
        browser,
        make_runner(tmp_path, decide),
        """
      <div data-automation-id="wd-popup-glass"><div data-automation-id="formField-source">
      <input data-uxi-widget-type="selectinput" aria-label="Source" aria-required="true"
        aria-controls="sourceOptions" onclick="sourceOptions.hidden=false">
      <div id="sourceOptions" hidden><button role="option"
        onclick="this.hidden=true;leaf.hidden=false">Job Board</button>
      <button id="leaf" role="option" hidden
        onclick="sourceOptions.hidden=true;chip.innerText=this.textContent">Indeed</button></div>
      <span id="chip" data-automation-id="selectedItem"></span>
      </div><button>Submit Application</button></div>""",
    )
    assert result.status == "dry_run_ready", result
    assert await browser.page.locator("#chip").inner_text() == "Indeed"


async def test_model_cannot_guess_prior_employment(browser, tmp_path):
    def guess(fields):
        return PagePlan(
            page_state="application_form",
            actions=[
                FieldAction(
                    action=ActionType.SELECT, element_id=fields[0]["element_id"], value="No"
                )
            ],
        )

    result = await run_fixture(
        browser,
        make_runner(tmp_path, guess),
        """
      <label>Previously employed here?<select><option></option><option>No</option></select></label>""",
    )
    assert result.status == "needs_review"
    assert await browser.page.locator("select").input_value() == ""


async def test_submit_as_ordinary_click_still_obeys_dry_run(browser, tmp_path):
    def click(fields):
        return PagePlan(
            page_state="application_form",
            actions=[FieldAction(action=ActionType.CLICK, element_id=fields[0]["element_id"])],
        )

    result = await run_fixture(
        browser,
        make_runner(tmp_path, click),
        '<button onclick="window.sent=true">Submit Application</button>',
    )
    assert result.status == "dry_run_ready"
    assert not await browser.page.evaluate("Boolean(window.sent)")


async def test_access_denied_stops_before_planning(browser, tmp_path):
    def unexpected_plan(fields):
        pytest.fail("Access-denied screen reached planner")

    result = await run_fixture(
        browser, make_runner(tmp_path, unexpected_plan), "<title>Access Denied</title>Access Denied"
    )
    assert result.status == "needs_human" and "denied access" in result.note


async def test_review_detects_later_field_overwriting_an_earlier_answer(browser, tmp_path):
    def decide(fields):
        for field in fields[:2]:
            if not field["current_value"]:
                return PagePlan(
                    page_state="application_form",
                    actions=[
                        FieldAction(
                            element_id=field["element_id"], action=ActionType.FILL, value="original"
                        )
                    ],
                )
        return submit_plan(fields)

    result = await run_fixture(
        browser,
        make_runner(tmp_path, decide),
        """
      <label>Project<input id="project"></label>
      <label>Description<input onblur="project.value='overwritten'"></label>
      <button>Submit Application</button>""",
    )
    assert result.status == "needs_review" and "Project" in result.note
    assert not list(tmp_path.glob("*pre_submit.png"))


async def test_conditional_receipt_text_does_not_mark_applied(browser, tmp_path):
    def confirmation(fields):
        return PagePlan(page_state="confirmation")

    result = await run_fixture(
        browser,
        make_runner(tmp_path, confirmation),
        "<p>If you have already applied, sign in to view your status.</p>",
    )
    assert result.status == "needs_review"


async def test_phone_remounted_on_blur_verifies_replacement(browser):
    await browser.page.set_content('''<label>Phone Number<input type="tel"
        onblur="const replacement=this.cloneNode();replacement.removeAttribute('data-job-bot-id');
                replacement.value=this.value;this.replaceWith(replacement)"></label>''')
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(FieldAction(element_id=field.element_id,
                                          action=ActionType.FILL, value="5550100"))
    assert result.verified and result.observed == "5550100"


async def test_country_calling_code_already_selected_uses_national_number(browser, tmp_path):
    result = await run_fixture(browser, make_runner(tmp_path, submit_plan, phone="+91 55555 12345"),
                               '''<label>Country Phone Code<input value="India (+91)" readonly></label>
                               <label>Phone Number<input type=tel required pattern="[0-9]{10}"></label>
                               <button>Submit Application</button>''')
    assert result.status == "dry_run_ready", result
    assert await browser.page.locator("input[type=tel]").input_value() == "5555512345"


async def test_file_input_reset_after_attachment_uses_scoped_filename(browser, tmp_path):
    await browser.page.set_content('''<fieldset><input type=file onchange="
        this.nextElementSibling.textContent=this.files[0].name;this.value='';">
        <span data-automation-id="fileName"></span></fieldset>
        <fieldset><span data-automation-id="fileName">other.pdf</span></fieldset>''')
    path = tmp_path / "resume.txt"
    path.write_text("Synthetic resume")
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(FieldAction(element_id=field.element_id,
                                          action=ActionType.UPLOAD_RESUME), resume_path=path)
    assert result.verified and result.observed == path.name
    assert (await browser.capture_snapshot()).elements[0].current_value == path.name


async def test_repeated_experience_sections_reach_review(browser, tmp_path):
    records = {"Work Experience": ["First Co", "Second Co"], "Education": ["University"]}
    def decide(fields):
        for section, values in records.items():
            group = [field for field in fields if section in field["section"]]
            rows = [field for field in group if field["tag"] == "input"]
            for row, value in zip(rows, values):
                if not row["current_value"]:
                    return PagePlan(page_state="application_form", actions=[
                        FieldAction(element_id=row["element_id"], action=ActionType.FILL, value=value)
                    ])
            if len(rows) < len(values):
                add = next(field for field in group if field["text"] == "Add")
                return PagePlan(page_state="application_form", actions=[
                    FieldAction(element_id=add["element_id"], action=ActionType.CLICK)
                ])
        return submit_plan(fields)

    html = """
    <script>
    function appendRow(button) {
      const row = document.createElement('fieldset');
      const index = button.parentElement.querySelectorAll('fieldset').length + 1;
      row.innerHTML = '<legend>Entry '+index+'</legend><label>Name<input required></label>';
      button.before(row);
    }
    </script>
    <h1>My Experience</h1>
    <section><h2>Work Experience</h2><button onclick="appendRow(this)">Add</button></section>
    <section><h2>Education</h2><button onclick="appendRow(this)">Add</button></section>
    <button>Submit Application</button>"""
    result = await run_fixture(browser, make_runner(tmp_path, decide), html)
    assert result.status == "dry_run_ready", result
    assert await browser.page.locator("input").evaluate_all(
        "fields => fields.map(field => field.value)"
    ) == ["First Co", "Second Co", "University"]


async def test_skills_picker_keeps_multiple_selected_skills_with_menu_open(browser):
    await browser.page.set_content("""
      <div data-automation-id="multiSelectContainer">
        <span data-automation-id="selectedItem">SQL</span>
        <input role="combobox" aria-label="Skills" aria-controls="skills" aria-expanded="true">
        <div id="skills"><button role="option" onclick="
          const chip = document.createElement('span');
          chip.dataset.automationId='selectedItem';chip.textContent=this.textContent;
          this.parentElement.before(chip)">Python</button></div>
      </div>""")
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.SELECT, value="Python")
    )
    assert result.verified
    assert result.observed == (await browser.capture_snapshot()).elements[0].current_value
    assert result.observed == "SQL, Python"


async def test_upload_survives_anonymous_file_input_replacement(browser, tmp_path):
    await browser.page.set_content("""
      <fieldset><input type=file onchange="
        this.nextElementSibling.textContent=this.files[0].name;
        const replacement=document.createElement('input');
        replacement.type='file';this.replaceWith(replacement)">
      <span data-automation-id="fileName"></span></fieldset>""")
    file = tmp_path / "resume.txt"
    file.write_text("Example")
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.UPLOAD_RESUME),
        resume_path=file,
    )
    assert result.verified and result.observed == file.name


async def test_workday_autofill_replaces_input_with_successful_attachment(browser, tmp_path):
    await browser.page.set_content("""
      <div data-automation-id="resumeUpload"><input type=file onchange="
        const row=document.createElement('div');row.dataset.automationId='file-upload-item';
        row.innerHTML='<span data-automation-id=file-upload-item-name></span><i data-automation-id=file-upload-successful></i>';
        row.firstChild.textContent=this.files[0].name;this.replaceWith(row)"></div>""")
    path = tmp_path / "resume.txt"
    path.write_text("Example")
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.UPLOAD_RESUME), resume_path=path
    )
    assert result.verified and not await browser.page.locator("input").count()


async def test_workday_search_query_is_not_a_selected_answer(browser):
    await browser.page.set_content("""
        <input aria-label="Skills" data-uxi-widget-type="selectinput"
               data-uxi-multiselect-id="skills" value="Pyt" aria-required="true">
        <div data-uxi-multiselect-id="skills">
          <div data-automation-id="promptOption">Python</div>
        </div>""")
    field = (await browser.capture_snapshot()).elements[0]
    assert field.empty and not field.current_value
    assert field.options == ["Python"]


async def test_resume_source_path_does_not_replace_already_selected_leaf(browser, tmp_path):
    from job_bot.forms import next_known_field
    await browser.page.set_content("""
      <div data-automation-id="multiSelectContainer">
        <input data-uxi-widget-type="selectinput" aria-label="Source">
        <span data-automation-id="selectedItem">Example Board</span>
      </div>""")
    runner = make_runner(tmp_path, submit_plan)
    runner.profile.custom_answers["Source"] = "External > Example Board"
    assert next_known_field(await browser.capture_snapshot(), runner.profile) is None


async def test_dropdown_verifies_unique_accented_state_name(browser):
    await browser.page.set_content("""
      <button aria-label="State" aria-haspopup="listbox" aria-controls="opts">Select One</button>
      <div id="opts"><div role="option" onclick="
        document.querySelector('button').textContent=this.textContent;this.hidden=true
      ">Telangāna</div></div>""")
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.SELECT, value="Telangana")
    )
    assert result.verified and result.observed == "Telangāna"


async def test_searchable_education_field_with_separate_skills_listbox(browser):
    await browser.page.set_content("""
      <div role="listbox">Selected skills</div>
      <div data-automation-id="multiSelectContainer" data-uxi-multiselect-id="study">
        <input aria-label="Field of Study" enterkeyhint="search" data-automation-id="searchBox"
          data-uxi-multiselect-id="study" data-uxi-widget-type="selectinput"
          onkeydown="if(event.key==='Enter') {event.preventDefault();choices.hidden=false}">
        <div id="choices" role="listbox" hidden>
          <button data-automation-id="promptOption" onclick="
            chip.textContent=this.textContent;choices.hidden=true">Computer Science</button>
        </div><span data-automation-id="selectedItem" id="chip"></span>
      </div>""")
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.SELECT, value="Computer Science")
    )
    assert result.verified and result.observed == "Computer Science"


async def test_open_degree_menu_replans_with_employers_actual_labels(browser, tmp_path):
    def decide(fields):
        degree = next(f for f in fields if f["label"] == "Degree")
        if degree["current_value"] == "BS":
            return submit_plan(fields)
        value = "BS" if "BS" in degree["options"] else "Bachelor of Science"
        return PagePlan(page_state="application_form", actions=[
            FieldAction(element_id=degree["element_id"], action=ActionType.SELECT, value=value)
        ])

    result = await run_fixture(browser, make_runner(tmp_path, decide), """
      <button id="degree" aria-label="Degree" aria-haspopup="listbox" aria-controls="opts"
        aria-expanded="false" onclick="opts.hidden=!opts.hidden;
          this.setAttribute('aria-expanded', String(!opts.hidden))">Select One</button>
      <div id="opts" role="listbox" hidden><button role="option" onclick="
        degree.innerText=this.innerText;degree.setAttribute('aria-expanded','false');
        opts.hidden=true">BS</button></div>
      <button>Submit Application</button>""")
    assert result.status == "dry_run_ready", result
    assert await browser.page.locator("#degree").inner_text() == "BS"


async def test_prior_employer_and_workday_source_advance_to_review(browser, tmp_path):
    def decide(fields):
        if any(field["text"] == "Submit Application" for field in fields):
            return submit_plan(fields)
        next_button = next(f for f in fields if f["text"] == "Save and Continue")
        # Even if the planner misclassifies it, this button opens the next step.
        return PagePlan(page_state="application_form", submit_element_id=next_button["element_id"])

    runner = make_runner(tmp_path, decide)
    runner.profile.prior_employers = ["Incedo Inc."]
    runner.profile.custom_answers["How Did You Hear About Us?"] = "Career Center/ Job Board"
    result = await run_fixture(browser, runner, """
      <section id="info">
        <fieldset><legend>Have you previously been employed by Wells Fargo or engaged as a contingent resource?*</legend>
          <label><input type="radio" name="past" checked>Yes</label>
          <label><input type="radio" name="past" id="no">No</label>
        </fieldset>
        <div data-automation-id="multiSelectContainer" data-uxi-multiselect-id="source">
          <input aria-label="How Did You Hear About Us?*" aria-required="true"
            data-uxi-widget-type="selectinput" data-uxi-multiselect-id="source" enterkeyhint="search"
            onkeydown="if(event.key==='Enter') choices.hidden=false">
          <div id="choices" hidden><button data-automation-id="promptOption" onclick="
            chip.textContent=this.textContent;choices.hidden=true">Career Center/ Job Board</button></div>
          <span data-automation-id="selectedItem" id="chip"></span>
        </div>
        <button onclick="if(no.checked && chip.textContent) {info.hidden=true;review.hidden=false}">
          Save and Continue</button>
      </section>
      <section hidden id="review"><button onclick="window.sent=true">Submit Application</button></section>
    """)
    assert result.status == "dry_run_ready", result
    assert await browser.page.locator("#no").is_checked()
    assert await browser.page.locator("#review").is_visible()
    assert not await browser.page.evaluate("Boolean(window.sent)")


async def test_workday_search_enter_commits_a_unique_chip(browser):
    await browser.page.set_content("""
      <div data-automation-id="multiSelectContainer" data-uxi-multiselect-id="school">
        <input aria-label="School" data-uxi-widget-type="selectinput" data-uxi-multiselect-id="school"
          enterkeyhint="search" onkeydown="if(event.key==='Enter') {
            chip.textContent=this.value;this.value='';chip.hidden=false;
          }">
        <span hidden id="chip" data-automation-id="selectedItem"></span>
      </div>""")
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.SELECT, value="Other")
    )
    assert result.verified and result.observed == "Other"


@pytest.mark.parametrize(("employer", "expected"), [("Incedo", "Yes"), ("Wells Fargo", "No")])
def test_named_employer_requires_complete_history(employer, expected):
    from job_bot.browser import DOMElement, PageSnapshot
    from job_bot.forms import next_known_field

    fields = [
        DOMElement(element_id=i, tag="input", input_type="radio", checked=False,
                   label=f"Have you previously worked for {employer}? -> {answer}")
        for i, answer in enumerate(("Yes", "No"), start=1)
    ]
    snap = PageSnapshot(url="https://example.com", title="", body_text="", elements=fields)
    assert next_known_field(snap, CandidateProfile(work_experience=[{"company": "Another"}])) is None
    action = next_known_field(snap, CandidateProfile(prior_employers=["Incedo Inc."]))
    assert action and action.value == expected


async def test_degree_reserved_for_this_job_pauses_before_planning(browser, tmp_path):
    runner = make_runner(tmp_path, lambda fields: pytest.fail("Manual field sent to planner"))
    runner.profile.manual_review_fields["https://fixture.invalid/job"] = ["Degree"]
    result = await run_fixture(browser, runner, """
      <button aria-haspopup="listbox" aria-label="Degree Select One Required">Select One</button>
      <button>Save and Continue</button>""")
    assert result.status == "needs_human"
    assert "Degree" in result.note and "blank" in result.note
    assert await browser.page.get_by_text("Select One", exact=True).is_visible()


async def test_date_segment_normalizes_leading_zero(browser):
    await browser.page.set_content("""
      <input aria-label="Month" onblur="this.value=Number(this.value)">""")
    month = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=month.element_id, action=ActionType.FILL, value="01")
    )
    assert result.verified and result.observed == "1"


async def test_experience_adds_and_verifies_languages_and_certificate(browser, tmp_path):
    def decide(fields):
        if any(f["text"] == "Submit Application" for f in fields):
            return submit_plan(fields)
        next_button = next(f for f in fields if f["text"] == "Save and Continue")
        return PagePlan(page_state="application_form", next_element_id=next_button["element_id"])

    runner = make_runner(tmp_path, decide)
    runner.profile.certifications = [{"name": "Cloud Practitioner", "issued": "2024-11-18"}]
    runner.profile.languages = [
        {"language": name, "fluent": True, "speaking": "Fluent"} for name in ("English", "Hindi")
    ]
    runner.profile.custom_answers["Certifications 1 / Certification"] = "Cloud Practitioner"
    html = """
      <main id="experience"><h1>My Experience</h1>
      <section><h2>Certifications</h2><button onclick="add(this, 'cert')">Add</button></section>
      <section><h2>Languages</h2><button onclick="add(this, 'lang')">Add</button></section>
      <button onclick="experience.hidden=true;review.hidden=false">Save and Continue</button></main>
      <main id="review" hidden><h1>Application Questions</h1><button>Submit Application</button></main>
      <template id="cert"><label>Certification<select required><option value="">Select One</option>
        <option>Cloud Practitioner</option></select></label><section><h4>Issued Date</h4>
        <label>Month<input required></label><label>Day<input required></label>
        <label>Year<input required></label></section></template>
      <template id="lang"><label>Language<select required><option value="">Select One</option>
        <option>English</option><option>Hindi</option></select></label>
        <label>I am fluent in this language.<input type="checkbox"></label>
        <label>Speaking<select required><option value="">Select One</option>
        <option>3 - Fluent</option></select></label></template>
      <script>
      function add(button, id) {
        let section = button.parentElement;
        let row = document.createElement("article");
        let heading = document.createElement("h3");
        heading.textContent = (id==="cert" ? "Certifications " : "Language ") +
                              (section.querySelectorAll("article").length + 1);
        row.append(heading, document.getElementById(id).content.cloneNode(true));
        button.before(row); button.textContent="Add Another";
      }
      </script>"""
    result = await run_fixture(browser, runner, html)
    assert result.status == "dry_run_ready", result
    assert await browser.page.locator("article").count() == 3
    assert await browser.page.locator("article select").evaluate_all(
        "fields=>fields.map(f=>f.value)"
    ) == ["Cloud Practitioner", "English", "3 - Fluent", "Hindi", "3 - Fluent"]
    assert await browser.page.locator("article input:not([type])").evaluate_all(
        "fields=>fields.map(f=>f.value)"
    ) == ["11", "18", "2024"]
    assert await browser.page.locator("article input:checked").count() == 2


def test_suggested_skills_and_unavailable_names_are_not_added_again():
    from job_bot.browser import DOMElement, PageSnapshot
    from job_bot.forms import next_known_field

    skills = DOMElement(element_id=1, tag="input", label="Type to Add Skills",
                        widget_type="selectinput", current_value=(
                            "Python (Programming Language) (Suggested), Structured Query Language (SQL) (Suggested)"
                        ))
    page = PageSnapshot(url="https://example.org/apply", title="My Experience",
                        body_text="", elements=[skills])
    profile = CandidateProfile(skills=["Python", "SQL", "FastAPI", "Docker"])
    action = next_known_field(page, profile, {"FastAPI"})
    assert action and action.value == "Docker"
    assert next_known_field(page, profile, {"FastAPI", "Docker"}) is None


async def test_workday_speaking_matches_numbered_level_on_first_open(browser):
    await browser.page.set_content("""
      <button id="level" aria-label="Speaking Select One Required" aria-haspopup="listbox"
        aria-controls="levels" onclick="setTimeout(()=>levels.hidden=false,100)">Select One</button>
      <div id="levels" hidden><button role="option" onclick="
        level.textContent=this.textContent;levels.hidden=true">3 - Fluent</button></div>
    """)
    field = (await browser.capture_snapshot()).elements[0]
    result = await browser.execute_action(
        FieldAction(element_id=field.element_id, action=ActionType.SELECT, value="Fluent")
    )
    assert result.verified and result.observed == "3 - Fluent"
