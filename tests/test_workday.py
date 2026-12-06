"""Tests for Workday tenant extraction and credential storage."""

from pathlib import Path

from job_bot.workday import WorkdayAccountStore, extract_workday_tenant_key, is_workday_url


def test_extract_workday_tenant_key_handles_myworkdaysite_and_myworkdayjobs() -> None:
    assert is_workday_url(
        "https://wd1.myworkdaysite.com/recruiting/wf/WellsFargoJobs/job/Bengaluru-India/Senior-Software-Engineer_R-576870"
    )
    assert (
        extract_workday_tenant_key(
            "https://wd1.myworkdaysite.com/recruiting/wf/WellsFargoJobs/job/Bengaluru-India/Senior-Software-Engineer_R-576870"
        )
        == "wd1.myworkdaysite.com/recruiting/wf/WellsFargoJobs"
    )
    assert (
        extract_workday_tenant_key(
            "https://wd1.myworkdaysite.com/en-US/recruiting/wf/WellsFargoJobs/job/Bengaluru-India/Senior-Software-Engineer_R-576870/apply/autofillWithResume"
        )
        == "wd1.myworkdaysite.com/recruiting/wf/WellsFargoJobs"
    )
    assert (
        extract_workday_tenant_key(
            "https://acme.wd5.myworkdayjobs.com/en-US/External_Careers/job/Remote/SWE"
        )
        == "acme.wd5.myworkdayjobs.com/External_Careers"
    )
    assert extract_workday_tenant_key("https://boards.greenhouse.io/acme/jobs/1") is None


def test_workday_account_store_persists_credentials(tmp_path: Path) -> None:
    store_path = tmp_path / "workday_accounts.json"
    store = WorkdayAccountStore(store_path)
    tenant = "wd1.myworkdaysite.com/recruiting/wf/WellsFargoJobs"

    assert store.get(tenant) is None
    store.save_account(tenant, "aasif@example.com", "Pass#123")

    reloaded = WorkdayAccountStore(store_path)
    saved = reloaded.get(tenant)
    assert saved is not None
    assert saved["email"] == "aasif@example.com"
    assert saved["password"] == "Pass#123"
    assert saved["verified"] is True
