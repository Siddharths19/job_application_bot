"""Tests for Google Sheets URL parsing, row extraction, and local state tracking."""

from pathlib import Path

import pytest

from job_bot.sheets import (
    LocalStateStore,
    _rows_from_dicts,
    _rows_from_table,
    build_csv_export_url,
    parse_google_sheet_url,
)


def test_parse_google_sheet_url_with_fragment_gid() -> None:
    url = "https://docs.google.com/spreadsheets/d/1AbCDefGhIjK_12345/edit#gid=67890"
    sheet_id, gid = parse_google_sheet_url(url)
    assert sheet_id == "1AbCDefGhIjK_12345"
    assert gid == "67890"


def test_parse_google_sheet_url_with_query_gid() -> None:
    url = "https://docs.google.com/spreadsheets/d/abc123/edit?gid=42&usp=sharing"
    sheet_id, gid = parse_google_sheet_url(url)
    assert sheet_id == "abc123"
    assert gid == "42"


def test_build_csv_export_url() -> None:
    url = "https://docs.google.com/spreadsheets/d/xyz999/edit#gid=0"
    assert build_csv_export_url(url) == (
        "https://docs.google.com/spreadsheets/d/xyz999/export?format=csv&gid=0"
    )


def test_parse_invalid_sheet_url_raises() -> None:
    with pytest.raises(ValueError):
        parse_google_sheet_url("https://example.com/not-a-sheet")


def test_rows_from_dicts_resolves_columns_and_skips_invalid_urls() -> None:
    records = [
        {"Company": "Acme", "Job Title": "SWE", "Job Link": "https://acme.com/jobs/1", "Status": ""},
        {"Company": "Beta", "Job Title": "ML", "Job Link": "not-a-url", "Status": ""},
        {"Company": "Gamma", "Job Title": "DE", "Job Link": "https://gamma.io/apply", "Status": "Applied"},
    ]
    jobs = _rows_from_dicts(records, url_column="url", status_column="status")
    assert len(jobs) == 2
    assert jobs[0].row_number == 2
    assert jobs[0].company == "Acme"
    assert jobs[0].is_completed is False
    assert jobs[1].row_number == 4
    assert jobs[1].is_completed is True


def test_local_state_store_roundtrip(tmp_path: Path) -> None:
    state_file = tmp_path / "state.json"
    store = LocalStateStore(state_file)
    assert not store.is_done("https://example.com/job/1")

    store.record("https://example.com/job/1", status="applied", note="done", final_url="https://example.com/thanks")
    reloaded = LocalStateStore(state_file)
    assert reloaded.is_done("https://example.com/job/1")
    assert reloaded.get_status("https://example.com/job/1") == "applied"


def test_rows_from_table_headerless_and_offset_headers() -> None:
    headerless = [
        [""],
        ["https://jobs.example.com/a"],
        ["https://jobs.example.com/b"],
    ]
    jobs, header_row, headers = _rows_from_table(headerless, "url", "status")
    assert header_row is None
    assert headers == []
    assert [(j.row_number, j.url) for j in jobs] == [
        (2, "https://jobs.example.com/a"),
        (3, "https://jobs.example.com/b"),
    ]

    offset = [
        ["My Job Tracker"],
        ["Company", "Link", "Status"],
        ["Acme", "https://jobs.example.com/c", ""],
    ]
    jobs2, header_row2, _ = _rows_from_table(offset, "url", "status")
    assert header_row2 == 2
    assert len(jobs2) == 1
    assert jobs2[0].row_number == 3
    assert jobs2[0].company == "Acme"
    assert jobs2[0].url == "https://jobs.example.com/c"
