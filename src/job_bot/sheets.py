"""Google Sheets reader/writer and local application state tracking."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from pydantic import BaseModel, Field

SHEET_ID_PATTERN = re.compile(r"/spreadsheets/d/([a-zA-Z0-9-_]+)")
DONE_STATUSES = {"applied", "submitted", "skipped", "done", "submission_unconfirmed"}


class JobRow(BaseModel):
    """Represents one job posting row from Google Sheets."""

    row_number: int
    url: str
    company: str = ""
    title: str = ""
    status: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_completed(self) -> bool:
        normalized = self.status.strip().lower()
        return normalized in DONE_STATUSES or normalized.startswith("applied")


def parse_google_sheet_url(sheet_url: str) -> tuple[str, str | None]:
    """Extract (spreadsheet_id, gid) from a Google Sheets URL."""
    match = SHEET_ID_PATTERN.search(sheet_url)
    if not match:
        raise ValueError(f"Could not extract spreadsheet ID from URL: {sheet_url}")
    sheet_id = match.group(1)

    parsed = urlparse(sheet_url)
    gid: str | None = None

    query_params = parse_qs(parsed.query)
    if "gid" in query_params and query_params["gid"]:
        gid = query_params["gid"][0]
    elif parsed.fragment:
        frag_params = parse_qs(parsed.fragment)
        if "gid" in frag_params and frag_params["gid"]:
            gid = frag_params["gid"][0]

    return sheet_id, gid


def build_csv_export_url(sheet_url: str) -> str:
    """Convert a Google Sheets sharing/edit URL into its CSV export URL."""
    sheet_id, gid = parse_google_sheet_url(sheet_url)
    export_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"
    if gid is not None:
        export_url += f"&gid={gid}"
    return export_url


def _find_column(headers: list[str], preferred: str, fallbacks: tuple[str, ...]) -> str | None:
    lower_map = {h.strip().lower(): h for h in headers if h is not None}
    if preferred.strip().lower() in lower_map:
        return lower_map[preferred.strip().lower()]
    for candidate in fallbacks:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


URL_COLUMN_FALLBACKS = (
    "url",
    "link",
    "job_url",
    "job_link",
    "job link",
    "posting_url",
    "job posting",
    "application link",
    "application_link",
)
STATUS_COLUMN_FALLBACKS = ("status", "state")
COMPANY_COLUMN_FALLBACKS = ("company", "organization", "employer")
TITLE_COLUMN_FALLBACKS = ("title", "role", "position", "job_title", "job title")


def _rows_from_table(
    rows: list[list[str]],
    url_column: str,
    status_column: str,
) -> tuple[list[JobRow], int | None, list[str]]:
    """Parse a 2D sheet grid, supporting headers on any top row or headerless URL lists."""
    if not rows:
        return [], None, []

    # 1. Look for a header row in the first 5 non-empty rows
    header_idx: int | None = None
    headers: list[str] = []
    for idx, row in enumerate(rows[:5]):
        if _find_column(row, url_column, URL_COLUMN_FALLBACKS):
            header_idx = idx
            headers = [cell.strip() for cell in row]
            break

    if header_idx is not None:
        url_col = _find_column(headers, url_column, URL_COLUMN_FALLBACKS)
        status_col = _find_column(headers, status_column, STATUS_COLUMN_FALLBACKS)
        company_col = _find_column(headers, "company", COMPANY_COLUMN_FALLBACKS)
        title_col = _find_column(headers, "title", TITLE_COLUMN_FALLBACKS)

        url_i = headers.index(url_col) if url_col else -1
        status_i = headers.index(status_col) if status_col else -1
        company_i = headers.index(company_col) if company_col else -1
        title_i = headers.index(title_col) if title_col else -1

        jobs: list[JobRow] = []
        for row_num, row in enumerate(rows[header_idx + 1 :], start=header_idx + 2):
            raw_url = row[url_i].strip() if 0 <= url_i < len(row) else ""
            if not raw_url.startswith(("http://", "https://")):
                continue
            raw_dict = {
                headers[i]: (row[i] if i < len(row) else "")
                for i in range(len(headers))
                if headers[i]
            }
            jobs.append(
                JobRow(
                    row_number=row_num,
                    url=raw_url,
                    company=row[company_i].strip() if 0 <= company_i < len(row) else "",
                    title=row[title_i].strip() if 0 <= title_i < len(row) else "",
                    status=row[status_i].strip() if 0 <= status_i < len(row) else "",
                    raw=raw_dict,
                )
            )
        return jobs, header_idx + 1, headers

    # 2. Fallback: headerless sheet — scan each row for the first http(s) URL cell
    jobs = []
    for row_num, row in enumerate(rows, start=1):
        for col_idx, cell in enumerate(row):
            val = cell.strip()
            if val.startswith(("http://", "https://")):
                jobs.append(JobRow(row_number=row_num, url=val, raw={"col": col_idx + 1}))
                break

    if not jobs:
        first_non_empty = next((r for r in rows if any(c.strip() for c in r)), [])
        raise ValueError(
            f"Could not find URL column '{url_column}' or any http(s) job links in sheet. "
            f"First row values: {first_non_empty}"
        )
    return jobs, None, []


def _rows_from_dicts(
    records: list[dict[str, Any]],
    url_column: str,
    status_column: str,
) -> list[JobRow]:
    if not records:
        return []
    headers = list(records[0].keys())
    resolved_url_col = _find_column(headers, url_column, URL_COLUMN_FALLBACKS)
    if not resolved_url_col:
        raise ValueError(
            f"Could not find URL column '{url_column}' in sheet headers: {headers}"
        )

    resolved_status_col = _find_column(headers, status_column, STATUS_COLUMN_FALLBACKS)
    resolved_company_col = _find_column(headers, "company", COMPANY_COLUMN_FALLBACKS)
    resolved_title_col = _find_column(headers, "title", TITLE_COLUMN_FALLBACKS)

    jobs: list[JobRow] = []
    for idx, record in enumerate(records, start=2):  # Row 1 is header
        raw_url = str(record.get(resolved_url_col, "") or "").strip()
        if not raw_url or not raw_url.startswith(("http://", "https://")):
            continue
        jobs.append(
            JobRow(
                row_number=idx,
                url=raw_url,
                company=str(record.get(resolved_company_col, "") or "").strip()
                if resolved_company_col
                else "",
                title=str(record.get(resolved_title_col, "") or "").strip()
                if resolved_title_col
                else "",
                status=str(record.get(resolved_status_col, "") or "").strip()
                if resolved_status_col
                else "",
                raw=record,
            )
        )
    return jobs


class GoogleSheetClient:
    """Reads job links from a Google Sheet and optionally writes status back."""

    def __init__(
        self,
        sheet_url: str,
        url_column: str = "url",
        status_column: str = "status",
        service_account_file: str | None = None,
    ) -> None:
        self.sheet_url = sheet_url
        self.url_column = url_column
        self.status_column = status_column
        self.service_account_file = service_account_file or ""
        self._worksheet: Any = None
        self._headers: list[str] = []
        self._header_row: int | None = 1

    @property
    def can_write_back(self) -> bool:
        return bool(self.service_account_file and Path(self.service_account_file).exists())

    def fetch_jobs(self) -> list[JobRow]:
        """Fetch job rows using Service Account if configured, else public CSV export."""
        if self.can_write_back:
            return self._fetch_via_gspread()
        return self._fetch_via_public_csv()

    def _fetch_via_public_csv(self) -> list[JobRow]:
        export_url = build_csv_export_url(self.sheet_url)
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            resp = client.get(export_url)
            resp.raise_for_status()

        content_type = resp.headers.get("content-type", "").lower()
        if "text/html" in content_type:
            raise PermissionError(
                "Google Sheet returned an HTML login page instead of CSV. "
                "Either set sharing to 'Anyone with the link (Viewer)' or configure "
                "GOOGLE_SERVICE_ACCOUNT_FILE in .env."
            )

        rows = list(csv.reader(io.StringIO(resp.text)))
        jobs, header_row, headers = _rows_from_table(rows, self.url_column, self.status_column)
        self._header_row = header_row
        self._headers = headers
        return jobs

    def _get_worksheet(self) -> Any:
        if self._worksheet is not None:
            return self._worksheet

        import gspread

        gc = gspread.service_account(filename=self.service_account_file)
        sheet_id, gid = parse_google_sheet_url(self.sheet_url)
        spreadsheet = gc.open_by_key(sheet_id)
        if gid is not None:
            try:
                self._worksheet = spreadsheet.get_worksheet_by_id(int(gid))
            except Exception:
                self._worksheet = spreadsheet.sheet1
        else:
            self._worksheet = spreadsheet.sheet1
        return self._worksheet

    def _fetch_via_gspread(self) -> list[JobRow]:
        ws = self._get_worksheet()
        rows = ws.get_all_values()
        jobs, header_row, headers = _rows_from_table(rows, self.url_column, self.status_column)
        self._header_row = header_row
        self._headers = headers
        return jobs

    def update_row_status(self, row_number: int, status: str) -> bool:
        """Write status back to Google Sheet if a service account and header row exist."""
        if not self.can_write_back or self._header_row is None:
            return False

        ws = self._get_worksheet()
        if not self._headers:
            self._headers = ws.row_values(self._header_row)

        status_col_name = _find_column(self._headers, self.status_column, STATUS_COLUMN_FALLBACKS)
        if status_col_name is None:
            col_idx = len(self._headers) + 1
            ws.update_cell(self._header_row, col_idx, self.status_column)
            self._headers.append(self.status_column)
        else:
            col_idx = self._headers.index(status_col_name) + 1

        ws.update_cell(row_number, col_idx, status)
        return True


class LocalStateStore:
    """Persists per-URL application outcomes locally to avoid duplicate applications."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    def get_status(self, url: str) -> str | None:
        entry = self._data.get(url)
        return entry.get("status") if entry else None

    def is_done(self, url: str) -> bool:
        status = (self.get_status(url) or "").strip().lower()
        return status in DONE_STATUSES

    def record(self, url: str, status: str, note: str = "", final_url: str = "") -> None:
        self._data[url] = {
            "status": status,
            "note": note,
            "final_url": final_url,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.save()
