"""Workday tenant identification and per-company credential store."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_LOCALE_RE = re.compile(r"^[a-z]{2}-[A-Z]{2}$")


def is_workday_url(url: str) -> bool:
    """Return True if the URL is hosted on a Workday domain."""
    host = (urlparse(url).hostname or "").lower()
    return (
        host.endswith(".myworkdayjobs.com")
        or host.endswith(".myworkdaysite.com")
        or host in {"myworkdayjobs.com", "myworkdaysite.com"}
    )


def extract_workday_tenant_key(url: str) -> str | None:
    """Extract a stable per-company Workday tenant key from a Workday URL.

    Examples:
        https://wd1.myworkdaysite.com/recruiting/wf/WellsFargoJobs/job/...
        -> "wd1.myworkdaysite.com/recruiting/wf/WellsFargoJobs"

        https://acme.wd5.myworkdayjobs.com/en-US/External_Careers/job/...
        -> "acme.wd5.myworkdayjobs.com/External_Careers"
    """
    if not is_workday_url(url):
        return None

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    parts = [part for part in parsed.path.split("/") if part]
    non_locale = [p for p in parts if not _LOCALE_RE.match(p)]

    if len(non_locale) >= 3 and non_locale[0].lower() == "recruiting":
        return f"{host}/recruiting/{non_locale[1]}/{non_locale[2]}"

    if non_locale:
        return f"{host}/{non_locale[0]}"

    return host


class WorkdayAccountStore:
    """Persists per-company Workday login credentials in a local JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except json.JSONDecodeError:
                self._data = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    def get(self, tenant_key: str) -> dict[str, Any] | None:
        return self._data.get(tenant_key)

    def save_account(
        self,
        tenant_key: str,
        email: str,
        password: str,
        verified: bool = True,
    ) -> None:
        existing = self._data.get(tenant_key, {})
        self._data[tenant_key] = {
            "email": email,
            "password": password,
            "created_at": existing.get("created_at") or datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "verified": verified,
        }
        self.save()
