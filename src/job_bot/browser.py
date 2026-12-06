"""Playwright browser controller for DOM inspection and form interaction."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, BrowserContext, Frame, Page, Playwright, async_playwright
from pydantic import BaseModel, Field

from job_bot.llm import ActionType, FieldAction

EXTRACT_INTERACTIVE_JS = """
(startId) => {
  const isVisible = (el) => {
    if (!el) return false;
    const tag = el.tagName ? el.tagName.toLowerCase() : '';
    const inputType = (el.getAttribute && el.getAttribute('type') || '').toLowerCase();
    if (tag === 'input' && inputType === 'file') return true;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };

  const getLabel = (el) => {
    if (el.getAttribute('aria-label')) return el.getAttribute('aria-label').trim();
    const labelledBy = el.getAttribute('aria-labelledby');
    if (labelledBy) {
      const text = labelledBy.split(/\\s+/).map(id => document.getElementById(id)?.innerText || '').join(' ').trim();
      if (text) return text;
    }
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl && lbl.innerText.trim()) return lbl.innerText.trim();
    }
    const parentLabel = el.closest('label');
    if (parentLabel && parentLabel.innerText.trim()) return parentLabel.innerText.trim();
    const container = el.closest('.field, .form-group, .form-field, [class*="field"], [class*="question"], fieldset');
    if (container) {
      const heading = container.querySelector('label, legend, .label, [class*="label"]');
      if (heading && heading.innerText.trim()) return heading.innerText.trim();
    }
    return (el.getAttribute('placeholder') || el.getAttribute('name') || '').trim();
  };

  const selector = [
    'input:not([type="hidden"])',
    'textarea',
    'select',
    'button',
    'a[href]',
    '[role="button"]',
    '[role="combobox"]',
    '[role="checkbox"]',
    '[role="radio"]'
  ].join(', ');

  for (const prev of document.querySelectorAll('[data-job-bot-id]')) {
    prev.removeAttribute('data-job-bot-id');
  }

  const modals = Array.from(document.querySelectorAll('[role="dialog"], [aria-modal="true"]')).filter(isVisible);
  const root = modals.length > 0 ? modals[modals.length - 1] : document;

  const elements = [];
  let nextId = startId;
  for (const el of root.querySelectorAll(selector)) {
    if (!isVisible(el)) continue;
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') continue;

    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const inputType = (el.getAttribute('type') || '').toLowerCase();
    const text = (el.innerText || el.value || '').replace(/\\s+/g, ' ').trim().slice(0, 120);

    // Skip generic nav links unless they look like action/apply/auth links or have role="button"
    if (tag === 'a' && role !== 'button') {
      const lower = text.toLowerCase();
      const interesting = /(apply|next|continue|submit|career|job|start|autofill|resume|manual|sign in|login|register|create account|upload)/.test(lower);
      if (!interesting) continue;
    }

    const id = nextId++;
    el.setAttribute('data-job-bot-id', String(id));

    let options = [];
    if (tag === 'select') {
      options = Array.from(el.options).slice(0, 40).map(o => o.text.trim()).filter(Boolean);
    }

    elements.push({
      element_id: id,
      tag,
      input_type: inputType,
      role: el.getAttribute('role') || '',
      label: getLabel(el).slice(0, 180),
      name: (el.getAttribute('name') || '').slice(0, 80),
      required: Boolean(el.required || el.getAttribute('aria-required') === 'true'),
      current_value: (tag === 'select'
        ? (el.options[el.selectedIndex]?.text || '')
        : (inputType === 'file' ? '' : (el.value || ''))).slice(0, 120),
      checked: (inputType === 'checkbox' || inputType === 'radio') ? Boolean(el.checked) : null,
      options,
      text
    });

    if (elements.length >= 120) break;
  }

  const bodyText = (document.body?.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 4000);
  const hasCaptcha = Boolean(
    document.querySelector('iframe[src*="recaptcha"], iframe[src*="hcaptcha"], iframe[src*="turnstile"], .g-recaptcha, .h-captcha, .cf-turnstile')
  );

  return { elements, nextId, bodyText, hasCaptcha };
}
"""


class DOMElement(BaseModel):
    """Interactive DOM element exposed to the LLM."""

    element_id: int
    tag: str
    input_type: str = ""
    role: str = ""
    label: str = ""
    name: str = ""
    required: bool = False
    current_value: str = ""
    checked: bool | None = None
    options: list[str] = Field(default_factory=list)
    text: str = ""
    frame_url: str = ""


class PageSnapshot(BaseModel):
    """Snapshot of the active page + accessible frames."""

    url: str
    title: str
    body_text: str
    has_captcha: bool = False
    elements: list[DOMElement] = Field(default_factory=list)

    def to_llm_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "has_captcha_detected": self.has_captcha,
            "page_text_excerpt": self.body_text,
            "interactive_elements": [
                el.model_dump(exclude={"frame_url"}, exclude_none=True) for el in self.elements
            ],
        }


class BrowserController:
    """Async Playwright wrapper for navigating and filling job forms."""

    def __init__(self, headless: bool = False, slow_mo_ms: int = 100) -> None:
        self.headless = headless
        self.slow_mo_ms = slow_mo_ms
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self.page: Page | None = None
        self._element_frames: dict[int, Frame] = {}

    async def __aenter__(self) -> BrowserController:
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(
            headless=self.headless,
            slow_mo=self.slow_mo_ms,
        )
        self._context = await self._browser.new_context(viewport={"width": 1366, "height": 900})
        self.page = await self._context.new_page()
        return self

    async def __aexit__(self, *_: Any) -> None:
        if self._context:
            await self._context.close()
        if self._browser:
            await self._browser.close()
        if self._pw:
            await self._pw.stop()

    async def navigate(self, url: str) -> None:
        assert self.page is not None
        if self._context is not None:
            for extra_page in list(self._context.pages):
                if extra_page is not self.page:
                    try:
                        await extra_page.close()
                    except Exception:
                        pass
        await self.page.goto(url, wait_until="domcontentloaded", timeout=45_000)
        await self._wait_for_settle()

    async def _first_visible_locator(self, selectors: tuple[str, ...]) -> Any | None:
        assert self.page is not None
        scope: Any = self.page
        modals = self.page.locator('[role="dialog"], [aria-modal="true"]')
        try:
            modal_count = await modals.count()
            for idx in range(modal_count - 1, -1, -1):
                candidate = modals.nth(idx)
                if await candidate.is_visible(timeout=300):
                    scope = candidate
                    break
        except Exception:
            pass

        for selector in selectors:
            locator = scope.locator(selector).first
            try:
                if await locator.is_visible(timeout=1_500):
                    return locator
            except Exception:
                continue
        return None

    async def login_naukri(self, email: str, password: str) -> bool:
        """Sign into Naukri.com using configured credentials. Returns True if logged in."""
        assert self.page is not None
        if not email or not password:
            return False

        await self.navigate("https://www.naukri.com/nlogin/login")
        if "/nlogin/login" not in self.page.url.lower():
            return True

        email_input = await self._first_visible_locator(
            (
                "#usernameField",
                'input[placeholder*="Email" i]',
                'input[placeholder*="Username" i]',
                'input[type="email"]',
            )
        )
        password_input = await self._first_visible_locator(
            (
                "#passwordField",
                'input[type="password"]',
                'input[placeholder*="Password" i]',
            )
        )
        submit_btn = await self._first_visible_locator(
            (
                'button[type="submit"]',
                'button:has-text("Login")',
            )
        )

        if not email_input or not password_input or not submit_btn:
            return False

        await email_input.fill(email, timeout=5_000)
        await password_input.fill(password, timeout=5_000)
        await submit_btn.click(timeout=10_000)

        try:
            await self.page.wait_for_url(
                lambda url: "/nlogin/login" not in url.lower(),
                timeout=10_000,
            )
        except Exception:
            pass

        await self._wait_for_settle()
        return "/nlogin/login" not in self.page.url.lower()

    async def _fill_workday_credentials(self, email: str, password: str, is_create: bool) -> bool:
        email_input = await self._first_visible_locator(
            (
                'input[data-automation-id="email"]',
                'input[type="email"]',
                'input[aria-label*="Email" i]',
            )
        )
        password_input = await self._first_visible_locator(
            (
                'input[data-automation-id="password"]',
                'input[type="password"]',
            )
        )
        if not email_input or not password_input:
            return False

        await email_input.fill(email, timeout=5_000)
        await password_input.fill(password, timeout=5_000)

        if is_create:
            verify_input = await self._first_visible_locator(
                (
                    'input[data-automation-id="verifyPassword"]',
                    'input[aria-label*="Verify" i][type="password"]',
                )
            )
            if verify_input:
                await verify_input.fill(password, timeout=5_000)

            terms_checkbox = await self._first_visible_locator(
                (
                    'input[data-automation-id="createAccountCheckbox"]',
                    'input[type="checkbox"]',
                )
            )
            if terms_checkbox:
                try:
                    if not await terms_checkbox.is_checked():
                        await terms_checkbox.check(timeout=3_000)
                except Exception:
                    await terms_checkbox.click(timeout=3_000)
        return True

    async def _submit_workday_auth(self, is_create: bool) -> bool:
        selectors = (
            (
                'button[data-automation-id="createAccountSubmitButton"]',
                'button[type="submit"]:has-text("Create Account")',
                'button:has-text("Create Account")',
            )
            if is_create
            else (
                'button[data-automation-id="signInSubmitButton"]',
                'button[type="submit"]:has-text("Sign In")',
                'button:has-text("Sign In")',
            )
        )
        submit_btn = await self._first_visible_locator(selectors)
        if not submit_btn:
            return False
        try:
            await submit_btn.click(timeout=5_000)
        except Exception:
            await submit_btn.click(force=True, timeout=5_000)
        await asyncio.sleep(1.5)
        await self._wait_for_settle()
        return True

    async def _is_workday_auth_still_visible(self) -> bool:
        return bool(
            await self._first_visible_locator(
                (
                    'input[data-automation-id="email"]',
                    'input[data-automation-id="password"]',
                )
            )
        )

    async def _ensure_workday_auth_form_visible(self) -> bool:
        """Wait for Workday's login/create-account form, clicking header Sign In if needed."""
        assert self.page is not None
        form_selectors = (
            'input[data-automation-id="email"], input[data-automation-id="password"], input[type="email"]'
        )
        try:
            await self.page.locator(form_selectors).first.wait_for(state="visible", timeout=4_000)
            return True
        except Exception:
            pass

        header_sign_in = await self._first_visible_locator(
            (
                'button[data-automation-id="utilityButtonSignIn"]',
                'button:has-text("Sign In")',
                'a:has-text("Sign In")',
            )
        )
        if header_sign_in:
            await header_sign_in.click(timeout=5_000)
            await self._wait_for_settle()
            try:
                await self.page.locator(form_selectors).first.wait_for(
                    state="visible", timeout=4_000
                )
                return True
            except Exception:
                pass
        return False

    async def authenticate_workday(
        self,
        email: str,
        password: str,
        create_if_missing: bool = False,
    ) -> str:
        """Sign into Workday or create an account.

        Returns one of: "signed_in", "created", "needs_human", "failed".
        """
        assert self.page is not None
        if not email or not password:
            return "failed"

        if not await self._ensure_workday_auth_form_visible():
            return "failed"

        if create_if_missing:
            create_link = await self._first_visible_locator(
                (
                    'button[data-automation-id="createAccountLink"]',
                    'a:has-text("Create Account")',
                    'button:has-text("Create Account")',
                )
            )
            # Only click the switch link if verifyPassword isn't already visible
            verify_visible = await self._first_visible_locator(
                ('input[data-automation-id="verifyPassword"]',)
            )
            if create_link and not verify_visible:
                await create_link.click(timeout=5_000)
                await self._wait_for_settle()

            if not await self._fill_workday_credentials(email, password, is_create=True):
                return "failed"
            if not await self._submit_workday_auth(is_create=True):
                return "failed"

            if not await self._is_workday_auth_still_visible():
                return "created"

            # If Workday redirected from Create Account to the Sign-In screen (verifyPassword gone),
            # try signing in with the newly created credentials before asking for human help.
            still_on_create = await self._first_visible_locator(
                ('input[data-automation-id="verifyPassword"]',)
            )
            if still_on_create:
                body_lower = ""
                try:
                    body_lower = (await self.page.inner_text("body")).lower()
                except Exception:
                    pass
                if not any(
                    hint in body_lower
                    for hint in ("already exists", "already registered", "already in use")
                ):
                    return "needs_human"

                # Account already exists — switch to Sign In and try with the same credentials
                sign_in_link = await self._first_visible_locator(
                    (
                        'button[data-automation-id="signInLink"]',
                        'a:has-text("Sign In")',
                        'button:has-text("Sign In")',
                    )
                )
                if sign_in_link:
                    await sign_in_link.click(timeout=5_000)
                    await self._wait_for_settle()

        # Sign In path: if currently on Create Account (verifyPassword visible), switch to Sign In first
        on_create_view = await self._first_visible_locator(
            ('input[data-automation-id="verifyPassword"]',)
        )
        if on_create_view:
            sign_in_link = await self._first_visible_locator(
                (
                    'button[data-automation-id="signInLink"]',
                    'a:has-text("Sign In")',
                    'button:has-text("Sign In")',
                )
            )
            if sign_in_link:
                await sign_in_link.click(timeout=5_000)
                await self._wait_for_settle()

        if not await self._fill_workday_credentials(email, password, is_create=False):
            return "failed"
        if not await self._submit_workday_auth(is_create=False):
            return "failed"
        return "signed_in" if not await self._is_workday_auth_still_visible() else "needs_human"

    async def _wait_for_settle(self) -> None:
        assert self.page is not None
        try:
            await self.page.wait_for_load_state("networkidle", timeout=5_000)
        except Exception:
            pass
        await asyncio.sleep(0.8)

    async def _switch_to_latest_tab_if_opened(self) -> bool:
        """Switch self.page to the newest open tab if another tab was opened."""
        if self._context is None or not self._context.pages:
            return False
        latest = self._context.pages[-1]
        if latest is not self.page:
            self.page = latest
            await self._wait_for_settle()
            return True
        return False

    async def capture_snapshot(self) -> PageSnapshot:
        """Inspect main page and accessible iframes to collect interactive elements."""
        await self._switch_to_latest_tab_if_opened()
        assert self.page is not None
        self._element_frames.clear()

        all_elements: list[DOMElement] = []
        body_parts: list[str] = []
        has_captcha = False
        next_id = 1

        for frame in self.page.frames:
            try:
                result = await frame.evaluate(EXTRACT_INTERACTIVE_JS, next_id)
            except Exception:
                continue

            next_id = result.get("nextId", next_id)
            if result.get("hasCaptcha"):
                has_captcha = True
            if result.get("bodyText"):
                body_parts.append(result["bodyText"])

            for raw_el in result.get("elements", []):
                el = DOMElement(**raw_el, frame_url=frame.url)
                self._element_frames[el.element_id] = frame
                all_elements.append(el)

        title = ""
        try:
            title = await self.page.title()
        except Exception:
            pass

        return PageSnapshot(
            url=self.page.url,
            title=title,
            body_text="\n---\n".join(body_parts)[:5000],
            has_captcha=has_captcha,
            elements=all_elements,
        )

    def _locator_for(self, element_id: int):
        frame = self._element_frames.get(element_id) or self.page
        assert frame is not None
        return frame.locator(f'[data-job-bot-id="{element_id}"]').first

    async def execute_action(
        self,
        action: FieldAction,
        resume_path: Path | None = None,
        cover_letter_path: Path | None = None,
    ) -> str:
        """Execute a single planned browser action and return a short log string."""
        if action.action in {ActionType.WAIT, ActionType.DONE, ActionType.NEEDS_HUMAN}:
            if action.action == ActionType.WAIT:
                await asyncio.sleep(2.0)
            return f"{action.action}: {action.reason or action.value}"

        if action.element_id is None:
            return f"skipped {action.action}: missing element_id"

        locator = self._locator_for(action.element_id)
        await locator.scroll_into_view_if_needed(timeout=5_000)

        if action.action == ActionType.FILL:
            await locator.click(timeout=5_000)
            await locator.fill(action.value, timeout=5_000)
            return f"filled [{action.element_id}] with '{action.value[:40]}'"

        if action.action == ActionType.SELECT:
            tag_name = await locator.evaluate("el => el.tagName.toLowerCase()")
            if tag_name == "select":
                try:
                    await locator.select_option(label=action.value, timeout=5_000)
                except Exception:
                    await locator.select_option(value=action.value, timeout=5_000)
            else:
                # Custom ARIA combobox / dropdown fallback
                await locator.click(timeout=5_000)
                assert self.page is not None
                await self.page.keyboard.type(action.value, delay=30)
                await asyncio.sleep(0.4)
                await self.page.keyboard.press("Enter")
            return f"selected [{action.element_id}] -> '{action.value}'"

        if action.action == ActionType.CHECK:
            try:
                await locator.check(timeout=5_000)
            except Exception:
                await locator.click(timeout=5_000)
            return f"checked [{action.element_id}]"

        if action.action in {ActionType.UPLOAD_RESUME, ActionType.UPLOAD_COVER_LETTER}:
            file_path = resume_path if action.action == ActionType.UPLOAD_RESUME else cover_letter_path
            label = "resume" if action.action == ActionType.UPLOAD_RESUME else "cover letter"
            if file_path is None or not file_path.exists():
                return f"skipped {label} upload [{action.element_id}]: file not found"
            tag_name = await locator.evaluate("el => el.tagName.toLowerCase()")
            input_type = await locator.evaluate(
                "el => (el.getAttribute('type') || '').toLowerCase()"
            )
            if tag_name == "input" and input_type == "file":
                await locator.set_input_files(str(file_path), timeout=10_000)
            else:
                assert self.page is not None
                async with self.page.expect_file_chooser(timeout=5_000) as fc_info:
                    await locator.click(timeout=5_000)
                file_chooser = await fc_info.value
                await file_chooser.set_files(str(file_path))
                await self._wait_for_settle()
            return f"uploaded {label} '{file_path.name}' to [{action.element_id}]"

        if action.action == ActionType.CLICK:
            await self._click_and_follow(locator)
            return f"clicked [{action.element_id}]"

        return f"noop [{action.element_id}]"

    async def _click_and_follow(self, locator: Any) -> None:
        """Click an element, handling potential new-tab popups."""
        assert self._context is not None
        assert self.page is not None
        await locator.click(timeout=10_000)
        await asyncio.sleep(1.0)
        if not await self._switch_to_latest_tab_if_opened():
            await self._wait_for_settle()
            await self._switch_to_latest_tab_if_opened()

    async def click_element_by_id(self, element_id: int) -> None:
        locator = self._locator_for(element_id)
        if await locator.count() == 0:
            raise LookupError(f"Element [{element_id}] is no longer present in the DOM")
        try:
            await locator.scroll_into_view_if_needed(timeout=2_500)
        except Exception:
            pass
        await self._click_and_follow(locator)

    async def highlight_element(self, element_id: int) -> None:
        locator = self._locator_for(element_id)
        try:
            await locator.scroll_into_view_if_needed(timeout=5_000)
            await locator.evaluate(
                "el => { el.style.outline = '3px solid #f59e0b'; el.style.outlineOffset = '2px'; }"
            )
        except Exception:
            pass

    async def save_screenshot(self, path: Path) -> None:
        assert self.page is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        await self.page.screenshot(path=str(path), full_page=False)
