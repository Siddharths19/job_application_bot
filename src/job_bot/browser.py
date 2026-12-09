"""Playwright browser controller for DOM inspection and form interaction."""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from playwright.async_api import Browser, BrowserContext, Frame, Page, Playwright, async_playwright
from playwright.async_api import Error as PlaywrightError
from pydantic import BaseModel, Field

from job_bot.llm import ActionType, FieldAction

# Some upload components clear the native input as soon as they attach the file.
# Prefer the associated attachment list when present and exclude neighboring fields.
FILE_NAMES_JS = r"""el => {
  const native = Array.from(el.files || [], f => f.name);
  const attachments = el.closest('[data-automation-id="attachments-FileUpload"]');
  if (attachments) {
    return Array.from(attachments.querySelectorAll('[data-automation-id="file-upload-item"]'))
      .filter(row => row.querySelector('[data-automation-id="file-upload-successful"]'))
      .map(row => row.querySelector('[data-automation-id="file-upload-item-name"]')?.textContent.trim()).filter(Boolean);
  }
  let node = el.parentElement;
  while (node && !node.matches('body, form, main, [role="main"]')) {
    if (node.querySelectorAll('input[type="file"]').length > 1) break;
    const names = Array.from(node.querySelectorAll(
      '[data-automation-id*="fileName" i], [data-automation-id*="file-name" i], [data-automation-id*="attachmentName" i], a[download]'
    )).filter(item => item.getClientRects().length).map(item =>
      (item.getAttribute('download') || item.innerText || '').trim()).filter(Boolean);
    if (names.length) return names;
    if (node.matches('fieldset, section, [data-automation-id^="formField"]')) break;
    node = node.parentElement;
  }
  return native;
}"""

EXTRACT_INTERACTIVE_JS = """
(startId) => {
  const isVisible = (el) => {
    if (!el) return false;
    const tag = el.tagName ? el.tagName.toLowerCase() : '';
    const inputType = (el.getAttribute && el.getAttribute('type') || '').toLowerCase();
    if (tag === 'input' && inputType === 'file') return true;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') {
      return false;
    }
    if (tag === 'input' && (inputType === 'radio' || inputType === 'checkbox')) {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) return true;
      const lbl = el.closest('label') || (el.id ? document.querySelector(`label[for="${CSS.escape(el.id)}"]`) : null) || el.parentElement;
      if (lbl) {
        const lRect = lbl.getBoundingClientRect();
        return lRect.width > 0 && lRect.height > 0;
      }
      return false;
    }
    if (parseFloat(style.opacity) === 0) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };

  const labelText = (label) => {
    const copy = label.cloneNode(true);
    copy.querySelectorAll('select, textarea, input, button, [role="listbox"]').forEach(node => node.remove());
    return copy.textContent.trim();
  };

  const getOptionText = (el) => {
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl && labelText(lbl)) return labelText(lbl);
    }
    const parentLabel = el.closest('label');
    if (parentLabel && labelText(parentLabel)) return labelText(parentLabel);
    return (el.getAttribute('aria-label') || el.getAttribute('value') || '').trim();
  };

  const getLabel = (el) => {
    const tag = el.tagName ? el.tagName.toLowerCase() : '';
    const inputType = (el.getAttribute && el.getAttribute('type') || '').toLowerCase();
    const role = (el.getAttribute && el.getAttribute('role') || '').toLowerCase();
    if (inputType === 'radio' || inputType === 'checkbox' || role === 'radio' || role === 'checkbox') {
      const optText = getOptionText(el);
      const group = el.closest('fieldset, [role="radiogroup"], [role="group"], [data-automation-id*="formField"]');
      if (group) {
        const heading = group.querySelector('legend, [data-automation-id="fieldLabel"], label, .label, [class*="label"]');
        const qText = heading ? heading.innerText.replace(/\\s+/g, ' ').trim() : '';
        if (qText && optText && qText.toLowerCase() !== optText.toLowerCase()) {
          return `${qText} -> ${optText}`;
        }
      }
      if (optText) return optText;
    }
    if (el.getAttribute('aria-label')) return el.getAttribute('aria-label').trim();
    const labelledBy = el.getAttribute('aria-labelledby');
    if (labelledBy) {
      const text = labelledBy.split(/\\s+/).map(id => document.getElementById(id)?.innerText || '').join(' ').trim();
      if (text) return text;
    }
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl && labelText(lbl)) return labelText(lbl);
    }
    const parentLabel = el.closest('label');
    if (parentLabel && labelText(parentLabel)) return labelText(parentLabel);
    const container = el.closest('.field, .form-group, .form-field, [class*="field"], [class*="question"], fieldset');
    if (container) {
      const heading = container.querySelector('label, legend, .label, [class*="label"]');
      if (heading && heading.innerText.trim()) return heading.innerText.trim();
    }
    return (el.getAttribute('placeholder') || el.getAttribute('name') || '').trim();
  };

  // Keep enclosing headings so repeated Add buttons and row fields are distinguishable.
  const sectionFor = (el) => {
    const headings = [];
    for (let node = el; node && node !== document.body; node = node.parentElement) {
      const parent = node.parentElement;
      if (!parent) break;
      const named = document.getElementById(parent.getAttribute('aria-labelledby'))?.innerText;
      let sibling = node.previousElementSibling;
      while (sibling && !sibling.matches('legend,h1,h2,h3,h4,h5,h6,[role="heading"]')) {
        sibling = sibling.previousElementSibling;
      }
      for (const text of [sibling?.innerText, named]) {
        if (text?.trim() && !/^current value is /i.test(text.trim()) && !headings.includes(text.trim())) headings.push(text.trim());
      }
      if (headings.length >= 3) break;
    }
    return headings.reverse().join(' / ');
  };

  const selector = [
    'input:not([type="hidden"])',
    'textarea',
    'select',
    'button',
    'a[href]',
    '[contenteditable="true"]',
    '[role="button"]',
    '[role="combobox"]',
    '[role="checkbox"]',
    '[role="radio"]'
  ].join(', ');

  for (const prev of document.querySelectorAll('[data-job-bot-id]')) {
    prev.removeAttribute('data-job-bot-id');
  }

  const modals = Array.from(document.querySelectorAll('dialog[open], [role="dialog"], [aria-modal="true"], [data-automation-id="wd-popup-glass"]')).filter(isVisible);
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

    // Skip Workday top error-banner jump links so the LLM doesn't mistake them for form fields
    if (tag === 'button' && (/^error\\s*[-–:]/i.test(text) || el.closest('[data-automation-id*="errorBanner"], [data-automation-id*="errorList"]'))) {
      continue;
    }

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
      options = Array.from(el.options).map(o => o.text.trim()).filter(Boolean);
    }

    const ownedList = document.getElementById(el.getAttribute('aria-controls'));
    if (ownedList && isVisible(ownedList) && el.getAttribute('aria-haspopup') === 'listbox') {
      options = Array.from(ownedList.querySelectorAll('[role="option"]'))
        .filter(isVisible).map(option => option.textContent.trim()).filter(Boolean);
    }
    const widgetId = el.getAttribute('data-uxi-multiselect-id');
    if (widgetId && el.getAttribute('data-uxi-widget-type') === 'selectinput') {
      const nodes = document.querySelectorAll(
        `[data-uxi-multiselect-id="${CSS.escape(widgetId)}"] [data-automation-id="promptOption"]`
      );
      options = Array.from(new Set(Array.from(nodes)
        .filter(n => isVisible(n) && !n.closest('[data-automation-id="selectedItemList"]'))
        .map(n => n.textContent.trim()).filter(Boolean))).slice(0, 80);
    }

    let currentValue = '';
    if (tag === 'select') {
      currentValue = el.options[el.selectedIndex]?.text || '';
    } else if (tag === 'button' && el.getAttribute('aria-haspopup')) {
      const btnText = text.trim();
      currentValue = /^select\\s*one$/i.test(btnText) ? '' : btnText;
    } else if (inputType === 'file') {
      currentValue = (__FILE_NAMES__)(el).join(', ');
    } else {
      currentValue = el.isContentEditable ? el.innerText : (el.value || '');
      if (el.getAttribute('data-uxi-widget-type') === 'selectinput' || role === 'combobox') {
        const container = el.closest('[data-automation-id="multiSelectContainer"], [data-uxi-widget-type="multiselect"], [class*="multiSelect"], .css-14lkp70, [data-automation-id*="formField"]') || el.parentElement;
        if (container) {
          const pills = Array.from(container.querySelectorAll('[data-automation-id="selectedItem"], [data-automation-id="multiSelectSelectedItem"], [data-uxi-widget-type="multiselectitem"]'))
            .map(p => (p.innerText || '').trim())
            .filter(Boolean);
          if (pills.length || el.getAttribute('data-uxi-widget-type') === 'selectinput') currentValue = pills.join(', ');
        }
      }
    }

    elements.push({
      element_id: id,
      tag,
      input_type: inputType,
      role: el.getAttribute('role') || '',
      label: getLabel(el).slice(0, 800),
      html_id: el.id || '',
      name: (el.getAttribute('name') || '').slice(0, 80),
      required: Boolean(el.required || el.getAttribute('aria-required') === 'true'
        || (el.getAttribute('aria-haspopup') === 'listbox' && /\\brequired$/i.test(el.getAttribute('aria-label') || ''))),
      current_value: inputType === 'password' ? '' : currentValue,
      section: sectionFor(el),
      widget_type: el.getAttribute('data-uxi-widget-type') || el.getAttribute('aria-haspopup') || '',
      autocomplete: el.getAttribute('autocomplete') || '',
      invalid: el.getAttribute('aria-invalid') === 'true' || el.validity?.valid === false,
      validation_message: el.validationMessage || document.getElementById(el.getAttribute('aria-errormessage'))?.innerText || '',
      empty: tag === 'select' ? !el.value : !currentValue,
      checked: ['checkbox', 'radio'].includes(inputType) ? Boolean(el.checked)
        : ['checkbox', 'radio'].includes(role) ? el.getAttribute('aria-checked') === 'true' : null,
      options,
      text: inputType === 'password' ? '' : text
    });


  }

  const bodyText = ((root === document ? document.body : root)?.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 4000);
  const hasCaptcha = Boolean(
    document.querySelector('iframe[src*="recaptcha"], iframe[src*="hcaptcha"], iframe[src*="turnstile"], .g-recaptcha, .h-captcha, .cf-turnstile')
  );

  return { elements, nextId, bodyText, hasCaptcha, modal: root !== document };
}
""".replace("__FILE_NAMES__", FILE_NAMES_JS)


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
    html_id: str = ""
    frame_url: str = ""
    section: str = ""
    autocomplete: str = ""
    invalid: bool = False
    validation_message: str = ""
    empty: bool = False
    widget_type: str = ""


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


def option_key(value: str) -> str:
    """Compare option labels across case and diacritic differences."""
    return "".join(
        ch for ch in unicodedata.normalize("NFD", value.strip().casefold())
        if not unicodedata.combining(ch)
    )


@dataclass(frozen=True)
class ActionResult:
    intended: str
    observed: str
    verified: bool
    reason: str = ""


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
        self._fields: dict[int, DOMElement] = {}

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
        modals = self.page.locator('dialog[open], [role="dialog"], [aria-modal="true"], [data-automation-id="wd-popup-glass"]')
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
        self._fields.clear()

        all_elements: list[DOMElement] = []
        body_parts: list[str] = []
        has_captcha = False
        next_id = 1

        modal_frames: set[Frame] = set()
        excluded_frames: set[Frame] = set()
        for frame in self.page.frames:
            try:
                parent = frame.parent_frame
                if parent in excluded_frames:
                    excluded_frames.add(frame)
                    continue
                if parent is not None:
                    owner = await frame.frame_element()
                    if not await owner.is_visible() or (parent in modal_frames and not await owner.evaluate(
                        """el => Boolean(el.closest('dialog[open], [role="dialog"], [aria-modal="true"], [data-automation-id="wd-popup-glass"]'))"""
                    )):
                        excluded_frames.add(frame)
                        continue
                result = await frame.evaluate(EXTRACT_INTERACTIVE_JS, next_id)
            except PlaywrightError:
                if not frame.is_detached():
                    raise
                continue

            if result.get("modal"):
                modal_frames.add(frame)
            next_id = result.get("nextId", next_id)
            if result.get("hasCaptcha"):
                has_captcha = True
            if result.get("bodyText"):
                body_parts.append(result["bodyText"])

            for raw_el in result.get("elements", []):
                el = DOMElement(**raw_el, frame_url=frame.url)
                self._element_frames[el.element_id] = frame
                self._fields[el.element_id] = el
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

    async def _field_locator(self, field: DOMElement, frame: Frame):
        """Re-resolve a remounted field within the original frame and question."""
        locator = frame.locator(f'[data-job-bot-id="{field.element_id}"]')
        if self._fields.get(field.element_id) is field and await locator.count() == 1:
            return locator
        if field.html_id:
            locator = frame.locator(f'{field.tag}[id={json.dumps(field.html_id)}]')
            if await locator.count() == 1:
                return locator
        snapshot = await self.capture_snapshot()
        matches = [item for item in snapshot.elements
                   if self._element_frames[item.element_id] == frame
                   and (item.tag, item.input_type, item.label, item.section, item.name)
                   == (field.tag, field.input_type, field.label, field.section, field.name)]
        if field.input_type == "file" and len(matches) == 1:
            # Workday's resume parser replaces its anonymous native upload input.
            return self._locator_for(matches[0].element_id)
        if not (field.label or field.name) or len(matches) != 1:
            raise ValueError("Could not uniquely identify the remounted field")
        return self._locator_for(matches[0].element_id)

    async def _scroll_center(self, locator: Any) -> None:
        """Scroll element to viewport center so sticky headers/footers do not cover it."""
        try:
            await locator.evaluate(
                "el => el.scrollIntoView({ block: 'center', inline: 'nearest' })"
            )
            await asyncio.sleep(0.15)
        except Exception:
            try:
                await locator.scroll_into_view_if_needed(timeout=2_500)
            except Exception:
                pass

    async def _pick_menu_item(
        self, locator: Any, frame: Frame, value: str, *, intermediate: bool = False
    ) -> None:
        """Select an exact option in the field's frame and read the committed value."""
        owned = await locator.get_attribute("aria-controls") or await locator.get_attribute(
            "aria-owns"
        )
        widget_id = await locator.get_attribute("data-uxi-multiselect-id")
        scope = frame
        if owned:
            scope = frame.locator(", ".join(f"[id={json.dumps(i)}]" for i in owned.split()))
        elif not widget_id and await frame.locator('[role="listbox"]:visible').count() > 1:
            raise ValueError("Multiple open menus and no associated popup")
        options = scope.locator(
            '[role="option"]:visible, [role="menuitem"]:visible, '
            '[data-automation-id="promptOption"]:visible, [data-automation-id="menuItem"]:visible, '
            '[data-automation-id="promptLeafNode"]:visible, [data-uxi-widget-type="selectinputlistitem"]:visible'
        )
        target = re.compile(r"^\s*" + re.escape(value.strip()) + r"\s*$", re.IGNORECASE)
        if widget_id:
            options = frame.locator(
                f'[data-uxi-multiselect-id={json.dumps(widget_id)}] [data-automation-id="promptOption"]:visible'
            ).locator('xpath=self::*[not(ancestor::*[@data-automation-id="selectedItemList"])]')
        # Workday numbers proficiency levels in some language menus. Resolve the
        # actual option after the popup renders, including on the first snapshot.
        label = (await locator.get_attribute("aria-label") or "").casefold()
        proficiency = re.match(r"^(reading|speaking|writing)\b", label)
        if proficiency:
            target = re.compile(r"^\s*(?:\d+\s*[-–:]\s*)?" + re.escape(value.strip()) + r"\s*$", re.I)
        matches = options.filter(has_text=target)
        if not await matches.count():
            labels = await options.all_text_contents()
            alternatives = [label for label in labels if option_key(label) == option_key(value)]
            if len(alternatives) == 1:
                matches = options.filter(has_text=re.compile("^" + re.escape(alternatives[0]) + "$"))

        if not await matches.count() and await locator.evaluate(
            "el => el.tagName === 'INPUT' && !el.readOnly"
        ):
            await locator.fill(value)
            if (await locator.get_attribute("enterkeyhint") == "search"
                    and await locator.get_attribute("data-uxi-widget-type") == "selectinput"):
                # Workday can commit a unique search result on Enter and immediately
                # remove its menu. The selected chip is the readback in that case.
                container = locator.locator('xpath=ancestor::*[@data-automation-id="multiSelectContainer"][1]')
                chip = container.locator('[data-automation-id="selectedItem"]:visible').filter(has_text=target)
                ready = matches if intermediate else matches.or_(chip)
                await locator.press("Enter")
                await ready.first.wait_for(state="visible", timeout=4_000)
                if not intermediate and await chip.count():
                    return
        await matches.first.wait_for(state="visible", timeout=3_000)
        if await matches.count() != 1:
            raise ValueError("Multiple matching options")
        await matches.click(timeout=4_000)
        if intermediate:
            await matches.first.wait_for(state="hidden", timeout=2_000)

    async def _select_custom_widget(self, locator: Any, frame: Frame, value: str) -> list[str]:
        # A Workday prompt can use an explicit parent > leaf path.
        workday_prompt = await locator.get_attribute("data-uxi-widget-type") == "selectinput"
        path = value.split(" > ") if workday_prompt else [value]
        if workday_prompt:
            container = locator.locator('xpath=ancestor::*[@data-automation-id="multiSelectContainer"][1]')
            # A preselected chip can completely cover the single-value search input.
            # Replace it only for an explicitly resolved hierarchy.
            if len(path) > 1 and await container.count():
                selected = container.locator('[data-automation-id="selectedItem"]')
                if await selected.count() == 1:
                    if (await selected.inner_text()).strip().casefold() == path[-1].casefold():
                        return [path[-1]]
                    remove = container.locator('[data-automation-id="DELETE_charm"]')
                    if await remove.count() == 1:
                        await remove.click(timeout=4_000)
        if await locator.get_attribute("aria-expanded") != "true":
            if (workday_prompt and await locator.get_attribute("enterkeyhint") == "search"
                    and await container.locator('[data-automation-id="selectedItem"]').count()):
                # Selected chips can cover a Workday search input. Keyboard focus
                # also preserves results that are already open after replanning.
                await locator.focus(timeout=4_000)
            else:
                await locator.click(timeout=4_000)
        for index, item in enumerate(path):
            await self._pick_menu_item(locator, frame, item, intermediate=index + 1 < len(path))
        await self._wait_for_settle()
        return await locator.evaluate("""el => {
          const owner = el.closest('[data-automation-id="multiSelectContainer"], [data-automation-id*="formField"], [data-uxi-widget-type="multiselect"]') || el.parentElement;
          const chips = owner.querySelectorAll('[data-automation-id="selectedItem"], [data-automation-id="multiSelectSelectedItem"], [data-uxi-widget-type="multiselectitem"]');
          if (chips.length) return Array.from(chips, c => c.innerText.trim());
          if (el.getAttribute('aria-expanded') === 'true' || el.getAttribute('data-uxi-widget-type') === 'selectinput') return [];
          return [el.tagName === 'BUTTON' ? el.innerText.trim() : el.value || el.innerText || ''];
        }""")

    async def execute_action(
        self,
        action: FieldAction,
        resume_path: Path | None = None,
        cover_letter_path: Path | None = None,
    ) -> ActionResult:
        value = action.value
        if action.element_id not in self._element_frames:
            return ActionResult(value, "", False, "Field is absent from the current snapshot")
        frame = self._element_frames[action.element_id]
        field_info = self._fields[action.element_id]
        try:
            locator = await self._field_locator(field_info, frame)
            if field_info.tag in {"a", "button"} or field_info.input_type in {"submit", "button"}:
                upload = action.action in {ActionType.UPLOAD_RESUME, ActionType.UPLOAD_COVER_LETTER}
                upload_control = re.search(
                    r"upload|attach|browse|choose file",
                    field_info.text + " " + field_info.label,
                    re.IGNORECASE,
                )
                if not (
                    (upload and upload_control)
                    or (
                        action.action == ActionType.SELECT
                        and (field_info.widget_type or field_info.role == "combobox")
                    )
                ):
                    raise ValueError("Target is not a recognized field widget")
            if action.action in {ActionType.UPLOAD_RESUME, ActionType.UPLOAD_COVER_LETTER}:
                path = (
                    resume_path if action.action == ActionType.UPLOAD_RESUME else cover_letter_path
                )
                if path is None or not path.is_file():
                    return ActionResult(value, "", False, "Configured upload file is missing")
                value = path.name
                if field_info.input_type == "file" and path.name in await locator.evaluate(FILE_NAMES_JS):
                    return ActionResult(value, value, True)
                resume_parser = '[data-automation-id="resumeUpload"]'
                parser_upload = await locator.evaluate(
                    "(el, selector) => Boolean(el.closest(selector))", resume_parser
                ) and await frame.locator(resume_parser).count() == 1
                if await locator.evaluate("el => el.type === 'file'"):
                    await locator.set_input_files(str(path), timeout=5_000)
                    field = locator
                else:
                    async with self.page.expect_file_chooser(timeout=5_000) as event:
                        await locator.click(timeout=5_000)
                    chooser = await event.value
                    await chooser.set_files(str(path))
                    field = chooser.element
                await self._wait_for_settle()
                if parser_upload:
                    # The autofill step removes the input while parsing. Verify the
                    # filename and success indicator together on the replacement row.
                    row = frame.locator(resume_parser).locator('[data-automation-id="file-upload-item"]').filter(
                        has=frame.locator('[data-automation-id="file-upload-item-name"]').filter(
                            has_text=re.compile(r"^\s*" + re.escape(value) + r"\s*$")
                        )
                    )
                    await row.locator('[data-automation-id="file-upload-successful"]').wait_for(
                        state="attached", timeout=30_000
                    )
                    return ActionResult(value, value, True)
                if field_info.input_type == "file":
                    field = await self._field_locator(field_info, frame)
                if field_info.input_type == "file" and await field.evaluate(
                    """el => Boolean(el.closest('[data-automation-id="attachments-FileUpload"]'))"""
                ):
                    await frame.wait_for_function(
                        "(args) => {const el = document.querySelector(args.selector); "
                        f"return el && ({FILE_NAMES_JS})(el).includes(args.name);}}",
                        arg={"selector": f'[data-job-bot-id="{field_info.element_id}"]',
                             "name": value}, timeout=30_000,
                    )
                values = await field.evaluate(FILE_NAMES_JS)
            elif action.action == ActionType.CHECK:
                await locator.check(timeout=4_000)
                value = "checked"
                values = ["checked" if await locator.is_checked() else "unchecked"]
            elif action.action in {ActionType.FILL, ActionType.SELECT}:
                tag = await locator.evaluate("el => el.tagName.toLowerCase()")
                if tag == "select":
                    labels = await locator.locator("option").all_text_contents()
                    matches = [
                        label
                        for label in labels
                        if option_key(label) == option_key(value)
                    ]
                    if len(matches) != 1:
                        raise ValueError("No unique matching select option")
                    await locator.select_option(label=matches[0], timeout=4_000)
                    values = await locator.locator("option:checked").all_text_contents()
                elif (
                    action.action == ActionType.SELECT
                    or await locator.get_attribute("role") == "combobox"
                    or await locator.get_attribute("data-uxi-widget-type") == "selectinput"
                ):
                    values = await self._select_custom_widget(locator, frame, value)
                else:
                    await locator.fill(value, timeout=4_000)
                    locator = await self._field_locator(field_info, frame)
                    await locator.blur(timeout=4_000)
                    locator = await self._field_locator(field_info, frame)
                    values = [
                        await locator.evaluate(
                            "el => el.isContentEditable ? el.innerText : el.value"
                        )
                    ]
            else:
                raise ValueError("Expected a field interaction")
            if action.action in {ActionType.SELECT, ActionType.CHECK} or field_info.role == "combobox":
                await self._wait_for_settle()
            if field_info.widget_type == "selectinput" and " > " in value:
                value = value.split(" > ")[-1]
            if action.action == ActionType.FILL and tag in {"input", "textarea"}:
                verified = value in values
                if not verified and field_info.label.casefold() in {"month", "day"}:
                    # Segmented Workday dates display 01 while the DOM stores 1.
                    verified = bool(re.fullmatch(r"0[1-9]", value)) and value[1:] in values
            elif action.action == ActionType.SELECT:
                verified = any(option_key(item) == option_key(value) for item in values)
                if not verified and re.match(r"^(reading|speaking|writing)\b", field_info.label, re.I):
                    verified = any(option_key(re.sub(r"^\d+\s*[-–:]\s*", "", item)) == option_key(value)
                                   for item in values)
            else:
                verified = value in values
            return ActionResult(
                value, ", ".join(values), verified, "" if verified else "Value mismatch"
            )
        except (PlaywrightError, ValueError, OSError) as exc:
            return ActionResult(value, "", False, str(exc).splitlines()[0])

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
        await self._scroll_center(locator)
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
