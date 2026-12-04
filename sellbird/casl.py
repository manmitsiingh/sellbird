"""Canada's anti-spam law (CASL) for cold email.

A cold email may go out only when three things are true, whichever model
wrote it:

- the sender's mailing address and a working unsubscribe line are on it
  (Sellbird adds both when it sends; a reply of STOP is already an opt-out
  and is suppressed);
- the exact address was published by the person or their business, with the
  page and the time recorded;
- that page does not say they don't want unsolicited messages, and the
  person has a business role.

A guessed address, an import with no page, or a personal mailbox that was
never published, is not emailed. The check is deterministic: Claude, Codex
and Grok never get to waive it.
"""

from __future__ import annotations

# A street address in the docs and the setup form. Not a real place.
EXAMPLE_POSTAL_ADDRESS = "100 Example Street, Toronto, ON M5V 2T6"

# Outbox error prefix. The approval queue shows these and will not
# approve them all at once.
CASL_HOLD = "CASL: "

CONSENT_PUBLISHED = "conspicuous_publication"
NO_CONSENT_STATUS = "no_consent"
# Fields for a person whose address was published. Tests that expect a
# cold email to be written spread these onto the prospect.
PUBLISHED_FIELDS = {
    "consent_basis": CONSENT_PUBLISHED,
    "email_found_url": "https://example.com/about",
    "email_found_at": "2026-06-01T15:00:00",
}

# Consumer mail hosts. An address here was not published by a business
# unless we also saw it on a business page.
PERSONAL_DOMAINS = frozenset("""
    gmail.com googlemail.com yahoo.com yahoo.ca ymail.com hotmail.com outlook.com
    live.com live.ca icloud.com me.com mac.com aol.com proton.me protonmail.com
    gmx.com gmx.ca msn.com rogers.com bell.net sympatico.ca shaw.ca telus.net
    videotron.ca eastlink.ca
""".split())

# The page itself asking not to be solicited. A published address is not
# consent when the same page says so.
_REFUSAL_PHRASES = (
    "no unsolicited",
    "no solicitation",
    "do not solicit",
    "don't solicit",
    "not for solicitation",
    "unsolicited email",
    "unsolicited e-mail",
    "unsolicited message",
    "do not send unsolicited",
    "please do not email",
    "please don't email",
    "no cold email",
    "no sales inquiries",
    "not accepting unsolicited",
)


def is_personal_mailbox(email: str) -> bool:
    host = (email or "").strip().lower().split("@")[-1]
    if host.startswith("www."):
        host = host[4:]
    return host in PERSONAL_DOMAINS


def solicitation_refused(text: str) -> bool:
    """True when the page says it doesn't want unsolicited messages."""
    folded = (text or "").lower()
    return any(phrase in folded for phrase in _REFUSAL_PHRASES)


def _http_url(url: str) -> str:
    url = (url or "").strip()
    if url.startswith("https://") or url.startswith("http://"):
        return url[:500]
    return ""


def publication_record(
    *,
    email: str,
    url: str,
    found_at: str,
    published_exact: bool,
    refused: bool,
    title: str,
    personal_published_note: str = "personal mailbox published on a business page",
) -> dict:
    """What to store on the person. ``consent_basis`` is
    ``conspicuous_publication`` only when this exact address was on a page
    that doesn't refuse solicitation, and they have a business role.

    A personal mailbox (gmail and the like) counts only when that exact
    address was on the business page. Anything else is recorded as a note
    and is not a basis for cold email.
    """
    url = _http_url(url)
    found_at = (found_at or "").strip()[:40]
    title = (title or "").strip()
    note = ""
    basis = ""
    if not published_exact:
        note = "this address was not published; it was built or imported without a page"
    elif not url or not found_at:
        note = "the page or the time this address was found was not recorded"
    elif refused:
        note = "the page says they don't want unsolicited messages"
    elif not title:
        note = "no business role on file, so the pitch can't be tied to one"
    elif is_personal_mailbox(email):
        basis = CONSENT_PUBLISHED
        note = personal_published_note
    else:
        basis = CONSENT_PUBLISHED
    if not basis:
        url = url if published_exact else ""
        found_at = found_at if url else ""
    return {
        "consent_basis": basis,
        "email_found_url": url if basis or published_exact else "",
        "email_found_at": found_at if (basis or published_exact) and url else "",
        "consent_note": note[:300],
    }


def consent_block_reason(prospect) -> str:
    """Why this person can't be sent a cold email, or "" when they can."""
    if prospect is None:
        return "no recorded consent basis for this recipient"
    basis = (getattr(prospect, "consent_basis", "") or "").strip()
    url = _http_url(getattr(prospect, "email_found_url", "") or "")
    found_at = (getattr(prospect, "email_found_at", "") or "").strip()
    if basis == CONSENT_PUBLISHED and url and found_at:
        return ""
    note = (getattr(prospect, "consent_note", "") or "").strip()
    if is_personal_mailbox(getattr(prospect, "email", "") or "") and not url:
        return "personal address with no business page where it was published"
    if note:
        return note
    return "no recorded consent basis (the page and time this address was published are missing)"


def identification_problems(body: str, postal_address: str, opt_out_line: str) -> list[str]:
    """What's missing from a cold email that is about to be sent."""
    body = body or ""
    problems = []
    address = (postal_address or "").strip()
    line = (opt_out_line or "").strip()
    if not address:
        problems.append(
            "mailing address is not set (compliance.postal_address). "
            f"Example: {EXAMPLE_POSTAL_ADDRESS}"
        )
    elif address not in body:
        problems.append("mailing address is missing from the email")
    if not line:
        problems.append(
            "unsubscribe line is not set (compliance.opt_out_line). "
            'Example: Reply STOP to unsubscribe and I won\'t email you again.'
        )
    elif line not in body:
        problems.append("unsubscribe line is missing from the email")
    return problems


def cold_email_block(body: str, postal_address: str, opt_out_line: str, prospect) -> str:
    """Every reason a cold email must not go out, or ""."""
    reasons = identification_problems(body, postal_address, opt_out_line)
    consent = consent_block_reason(prospect)
    if consent:
        reasons.append(consent)
    return "; ".join(reasons)
