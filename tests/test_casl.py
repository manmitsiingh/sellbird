"""CASL: a cold email needs a mailing address, an unsubscribe line, and a
published address. The check does not depend on which model wrote the draft."""

import logging

import pytest

from sellbird.agents.writer import Writer
from sellbird.casl import (
    CASL_HOLD, CONSENT_PUBLISHED, EXAMPLE_POSTAL_ADDRESS, NO_CONSENT_STATUS,
    PUBLISHED_FIELDS, cold_email_block, is_personal_mailbox, publication_record,
    solicitation_refused,
)
from sellbird.config import ComplianceConfig
from sellbird.models.prospect import Prospect
from tests.test_outbox_native import FakeProvider, seed_prospect, state  # noqa: F401
from tests.test_compliance_footer import _approved, _now_iso, _sender
from tests.test_writer_retry import CONFIG, FakeBrain, GOOD


def _person(**kw):
    base = dict(first_name="Jane", last_name="Doe", title="Broker", company="Acme",
                email="jane@acme.example", email_status="verified", **PUBLISHED_FIELDS)
    base.update(kw)
    return Prospect(**base)


def test_a_published_business_address_is_consent():
    record = publication_record(
        email="jane@acme.example", url="https://acme.example/team",
        found_at="2026-06-01T15:00:00", published_exact=True, refused=False, title="Broker")
    assert record["consent_basis"] == CONSENT_PUBLISHED
    assert record["email_found_url"] == "https://acme.example/team"
    assert record["email_found_at"] == "2026-06-01T15:00:00"


def test_a_guess_and_a_personal_mailbox_and_a_refusal_are_not_consent():
    guess = publication_record(
        email="jane@acme.example", url="", found_at="", published_exact=False,
        refused=False, title="Broker")
    assert guess["consent_basis"] == ""
    assert "not published" in guess["consent_note"]

    personal = publication_record(
        email="jane@gmail.com", url="", found_at="2026-06-01T15:00:00",
        published_exact=False, refused=False, title="Broker")
    assert personal["consent_basis"] == ""

    on_the_site = publication_record(
        email="jane@gmail.com", url="https://acme.example/team",
        found_at="2026-06-01T15:00:00", published_exact=True, refused=False, title="Broker")
    assert on_the_site["consent_basis"] == CONSENT_PUBLISHED
    assert "personal mailbox" in on_the_site["consent_note"]

    refused = publication_record(
        email="jane@acme.example", url="https://acme.example/contact",
        found_at="2026-06-01T15:00:00", published_exact=True, refused=True, title="Broker")
    assert refused["consent_basis"] == ""
    assert solicitation_refused("Please, no unsolicited email.")
    assert is_personal_mailbox("a@gmail.com")
    assert not is_personal_mailbox("a@acme.example")


def test_the_send_check_does_not_ask_a_model():
    body = "A short note.\n\n" + EXAMPLE_POSTAL_ADDRESS + "\n" + ComplianceConfig().opt_out_line
    assert cold_email_block(body, EXAMPLE_POSTAL_ADDRESS, ComplianceConfig().opt_out_line,
                            _person()) == ""
    missing = cold_email_block(
        "A short note.\n\n" + ComplianceConfig().opt_out_line,
        "", ComplianceConfig().opt_out_line, _person())
    assert "mailing address" in missing
    assert "unsubscribe line is missing" not in missing
    no_line = cold_email_block(
        "A short note.\n\n" + EXAMPLE_POSTAL_ADDRESS, EXAMPLE_POSTAL_ADDRESS, "", _person())
    assert "unsubscribe" in no_line
    no_consent = cold_email_block(
        body, EXAMPLE_POSTAL_ADDRESS, ComplianceConfig().opt_out_line,
        _person(consent_basis="", email_found_url="", email_found_at=""))
    assert "no recorded consent" in no_consent or "missing" in no_consent


@pytest.mark.asyncio
async def test_a_recipient_with_no_published_address_is_not_sent(state):
    pid = await seed_prospect(state, status="contacted")
    prospect = await state.get_prospect(pid)
    prospect.consent_basis = ""
    prospect.email_found_url = ""
    prospect.email_found_at = ""
    # The stored row is what the sender reads.
    await state.add_prospect(Prospect(
        id=pid, first_name="Jane", last_name="Doe", title="VP", company="Acme",
        email="jane@acme.com", email_status="verified", status="contacted"))
    # add_prospect ignores the duplicate and does not clear consent. Write it
    # the way a guessed address is stored.
    async with state._connect() as db:
        await db.execute(
            "UPDATE prospects SET consent_basis = '', email_found_url = '', "
            "email_found_at = '', consent_note = '' WHERE id = ?", (pid,))
        await db.commit()
    item_id = await _approved(state, pid)
    provider = FakeProvider()
    await _sender(state, provider)._drain_due()
    assert provider.sent == []
    item = await state.get_outbox_item(item_id)
    assert item["status"] == "pending_review"
    assert item["error"].startswith(CASL_HOLD)


@pytest.mark.asyncio
async def test_writer_does_not_draft_without_a_published_address(state, caplog):
    pid = await state.add_prospect(Prospect(
        first_name="Pat", last_name="Lee", title="Owner", company="Co",
        email="pat@co.example", email_status="verified"))
    caplog.set_level(logging.INFO, logger="sellbird.writer")
    await Writer(FakeBrain(reply=GOOD), state, CONFIG, None).run()
    assert (await state.get_prospect(pid)).status == NO_CONSENT_STATUS
    assert "not writing" in caplog.text
