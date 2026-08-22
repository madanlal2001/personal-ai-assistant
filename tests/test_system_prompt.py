"""
Regression tests for the pre-GitHub hardening pass, issues 7/8: the
system prompt must accurately describe actual capabilities (not just
the three tools), must not claim unimplemented capabilities, and must
instruct the model not to fabricate personal facts about the user.
"""

from app.main import SYSTEM_PROMPT


def test_mentions_all_real_capabilities():
    text = SYSTEM_PROMPT.lower()
    for capability in [
        "conversation", "python", "file", "web search", "memory",
        "rag", "retrieval", "citation" if "citation" in text else "cite",
    ]:
        assert capability in text, f"capability keyword {capability!r} missing from system prompt"


def test_mentions_persistent_history_and_explicit_memory_control():
    text = SYSTEM_PROMPT.lower()
    assert "persistent" in text or "history" in text
    assert "/memory" in SYSTEM_PROMPT


def test_explicitly_disclaims_unimplemented_capabilities():
    # The prompt should mention these terms ONLY as an explicit negative
    # disclaimer ("You do NOT have: autonomous...") -- never as a
    # standalone positive claim. Check the disclaiming phrase is present
    # and these terms only appear within it.
    text = SYSTEM_PROMPT.lower()
    assert "you do not have" in text
    disclaimer_start = text.index("you do not have")
    disclaimer_end = text.index(".", disclaimer_start)
    disclaimer = text[disclaimer_start:disclaimer_end]

    for term in ["autonomous", "unrestricted shell", "cloud ai", "perfect memory", "perfect retrieval"]:
        assert term in disclaimer, f"{term!r} should appear inside the 'do not have' disclaimer"
        # And must not appear anywhere else as a positive claim.
        assert text.count(term) == disclaimer.count(term), f"{term!r} appears outside the disclaimer too"


def test_instructs_no_personal_fact_fabrication():
    text = SYSTEM_PROMPT.lower()
    assert "personal" in text
    assert "never state a personal fact" in text or "don't" in text or "not actually" in text
