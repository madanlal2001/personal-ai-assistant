"""
Regression tests for V1.2's deterministic identity/relationship
resolver (app/memory/identity.py). Covers Phase I items 2, 3, 4, 6, 7,
8 -- the actual reported failure ("What is my friend's name?"
surfacing the user's own identity memory) and its fix.

Uses SQLiteMemoryStore directly (the real implementation, not a fake)
against a temp database, in the same style as tests/test_memory_store.py,
since the structured lookups (get_latest_user_identity,
find_relationships) are exercised through real SQL here.
"""

import pytest

from app.memory.classifier import classify_memory, classify_memory_facts
from app.memory.identity import resolve_identity_query
from app.memory.sqlite_store import SQLiteMemoryStore
from tests.fakes import FakeMemoryStore


@pytest.fixture
def store(tmp_path):
    s = SQLiteMemoryStore(tmp_path / "test.db")
    yield s
    s.close()


def remember(store, fact: str, source: str = "cli_explicit"):
    classified = classify_memory(fact)
    return store.store_memory(
        fact, classified.category_label, source,
        memory_type=classified.memory_type, structured_data=classified.structured_data,
    )


def remember_all(store, fact: str, source: str = "cli_explicit"):
    """Like remember(), but splits compound input the way the real CLI/
    Agent entry points do -- see classify_memory_facts."""
    records = []
    for clause in classify_memory_facts(fact):
        records.append(store.store_memory(
            clause.content, clause.classified.category_label, source,
            memory_type=clause.classified.memory_type, structured_data=clause.classified.structured_data,
        ))
    return records


# -- item 2/3: user identity retrieval --------------------------------------


def test_what_is_my_name_resolves_from_identity(store):
    remember(store, "My name is Madan.")
    assert resolve_identity_query("What is my name?", store) == "Your name is Madan."


def test_who_am_i_resolves_from_identity(store):
    # The concrete pre-V1.2 bug: "Who am I?" retrieved zero memories via
    # plain keyword overlap (verified during the audit). Must now
    # resolve directly.
    remember(store, "My name is Madan.")
    assert resolve_identity_query("Who am I?", store) == "Your name is Madan."


def test_no_identity_stored_returns_none_falls_through(store):
    assert resolve_identity_query("Who am I?", store) is None
    assert resolve_identity_query("What is my name?", store) is None


# -- item 4: entity disambiguation -------------------------------------------


def test_who_is_named_entity_matching_user_identity(store):
    remember(store, "My name is Madan.")
    answer = resolve_identity_query("Who is Madan?", store)
    assert answer is not None
    assert "you" in answer.lower()


# -- item 5/6: relationship storage and retrieval ----------------------------


def test_relationship_stored_and_retrieved_by_role(store):
    remember(store, "Rahil is my friend.")
    assert resolve_identity_query("What is my friend's name?", store) == "Your friend is Rahil."
    assert resolve_identity_query("Who is my friend?", store) == "Your friend is Rahil."


def test_who_is_named_entity_matching_relationship(store):
    remember(store, "Rahil is my friend.")
    answer = resolve_identity_query("Who is Rahil?", store)
    assert answer == "Rahil is your friend."


# -- item 7: no relationship inference (the actual reported bug) ------------


def test_reported_bug_friend_question_does_not_surface_user_identity(store):
    # The exact reported failure: only "My name is Madan." is stored,
    # nothing else. "What is my friend's name?" must NEVER answer
    # "Madan" here -- either a real relationship exists, or the honest
    # "I don't have that" answer, never the user's own identity.
    remember(store, "My name is Madan.")
    answer = resolve_identity_query("What is my friend's name?", store)
    assert answer is not None
    assert "madan" not in answer.lower()
    assert "don't have" in answer.lower()


def test_unrelated_mention_not_treated_as_relationship_for_retrieval(store):
    remember(store, "My name is Madan.")
    remember(store, "Rahil called me yesterday.")
    answer = resolve_identity_query("What is my friend's name?", store)
    assert answer is not None
    assert "rahil" not in answer.lower()
    assert "don't have" in answer.lower()


# -- item 8: unknown person ---------------------------------------------------


def test_who_is_unknown_person_returns_none(store):
    remember(store, "My name is Madan.")
    # Deterministic resolver must not claim to know -- it returns None
    # and lets the existing (already-correct) LLM path give the honest
    # "no information" answer, exactly as it does today.
    assert resolve_identity_query("Who is Rahil?", store) is None
    assert resolve_identity_query("Who is XYZ123?", store) is None


# -- item 9: conflicting identity facts (newest wins) ------------------------


def test_conflicting_identity_facts_newest_wins(store):
    remember(store, "My name is Madan.")
    remember(store, "My name is Rahul.")
    assert resolve_identity_query("What is my name?", store) == "Your name is Rahul."
    assert resolve_identity_query("Who am I?", store) == "Your name is Rahul."


# -- item 10: provenance ------------------------------------------------------


def test_identity_memory_preserves_explicit_source(store):
    record = remember(store, "My name is Madan.")
    assert record.source == "cli_explicit"
    assert record.memory_type == "USER_IDENTITY"


# -- unaffected queries fall through cleanly ---------------------------------


def test_ordinary_question_not_intercepted(store):
    remember(store, "My name is Madan.")
    assert resolve_identity_query("What is the capital of France?", store) is None


# -- V1.2.1 adversarial test: X/Y/Z compound scenario ------------------------


def test_adversarial_compound_input_resolves_all_three_facts(store):
    # Items 5-11: the exact reported failure scenario, end to end.
    remember_all(store, "your name is X, my name is Y, my friend name is Z.")

    assert resolve_identity_query("What is my name?", store) == "Your name is Y."  # item 6
    assert resolve_identity_query("What is your name?", store) == "You can call me X."  # item 7
    assert resolve_identity_query("What is my friend's name?", store) == "Your friend is Z."  # item 8
    assert resolve_identity_query("What is my friend name?", store) == "Your friend is Z."  # no apostrophe


def test_who_is_x_resolves_to_assistant_identity(store):
    # Item 9.
    remember_all(store, "your name is X, my name is Y, my friend name is Z.")
    answer = resolve_identity_query("Who is X?", store)
    assert answer is not None
    assert "me" in answer.lower()


def test_who_is_y_resolves_to_user_identity(store):
    # Item 10.
    remember_all(store, "your name is X, my name is Y, my friend name is Z.")
    answer = resolve_identity_query("Who is Y?", store)
    assert answer is not None
    assert "you" in answer.lower()


def test_who_is_z_resolves_to_friend_relationship(store):
    # Item 11.
    remember_all(store, "your name is X, my name is Y, my friend name is Z.")
    answer = resolve_identity_query("Who is Z?", store)
    assert answer == "Z is your friend."


def test_your_name_never_answers_what_is_my_name(store):
    # The core adversarial-test requirement, checked directly at the
    # resolver level: even with an ASSISTANT_IDENTITY of X stored,
    # "what is my name" must never return X.
    remember_all(store, "your name is X, my name is Y, my friend name is Z.")
    answer = resolve_identity_query("What is my name?", store)
    assert answer == "Your name is Y."
    assert "X" not in answer


def test_legacy_unclassified_identity_does_not_override_newer_structured_identity(store):
    # Item 12: a legacy/unstructured "My name is Madan." (memory_type=
    # None, as if written before V1.2 or never classified) must not
    # interfere with -- and must not be preferred over -- a newer,
    # properly structured USER_IDENTITY.
    store.store_memory("My name is Madan.", "other", "cli_explicit")  # legacy, no memory_type
    remember(store, "My name is Y.")  # newer, structured

    assert resolve_identity_query("What is my name?", store) == "Your name is Y."


def test_unknown_person_in_adversarial_scenario_remains_unknown(store):
    # Item 13.
    remember_all(store, "your name is X, my name is Y, my friend name is Z.")
    assert resolve_identity_query("Who is W?", store) is None


def test_friend_question_never_surfaces_assistant_or_user_identity_as_the_friend(store):
    # Direct guard against the exact reported confusion: with all three
    # facts stored, a friend-name question must return Z -- never X
    # (assistant) or Y (user).
    remember_all(store, "your name is X, my name is Y, my friend name is Z.")
    answer = resolve_identity_query("What is my friend's name?", store)
    # Exact equality is the real assertion -- "X"/"Y" substring checks
    # would be unreliable here since "Your" legitimately contains "Y".
    assert answer == "Your friend is Z."


def test_space_before_question_mark_and_name_of_phrasing():
    # Exact phrasings from a real session that fell through to the model,
    # which then gave the wrong friend's name.
    store = FakeMemoryStore()
    store.store_memory("my friend name is Z", "relationship", "test", memory_type="RELATIONSHIP",
                       structured_data={"subject": "Z", "relationship": "friend"})
    for question in ("who is my friend ?", "what is name of my friend ?", "what is the name of my friend?",
                     "what is my friend name ?"):
        assert resolve_identity_query(question, store) == "Your friend is Z."
