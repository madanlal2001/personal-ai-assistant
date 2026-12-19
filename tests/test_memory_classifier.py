"""
Regression tests for V1.2's deterministic memory classifier
(app/memory/classifier.py). Covers Phase I items 1, 5, 7, 9 (via
conflict-policy-relevant classification), 10, 11, plus V1.2.1's
adversarial-test items 1-5 (ASSISTANT_IDENTITY, "friend name" without
an apostrophe, and compound-clause splitting).
"""

from app.memory.classifier import classify_memory, classify_memory_facts


def test_explicit_name_statement_classified_as_user_identity():
    result = classify_memory("My name is Arjun.")
    assert result.memory_type == "USER_IDENTITY"
    assert result.structured_data == {
        "subject": "user", "attribute": "name", "value": "Arjun", "confidence": "high",
    }
    assert result.category_label == "identity"


def test_full_name_and_call_me_variants_also_classified_as_identity():
    for fact in ["My full name is Arjun Kumar.", "You can call me Arjun.", "I am called Arjun."]:
        result = classify_memory(fact)
        assert result.memory_type == "USER_IDENTITY", fact
        assert result.structured_data["attribute"] == "name"


def test_relationship_statement_subject_first():
    # "Priya is my friend." -> relationship(user, Priya, friend)
    result = classify_memory("Priya is my friend.")
    assert result.memory_type == "RELATIONSHIP"
    assert result.structured_data == {
        "subject": "Priya", "relationship": "friend", "relationship_to": "user", "confidence": "high",
    }
    assert result.category_label == "relationship"


def test_relationship_statement_attribute_first():
    result = classify_memory("My friend is Priya.")
    assert result.memory_type == "RELATIONSHIP"
    assert result.structured_data["subject"] == "Priya"
    assert result.structured_data["relationship"] == "friend"


def test_unrelated_mention_does_not_infer_relationship():
    # Phase C's critical distinction: no explicit "is my <relationship>"
    # statement means no RELATIONSHIP is created, ever.
    result = classify_memory("Priya called me yesterday.")
    assert result.memory_type != "RELATIONSHIP"
    assert result.structured_data is None


def test_generic_user_attribute_statement():
    result = classify_memory("My favorite color is teal.")
    assert result.memory_type == "USER_ATTRIBUTE"
    assert result.structured_data == {
        "subject": "user", "attribute": "favorite color", "value": "teal", "confidence": "high",
    }


def test_conflicting_identity_facts_are_each_classified_independently():
    # The classifier itself has no notion of "conflict" -- that's
    # get_latest_user_identity's job (newest wins, see
    # test_memory_store.py). Confirms each statement classifies cleanly
    # on its own regardless of what was said before.
    first = classify_memory("My name is Arjun.")
    second = classify_memory("My name is Rahul.")
    assert first.structured_data["value"] == "Arjun"
    assert second.structured_data["value"] == "Rahul"
    assert first.memory_type == second.memory_type == "USER_IDENTITY"


def test_non_personal_statement_classified_as_unknown():
    result = classify_memory("The sky is blue.")
    assert result.memory_type == "UNKNOWN"
    assert result.structured_data is None
    assert result.category_label == "other"


def test_personal_but_unstructured_statement_classified_as_general_personal_fact():
    result = classify_memory("I had cereal for breakfast.")
    assert result.memory_type == "GENERAL_PERSONAL_FACT"
    assert result.structured_data is None


# -- V1.2.1 adversarial test: ASSISTANT_IDENTITY, "friend name", compound --


def test_your_name_is_classified_as_assistant_identity_not_user():
    # Item 2: "Your name is X." -> ASSISTANT_IDENTITY(X), NEVER
    # USER_IDENTITY. This is the core adversarial-test requirement.
    result = classify_memory("Your name is X.")
    assert result.memory_type == "ASSISTANT_IDENTITY"
    assert result.structured_data == {
        "subject": "assistant", "attribute": "name", "value": "X", "confidence": "high",
    }
    assert result.category_label == "assistant_identity"


def test_my_friend_is_z_classified_as_relationship():
    # Item 3.
    result = classify_memory("My friend is Z.")
    assert result.memory_type == "RELATIONSHIP"
    assert result.structured_data["subject"] == "Z"
    assert result.structured_data["relationship"] == "friend"


def test_z_is_my_friend_classified_as_relationship():
    # Item 4.
    result = classify_memory("Z is my friend.")
    assert result.memory_type == "RELATIONSHIP"
    assert result.structured_data["subject"] == "Z"
    assert result.structured_data["relationship"] == "friend"


def test_my_friend_name_is_z_without_apostrophe_classified_as_relationship():
    # The actual reported bug: "my friend name is Z" (no apostrophe) is
    # just as natural as "my friend's name is Z" but the original
    # pattern only captured the compound phrase "friend name" as a
    # single attribute string, which isn't in the relationship
    # vocabulary as a compound -- see extract_relationship_word.
    result = classify_memory("my friend name is Z")
    assert result.memory_type == "RELATIONSHIP"
    assert result.structured_data["subject"] == "Z"
    assert result.structured_data["relationship"] == "friend"


def test_my_friends_name_is_z_with_apostrophe_classified_as_relationship():
    result = classify_memory("my friend's name is Z")
    assert result.memory_type == "RELATIONSHIP"
    assert result.structured_data["subject"] == "Z"
    assert result.structured_data["relationship"] == "friend"


def test_your_name_never_produces_user_identity_or_relationship():
    # Explicit negative per the required semantics: "your name is X"
    # must never be interpreted as the user's identity.
    result = classify_memory("your name is X")
    assert result.memory_type != "USER_IDENTITY"
    assert result.memory_type != "RELATIONSHIP"


def test_compound_adversarial_input_splits_into_three_structured_facts():
    # Item 5: the exact failing input from the live adversarial test.
    facts = classify_memory_facts("your name is X, my name is Y, my friend name is Z.")
    assert len(facts) == 3

    by_type = {f.classified.memory_type: f for f in facts}
    assert set(by_type) == {"ASSISTANT_IDENTITY", "USER_IDENTITY", "RELATIONSHIP"}

    assert by_type["ASSISTANT_IDENTITY"].classified.structured_data["value"] == "X"
    assert by_type["ASSISTANT_IDENTITY"].content == "your name is X"

    assert by_type["USER_IDENTITY"].classified.structured_data["value"] == "Y"
    assert by_type["USER_IDENTITY"].content == "my name is Y"

    assert by_type["RELATIONSHIP"].classified.structured_data["subject"] == "Z"
    assert by_type["RELATIONSHIP"].classified.structured_data["relationship"] == "friend"
    assert by_type["RELATIONSHIP"].content == "my friend name is Z"


def test_single_clause_input_unaffected_by_clause_splitting():
    # A plain, non-compound fact still produces exactly one classified
    # fact, identical to calling classify_memory directly.
    facts = classify_memory_facts("My name is Arjun.")
    assert len(facts) == 1
    assert facts[0].classified.memory_type == "USER_IDENTITY"
    assert facts[0].content == "My name is Arjun"


def test_classifier_never_produces_inferred_or_system_generated_type():
    # Provenance guarantee (Phase E/11): the classifier only ever
    # confirms structure in what the user explicitly wrote -- it has no
    # code path that fabricates a fact or marks anything as machine-
    # inferred. This is what "an inferred fact cannot be presented as
    # explicit" actually reduces to here: there IS no inferred type.
    facts = [
        "My name is Arjun.", "Priya is my friend.", "My favorite color is teal.",
        "Priya called me yesterday.", "The sky is blue.", "I had cereal for breakfast.",
    ]
    for fact in facts:
        result = classify_memory(fact)
        assert result.memory_type in {
            "USER_IDENTITY", "USER_ATTRIBUTE", "PERSON_ENTITY", "RELATIONSHIP",
            "GENERAL_PERSONAL_FACT", "UNKNOWN",
        }
