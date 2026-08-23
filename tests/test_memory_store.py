import pytest

from app.memory.sqlite_store import SQLiteMemoryStore


@pytest.fixture
def store(tmp_path):
    s = SQLiteMemoryStore(tmp_path / "test.db")
    yield s
    s.close()


# -- conversation memory --------------------------------------------------


def test_create_session(store):
    session = store.create_session()
    assert session.id
    assert session.created_at
    assert session.updated_at


def test_get_session_returns_none_for_unknown(store):
    assert store.get_session("does-not-exist") is None


def test_get_session_returns_created_session(store):
    created = store.create_session()
    fetched = store.get_session(created.id)
    assert fetched == created


def test_save_and_retrieve_message(store):
    session = store.create_session()
    store.add_message(session.id, "user", "My name is Alex.")

    messages = store.get_recent_messages(session.id, limit=10)

    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].content == "My name is Alex."


def test_messages_persist_across_separate_calls(tmp_path):
    db_path = tmp_path / "test.db"
    store1 = SQLiteMemoryStore(db_path)
    session = store1.create_session()
    store1.add_message(session.id, "user", "hello")
    store1.close()

    store2 = SQLiteMemoryStore(db_path)  # simulates a fresh process/CLI restart
    messages = store2.get_recent_messages(session.id, limit=10)
    store2.close()

    assert len(messages) == 1
    assert messages[0].content == "hello"


def test_recent_messages_respects_limit_and_order(store):
    session = store.create_session()
    for i in range(20):
        store.add_message(session.id, "user", f"message {i}")

    messages = store.get_recent_messages(session.id, limit=5)

    assert len(messages) == 5
    # Most recent 5, in chronological order.
    assert [m.content for m in messages] == [f"message {i}" for i in range(15, 20)]


def test_session_isolation(store):
    session_a = store.create_session()
    session_b = store.create_session()
    store.add_message(session_a.id, "user", "secret for A")
    store.add_message(session_b.id, "user", "secret for B")

    messages_a = store.get_recent_messages(session_a.id, limit=10)
    messages_b = store.get_recent_messages(session_b.id, limit=10)

    assert [m.content for m in messages_a] == ["secret for A"]
    assert [m.content for m in messages_b] == ["secret for B"]


# -- long-term memory -------------------------------------------------------


def test_store_and_list_memory(store):
    record = store.store_memory("prefers concise answers", "preference", "cli_explicit")

    memories = store.list_memories()

    assert len(memories) == 1
    assert memories[0].id == record.id
    assert memories[0].content == "prefers concise answers"
    assert memories[0].category == "preference"
    assert memories[0].source == "cli_explicit"


def test_list_memories_filters_by_category(store):
    store.store_memory("likes concise answers", "preference", "cli_explicit")
    store.store_memory("project is refrigerant screening", "project", "cli_explicit")

    preferences = store.list_memories(category="preference")

    assert len(preferences) == 1
    assert preferences[0].category == "preference"


def test_retrieve_memories_matches_keywords(store):
    store.store_memory("main project is computational refrigerant screening", "project", "cli_explicit")
    store.store_memory("likes concise answers", "preference", "cli_explicit")

    results = store.retrieve_memories("What is my primary research project?", limit=5)

    assert len(results) == 1
    assert "refrigerant" in results[0].content


def test_retrieve_memories_returns_empty_when_no_match(store):
    store.store_memory("likes concise answers", "preference", "cli_explicit")

    results = store.retrieve_memories("what is the capital of France", limit=5)

    assert results == []


def test_delete_memory(store):
    record = store.store_memory("temporary fact", "other", "cli_explicit")

    deleted = store.delete_memory(record.id)

    assert deleted is True
    assert store.list_memories() == []


def test_delete_memory_returns_false_for_unknown_id(store):
    assert store.delete_memory(99999) is False


# -- failed write does not leave a dangling transaction --------------------


def test_failed_write_does_not_block_subsequent_writes(store):
    # add_message references a session_id that was never created via
    # create_session() -- violates the FK to sessions(id) and must raise.
    with pytest.raises(Exception):
        store.add_message("session-that-does-not-exist", "user", "hello")

    # If the failed statement above left a dangling open transaction, this
    # next write would fail with "database is locked" even though it has
    # nothing to do with the first call. It must succeed.
    session = store.create_session()
    assert store.get_session(session.id) is not None


# -- broad personal-memory queries (pre-GitHub hardening pass, issue 1) ------


def test_broad_query_retrieves_stored_memory_with_no_keyword_overlap(store):
    # "My name is Madan." shares literally zero words with "What do you
    # know about me?" -- this is the exact scenario that failed in manual
    # testing: pure keyword-overlap scoring returns nothing here no matter
    # what's stored.
    store.store_memory("My name is Madan.", "identity", "cli_explicit")

    results = store.retrieve_memories("what do you know about me?", limit=5)

    assert len(results) == 1
    assert "Madan" in results[0].content


def test_broad_query_retrieves_multiple_memories_bounded_by_limit(store):
    store.store_memory("My name is Madan.", "identity", "cli_explicit")
    store.store_memory("My research project is computational refrigerant screening.", "project", "cli_explicit")
    store.store_memory("I prefer concise answers.", "preference", "cli_explicit")

    results = store.retrieve_memories("what do you know about me?", limit=2)

    assert len(results) == 2  # bounded by limit, not all 3


def test_broad_query_variants_all_trigger_recency_fallback(store):
    store.store_memory("My name is Madan.", "identity", "cli_explicit")

    for query in [
        "What do you know about me?",
        "what do you remember about me?",
        "tell me about me",
        "what have I told you about myself?",
        "do you know anything about me?",
    ]:
        results = store.retrieve_memories(query, limit=5)
        assert len(results) == 1, f"query {query!r} did not retrieve the stored memory"


def test_ordinary_query_still_uses_keyword_overlap_not_recency_fallback(store):
    # Confirms the fix is narrowly scoped -- normal keyword-matched
    # queries are completely unaffected.
    store.store_memory("My favorite color is teal.", "preference", "cli_explicit")
    store.store_memory("I had cereal for breakfast.", "other", "cli_explicit")

    results = store.retrieve_memories("What is my favorite color?", limit=5)

    assert len(results) == 1
    assert "teal" in results[0].content


def test_broad_query_with_no_memories_stored_returns_empty(store):
    results = store.retrieve_memories("what do you know about me?", limit=5)
    assert results == []


# -- stopword exclusion in keyword-overlap scoring (V1.1) --------------------


def test_stopword_only_overlap_does_not_match(store):
    # Documented false positive (docs/architecture.md Known limitations):
    # "my"/"is" alone caused an unrelated memory to match. Query and
    # stored content here share only stopwords ("is", "my"), no real
    # topic word.
    store.store_memory("This is my personal project note.", "other", "cli_explicit")

    results = store.retrieve_memories("What is my favorite color?", limit=5)

    assert results == []


def test_genuine_keyword_overlap_still_matches_with_stopwords_present(store):
    store.store_memory("My favorite color is teal.", "preference", "cli_explicit")
    store.store_memory("This is my personal project note.", "other", "cli_explicit")

    results = store.retrieve_memories("What is my favorite color?", limit=5)

    assert len(results) == 1
    assert "teal" in results[0].content


def test_query_of_only_stopwords_returns_empty(store):
    store.store_memory("My favorite color is teal.", "preference", "cli_explicit")

    results = store.retrieve_memories("what is it", limit=5)

    assert results == []


# -- structured lookups (V1.2) -----------------------------------------------


def test_get_latest_user_identity_returns_none_when_nothing_stored(store):
    assert store.get_latest_user_identity() is None


def test_get_latest_user_identity_returns_stored_identity(store):
    store.store_memory(
        "My name is Madan.", "identity", "cli_explicit",
        memory_type="USER_IDENTITY",
        structured_data={"subject": "user", "attribute": "name", "value": "Madan", "confidence": "high"},
    )
    identity = store.get_latest_user_identity()
    assert identity is not None
    assert identity.structured_data["value"] == "Madan"


def test_get_latest_user_identity_conflict_policy_newest_wins(store):
    # Item 9: contradictory explicit identity facts -- deterministic
    # policy is "newest explicit fact wins," no vector similarity, no
    # silent averaging.
    store.store_memory(
        "My name is Madan.", "identity", "cli_explicit",
        memory_type="USER_IDENTITY",
        structured_data={"subject": "user", "attribute": "name", "value": "Madan", "confidence": "high"},
    )
    store.store_memory(
        "My name is Rahul.", "identity", "cli_explicit",
        memory_type="USER_IDENTITY",
        structured_data={"subject": "user", "attribute": "name", "value": "Rahul", "confidence": "high"},
    )
    identity = store.get_latest_user_identity()
    assert identity.structured_data["value"] == "Rahul"


def test_get_latest_user_identity_ignores_unclassified_memories(store):
    # A legacy (pre-V1.2) or unclassified memory containing "name" as
    # plain text must not be mistaken for a structured identity fact.
    store.store_memory("My name is mentioned somewhere in my notes.", "other", "cli_explicit")
    assert store.get_latest_user_identity() is None


def test_find_relationships_empty_when_none_stored(store):
    assert store.find_relationships(entity_name="Rahil") == []
    assert store.find_relationships(relationship="friend") == []


def test_find_relationships_by_entity_name(store):
    store.store_memory(
        "Rahil is my friend.", "relationship", "cli_explicit",
        memory_type="RELATIONSHIP",
        structured_data={"subject": "Rahil", "relationship": "friend", "relationship_to": "user", "confidence": "high"},
    )
    results = store.find_relationships(entity_name="rahil")  # case-insensitive
    assert len(results) == 1
    assert results[0].structured_data["relationship"] == "friend"


def test_find_relationships_by_role(store):
    store.store_memory(
        "Rahil is my friend.", "relationship", "cli_explicit",
        memory_type="RELATIONSHIP",
        structured_data={"subject": "Rahil", "relationship": "friend", "relationship_to": "user", "confidence": "high"},
    )
    results = store.find_relationships(relationship="FRIEND")  # case-insensitive
    assert len(results) == 1
    assert results[0].structured_data["subject"] == "Rahil"


def test_find_relationships_does_not_match_unrelated_mention(store):
    # Item 7 at the storage layer: a plain mention (no RELATIONSHIP
    # memory_type at all, since the classifier never assigns one here)
    # never satisfies a relationship lookup.
    store.store_memory("Rahil called me yesterday.", "other", "cli_explicit", memory_type="UNKNOWN")
    assert store.find_relationships(entity_name="Rahil") == []
    assert store.find_relationships(relationship="friend") == []


def test_migration_adds_columns_to_pre_v12_database(tmp_path):
    # Simulates a real V1.0/V1.1 database: old schema, no memory_type/
    # structured_data columns, one legacy row. Must open without error,
    # migrate in place, and keep the legacy row fully readable.
    import sqlite3

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE sessions (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, timestamp TEXT NOT NULL);
        CREATE TABLE memories (id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT NOT NULL,
            category TEXT NOT NULL, source TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        INSERT INTO memories (content, category, source, created_at, updated_at)
            VALUES ('My name is Madan.', 'other', 'cli_explicit', 't', 't');
        """
    )
    conn.commit()
    conn.close()

    migrated_store = SQLiteMemoryStore(db_path)
    try:
        memories = migrated_store.list_memories()
        assert len(memories) == 1
        assert memories[0].content == "My name is Madan."
        assert memories[0].memory_type is None  # legacy row -- unclassified, not an error
        assert migrated_store.get_latest_user_identity() is None  # correctly finds nothing structural

        # New writes on the migrated database work normally.
        migrated_store.store_memory(
            "My name is Madan.", "identity", "cli_explicit",
            memory_type="USER_IDENTITY",
            structured_data={"subject": "user", "attribute": "name", "value": "Madan", "confidence": "high"},
        )
        assert migrated_store.get_latest_user_identity().structured_data["value"] == "Madan"
    finally:
        migrated_store.close()
