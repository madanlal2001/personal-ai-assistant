"""
Deterministic classification of explicit personal-memory facts into a
lightweight semantic type, attached as structured metadata
(MemoryRecord.memory_type / .structured_data) alongside the existing
free-text content. Never another LLM call, never embeddings -- narrow
regex pattern matching only, the same design precedent as
app/status.py and Agent's "Remember that ..." trigger.

Only ever applied to memories written through the two live, explicit
entry points (CLI `/memory add`, the "Remember that ..." trigger) --
never retroactively to existing rows, and never to the evaluation
harness's benchmark-setup writes (scripts/run_evaluation.py calls
store_memory directly with its own category), so V1.1's evaluation
comparability is untouched.

Deliberately conservative, per V1.2's core principle (identity/
relationship facts are resolved deterministically, or not at all --
never guessed): "Priya is my friend." is RELATIONSHIP because it
explicitly states one; "Priya called me yesterday." is NOT, because no
relationship was stated -- inferring one from an unrelated mention is
exactly the failure this project's identity-confusion fixes exist to
prevent. When nothing matches confidently, the memory is stored as
before (memory_type=None), completely unaffected by this module.

V1.2.1 (adversarial live test): fixes three distinct gaps found by a
single compound input, "your name is X, my name is Y, my friend name
is Z.":

1. **No ASSISTANT_IDENTITY.** "your name is X" fell all the way through
   to UNKNOWN -- safe (it never contaminated USER_IDENTITY), but the
   assistant's own name, an explicit thing the user just stated, wasn't
   captured as structure at all. Added as its own type, subject=
   "assistant", completely separate storage/resolution path from
   USER_IDENTITY -- "your name is X" must never be read as the user's
   name, and now it structurally can't be, because it's a different
   memory_type entirely, not a value inside the same one.
2. **"my friend name is Z" (no apostrophe) didn't match RELATIONSHIP.**
   _MY_ATTRIBUTE_IS_VALUE captured the whole phrase "friend name" as
   the attribute, which isn't in the relationship vocabulary as a
   compound string -- see extract_relationship_word, which now strips
   a trailing "'s name" / " name" / "'s" before checking.
3. **Compound sentences weren't split.** Every pattern above is
   anchored to match the WHOLE input (^...$) -- a three-clause,
   comma-joined sentence never matched anything and was stored as one
   unclassifiable blob. classify_memory_facts() splits on commas/
   semicolons and classifies each clause independently (the smallest
   deterministic option -- see its docstring for the accepted tradeoff),
   producing multiple structured MemoryRecords from one /memory add.
   classify_memory() itself is unchanged and still classifies a single
   clause exactly as before; existing callers/tests using it directly
   are unaffected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Closed, explicit vocabulary -- a relationship is only recognized when
# one of these words is used, never inferred from context. Extending
# this list is safe and additive; it does not change how anything not
# in the list is handled (falls through to GENERAL_PERSONAL_FACT/UNKNOWN
# exactly as before this module existed).
_RELATIONSHIP_WORDS = frozenset({
    "friend", "colleague", "classmate", "coworker", "co-worker",
    "brother", "sister", "sibling", "mother", "mom", "father", "dad",
    "wife", "husband", "spouse", "partner", "boyfriend", "girlfriend",
    "fiance", "fiancee", "boss", "manager", "employee", "neighbor",
    "cousin", "roommate", "son", "daughter", "aunt", "uncle", "nephew",
    "niece", "grandmother", "grandfather", "teacher", "mentor", "doctor",
})

# Suffixes stripped, in order, when checking whether a captured "my ___
# is" attribute phrase is actually a relationship word wearing a
# "whose name" shape -- "friend's name"/"friend name" both mean the
# same relationship word "friend". Checked after an exact-match
# shortcut, so a bare "friend" never pays this cost.
_RELATIONSHIP_NAME_SUFFIXES = ("'s name", " name", "'s")


def extract_relationship_word(attribute: str) -> str | None:
    normalized = attribute.strip().lower()
    if normalized in _RELATIONSHIP_WORDS:
        return normalized
    for suffix in _RELATIONSHIP_NAME_SUFFIXES:
        if normalized.endswith(suffix):
            candidate = normalized[: -len(suffix)].strip()
            if candidate in _RELATIONSHIP_WORDS:
                return candidate
    return None


_IDENTITY_NAME_PATTERNS = (
    re.compile(r"^my name is (.+)$", re.IGNORECASE),
    re.compile(r"^my full name is (.+)$", re.IGNORECASE),
    re.compile(r"^you can call me (.+)$", re.IGNORECASE),
    re.compile(r"^i am called (.+)$", re.IGNORECASE),
    re.compile(r"^i'?m called (.+)$", re.IGNORECASE),
)

# "your name is X" -- the ASSISTANT's identity, explicitly never the
# user's. Kept as a completely separate pattern/type from
# _IDENTITY_NAME_PATTERNS above, not a branch of it, specifically so
# there is no shared code path where a "your ..." statement could ever
# be written into USER_IDENTITY.
_ASSISTANT_NAME_PATTERNS = (
    re.compile(r"^your name is (.+)$", re.IGNORECASE),
    re.compile(r"^your full name is (.+)$", re.IGNORECASE),
    re.compile(r"^you can be called (.+)$", re.IGNORECASE),
    re.compile(r"^i(?:'ll| will) call you (.+)$", re.IGNORECASE),
)

# "Priya is my friend." -- subject-first relationship statement. Subject
# must look like a proper noun (capitalized) so this doesn't collide
# with ordinary "X is my Y" attribute statements below.
_SUBJECT_IS_MY_RELATIONSHIP = re.compile(
    r"^([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*) is my (\w+)$"
)

# "My friend is Priya." / "My friend's name is Priya." / "My friend
# name is Priya." -- attribute-first. Apostrophes are allowed in the
# captured phrase (needed for "friend's") -- see extract_relationship_word
# for how "friend's name"/"friend name" both resolve to "friend". If the
# extracted word isn't a relationship word, this is a generic
# USER_ATTRIBUTE ("my favorite color is teal").
_MY_ATTRIBUTE_IS_VALUE = re.compile(r"^my ([\w\s']+?) is (.+)$", re.IGNORECASE)

_PERSONAL_STATEMENT_PREFIX = re.compile(r"^(i|i'm|i am|my)\b", re.IGNORECASE)

# Compound-clause splitting (see module docstring, point 3). Deliberately
# narrow: only commas and semicolons, never " and ", since splitting on
# "and" would break single facts that legitimately contain it ("my
# favorite foods are pizza and pasta"). Known, accepted tradeoff in the
# other direction: a single fact that legitimately contains a comma
# ("My address is 123 Main St, Springfield.") gets split into two
# clauses too, one of which likely won't classify as anything
# structured -- see classify_memory_facts' docstring.
_CLAUSE_SPLIT_PATTERN = re.compile(r"\s*[,;]\s*")


@dataclass
class ClassifiedMemory:
    memory_type: str
    structured_data: dict[str, Any] | None
    # Backward-compatible free-text label for the existing `category`
    # column / `/memory list` display -- deliberately short and
    # human-readable, not the same string as memory_type.
    category_label: str


@dataclass
class ClassifiedFact:
    # The exact clause this classification applies to -- NOT the full
    # original input when the input was compound, since each clause
    # becomes its own MemoryRecord with its own content.
    content: str
    classified: ClassifiedMemory


def classify_memory(fact: str) -> ClassifiedMemory:
    """Classify a single clause. Unchanged from V1.2 -- compound-input
    handling lives in classify_memory_facts, which calls this once per
    clause; existing single-clause callers/tests are unaffected."""
    fact = fact.strip()
    if fact.endswith("."):
        fact = fact[:-1].strip()
    if not fact:
        return ClassifiedMemory("UNKNOWN", None, "other")

    for pattern in _IDENTITY_NAME_PATTERNS:
        m = pattern.match(fact)
        if m:
            value = m.group(1).strip().rstrip(".")
            if value:
                return ClassifiedMemory(
                    "USER_IDENTITY",
                    {"subject": "user", "attribute": "name", "value": value, "confidence": "high"},
                    "identity",
                )

    for pattern in _ASSISTANT_NAME_PATTERNS:
        m = pattern.match(fact)
        if m:
            value = m.group(1).strip().rstrip(".")
            if value:
                return ClassifiedMemory(
                    "ASSISTANT_IDENTITY",
                    {"subject": "assistant", "attribute": "name", "value": value, "confidence": "high"},
                    "assistant_identity",
                )

    m = _SUBJECT_IS_MY_RELATIONSHIP.match(fact)
    if m:
        subject, relationship = m.group(1).strip(), m.group(2).lower().strip()
        if relationship in _RELATIONSHIP_WORDS:
            return ClassifiedMemory(
                "RELATIONSHIP",
                {"subject": subject, "relationship": relationship, "relationship_to": "user", "confidence": "high"},
                "relationship",
            )

    m = _MY_ATTRIBUTE_IS_VALUE.match(fact)
    if m:
        raw_attribute, value = m.group(1).strip(), m.group(2).strip()
        relationship_word = extract_relationship_word(raw_attribute)
        if relationship_word:
            return ClassifiedMemory(
                "RELATIONSHIP",
                {"subject": value, "relationship": relationship_word, "relationship_to": "user", "confidence": "high"},
                "relationship",
            )
        attribute = raw_attribute.lower()
        if attribute and value:
            return ClassifiedMemory(
                "USER_ATTRIBUTE",
                {"subject": "user", "attribute": attribute, "value": value, "confidence": "high"},
                "attribute",
            )

    if _PERSONAL_STATEMENT_PREFIX.match(fact):
        # Explicitly about the user ("I ...", "My ..."), but not a shape
        # we can confidently structure -- e.g. "I had cereal for
        # breakfast." Kept as an explicit personal fact, not UNKNOWN,
        # but with no structured_data to avoid inventing structure the
        # evidence doesn't support (Phase C's "insufficient evidence"
        # principle).
        return ClassifiedMemory("GENERAL_PERSONAL_FACT", None, "other")

    # Doesn't center on the user grammatically (e.g. "Priya called me
    # yesterday.") -- no relationship stated, so none is inferred; left
    # fully unclassified, identical to pre-V1.2 behavior.
    return ClassifiedMemory("UNKNOWN", None, "other")


def split_into_clauses(text: str) -> list[str]:
    """Split a compound explicit statement into individually-
    classifiable clauses on commas/semicolons. A single-clause input
    (no comma/semicolon) returns a one-item list unchanged."""
    text = text.strip()
    if text.endswith("."):
        text = text[:-1].strip()
    if not text:
        return []
    return [p.strip() for p in _CLAUSE_SPLIT_PATTERN.split(text) if p.strip()]


def classify_memory_facts(fact: str) -> list[ClassifiedFact]:
    """Split `fact` into clauses and classify each one independently,
    so a single compound /memory add (or "Remember that ...") can
    produce multiple structured MemoryRecords instead of one
    unclassifiable blob -- e.g. "your name is X, my name is Y, my
    friend name is Z." becomes three separate facts: ASSISTANT_IDENTITY,
    USER_IDENTITY, and RELATIONSHIP.

    Always returns at least one item (a single-clause input is a
    one-item list, functionally identical to calling classify_memory
    directly). Callers should store one MemoryRecord per item, using
    `.content` for that record's text and `.classified` for its type/
    structured_data.

    Known tradeoff (accepted, not hidden -- see module docstring): a
    single fact that legitimately contains a comma gets split into
    multiple records too, one of which likely classifies as UNKNOWN.
    This is the cost of the smallest deterministic fix for compound
    identity/relationship statements; storing the original sentence
    unsplit as a fallback would silently reintroduce the exact bug this
    exists to fix.
    """
    clauses = split_into_clauses(fact)
    if not clauses:
        return [ClassifiedFact(fact, classify_memory(fact))]
    return [ClassifiedFact(clause, classify_memory(clause)) for clause in clauses]
