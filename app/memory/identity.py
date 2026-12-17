"""
Deterministic resolution of identity/relationship questions from
structured memory (see app/memory/classifier.py), so the local model
never has to infer fundamental "who is this person" facts from
unstructured prose -- the confirmed root cause of V1.2's
identity-confusion fixes (reproduced directly: "What is my friend's
name?" surfaced "My name is Madan." via plain keyword overlap on
"name", with nothing telling the model that Madan is the user, not a
friend).

Same design precedent as app/status.py: narrow regex recognition,
returns None for anything it doesn't confidently resolve, and callers
fall through to the normal LLM/retrieval path unaffected. Critically,
"doesn't resolve" is NOT the same as "answers unknown" -- this module
never fabricates or asserts an unknown entity is anything in
particular; it only ever returns a definite answer when structured
memory actually contains one. The existing "I don't have information
about X" behavior for genuinely unknown entities (e.g. "Who is Rahil?"
with no Rahil memory) already works correctly today and is left
completely alone by this module -- it simply returns None and lets the
existing LLM path produce that same honest answer.

V1.2.1 (adversarial live test): adds ASSISTANT_IDENTITY resolution
("what is your name") as its own path, distinct from and never merged
with USER_IDENTITY -- see app/memory/classifier.py's module docstring
for the full root-cause writeup. Also fixes _WHAT_IS_MY_ROLE_NAME,
which required "friend's name" (apostrophe-s) and silently failed to
match the equally natural "friend name" (no apostrophe) -- the same
gap the classifier had on the storage side, now fixed the same way on
the query side (see extract_relationship_word, imported from
classifier.py so both sides agree on what counts as "the same word").
"""

from __future__ import annotations

import re

from app.memory.base import MemoryStore
from app.memory.classifier import extract_relationship_word

_NAME_QUERY_PATTERNS = (
    re.compile(r"\bwhat is my (full )?name\b", re.IGNORECASE),
    re.compile(r"\bwhat'?s my (full )?name\b", re.IGNORECASE),
    re.compile(r"\bwho am i\b", re.IGNORECASE),
)

# "what is your name" -- the ASSISTANT's identity. Deliberately a
# separate pattern set/branch from _NAME_QUERY_PATTERNS, resolved via
# get_latest_assistant_identity, never get_latest_user_identity.
_ASSISTANT_NAME_QUERY_PATTERNS = (
    re.compile(r"\bwhat is your (full )?name\b", re.IGNORECASE),
    re.compile(r"\bwhat'?s your (full )?name\b", re.IGNORECASE),
)

# "who is my friend" / "who's my colleague" -- generic relationship-role
# query, no specific name given. Captures the role word.
_WHO_IS_MY_ROLE = re.compile(r"\bwho is my (\w+)\??$", re.IGNORECASE)
_WHO_S_MY_ROLE = re.compile(r"\bwho'?s my (\w+)\??$", re.IGNORECASE)

# "what is my friend's name" / "what is my friend name" (no apostrophe,
# just as natural a phrasing) / "what's my friend's name". Captures the
# whole role phrase (letters, spaces, apostrophes) up to " name", then
# extract_relationship_word normalizes "friend's"/"friend" -> "friend".
_WHAT_IS_MY_ROLE_NAME = re.compile(r"\bwhat(?:'s| is) my ([\w\s']+?) name\??$", re.IGNORECASE)

# "what is the name of my friend" / "what is name of my friend".
_WHAT_IS_NAME_OF_MY_ROLE = re.compile(r"\bwhat(?:'s| is) (?:the )?name of my ([\w\s-]+)$", re.IGNORECASE)

# "who is Madan?" -- a specific, capitalized name. Requiring the NAME
# (not "who"/"is") to be capitalized is what keeps this from colliding
# with "who is my friend" (lowercase "my"), without a more fragile
# negative-lookahead. Only the leading "who is" is case-insensitive --
# the captured group's own [A-Z] requirement stays case-sensitive by
# design, so re.IGNORECASE (which would also loosen that) is applied
# manually per-alternative instead of on the whole pattern.
_WHO_IS_NAMED_ENTITY = re.compile(r"\b[Ww]ho is ([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*)\??$")


def resolve_identity_query(text: str, memory_store: MemoryStore) -> str | None:
    """Return a deterministic answer if `text` is a high-confidence
    identity or relationship question structured memory can actually
    resolve, else None (caller falls through to the normal path)."""
    # Drop trailing punctuation *and the space before it*: "who is my
    # friend ?" used to miss every end-anchored pattern below, fall
    # through to the model, and get a wrong name back.
    text = re.sub(r"[\s?.!/]+$", "", text.strip())

    if any(p.search(text) for p in _ASSISTANT_NAME_QUERY_PATTERNS):
        identity = memory_store.get_latest_assistant_identity("name")
        if identity is None or not identity.structured_data:
            return None
        name = identity.structured_data.get("value")
        return f"You can call me {name}." if name else None

    if any(p.search(text) for p in _NAME_QUERY_PATTERNS):
        identity = memory_store.get_latest_user_identity("name")
        if identity is None or not identity.structured_data:
            return None
        name = identity.structured_data.get("value")
        return f"Your name is {name}." if name else None

    role = None
    name_match = _WHAT_IS_MY_ROLE_NAME.search(text) or _WHAT_IS_NAME_OF_MY_ROLE.search(text)
    if name_match:
        role = extract_relationship_word(name_match.group(1))
    if role is None:
        role_match = _WHO_S_MY_ROLE.search(text) or _WHO_IS_MY_ROLE.search(text)
        if role_match:
            role = role_match.group(1).lower()

    if role:
        matches = memory_store.find_relationships(relationship=role)
        if not matches:
            return f"I don't have a stored relationship telling me who your {role} is."
        entity = matches[0].structured_data.get("subject") if matches[0].structured_data else None
        return f"Your {role} is {entity}." if entity else None

    entity_match = _WHO_IS_NAMED_ENTITY.search(text)
    if entity_match:
        name = entity_match.group(1).strip()

        identity = memory_store.get_latest_user_identity("name")
        if identity and identity.structured_data:
            stored_name = identity.structured_data.get("value", "")
            if stored_name and stored_name.lower() == name.lower():
                return f"{name} is you -- that's the name you asked me to remember."

        assistant_identity = memory_store.get_latest_assistant_identity("name")
        if assistant_identity and assistant_identity.structured_data:
            stored_name = assistant_identity.structured_data.get("value", "")
            if stored_name and stored_name.lower() == name.lower():
                return f"{name} is me -- that's the name you asked me to go by."

        rel_matches = memory_store.find_relationships(entity_name=name)
        if rel_matches and rel_matches[0].structured_data:
            relationship = rel_matches[0].structured_data.get("relationship")
            if relationship:
                return f"{name} is your {relationship}."

        # Not resolvable structurally -- NOT "unknown", just not
        # something this deterministic layer can answer. Falls through
        # to the existing LLM path, which already handles genuinely
        # unknown entities honestly (see module docstring).
        return None

    return None
