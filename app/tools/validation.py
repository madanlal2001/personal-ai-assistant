"""
Lightweight JSON-schema-shaped argument validation for tool calls.

Deliberately minimal: checks that arguments is an object, required
properties are present, declared property types match, and enum values
(if declared) are respected. This is NOT a full JSON Schema
implementation -- no $ref, oneOf/anyOf, patterns, nested object/array
item validation, etc. That's a conscious scope decision for a personal
project (see docs/security.md), not an oversight.
"""

from __future__ import annotations

from typing import Any

_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def validate_arguments(schema: dict[str, Any], arguments: Any) -> list[str]:
    """Return a list of human-readable validation errors (empty if valid)."""
    if not isinstance(arguments, dict):
        return [f"arguments must be a JSON object, got {type(arguments).__name__}"]

    errors: list[str] = []
    properties: dict[str, Any] = schema.get("properties", {})
    required: list[str] = schema.get("required", [])

    for field_name in required:
        if field_name not in arguments:
            errors.append(f"missing required argument: '{field_name}'")

    for key, value in arguments.items():
        prop_schema = properties.get(key)
        if prop_schema is None:
            continue  # unknown/additional fields are tolerated, not rejected

        expected_type = prop_schema.get("type")
        allowed_py_types = _TYPE_MAP.get(expected_type)
        if allowed_py_types and not isinstance(value, allowed_py_types):
            errors.append(f"argument '{key}' must be of type '{expected_type}', got {type(value).__name__}")

        allowed_values = prop_schema.get("enum")
        if allowed_values is not None and value not in allowed_values:
            errors.append(f"argument '{key}' must be one of {allowed_values}, got {value!r}")

    return errors
