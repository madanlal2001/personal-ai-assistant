from app.tools.validation import validate_arguments

SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "max_results": {"type": "integer"},
        "action": {"type": "string", "enum": ["analyze", "read"]},
    },
    "required": ["path"],
}


def test_valid_arguments_pass():
    errors = validate_arguments(SCHEMA, {"path": "notes.md"})
    assert errors == []


def test_missing_required_argument():
    errors = validate_arguments(SCHEMA, {"max_results": 5})
    assert any("path" in e for e in errors)


def test_wrong_argument_type():
    errors = validate_arguments(SCHEMA, {"path": "notes.md", "max_results": "five"})
    assert any("max_results" in e and "integer" in e for e in errors)


def test_unknown_field_is_tolerated():
    errors = validate_arguments(SCHEMA, {"path": "notes.md", "unexpected_field": "value"})
    assert errors == []


def test_enum_violation():
    errors = validate_arguments(SCHEMA, {"path": "notes.md", "action": "delete"})
    assert any("action" in e for e in errors)


def test_arguments_not_a_dict():
    errors = validate_arguments(SCHEMA, ["not", "a", "dict"])
    assert len(errors) == 1
    assert "must be a JSON object" in errors[0]


def test_multiple_errors_all_reported():
    errors = validate_arguments(SCHEMA, {"max_results": "not a number"})
    assert len(errors) == 2  # missing 'path' AND wrong type for max_results
