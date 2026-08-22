import pytest

from app.tools.builtin.python_tool import PythonTool, SafeEvaluationError, safe_eval


# -- safe_eval: the underlying restricted evaluator -----------------------


def test_safe_eval_arithmetic():
    assert safe_eval("823 * 47") == 38681


def test_safe_eval_statistics():
    assert safe_eval("mean([12, 17, 21, 14])") == pytest.approx(16.0)


def test_safe_eval_nested_expression():
    assert safe_eval("(2 + 3) * 4 - 1") == 19


def test_safe_eval_list_functions():
    assert safe_eval("sum([1, 2, 3, 4])") == 10
    assert safe_eval("max([3, 1, 4, 1, 5])") == 5


def test_safe_eval_division_by_zero():
    with pytest.raises(SafeEvaluationError, match="division by zero"):
        safe_eval("1 / 0")


def test_safe_eval_invalid_syntax():
    with pytest.raises(SafeEvaluationError, match="invalid syntax"):
        safe_eval("823 *")


def test_safe_eval_empty_expression():
    with pytest.raises(SafeEvaluationError):
        safe_eval("")


def test_safe_eval_rejects_import():
    with pytest.raises(SafeEvaluationError):
        safe_eval("__import__('os').system('ls')")


def test_safe_eval_rejects_arbitrary_function_call():
    with pytest.raises(SafeEvaluationError, match="function not allowed"):
        safe_eval("open('/etc/passwd')")


def test_safe_eval_rejects_attribute_access():
    with pytest.raises(SafeEvaluationError):
        safe_eval("().__class__")


def test_safe_eval_rejects_name_lookup():
    with pytest.raises(SafeEvaluationError):
        safe_eval("some_variable + 1")


def test_safe_eval_rejects_string_literal():
    with pytest.raises(SafeEvaluationError):
        safe_eval("'hello'")


def test_safe_eval_rejects_excessive_exponent():
    with pytest.raises(SafeEvaluationError, match="exponent too large"):
        safe_eval("9 ** 999999999")


def test_safe_eval_allows_reasonable_exponent():
    assert safe_eval("2 ** 10") == 1024


# -- PythonTool: the Tool wrapper around safe_eval ------------------------


def test_python_tool_valid_arithmetic():
    tool = PythonTool()
    result = tool.execute({"expression": "823 * 47"})
    assert result.success is True
    assert result.output == "38681"
    assert result.metadata["expression"] == "823 * 47"


def test_python_tool_invalid_expression_returns_structured_failure():
    tool = PythonTool()
    result = tool.execute({"expression": "823 *"})
    assert result.success is False
    assert "invalid syntax" in result.error


def test_python_tool_forbidden_operation_returns_structured_failure():
    tool = PythonTool()
    result = tool.execute({"expression": "__import__('os').system('ls')"})
    assert result.success is False
    assert result.error is not None


def test_python_tool_division_by_zero():
    tool = PythonTool()
    result = tool.execute({"expression": "1 / 0"})
    assert result.success is False
    assert "division by zero" in result.error


def test_python_tool_malformed_input_missing_expression():
    tool = PythonTool()
    result = tool.execute({})
    assert result.success is False


def test_python_tool_schema_requires_expression():
    tool = PythonTool()
    assert tool.input_schema["required"] == ["expression"]
