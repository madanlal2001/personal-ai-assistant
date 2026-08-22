import pytest

from app.tools.registry import DuplicateToolError, ToolNotFoundError, ToolRegistry
from tests.fakes import DummyTool


def test_register_and_get():
    registry = ToolRegistry()
    tool = DummyTool(name="example")

    registry.register(tool)

    assert registry.get("example") is tool
    assert registry.has("example") is True


def test_duplicate_registration_rejected():
    registry = ToolRegistry()
    registry.register(DummyTool(name="example"))

    with pytest.raises(DuplicateToolError):
        registry.register(DummyTool(name="example"))


def test_unknown_tool_get_raises():
    registry = ToolRegistry()

    with pytest.raises(ToolNotFoundError):
        registry.get("does_not_exist")


def test_has_returns_false_for_unknown_tool():
    registry = ToolRegistry()
    assert registry.has("does_not_exist") is False


def test_unregister_removes_tool():
    registry = ToolRegistry()
    registry.register(DummyTool(name="example"))

    registry.unregister("example")

    assert registry.has("example") is False


def test_unregister_unknown_tool_raises():
    registry = ToolRegistry()
    with pytest.raises(ToolNotFoundError):
        registry.unregister("does_not_exist")


def test_list_tools():
    registry = ToolRegistry()
    tool_a = DummyTool(name="a")
    tool_b = DummyTool(name="b")
    registry.register(tool_a)
    registry.register(tool_b)

    tools = registry.list_tools()

    assert {t.name for t in tools} == {"a", "b"}
