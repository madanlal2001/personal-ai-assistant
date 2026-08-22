"""
PythonTool: safe arithmetic and basic statistics, for calculations the
LLM should not be trying to do by token-prediction.

SECURITY DESIGN -- read before extending this file:

This is NOT a Python sandbox and does not run arbitrary Python. There is
no eval(), no exec(), no subprocess, no os.system, no imports, no file
or network access, and no shell of any kind. Expressions are parsed with
`ast.parse` and walked by hand; only a small allow-list of AST node
types, operators, and function names are evaluated -- everything else
(names, attribute access, subscripting, comprehensions, lambdas, string
literals with function calls, imports, etc.) is rejected before
evaluation ever happens. This is a deny-by-default interpreter for a
tiny expression language that happens to look like Python, not a
restricted-but-general Python runtime.

If a future phase needs real arbitrary code execution, that requires an
actual sandbox (subprocess with resource limits, a container, gVisor,
WASM, etc.) -- do not expand this evaluator's allow-list to fake it.
"""

from __future__ import annotations

import ast
import operator
import statistics
import time
from typing import Any, Callable

from app.tools.base import Tool, ToolResult

_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARYOPS: dict[type, Callable[[Any], Any]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sum": sum,
    "min": min,
    "max": max,
    "len": len,
    "abs": abs,
    "round": round,
    "sorted": sorted,
    "mean": statistics.mean,
    "median": statistics.median,
    "mode": statistics.mode,
    "stdev": statistics.stdev,
    "pstdev": statistics.pstdev,
    "variance": statistics.variance,
}
MAX_EXPRESSION_LENGTH = 500  # guards against pathological input, not a security boundary by itself
MAX_EXPONENT = 1000  # blocks e.g. `9 ** 999999999` from hanging the process on a huge bigint


class SafeEvaluationError(Exception):
    """Raised for any expression this evaluator refuses or cannot compute."""


def safe_eval(expression: str) -> Any:
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise SafeEvaluationError(f"expression too long (max {MAX_EXPRESSION_LENGTH} characters)")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise SafeEvaluationError(f"invalid syntax: {exc.msg}") from exc
    return _eval_node(tree.body)


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise SafeEvaluationError(f"unsupported literal: {node.value!r}")
        return node.value

    if isinstance(node, ast.List):
        return [_eval_node(el) for el in node.elts]

    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(el) for el in node.elts)

    if isinstance(node, ast.BinOp):
        op_func = _BINOPS.get(type(node.op))
        if op_func is None:
            raise SafeEvaluationError(f"operator not allowed: {type(node.op).__name__}")
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > MAX_EXPONENT:
            # Without this, something like `9 ** 999999999` passes every other
            # check (short input, allowed operator, numeric operands) but can
            # hang the process computing a multi-million-digit integer -- a
            # trivial CPU/memory exhaustion path that has nothing to do with
            # the AST allow-list this evaluator otherwise relies on.
            raise SafeEvaluationError(f"exponent too large (max magnitude {MAX_EXPONENT})")
        try:
            return op_func(left, right)
        except ZeroDivisionError as exc:
            raise SafeEvaluationError("division by zero") from exc

    if isinstance(node, ast.UnaryOp):
        op_func = _UNARYOPS.get(type(node.op))
        if op_func is None:
            raise SafeEvaluationError(f"operator not allowed: {type(node.op).__name__}")
        return op_func(_eval_node(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            func_repr = getattr(node.func, "id", "<expression>")
            raise SafeEvaluationError(f"function not allowed: {func_repr}")
        if node.keywords:
            raise SafeEvaluationError("keyword arguments are not allowed")
        args = [_eval_node(a) for a in node.args]
        try:
            return _FUNCTIONS[node.func.id](*args)
        except statistics.StatisticsError as exc:
            raise SafeEvaluationError(str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise SafeEvaluationError(str(exc)) from exc

    raise SafeEvaluationError(f"expression element not allowed: {type(node).__name__}")


class PythonTool(Tool):
    @property
    def name(self) -> str:
        return "python_analysis"

    @property
    def description(self) -> str:
        return (
            "Safely evaluate arithmetic and basic statistics. Use this for any "
            "calculation instead of computing numbers yourself. Supports "
            "+ - * / // % ** on numbers and lists of numbers, and the functions "
            "sum, min, max, len, abs, round, sorted, mean, median, mode, stdev, "
            "pstdev, variance. Examples: '823 * 47', 'mean([12, 17, 21, 14])'. "
            "Cannot import modules, access variables/files, or run any code "
            "beyond this fixed set of operations."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A restricted Python-like expression, e.g. '823 * 47' or 'mean([12, 17, 21, 14])'.",
                }
            },
            "required": ["expression"],
        }

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        expression = arguments.get("expression", "")
        start = time.monotonic()
        try:
            result = safe_eval(expression)
        except SafeEvaluationError as exc:
            return ToolResult(success=False, error=str(exc), metadata={"expression": expression})

        elapsed = time.monotonic() - start
        return ToolResult(
            success=True,
            output=str(result),
            metadata={"expression": expression, "execution_seconds": round(elapsed, 6)},
        )
