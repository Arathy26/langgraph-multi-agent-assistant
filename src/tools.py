"""Safe tools for the analyst agent: arithmetic and date differences. No eval(), no file access."""

import ast
import operator
from datetime import date

MAX_EXPONENT = 100
MAX_EXPRESSION_LENGTH = 200
UNITS = ("days", "weeks", "years")

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class ToolError(ValueError):
    """A tool was given input it cannot use."""


def _evaluate(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ToolError("exponent too large")
        try:
            return _BINARY[type(node.op)](left, right)
        except ZeroDivisionError as err:
            raise ToolError("division by zero") from err
        except OverflowError as err:
            raise ToolError("number too large") from err
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    raise ToolError("only numbers and the operators + - * / // % ** are allowed")


def calculate(expression: str):
    """Evaluate a plain arithmetic expression such as '2026 - 2019'."""
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("the expression is empty")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ToolError("the expression is too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as err:
        raise ToolError(f"not a valid expression: {expression!r}") from err
    result = _evaluate(tree.body)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


def _parse_date(value) -> date:
    try:
        return date.fromisoformat(str(value))
    except ValueError as err:
        raise ToolError(f"dates must look like 2026-09-12, got {value!r}") from err


def date_diff(start, end, unit: str = "days") -> int:
    """Whole units between two ISO dates (end minus start)."""
    if unit not in UNITS:
        raise ToolError(f"unit must be one of {', '.join(UNITS)}")
    first, second = _parse_date(start), _parse_date(end)
    days = (second - first).days
    if unit == "days":
        return days
    if unit == "weeks":
        return days // 7
    years = second.year - first.year - ((second.month, second.day) < (first.month, first.day))
    return years


def run_tool(request: dict) -> str | None:
    """Run the tool the analyst asked for and describe the result in one sentence.

    Returns None when the analyst decided no calculation is needed.
    """
    tool = request.get("tool")
    if tool in (None, "none"):
        return None
    if tool == "calculator":
        expression = request.get("expression")
        return f"Calculation: {str(expression).strip()} = {calculate(expression)}"
    if tool == "date_diff":
        unit = request.get("unit", "days")
        value = date_diff(request.get("start"), request.get("end"), unit)
        return f"Calculation: between {request.get('start')} and {request.get('end')} there are {value} {unit}"
    raise ToolError(f"unknown tool {tool!r}")
