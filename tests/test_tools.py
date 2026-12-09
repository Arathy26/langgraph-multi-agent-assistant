import pytest

from src import tools


def test_calculator_basic_and_integer_result():
    assert tools.calculate("2026 - 2019") == 7
    assert tools.calculate("10 / 4") == 2.5
    assert tools.calculate("6 / 3") == 2


@pytest.mark.parametrize("bad", ["", "   ", "__import__('os')", "2 +", "abs(-1)", "1" * 300, "2 ** 1000", "1 / 0", "True + 1"])
def test_calculator_rejects_unsafe_or_invalid_input(bad):
    with pytest.raises(tools.ToolError):
        tools.calculate(bad)


def test_date_diff_units():
    assert tools.date_diff("2026-09-12", "2026-10-03", "days") == 21
    assert tools.date_diff("2026-09-12", "2026-10-03", "weeks") == 3
    assert tools.date_diff("2019-06-01", "2026-05-31", "years") == 6
    assert tools.date_diff("2019-06-01", "2026-06-01", "years") == 7


def test_date_diff_rejects_bad_input():
    with pytest.raises(tools.ToolError):
        tools.date_diff("12 September 2026", "2026-10-03")
    with pytest.raises(tools.ToolError):
        tools.date_diff("2026-09-12", "2026-10-03", "centuries")


def test_run_tool_dispatch():
    assert tools.run_tool({"tool": "none"}) is None
    assert tools.run_tool({"tool": "calculator", "expression": "2026 - 2022"}) == "Calculation: 2026 - 2022 = 4"
    assert "21 days" in tools.run_tool({"tool": "date_diff", "start": "2026-09-12", "end": "2026-10-03", "unit": "days"})
    with pytest.raises(tools.ToolError):
        tools.run_tool({"tool": "shell", "command": "rm -rf /"})
