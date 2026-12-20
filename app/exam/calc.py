"""Deterministic execution of solution programs written by LLM agents.

Agents describe *how* to solve a question (givens + ordered formulas). This
module does all arithmetic, with physical units attached, so a language model
never supplies a final number. Expressions are walked as an AST against a
whitelist; nothing is passed to ``eval``.
"""

import ast
import math
from typing import Callable

import mpmath
import pint
from pydantic import BaseModel, Field

ureg = pint.UnitRegistry()
Quantity = ureg.Quantity

RELATIVE_TOLERANCE = 0.005
MAX_NODES = 200


class CalcError(ValueError):
    """The program cannot be executed, so it is not usable evidence."""


class UnknownName(CalcError):
    """A symbol has no value (yet)."""


class Formula:
    """A step such as f = a*x**2 + c, kept symbolic until integral() etc. supply x."""

    def __init__(self, tree: ast.expr):
        self.tree = tree


class Given(BaseModel):
    name: str = Field(max_length=40)
    value: float
    unit: str = Field(default="", max_length=40)


class Step(BaseModel):
    name: str = Field(max_length=40)
    expression: str = Field(max_length=300)


_NO_UNIT = {"", "1", "-", "none", "unitless", "dimensionless", "unit", "units", "n/a"}
_UNIT_CHARS = {
    "⁻¹": "^-1", "⁻²": "^-2", "²": "^2", "³": "^3", "·": "*", "⋅": "*", "×": "*",
    "\u03a9": "ohm", "\u2126": "ohm", "°": "degree", "\u03bc": "u", "\u00b5": "u",
    "%": "percent",
}


def parse_unit(text: str) -> pint.Unit:
    cleaned = text.strip()
    if cleaned.lower() in _NO_UNIT:
        return ureg.dimensionless
    for old, new in _UNIT_CHARS.items():
        cleaned = cleaned.replace(old, new)
    try:
        unit = ureg.parse_units(cleaned)
        # Offset units (degC, degF) make arithmetic ambiguous: fail closed.
        Quantity(1.0, unit) * 2
        return unit
    except Exception as exc:
        raise CalcError(f"unusable unit '{text}'") from exc


def _plain(value) -> float:
    try:
        return float(value.to(ureg.dimensionless).magnitude)
    except pint.DimensionalityError as exc:
        raise CalcError(f"expected a pure number, got units '{value.units}'") from exc


def _whole(value) -> int:
    number = _plain(value)
    if abs(number - round(number)) > 1e-9 or not 0 <= number <= 170:
        raise CalcError("expected a whole number from 0 to 170")
    return round(number)


def _pure(function: Callable) -> Callable:
    return lambda *args: Quantity(float(function(*(_plain(a) for a in args))))


def _angle(function: Callable) -> Callable:
    return lambda x: Quantity(function(_plain(x)), "radian")


_FUNCTIONS: dict[str, Callable] = {
    "sqrt": lambda x: x**0.5,
    "cbrt": lambda x: x ** (1 / 3),
    "abs": abs,
    "round": lambda x, digits=None: x,  # Rounding is done once, when the key is printed.
    "min": min,
    "max": max,
    "sin": _pure(math.sin),
    "cos": _pure(math.cos),
    "tan": _pure(math.tan),
    "asin": _angle(math.asin),
    "acos": _angle(math.acos),
    "atan": _angle(math.atan),
    "exp": _pure(math.exp),
    "ln": _pure(math.log),
    "log": _pure(math.log),
    "log10": _pure(math.log10),
    "log2": _pure(math.log2),
    "floor": _pure(math.floor),
    "ceil": _pure(math.ceil),
    "factorial": lambda n: Quantity(float(math.factorial(_whole(n)))),
    "comb": lambda n, k: Quantity(float(math.comb(_whole(n), _whole(k)))),
    "perm": lambda n, k: Quantity(float(math.perm(_whole(n), _whole(k)))),
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
# derivative(f, x, at) | integral(f, x, a, b) | root(f, x, lo, hi) | total(f, k, a, b)
_BOUND_FUNCTIONS = {"derivative": 3, "integral": 4, "root": 4, "total": 4}
RESERVED_NAMES = set(_FUNCTIONS) | set(_BOUND_FUNCTIONS) | {"pi"}


def _parse(expression: str) -> ast.expr:
    source = expression.strip().replace("^", "**").replace("−", "-").replace("×", "*")
    if source.count("=") == 1:  # "v = u + a*t" -> the formula itself
        source = source.split("=")[1].strip()
    try:
        tree = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise CalcError(f"cannot parse '{expression}'") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalcError("expression is too large")
    return tree


def _add(left, right):
    """Addition where a bare 0 fits any unit and float noise cancels to exactly 0."""
    if left.unitless and left.magnitude == 0:
        return right
    if right.unitless and right.magnitude == 0:
        return left
    result = left + right
    scale = max(abs(left.to(result.units).magnitude), abs(right.to(result.units).magnitude))
    return result * 0 if abs(result.magnitude) < 1e-12 * scale else result


def _converts_angle(node: ast.AST) -> bool:
    """True if this subtree holds both parts of a hand-written pi/180 conversion."""
    parts = list(ast.walk(node))
    return (any(isinstance(n, ast.Name) and n.id == "pi" for n in parts)
            and any(isinstance(n, ast.Constant) and n.value == 180 for n in parts))


def _relabel_angle(node: ast.BinOp, left, right, result):
    """Units already convert angles, so theta*pi/180 must not convert a second time."""
    already_done = any(_converts_angle(child) and value.units in (ureg.degree, ureg.radian)
                       for child, value in ((node.left, left), (node.right, right)))
    if _converts_angle(node) and not already_done:
        if result.units == ureg.degree:
            return Quantity(result.magnitude, "radian")
        if result.units == ureg.radian:
            return Quantity(result.magnitude, "degree")
    return result


def _walk(node: ast.AST, names: dict):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Quantity(float(node.value))
    if isinstance(node, ast.Name):
        if node.id in names:
            value = names[node.id]
            return _walk(value.tree, names) if isinstance(value, Formula) else value
        if node.id in _CONSTANTS:
            return Quantity(_CONSTANTS[node.id])
        raise UnknownName(f"unknown name '{node.id}'")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _walk(node.operand, names)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _walk(node.left, names), _walk(node.right, names)
        if isinstance(node.op, ast.Add):
            return _add(left, right)
        if isinstance(node.op, ast.Sub):
            return _add(left, -right)
        if isinstance(node.op, ast.Mult):
            return _relabel_angle(node, left, right, left * right)
        if isinstance(node.op, ast.Div):
            return _relabel_angle(node, left, right, left / right)
        if isinstance(node.op, ast.Mod):
            return Quantity(_plain(left) % _plain(right))
        if isinstance(node.op, ast.Pow):
            return left ** _plain(right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if name in _BOUND_FUNCTIONS:
            return _bound_call(name, node.args, names)
        if name in _FUNCTIONS:
            return _FUNCTIONS[name](*(_walk(arg, names) for arg in node.args))
        raise CalcError(f"unsupported function '{name}'")
    raise CalcError(f"unsupported syntax '{type(node).__name__}'")


def _bound_call(name: str, args: list[ast.expr], names: dict):
    if len(args) != _BOUND_FUNCTIONS[name] or not isinstance(args[1], ast.Name):
        raise CalcError(f"wrong arguments for {name}()")
    body, variable = args[0], args[1].id
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in _BOUND_FUNCTIONS for n in ast.walk(body)):
        raise CalcError(f"nested calls inside {name}() are not supported")

    def f(x):
        return _plain(_walk(body, {**names, variable: Quantity(float(x))}))

    limits = [_plain(_walk(arg, names)) for arg in args[2:]]
    if name == "derivative":
        at = limits[0]
        h = 1e-3 * max(1.0, abs(at))  # five-point stencil
        slope = (f(at - 2 * h) - 8 * f(at - h) + 8 * f(at + h) - f(at + 2 * h)) / (12 * h)
        return Quantity(slope)
    low, high = limits
    if name == "integral":
        return Quantity(float(mpmath.quad(f, [low, high])))
    if name == "total":
        if low != int(low) or high != int(high) or not 0 <= high - low <= 10_000:
            raise CalcError("total() needs whole limits spanning at most 10000")
        return Quantity(sum(f(k) for k in range(int(low), int(high) + 1)))
    return Quantity(_single_root(f, low, high))


def _single_root(f: Callable, low: float, high: float) -> float:
    """Bisection, refusing intervals that visibly contain several roots."""
    if not low < high:
        raise CalcError("root() needs lo < hi")
    points = [low + (high - low) * i / 400 for i in range(401)]
    values = [f(p) for p in points]
    found = [(p, p) for p, v in zip(points, values) if v == 0]
    found += [(points[i], points[i + 1]) for i in range(400)
              if values[i] * values[i + 1] < 0]
    if len(found) != 1:
        raise CalcError(f"root() found {len(found)} roots in the interval, expected 1")
    a, b = found[0]
    sign = f(a)
    while b - a > 1e-12 * max(1.0, abs(a)):
        middle = (a + b) / 2
        if middle in (a, b):
            break
        if f(middle) * sign > 0:
            a = middle
        else:
            b = middle
    return (a + b) / 2


def evaluate(expression: str, names: dict):
    try:
        result = _walk(_parse(expression), names)
        if not isinstance(result, Quantity):
            result = Quantity(result)
        if isinstance(result.magnitude, complex) or not math.isfinite(result.magnitude):
            raise CalcError(f"'{expression}' has no finite real value")
        return result
    except CalcError:
        raise
    except pint.DimensionalityError as exc:
        raise CalcError(f"inconsistent units in '{expression}': {exc}") from exc
    except Exception as exc:
        raise CalcError(f"cannot evaluate '{expression}': {exc}") from exc


def _claim(name: str, names: dict) -> None:
    if not name.isidentifier() or name in RESERVED_NAMES:
        raise CalcError(f"invalid name '{name}'")
    if name in names:
        raise CalcError(f"name '{name}' is defined twice")


def run_program(givens: list[Given], steps: list[Step]) -> dict:
    """Execute the steps in order; the last step is the answer."""
    if not steps:
        raise CalcError("the program has no steps")
    names: dict = {}
    for given in givens:
        _claim(given.name, names)
        if not math.isfinite(given.value):
            raise CalcError(f"given '{given.name}' is not finite")
        names[given.name] = Quantity(given.value, parse_unit(given.unit))
    for step in steps:
        _claim(step.name, names)
        try:
            names[step.name] = evaluate(step.expression, names)
        except UnknownName:
            tree = _parse(step.expression)
            nested = any(isinstance(n, ast.Name) and n.id in _BOUND_FUNCTIONS
                         for n in ast.walk(tree))
            if step is steps[-1] or nested:
                raise
            names[step.name] = Formula(tree)
    return names


def same_value(a, b, tolerance: float = RELATIVE_TOLERANCE) -> bool:
    """Same physical quantity: compatible units and equal within tolerance."""
    if not a.is_compatible_with(b):
        return False
    x, y = a.to_base_units().magnitude, b.to_base_units().magnitude
    return math.isclose(x, y, rel_tol=tolerance)


def literals(expression: str) -> list[float]:
    return [float(n.value) for n in ast.walk(_parse(expression))
            if isinstance(n, ast.Constant) and type(n.value) in (int, float)]


def used_names(expression: str) -> set[str]:
    return {n.id for n in ast.walk(_parse(expression)) if isinstance(n, ast.Name)}
