"""Deterministic execution of solution programs written by LLM agents.

Agents describe *how* to solve a question (givens + ordered formulas). This
module does all arithmetic, with physical units attached, so a language model
never supplies a final number. Expressions are walked as an AST against a
whitelist; nothing is passed to ``eval``.
"""

import ast
import keyword
import math
import re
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


class UnitMismatch(CalcError):
    """Units that cannot be combined."""


class Formula:
    """A step such as f = a*x**2 + c, kept symbolic until integral() etc. supply x."""

    def __init__(self, tree: ast.expr):
        self.tree = tree
        self.busy = False  # being evaluated, to detect circular steps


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


# "square units" or "units^2" in a mathematics answer is a plain number, not micro-nits.
_ABSTRACT_UNITS = re.compile(r"(square|sq\.?|cubic)?\s*units?\s*(\^\s*[23]|²|³)?", re.I)


# Spellings common in Indian textbooks that pint reads wrongly ("kmph" as kilo-miles per hour,
# "AU" as absorbance) or not at all. Whole unit strings only.
_UNIT_ALIASES = {
    "kmph": "km/h", "kmh": "km/h", "kmhr": "km/h", "au": "astronomical_unit",
    "light year": "light_year", "light years": "light_year", "torr": "torr",
    "mm hg": "mmHg", "rev/min": "rpm", "molal": "mol/kg",
    "kg": "kg", "km": "km", "kj": "kJ", "kj/mol": "kJ/mol", "kw": "kW",
    "%w/w": "%", "% w/w": "%", "mol%": "%", "mol %": "%",
}
CELSIUS = r"(?:°\s*C|℃|deg\s*C|degrees?\s*C(?:elsius)?|Celsius)\b"
CELSIUS_HINT = ("Celsius cannot be computed (25 °C could be a temperature or a change). Write "
                "temperatures in K: 25 °C is 298.15 K, and a change of 10 °C is a change of 10 K.")


def _per_degree(text: str) -> str:
    """In 'J/(g °C)' a degree is always a temperature step, so it becomes delta_degC."""
    step = "\x00"  # a placeholder: "delta_degC" itself contains "degC"
    text = re.sub(rf"/\s*([A-Za-z]+)\s*[·*.]?\s*{CELSIUS}", rf"/(\1*{step})", text)
    text = re.sub(rf"([A-Za-z0-9)])\s*[·*.]?\s*{CELSIUS}", rf"\1*{step}", text)
    return re.sub(CELSIUS, step, text).replace(step, "delta_degC")


def parse_unit(text: str) -> pint.Unit:
    cleaned = text.strip()
    if cleaned.lower() in _NO_UNIT or _ABSTRACT_UNITS.fullmatch(cleaned):
        return ureg.dimensionless
    alias = _UNIT_ALIASES.get(re.sub(r"\s+", " ", cleaned.lower()))
    if alias:
        cleaned = alias
    if re.search(CELSIUS, cleaned) or re.fullmatch(r"°\s*F|degF|Fahrenheit", cleaned):
        if re.fullmatch(rf"\s*{CELSIUS}\s*|°\s*F|degF|Fahrenheit", cleaned):
            raise CalcError(f"unusable unit '{text}'. {CELSIUS_HINT}")
        cleaned = _per_degree(cleaned)
    cleaned = re.sub(r"\bNm\b", "N*m", cleaned)
    cleaned = re.sub(r"(?<=[A-Za-z])-(\d)\b", r"^-\1", cleaned)  # "s-1" is s^-1
    for old, new in _UNIT_CHARS.items():
        cleaned = cleaned.replace(old, new)
    try:
        unit = ureg.parse_units(cleaned)
        # Offset units (degC, degF) make arithmetic ambiguous: fail closed.
        Quantity(1.0, unit) * 2
        return unit
    except Exception as exc:
        hint = (" Put powers of ten in the value (6.63e-34), not in the unit."
                if re.search(r"\d", text) else "")
        raise CalcError(f"unusable unit '{text}'.{hint}") from exc


# Models write 9.11 with unit "e-31 kg" or "10^-31 kg" for 9.11e-31 kg. The power of ten is
# unambiguous, so it is moved into the value.
_SCALE = re.compile(r"^\s*(?:[x×*]\s*)?(?:10\s*\^\s*\(?\s*([+\-−]?\d+)\s*\)?|[eE]([+\-−]?\d+))(?=\s|$|[·*/])\s*[·*]?\s*")


def split_scale(unit: str) -> tuple[float, str]:
    match = _SCALE.match(unit)
    if not match:
        return 1.0, unit
    exponent = int((match[1] or match[2]).replace("−", "-"))
    return 10.0 ** exponent, unit[match.end():]


def _plain(value) -> float:
    try:
        return float(value.to(ureg.dimensionless).magnitude)
    except pint.DimensionalityError as exc:
        raise UnitMismatch(f"expected a pure number, got units '{value.units}'") from exc


def _whole(value) -> int:
    number = _plain(value)
    if abs(number - round(number)) > 1e-9 or not 0 <= number <= 170:
        raise CalcError("expected a whole number from 0 to 170")
    return round(number)


def _pure(function: Callable) -> Callable:
    return lambda *args: Quantity(float(function(*(_plain(a) for a in args))))


def _log(function: Callable) -> Callable:
    """A concentration enters a logarithm in mol/L, as in pH = -log10(c)."""
    def log(x):
        if isinstance(x, Quantity) and x.dimensionality == ureg("mol/L").dimensionality:
            return Quantity(float(function(float(x.to("mol/L").magnitude))))
        try:
            return Quantity(float(function(_plain(x))))
        except UnitMismatch as exc:
            hint = ""
            if "[substance]" in str(getattr(x, "dimensionality", "")):
                hint = (". Give equilibrium constants units so concentrations come out in "
                        "mol/L: Ka and Kb in mol/L, Kw in mol^2/L^2")
            raise UnitMismatch(f"{exc}{hint}") from exc
    return log


def _ambiguous_log(*args):
    raise CalcError("'log' is ambiguous: write log10 for base 10 (pH = -log10(c)) or ln for the "
                    "natural logarithm")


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
    "ln": _log(math.log),
    "log": _ambiguous_log,
    "log10": _log(math.log10),
    "log2": _log(math.log2),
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
# Function names stay usable as value names: "integral = integral(f, x, 0, 1)" is unambiguous.
_UNCLAIMABLE = {"pi"}
_BASE_UNITS = ["second", "meter", "kilogram", "ampere", "kelvin", "mole", "radian"]


def _parse(expression: str) -> ast.expr:
    source = expression.strip().replace("^", "**").replace("−", "-").replace("×", "*")
    if source.count("=") == 1:  # "v = u + a*t" -> the formula itself
        source = source.split("=")[1].strip()
    try:
        tree = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        hint = ""
        if re.search(r"\bif\b", source):
            hint = (". There is no 'if': the answer is a number, and to take the smaller of"
                    " two amounts (a limiting reagent) write min(a, b), or max(a, b)")
        raise CalcError(f"cannot parse '{expression}'{hint}") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalcError("expression is too large")
    return tree


def _written_zero(node: ast.AST) -> bool:
    """A zero written as such ("0" or "0 * t"), not a value that happens to be zero."""
    if isinstance(node, ast.Constant):
        return node.value == 0
    return (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div))
            and _written_zero(node.left))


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
            if not isinstance(value, Formula):
                return value
            if value.busy:  # f uses g, which uses f again
                raise CalcError(f"steps refer to each other in a circle through '{node.id}'; "
                                "compute each step only from givens and earlier steps")
            value.busy = True
            try:
                return _walk(value.tree, names)
            finally:
                value.busy = False
        if node.id in _CONSTANTS:
            return Quantity(_CONSTANTS[node.id])
        raise UnknownName(f"unknown name '{node.id}'")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _walk(node.operand, names)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _walk(node.left, names), _walk(node.right, names)
        if isinstance(node.op, (ast.Add, ast.Sub)) and _written_zero(node.left):
            return right if isinstance(node.op, ast.Add) else -right
        if isinstance(node.op, (ast.Add, ast.Sub)) and _written_zero(node.right):
            return left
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
        known = ", ".join(sorted(_FUNCTIONS) + sorted(_BOUND_FUNCTIONS))
        raise CalcError(f"unsupported function '{name}'. Only these exist: {known}. Integrate "
                        "with integral(f, x, a, b). Never call a function you named yourself, "
                        "such as f(2); write its expression instead")
    raise CalcError(_SYNTAX_HELP.get(type(node).__name__,
                                     f"unsupported syntax '{type(node).__name__}'"))


# The repair prompt shows these, so each says what to write instead.
_SYNTAX_HELP = {
    "Call": "unsupported call: use the listed functions by name with plain arguments only, "
            "e.g. integral(3*x**2, x, 0, 2)",
    "Compare": "comparisons such as == or < cannot be computed; to solve an equation use "
               "root(f, x, lo, hi) with f written so that f = 0",
    "Subscript": "indexing such as roots[0] is not allowed; each step has one value, so find "
                 "each root with its own root(f, x, lo, hi) over an interval holding only it",
}


def _fits(body: ast.expr, names: dict, variable: str, value) -> bool:
    """True if the curve can be evaluated with the variable in these units."""
    try:
        _walk(body, {**names, variable: value})
        return True
    except (UnitMismatch, pint.DimensionalityError):
        return False
    except Exception:
        return True  # e.g. sqrt of a negative at this point: the units themselves are fine


def _variable_unit(body: ast.expr, names: dict, variable: str, limits: list):
    """The unit of x in integral(f, x, a, b): from the limits, else the only one f accepts."""
    given = {limit.units for limit in limits if not limit.unitless}
    if given:
        unit = limits[[not limit.unitless for limit in limits].index(True)].units
        if not all(limit.unitless and limit.magnitude == 0 or limit.is_compatible_with(unit)
                   for limit in limits):
            raise UnitMismatch("the limits have different units")
        return unit
    middle = sum(limit.magnitude for limit in limits) / len(limits) or 1.0
    if _fits(body, names, variable, Quantity(middle)):
        return ureg.dimensionless
    candidates = [value.units for value in names.values()
                  if isinstance(value, Quantity) and not value.unitless]
    candidates += [ureg.parse_units(unit) for unit in _BASE_UNITS]
    found: dict = {}
    for unit in candidates:
        dimension = Quantity(1.0, unit).dimensionality
        if dimension not in found and _fits(body, names, variable, Quantity(middle, unit)):
            found[dimension] = unit
    if len(found) != 1:
        raise UnitMismatch(f"cannot tell the unit of '{variable}': give the limits with units")
    return next(iter(found.values()))


def _curve(body: ast.expr, names: dict, variable: str, limits: list, whole: bool = False):
    """f(x) as plain floats, with the units of x, f(x) and the limits as plain floats."""
    unit = _variable_unit(body, names, variable, limits)
    magnitudes = [limit.to(unit).magnitude if not limit.unitless else limit.magnitude
                  for limit in limits]

    def value(x):
        return _walk(body, {**names, variable: Quantity(float(x), unit)})

    middle = sum(magnitudes) / len(magnitudes)
    if whole:  # comb() needs a whole number; try a few until one is defined
        sample = None
        for n in range(math.floor(magnitudes[-1]), math.ceil(magnitudes[0]) - 1, -1):
            try:
                sample = value(n)
                break
            except CalcError:
                continue
        if sample is None:
            raise CalcError("root() could not evaluate f at any whole number in the interval")
    else:
        sample = value(middle) if middle else value(magnitudes[-1] or 1.0)
    out = ureg.dimensionless if sample.unitless else sample.units

    def f(x):
        result = value(x)
        if out == ureg.dimensionless:
            return _plain(result)
        return float(result.to(out).magnitude) if result.magnitude else 0.0

    return f, unit, out, magnitudes


def _bound_call(name: str, args: list[ast.expr], names: dict):
    if len(args) != _BOUND_FUNCTIONS[name] or not isinstance(args[1], ast.Name):
        raise CalcError(f"wrong arguments for {name}()")
    body, variable = args[0], args[1].id
    if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in _BOUND_FUNCTIONS for n in ast.walk(body)):
        raise CalcError(f"nested calls inside {name}() are not supported")
    limits = [_walk(arg, names) for arg in args[2:]]
    if name == "total" and not all(limit.unitless for limit in limits):
        raise UnitMismatch("total() counts whole numbers, so its limits have no units")
    whole = name == "root" and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                                   and n.func.id in _WHOLE_FUNCTIONS for n in ast.walk(body))
    f, unit, out, limits = _curve(body, names, variable, limits, whole)
    if whole:
        return Quantity(_whole_root(f, *limits), unit)
    if name == "derivative":
        at = limits[0]
        h = 1e-3 * max(1.0, abs(at))  # five-point stencil
        slope = (f(at - 2 * h) - 8 * f(at - h) + 8 * f(at + h) - f(at + 2 * h)) / (12 * h)
        return Quantity(slope, out / unit)
    low, high = limits
    if name == "integral":
        return Quantity(float(mpmath.quad(f, [low, high])), out * unit)
    if name == "total":
        if low != int(low) or high != int(high) or not 0 <= high - low <= 10_000:
            raise CalcError("total() needs whole limits spanning at most 10000")
        return Quantity(sum(f(k) for k in range(int(low), int(high) + 1)), out)
    return Quantity(_single_root(f, low, high), unit)


# comb(n, 3) only exists for whole n, so root() over it searches whole numbers.
_WHOLE_FUNCTIONS = {"comb", "perm", "factorial"}


def _whole_root(f: Callable, low: float, high: float) -> float:
    """The one whole n in [lo, hi] with f(n) = 0, e.g. root(comb(n, 3) - 10, n, 0, 50) = 5."""
    if not low < high or high - low > 10_000:
        raise CalcError("root() needs lo < hi, at most 10000 apart")
    found = []
    for n in range(math.ceil(low), math.floor(high) + 1):
        try:
            value = f(n)
        except CalcError:
            continue  # e.g. factorial(n - 5) with n below 5 is not defined here
        if abs(value) <= 1e-9:
            found.append(n)
    if len(found) != 1:
        raise CalcError(f"root() found {len(found)} whole-number roots in the interval, expected 1"
                        + (": no whole n fits, so the stated values are inconsistent"
                           if not found else ""))
    return float(found[0])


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
        hint = ""
        if "coulomb" in str(exc) and ("kelvin" in str(exc) or "temperature" in str(exc)):
            hint = f" ('C' means coulomb.) {CELSIUS_HINT}"
        raise CalcError(f"inconsistent units in '{expression}': {exc}{hint}") from exc
    except Exception as exc:
        raise CalcError(f"cannot evaluate '{expression}': {exc}") from exc


def _claim(name: str, names: dict) -> None:
    if not name.isidentifier() or name in _UNCLAIMABLE:
        raise CalcError(f"invalid name '{name}'")
    if name in names:
        raise CalcError(f"name '{name}' is defined twice")


def written_name(step: Step, givens: list[Given], steps: list[Step]) -> str:
    """The name a model wrote inside the expression ("t_up = v/g"), if it is a new one.

    Models often label the step differently but use this name in later steps.
    """
    left, equals, _ = step.expression.partition("=")
    left = left.strip()
    taken = {g.name for g in givens} | {s.name for s in steps} | RESERVED_NAMES
    clear = step.expression.count("=") == 1 and left.isidentifier() and left not in taken
    return left if equals and clear else step.name


def run_program(givens: list[Given], steps: list[Step]) -> dict:
    """Execute the steps in order; the last step is the answer."""
    if not steps:
        raise CalcError("the program has no steps")
    names: dict = {}
    for given in givens:
        _claim(given.name, names)
        if not math.isfinite(given.value):
            raise CalcError(f"given '{given.name}' is not finite")
        scale, unit = split_scale(given.unit)
        names[given.name] = Quantity(given.value * scale, parse_unit(unit))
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
        written = written_name(step, givens, steps)
        if written != step.name:
            _claim(written, names)
            names[written] = names[step.name]
    return names


def _is_square_root(tree: ast.expr) -> bool:
    if isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name):
        return tree.func.id == "sqrt"
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Pow):
        power = tree.right
        if isinstance(power, ast.Constant):
            return power.value == 0.5
        return (isinstance(power, ast.BinOp) and isinstance(power.op, ast.Div)
                and all(isinstance(n, ast.Constant) for n in (power.left, power.right))
                and power.left.value * 2 == power.right.value)
    return False


def other_sign_answers(givens: list[Given], steps: list[Step]) -> list:
    """The answer again with each square-root step taken negative, where that changes it.

    "r = sqrt(16/2)" also allows r = -2*sqrt(2); if the answer then differs, the question
    has two answers unless it says which sign applies.
    """
    names = run_program(givens, steps)
    final = names[steps[-1].name]
    others = []
    for index, step in enumerate(steps):
        if isinstance(names[step.name], Formula) or not _is_square_root(_parse(step.expression)):
            continue
        trial = dict(names)
        later_steps = steps[index:]
        try:
            for later in later_steps:
                if isinstance(names[later.name], Formula):
                    continue
                value = -names[step.name] if later is step else evaluate(later.expression, trial)
                trial[later.name] = value
                trial[written_name(later, givens, steps)] = value
        except CalcError:
            continue
        if not same_value(trial[steps[-1].name], final):
            others.append(trial[steps[-1].name])
    return others


# "molar_mass_Cu(OH)2" names a quantity, but the brackets read as a function call.
_FORMULA_NAME = re.compile(r"\b([A-Za-z_]\w*_[A-Z][A-Za-z0-9]*)\(([A-Z][A-Za-z0-9]*)\)(\d*)")


def _plain_formula_names(text: str) -> str:
    return _FORMULA_NAME.sub(lambda m: "_".join(p for p in m.groups() if p), text)


def rename_keywords(draft):
    """Make names usable: "lambda" (a wavelength) becomes "lambda_", and a name with a
    chemical formula in brackets, "mass_Ca(NO3)2", becomes "mass_Ca_NO3_2".

    Expressions are parsed as Python, where such names are syntax errors.
    """
    names = {g.name for g in draft.givens} | {s.name for s in draft.steps}
    bad = sorted(n for n in names if keyword.iskeyword(n))
    if not bad and not any(_FORMULA_NAME.search(n) for n in names):
        return draft

    def fix(text: str) -> str:
        text = _plain_formula_names(text)
        for name in bad:
            text = re.sub(rf"\b{name}\b", f"{name}_", text)
        return text

    update = {
        "givens": [g.model_copy(update={"name": fix(g.name)}) for g in draft.givens],
        "steps": [s.model_copy(update={"name": fix(s.name), "expression": fix(s.expression)})
                  for s in draft.steps],
    }
    if hasattr(draft, "wrong_approaches"):
        update["wrong_approaches"] = [w.model_copy(update={"expression": fix(w.expression)})
                                      for w in draft.wrong_approaches]
    return draft.model_copy(update=update)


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


def called_functions(expression: str) -> set[str]:
    return {n.func.id for n in ast.walk(_parse(expression))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def _values_used(tree: ast.expr) -> set[str]:
    """Names used as values, not as the function being called."""
    functions = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in functions}


def _is_calculation(expression: str) -> bool:
    """False for a bare value, a copy, or one quantity merely rescaled or squared.

    A function applied to a quantity counts: ln(2) / t_half, sqrt(v), comb(n, 3).
    """
    tree = _parse(expression)
    nodes = list(ast.walk(tree))
    names = _values_used(tree) - _UNCLAIMABLE
    if called_functions(expression) & set(_BOUND_FUNCTIONS) or len(names) > 1:
        return True
    if names and called_functions(expression):
        return True
    return bool(names) and any(isinstance(n, (ast.Add, ast.Sub)) for n in nodes)


def linked_calculations(givens: list[Given], steps: list[Step]) -> int:
    """How many steps really calculate something that the final answer depends on."""
    values = run_program(givens, steps)
    needed, count = {steps[-1].name}, 0
    for step in reversed(steps):
        if needed & {step.name, written_name(step, givens, steps)}:
            needed |= used_names(step.expression)
            # Writing down f(x) for a later integral is not a calculation yet.
            if not isinstance(values[step.name], Formula):
                count += _is_calculation(step.expression)
    return count


def integrands_below_zero(givens: list[Given], steps: list[Step]) -> list[str]:
    """Integrals whose curve is negative somewhere, so "area" could mean two things."""
    names = run_program(givens, steps)
    found = []
    for step in steps:
        for call in ast.walk(_parse(step.expression)):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == "integral"):
                continue
            body, variable = call.args[0], call.args[1].id
            while isinstance(body, ast.Name) and isinstance(names.get(body.id), Formula):
                body = names[body.id].tree
            if (isinstance(body, ast.Call) and isinstance(body.func, ast.Name)
                    and body.func.id == "abs"):
                body = body.args[0]  # abs() picks one meaning; the wording still has two.
            limits = [_walk(arg, names) for arg in call.args[2:]]
            f, _, _, (low, high) = _curve(body, names, variable, limits)
            curve = [f(low + (high - low) * i / 400) for i in range(401)]
            if min(curve) < -1e-9 * max(map(abs, curve)):
                found.append(step.name)
    return found
