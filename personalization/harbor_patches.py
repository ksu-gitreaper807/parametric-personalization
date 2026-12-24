"""Parse single-feature Python patches and evaluate them in a narrow language."""

import ast
import builtins
from copy import deepcopy
import re
import signal

from personalization.harbor_tasks import FEATURES, Feature


SAFE_BUILTINS = {
    name: getattr(builtins, name) for name in (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "float", "int", "isinstance",
        "len", "list", "max", "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
    )
}
SAFE_METHODS = {
    "append", "casefold", "copy", "count", "extend", "get", "index", "items", "join", "keys", "lower",
    "pop", "replace", "setdefault", "sort", "split", "splitlines", "strip", "upper", "values", "add",
}
FORBIDDEN = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.With, ast.AsyncWith, ast.AsyncFunctionDef,
             ast.Try, ast.TryStar, ast.Raise, ast.Delete, ast.Await, ast.Yield, ast.YieldFrom)
FEATURE_NAMES = {feature.name for feature in FEATURES}
FENCE = re.compile(r"\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)\x60{3}", re.DOTALL | re.IGNORECASE)


class InvalidPatch(ValueError):
    """Generated code is outside the feature patch contract."""


class CaseTimeout(BaseException):
    """The generated function exhausted its test slot."""


def validate_patch(feature: Feature, generated: str) -> str:
    match = FENCE.search(generated)
    source = (match.group(1) if match else generated).strip()
    if not source or len(source) > 20_000:
        raise InvalidPatch("Missing or oversized implementation.")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as error:
        raise InvalidPatch("The response does not contain valid Python.") from error
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise InvalidPatch("Return a single function definition.")
    function = tree.body[0]
    args = function.args
    if (
        function.name != feature.name or function.decorator_list or function.returns or args.posonlyargs
        or args.kwonlyargs or args.vararg or args.kwarg or args.defaults
        or [arg.arg for arg in args.args] != feature.parameters.split(", ")
        or any(arg.annotation for arg in args.args)
    ):
        raise InvalidPatch("The function signature must match the feature request.")
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN) or isinstance(node, ast.FunctionDef) and node is not function:
            raise InvalidPatch("The implementation uses an unsupported construct.")
        if isinstance(node, (ast.Name, ast.arg)):
            name = node.id if isinstance(node, ast.Name) else node.arg
            if name.startswith("_") and name != "_":
                raise InvalidPatch("Private names are outside the patch contract.")
        if isinstance(node, ast.Attribute) and node.attr not in SAFE_METHODS:
            raise InvalidPatch(f"The attribute {node.attr} is outside the patch contract.")
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name) and target.id in SAFE_BUILTINS.keys() | FEATURE_NAMES:
                continue
            if isinstance(target, ast.Attribute) and target.attr in SAFE_METHODS:
                continue
            raise InvalidPatch("The call is outside the feature API.")
    try:
        compile(tree, "<feature>", "exec")
    except SyntaxError as error:
        raise InvalidPatch("The response does not compile.") from error
    return source + "\n"


def release_namespace(sources: dict[str, str]) -> dict:
    scope = {"__builtins__": SAFE_BUILTINS.copy()}
    for feature in FEATURES:
        if feature.name in sources:
            source = validate_patch(feature, sources[feature.name])
            exec(compile(source, f"<{feature.module}.{feature.name}>", "exec"), scope)
    return {feature.name: scope[feature.name] for feature in FEATURES if feature.name in scope}


def _expire(signum, frame):
    raise CaseTimeout()


def bounded_call(call, *args):
    old = signal.signal(signal.SIGALRM, _expire)
    signal.setitimer(signal.ITIMER_REAL, 0.1)
    try:
        return call(*deepcopy(args))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def unit_outcomes(features: dict) -> dict:
    outcomes = {}
    for feature in FEATURES:
        results = []
        for arguments, expected in feature.cases:
            try:
                results.append(bool(bounded_call(features[feature.name], *arguments) == expected))
            except (Exception, CaseTimeout):
                results.append(False)
        outcomes[feature.name] = results
    return outcomes
