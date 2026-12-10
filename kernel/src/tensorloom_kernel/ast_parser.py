"""Extract normalized source evidence without executing a model file."""

import ast
import inspect
import json
from functools import lru_cache, wraps
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from .protocol import canonical_json, digest


@lru_cache(maxsize=64)
def parse_source(source):
    return ast.parse(source)


def file_ast(path):
    return parse_source(path.read_text(encoding="utf-8"))


def anchor(path, node, root):
    torch_root = Path(torch.__file__).resolve().parent.parent
    if path.is_relative_to(root):
        file = path.relative_to(root).as_posix()
    elif path.is_relative_to(torch_root / "torch"):
        file = path.relative_to(torch_root).as_posix()
    else:
        file = path.name
    return {
        "source_anchor": {
            "file": file, "line": node.lineno, "start_line": node.lineno, "column": node.col_offset,
            "end_line": node.end_lineno, "end_column": node.end_col_offset,
        },
        "ast_hash": digest(ast.dump(node, include_attributes=False)),
    }


def constructor_signature(node):
    constructor = next((item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.name == "__init__"), None)
    if constructor is None:
        return None
    args = constructor.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    parameters = []
    for index, (arg, default) in enumerate(zip(positional, defaults)):
        if index == 0:
            continue  # Instance receiver.
        kind = "positional_only" if index < len(args.posonlyargs) else "positional_or_keyword"
        parameters.append(parameter(arg, kind, default))
    if args.vararg:
        parameters.append(parameter(args.vararg, "var_positional"))
    parameters.extend(parameter(arg, "keyword_only", default)
                      for arg, default in zip(args.kwonlyargs, args.kw_defaults))
    if args.kwarg:
        parameters.append(parameter(args.kwarg, "var_keyword"))
    return parameters


def parameter(arg, kind, default=None):
    result = {"name": arg.arg, "kind": kind}
    if arg.annotation is not None:
        result["annotation"] = ast.unparse(arg.annotation)
    if default is not None:
        result["default"] = ast.unparse(default)
    return result


def class_evidence(path, node, root):
    result = anchor(path, node, root)
    signature = constructor_signature(node)
    if signature is not None:
        result["init_signature"] = signature
    return result


def parse_module_classes(path, root):
    """Return class evidence keyed by qualified name without importing the file."""
    classes = {}

    def visit(body, prefix):
        for node in body:
            if isinstance(node, ast.ClassDef):
                name = prefix + node.name
                classes[name] = class_evidence(path, node, root)
                visit(node.body, name + ".")
            elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(ast.iter_child_nodes(node), prefix)

    visit(file_ast(path).body, "")
    return classes


def capture_constructor_arguments(target, class_names, stack):
    """Bind actual arguments for constructors defined in the target source file."""
    arguments = {}

    def wrap(constructor, signature):
        receiver = next(iter(signature.parameters))

        @wraps(constructor)
        def initialize(instance, *args, **kwargs):
            constructor(instance, *args, **kwargs)
            bound = signature.bind(instance, *args, **kwargs)
            bound.apply_defaults()
            values = {}
            for name, value in bound.arguments.items():
                kind = signature.parameters[name].kind
                if name == receiver or kind is inspect.Parameter.VAR_POSITIONAL:
                    continue
                for key, item in (value.items() if kind is inspect.Parameter.VAR_KEYWORD else [(name, value)]):
                    try:
                        values[key] = json.loads(canonical_json(item))
                    except (TypeError, ValueError, RecursionError):
                        continue
            arguments[id(instance)] = (instance, values)

        return initialize

    module = inspect.getmodule(target)
    seen = set()
    for name in class_names:
        cls = module
        for component in name.split("."):
            cls = vars(cls).get(component) if hasattr(cls, "__dict__") else None
        if not isinstance(cls, type) or not issubclass(cls, nn.Module) or cls.__module__ != target.__module__:
            continue
        constructor = vars(cls).get("__init__")
        if constructor is None or cls in seen:
            continue
        try:
            signature = inspect.signature(constructor)
        except (TypeError, ValueError):
            continue
        if signature.parameters:
            stack.enter_context(patch.object(cls, "__init__", wrap(constructor, signature)))
            seen.add(cls)
    return arguments


def class_anchor(cls, root):
    path = Path(inspect.getsourcefile(cls)).resolve()
    _, first_line = inspect.getsourcelines(cls)
    for node in ast.walk(file_ast(path)):
        if isinstance(node, ast.ClassDef) and node.name == cls.__name__:
            start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            if start == first_line:
                return class_evidence(path, node, root)
    raise ValueError(f"No class AST found for {cls.__qualname__}")


def call_anchor(root, fallback):
    frame = inspect.currentframe().f_back
    while frame is not None:
        filename = frame.f_code.co_filename
        if not filename.startswith("<") and not frame.f_globals.get("__name__", "").startswith("tensorloom_kernel."):
            path = Path(filename).resolve()
            if path.is_relative_to(root) and path.is_file():
                position = inspect.getframeinfo(frame, context=0).positions
                if position is not None:
                    for node in ast.walk(file_ast(path)):
                        if isinstance(node, ast.Call) and (
                            node.lineno, node.end_lineno, node.col_offset, node.end_col_offset
                        ) == tuple(position):
                            return anchor(path, node, root)
        frame = frame.f_back
    return {key: fallback[key] for key in ("source_anchor", "ast_hash")}


