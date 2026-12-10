"""Capture module calls and tensor metadata from a local meta-device forward pass."""

import platform
import sys
from collections import defaultdict
from contextlib import ExitStack
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from urllib.parse import quote

import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .ast_parser import call_anchor, capture_constructor_arguments, class_anchor, parse_module_classes
from .canonicalizer import finalize, fingerprint, fold_module_lists, scoped_id
from .manifest import build_inputs, load_manifest
from .metrics import SUPPORTED, CoverageTracker, forward_flops
from .protocol import digest


def runtime_fingerprint():
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "capture_backend": f"FakeTensorMode/meta/{KERNEL_VERSION}"}


KERNEL_VERSION = fingerprint([
    (path.name, digest(path.read_text(encoding="utf-8"))) for path in sorted(Path(__file__).parent.glob("*.py"))
])

PROVENANCE_OPERATIONS = frozenset(
    function for namespace in (torch, torch.Tensor)
    for name in ("view", "view_as", "reshape", "reshape_as", "transpose", "permute", "contiguous",
                 "repeat_interleave", "split", "chunk", "unbind", "flatten", "unsqueeze", "squeeze",
                 "expand", "expand_as", "swapaxes", "swapdims", "__getitem__")
    if (function := getattr(namespace, name, None)) is not None
)
SDPA = torch.nn.functional.scaled_dot_product_attention


def tensor_ports(value, port):
    if isinstance(value, torch.Tensor):
        yield port, value
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from tensor_ports(item, f"{port}/{index}")
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from tensor_ports(value[key], scoped_id(port, str(key)))


def metadata(port, tensor):
    return {"port": port, "shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}


def load_target(path, qualname, stack):
    module_name = f"_tensorloom_model_{digest(str(path))}"
    module_spec = spec_from_file_location(module_name, path)
    module = module_from_spec(module_spec)
    sys.modules[module_name] = module
    stack.callback(sys.modules.pop, module_name, None)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    cls = module
    for attribute in qualname.split("."):
        cls = getattr(cls, attribute)
    if not isinstance(cls, type) or not issubclass(cls, nn.Module):
        raise TypeError("Target must be a torch.nn.Module class")
    return cls


def target_file(root, target):
    filename, qualname = target.split(":", 1)
    path = (root / filename).resolve()
    if path.suffix != ".py" or not path.is_relative_to(root):
        raise ValueError("Expected a Python file relative to the manifest directory")
    return path, qualname


def show_module_call(module, has_path, expose_root):
    return has_path or expose_root or type(module) in SUPPORTED or not any(module.children())


def missing_evidence(filename, target):
    return {
        "source_anchor": {"file": filename, "line": 1, "start_line": 1, "column": 0,
                          "end_line": 1, "end_column": 0},
        "ast_hash": digest(target),
    }


class Capture:
    def __init__(self, root, ir, calls, prefix, spec, expose_root):
        self.root = root
        self.ir = ir
        self.calls = calls
        self.prefix = prefix
        self.spec = spec
        self.expose_root = expose_root
        self.by_definition = defaultdict(list)
        self.definitions = {}
        self.producers = {}
        self.tracker = CoverageTracker()
        self.failed_exceptions = []
        self.parameters = {}
        self.parameters_known = False
        self.root_call = None
        self.module_stack = []
        self.functional_counts = defaultdict(int)
        self.user_composites = set()
        self.inside_sdpa = False

    def report(self, phase, error, call):
        self.ir["diagnostics"].append({
            "severity": "warning", "code": f"capture.{phase}", "node_id": call["id"],
            "message": f"{phase.capitalize()} capture failed ({type(error).__name__})",
        })

    def record(self, definition, evidence, inputs=(), output=None, sources=(), opaque=False, metrics=None):
        definition_id = definition["id"]
        prior = self.by_definition[definition_id]
        call_id = f"{definition_id}#{len(prior) + 1}"
        outputs = list(tensor_ports(output, "output"))
        call = {
            "id": call_id, "module_definition_id": definition_id, **evidence,
            "inputs": [metadata(port, tensor) for port, tensor in inputs],
            "outputs": [metadata(port, tensor) for port, tensor in outputs],
        }
        if opaque:
            call["opaque"] = True
        if metrics is not None:
            call["metrics"] = metrics
        prior.append(call)
        self.ir["call_occurrences"].append(call)
        self.calls.append(call_id)
        if definition_id == self.prefix:
            self.root_call = call_id
        for port, source in sources:
            self.ir["edges"].append({
                "id": f"{call_id}:{port}", "source": source,
                "target": {"node_id": call_id, "port": port},
            })
        for port, tensor in reversed(outputs):
            # Keep a reference to prevent identity reuse during the pass.
            self.producers[id(tensor)] = (tensor, {"node_id": call_id, "port": port})
        return call

    def record_functional(self, kind, target, inputs, output, evidence=None):
        parent = self.module_stack[-1]
        parent_id = parent["id"]
        suffix = {
            "ResidualAdd": "residual_add",
            "Concat": "concat",
            "SiLU": "silu",
            "GELU": "gelu",
            "ScaledDotProductAttention": "sdpa",
        }[kind]
        count_key = (parent_id, kind)
        self.functional_counts[count_key] += 1
        ordinal = self.functional_counts[count_key]
        # User module names are URL-encoded, so a literal dollar sign is reserved.
        definition_id = f"{parent_id}/$op:{suffix}_{ordinal}"
        if definition_id not in self.definitions:
            definition = {
                "id": definition_id, "kind": kind, "target": target,
                "source_anchor": parent["source_anchor"], "ast_hash": parent["ast_hash"],
                "parameter_count": 0, "parameter_shapes": {},
                "structural_hash": fingerprint([parent["ast_hash"], kind, ordinal]),
            }
            self.definitions[definition_id] = definition
            self.ir["module_definitions"].append(definition)
        inputs = list(inputs)
        sources = [(port, self.producers[id(tensor)][1]) for port, tensor in inputs
                   if id(tensor) in self.producers]
        return self.record(self.definitions[definition_id],
                           evidence or {"source_anchor": parent["source_anchor"], "ast_hash": parent["ast_hash"]},
                           inputs=inputs, output=output, sources=sources)

    def function_mode(self):
        capture = self

        class FunctionalCapture(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if not capture.module_stack:
                    return func(*args, **kwargs)
                if func is SDPA:
                    capture.inside_sdpa = True
                    try:
                        output = func(*args, **kwargs)
                    finally:
                        capture.inside_sdpa = False
                    inputs = ((port, args[index] if index < len(args) else kwargs.get(name))
                              for index, (name, port) in enumerate(zip(
                                  ("query", "key", "value", "attn_mask"), ("q", "k", "v", "attn_mask"))))
                    capture.record_functional(
                        "ScaledDotProductAttention", "torch.functional:ScaledDotProductAttention",
                        ((port, tensor) for port, tensor in inputs if isinstance(tensor, torch.Tensor)),
                        output, call_anchor(capture.root, capture.module_stack[-1]),
                    )
                    return output
                output = func(*args, **kwargs)
                if func in PROVENANCE_OPERATIONS:
                    source = args[0] if args else kwargs.get("input")
                    producer = capture.producers.get(id(source))
                    if producer is not None:
                        for _, tensor in tensor_ports(output, "output"):
                            capture.producers.setdefault(id(tensor), (tensor, producer[1]))
                return output

        return FunctionalCapture()

    def dispatch_mode(self):
        capture = self

        class FunctionalDispatch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                output = func(*args, **(kwargs or {}))
                if not capture.module_stack or capture.inside_sdpa:
                    return output
                parent = capture.module_stack[-1]
                if parent["id"] not in capture.user_composites:
                    return output
                name = str(func)
                kind = target = None
                if name == "aten.add.Tensor":
                    tensors = [item for _, item in tensor_ports(args, "args")]
                    producers = [capture.producers.get(id(item)) for item in tensors]
                    if len(tensors) == 2 and all(producers) and producers[0][1] != producers[1][1]:
                        kind, target = "ResidualAdd", "torch.functional:ResidualAdd"
                elif name == "aten.cat.default":
                    kind, target = "Concat", "torch.functional:Concat"
                elif name.startswith("aten.silu"):
                    kind, target = "SiLU", "torch.functional:SiLU"
                elif name.startswith("aten.gelu"):
                    kind, target = "GELU", "torch.functional:GELU"
                elif name.startswith(("aten.scaled_dot_product_attention", "aten._scaled_dot_product_")):
                    kind, target = "ScaledDotProductAttention", "torch.functional:ScaledDotProductAttention"
                if kind is not None:
                    capture.record_functional(kind, target, tensor_ports(args, "args"), output)
                return output

        return FunctionalDispatch()

    def setup_modules(self, model, cls, static, init_arguments, stack):
        modules = list(model.named_modules())
        aliases = {id(module): name for name, module in modules}
        ids = {name: scoped_id(self.prefix, name) if name else self.prefix for name, _ in modules}
        structures = {}
        filename = self.spec["target"].split(":", 1)[0]
        for name, module in reversed(modules):
            kind = type(module)
            target = f"{kind.__module__}:{kind.__qualname__}"
            if kind.__module__ == cls.__module__:
                target = f"{filename}:{kind.__qualname__}"
            try:
                evidence = static.get(kind.__qualname__) if kind.__module__ == cls.__module__ else None
                evidence = evidence or class_anchor(kind, self.root)
            except (OSError, TypeError, ValueError):
                evidence = missing_evidence(filename, target)
            parameters = dict(module.named_parameters(recurse=False, remove_duplicate=False))
            parameter_shapes = {key: list(value.shape) for key, value in parameters.items()}
            definition = {
                "id": ids[name], "kind": kind.__name__, "target": target, **evidence,
                "parameter_count": sum(value.numel() for value in {id(v): v for v in parameters.values()}.values()),
                "parameter_shapes": parameter_shapes,
            }
            if not name:
                definition["target"] = self.spec["target"]
                definition["init_kwargs"] = self.spec.get("init_kwargs", {})
            elif id(module) in init_arguments:
                definition["init_kwargs"] = init_arguments[id(module)][1]
            # Shared children can be reached through an earlier or a later registered parent.
            configuration = kind.extra_repr(module) if kind.__module__.startswith("torch.nn.") else ""
            if isinstance(module, nn.MultiheadAttention):
                configuration = [module.embed_dim, module.num_heads, module.dropout, module.batch_first,
                                 module.add_zero_attn, module.bias_k is not None]
            structures[id(module)] = [kind.__qualname__, definition["ast_hash"], parameter_shapes, configuration,
                                      definition.get("init_kwargs", {})]
            self.definitions[ids[name]] = definition
            if kind.__module__ == cls.__module__ and any(module.children()):
                self.user_composites.add(ids[name])

        def structure(module, active):
            key = id(module)
            if key in active:
                return structures[key]
            if key not in hashes:
                children = [(name, structure(child, active | {key}))
                            for name, child in module._modules.items() if child is not None]
                hashes[key] = fingerprint([structures[key], children])
            return hashes[key]

        hashes = {}
        module_lists = []
        for name, module in modules:
            definition = self.definitions[ids[name]]
            definition["structural_hash"] = structure(module, set())
            self.ir["module_definitions"].append(definition)
            if isinstance(module, nn.ModuleList):
                members = [ids[aliases[id(member)]] for member in module]
                module_lists.append((ids[name], members))
        for name, module in modules:
            show = show_module_call(module, bool(name), self.expose_root)
            self.wrap_forward(module, self.definitions[ids[name]], show, stack)
        return module_lists

    def wrap_forward(self, module, definition, show, stack):
        forward = module.forward
        supported = type(module) in SUPPORTED
        leaf = not any(module.children())

        def capture_forward(*args, **kwargs):
            # MultiheadAttention owns its projection work, including any child calls.
            measure = not self.tracker.modeled_depth
            inputs = [*tensor_ports(args, "args"), *tensor_ports(kwargs, "kwargs")]
            sources = [(port, self.producers[id(tensor)][1]) for port, tensor in inputs
                       if id(tensor) in self.producers]
            self.module_stack.append(definition)
            self.tracker.modeled_depth += int(supported)
            try:
                output = forward(*args, **kwargs)
            except (Exception, SystemExit) as error:
                if not any(previous is error for previous in self.failed_exceptions):
                    self.failed_exceptions.append(error)
                    call = self.record(definition, call_anchor(self.root, definition), inputs, sources=sources, opaque=True)
                    self.report("forward", error, call)
                raise
            finally:
                self.tracker.modeled_depth -= int(supported)
                self.module_stack.pop()
            if show:
                metrics = None
                if measure and (supported or leaf):
                    tensors = {id(tensor): tensor for _, tensor in tensor_ports(output, "output")}
                    metrics = {"activation_bytes": sum(t.numel() * t.element_size() for t in tensors.values())}
                    if supported and isinstance(output, (torch.Tensor, tuple)):
                        primary = output[0] if isinstance(output, tuple) else output
                        metrics["forward_flops"] = forward_flops(module, args, kwargs, primary)
                self.record(definition, call_anchor(self.root, definition), inputs, output, sources, metrics=metrics)
            return output

        if "forward" in vars(module):
            stack.callback(setattr, module, "forward", vars(module)["forward"])
        else:
            stack.callback(delattr, module, "forward")
        module.forward = capture_forward

    def run(self):
        target = self.spec["target"]
        path, qualname = target_file(self.root, target)
        evidence = missing_evidence(path.relative_to(self.root).as_posix(), target)
        phase = "source"
        try:
            static = parse_module_classes(path, self.root)
            evidence = static.get(qualname, evidence)
            with ExitStack() as stack:
                phase = "import"
                cls = load_target(path, qualname, stack)
                stack.enter_context(FakeTensorMode())
                stack.enter_context(self.dispatch_mode())
                stack.enter_context(torch.device("meta"))
                stack.enter_context(torch.no_grad())
                phase = "instantiate"
                with ExitStack() as constructors:
                    init_arguments = capture_constructor_arguments(cls, static, constructors)
                    model = cls(**self.spec.get("init_kwargs", {})).eval()
                # Retain the objects until aggregation so IDs cannot be reused between captures.
                self.parameters = {id(parameter): (parameter, parameter.numel())
                                   for parameter in model.parameters()}
                self.parameters_known = True
                phase = "inspect"
                module_lists = self.setup_modules(model, cls, static, init_arguments, stack)
                phase = "inputs"
                args, kwargs = build_inputs(self.spec, torch.empty)
                phase = "forward"
                try:
                    with self.tracker, self.function_mode():
                        model(*args, **kwargs)
                finally:
                    fold_module_lists(module_lists, self.definitions, self.by_definition, self.ir["folding_groups"])
        except (Exception, SystemExit) as error:
            diagnosed = any(previous is error for previous in self.failed_exceptions)
            if not diagnosed or (self.expose_root and self.root_call is None):
                definition = self.definitions.get(self.prefix) or {
                    "id": self.prefix, "kind": qualname.rsplit(".", 1)[-1], "target": target,
                    **evidence, "init_kwargs": self.spec.get("init_kwargs", {}),
                }
                if not any(item["id"] == self.prefix for item in self.ir["module_definitions"]):
                    self.ir["module_definitions"].append(definition)
                call = self.record(definition, {key: definition[key] for key in ("source_anchor", "ast_hash")}, opaque=True)
                if not diagnosed:
                    self.report(phase, error, call)
        finally:
            self.producers.clear()
            self.failed_exceptions.clear()


def capture_view(root, view, ir):
    calls = []
    captures = []
    system_graph = view["kind"] == "system_graph"
    spec_ids = {spec["id"] for spec in view["nodes"]}
    if len(spec_ids) != len(view["nodes"]):
        raise ValueError("Expected unique node IDs within each view")
    if len({edge["id"] for edge in view["edges"]}) != len(view["edges"]):
        raise ValueError("Expected unique edge IDs within each view")
    for edge in view["edges"]:
        if any(edge[endpoint]["node_id"] not in spec_ids for endpoint in ("source", "target")):
            raise ValueError("Declared edge refers to an unknown node")
    endpoints = {edge[end]["node_id"] for edge in view["edges"] for end in ("source", "target")}
    view_id = quote(view["id"], safe="")
    roots = {}
    for spec in view["nodes"]:
        expose_root = system_graph or spec["id"] in endpoints
        capture = Capture(root, ir, calls, scoped_id(view_id, spec["id"]), spec, expose_root)
        if system_graph:
            starts = {key: len(ir[key]) for key in (
                "call_occurrences", "module_definitions", "edges", "folding_groups", "diagnostics",
            )}
            capture.run()
            for diagnostic in ir["diagnostics"][starts["diagnostics"]:]:
                diagnostic["node_id"] = capture.root_call
            for key in ("edges", "folding_groups"):
                del ir[key][starts[key]:]
            for key, root_id in (("call_occurrences", capture.root_call), ("module_definitions", capture.prefix)):
                start = starts[key]
                ir[key][start:] = [item for item in ir[key][start:] if item["id"] == root_id]
        else:
            capture.run()
        captures.append(capture)
        roots[spec["id"]] = capture.root_call
    for edge in view["edges"]:
        ir["edges"].append({
            "id": scoped_id(f"{view_id}:declared", edge["id"]),
            **{end: {**edge[end], "node_id": roots[edge[end]["node_id"]]} for end in ("source", "target")},
        })
    ir["views"].append({"id": view["id"], "kind": view["kind"], "call_occurrence_ids": list(roots.values()) if system_graph else calls})
    return captures


def analyze_model(manifest_path, view_id=None):
    manifest_path = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    env = manifest.get("env", {})
    if env.get("device", "meta") != "meta" or "ssh_host" in env or "python" in env:
        raise ValueError("Capture uses the local interpreter and meta device")
    views = [view for view in manifest["views"] if view_id is None or view["id"] == view_id]
    if not views or len({view["id"] for view in views}) != len(views):
        raise ValueError("Expected existing views with unique IDs")
    ir = {
        "schema_version": 1,
        "runtime_fingerprint": runtime_fingerprint(),
        "views": [], "module_definitions": [], "call_occurrences": [], "edges": [],
        "folding_groups": [], "diagnostics": [],
    }
    captures = [capture for view in sorted(views, key=lambda view: view["id"])
                for capture in capture_view(manifest_path.parent, view, ir)]
    measured_calls = [call for capture in captures for calls in capture.by_definition.values() for call in calls]
    opaque = any(call.get("opaque") for call in measured_calls)
    known = sum(capture.parameters_known for capture in captures)
    parameters = {key: size for capture in captures for key, size in capture.parameters.items()}
    ir["metrics"] = {"parameter_count": sum(size for _, size in parameters.values())} if known else {}
    coverage = ir["metrics_coverage"] = {
        "shapes": "partial" if opaque else "complete",
        "parameter_count": "complete" if known == len(captures) else "partial" if known else "unavailable",
        "dataflow": "partial",
    }
    for metric in ("forward_flops", "activation_bytes"):
        values = [call["metrics"][metric] for call in measured_calls if metric in call.get("metrics", {})]
        if values:
            ir["metrics"][metric] = sum(values)
        coverage[metric] = ("partial" if opaque else "unknown" if not values
                            else "partial" if any(c.tracker.unmodeled for c in captures) else "exact")
    return finalize(ir)
