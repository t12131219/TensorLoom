"""Measure real forward and backward passes for local manifest targets."""

import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter_ns
from urllib.parse import quote

import torch
from torch import nn
from torch.autograd.graph import register_multi_grad_hook

from .canonicalizer import scoped_id
from .manifest import build_inputs, load_manifest
from .meta_capture import load_target, show_module_call, target_file, tensor_ports

MIB = 1024 ** 2
PROFILER_LOCK = Lock()


def backward(output):
    terms = [tensor.sum(dtype=torch.float64 if tensor.dtype == torch.float64 else torch.float32)
             for _, tensor in tensor_ports(output, "output")
             if tensor.is_floating_point() and tensor.requires_grad]
    if not terms:
        raise ValueError("Profiling requires a differentiable floating-point output")
    sum(terms).backward()


def gradient_norms(model):
    squared = {}
    for parameter in model.parameters():
        grad = parameter.grad
        if grad is None:
            continue
        if grad.is_sparse:
            grad = grad.coalesce().values()
        dtype = torch.complex128 if grad.is_complex() else torch.float64
        squared[id(parameter)] = torch.linalg.vector_norm(grad, dtype=dtype).item() ** 2
    return {module: math.sqrt(sum(squared.get(id(p), 0) for p in module.parameters()))
            for module in model.modules()}


def cpu_peak(profiler):
    # The trace includes allocator events that occur inside operator ranges.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "memory.json"
        profiler.export_chrome_trace(str(path))
        with path.open(encoding="utf-8") as stream:
            events = json.load(stream)["traceEvents"]
    return max((event["args"]["Total Allocated"] for event in events
                if event.get("name") == "[memory]" and event["args"]["Device Type"] == 0), default=0)


class ModuleTimings:
    def __init__(self, device, definitions):
        self.device = device
        self.cuda = device.type == "cuda"
        self.definitions = definitions
        self.parameters = {module: tuple(p for p in module.parameters() if p.requires_grad)
                           for module in definitions}
        self.counts = Counter()
        self.frames = defaultdict(list)
        self.calls = {}
        self.cpu_ranges = {}
        self.backward_hooks = []
        self.step = 0

    def now(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)
        return perf_counter_ns()

    def before_forward(self, module, args, kwargs):
        if self.cuda:
            scope = name = None
            allocated = torch.cuda.memory_allocated(self.device)
        else:
            name = f"tensorloom forward {self.step}/{len(self.cpu_ranges)}"
            self.cpu_ranges[name] = None
            scope = torch.profiler.record_function(name)
            scope.__enter__()
            allocated = 0
        self.frames[module].append((self.now(), allocated, name, scope))

    def after_forward(self, module, args, kwargs, output):
        if not self.frames[module]:
            return
        start, allocated, name, scope = self.frames[module].pop()
        elapsed = self.now() - start
        if scope is not None:
            scope.__exit__(None, None, None)
        definition = self.definitions[module]
        self.counts[definition] += 1
        call_id = f"{definition}#{self.counts[definition]}"
        samples = self.calls.setdefault(call_id, (module, []))[1]
        sample = {"forward_ms": elapsed / 1e6, "backward_ms": 0.0, "memory_mb": 0.0}
        samples.append(sample)
        if self.cuda:
            sample["memory_mb"] = max(0, torch.cuda.memory_allocated(self.device) - allocated) / MIB
        else:
            self.cpu_ranges[name] = sample
        self.measure_backward(module, args, kwargs, output, sample)

    def measure_backward(self, module, args, kwargs, output, sample):
        # Tensor hooks avoid the output views installed by full module backward hooks,
        # which can break models that use in-place activations.
        outputs = {id(t): t for _, t in tensor_ports(output, "output") if t.requires_grad}
        inputs = {id(t): t for _, t in tensor_ports((args, kwargs), "input") if t.requires_grad}
        inputs.update((id(p), p) for p in self.parameters[module])
        for key in outputs:
            inputs.pop(key, None)
        if not inputs or not outputs:
            return
        start = None

        def begin(_gradient):
            nonlocal start
            start = self.now()

        def end(_gradients):
            if start is not None:
                sample["backward_ms"] = (self.now() - start) / 1e6

        self.backward_hooks.append(register_multi_grad_hook(tuple(outputs.values()), begin, mode="any"))
        self.backward_hooks.append(register_multi_grad_hook(tuple(inputs.values()), end))

    def clear_backward_hooks(self):
        for hook in self.backward_hooks:
            hook.remove()
        self.backward_hooks.clear()

    def read_cpu_memory(self, profiler):
        for event in profiler.events():
            sample = self.cpu_ranges.get(event.name)
            if sample is not None:
                sample["memory_mb"] = max(0, event.cpu_memory_usage) / MIB


def profile_target(model, spec, prefix, device, warmup, steps, expose_root, system_graph):
    embedding_limit = min((m.num_embeddings for m in model.modules() if isinstance(m, nn.Embedding)), default=10)

    def random_tensor(shape, dtype):
        if dtype.is_floating_point or dtype.is_complex:
            return torch.randn(shape, dtype=dtype, device=device)
        limit = 2 if dtype == torch.bool else min(embedding_limit, torch.iinfo(dtype).max + 1)
        return torch.randint(limit, shape, dtype=dtype, device=device)

    args, kwargs = build_inputs(spec, random_tensor)
    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        backward(model(*args, **kwargs))
    model.zero_grad(set_to_none=True)

    definitions = {module: scoped_id(prefix, name) if name else prefix
                   for name, module in model.named_modules()}
    timings = ModuleTimings(device, definitions)
    cpu_profiler = nullcontext() if timings.cuda else torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True, acc_events=True,
    )
    total_forward_ms = 0.0
    with ExitStack() as stack:
        for module in definitions:
            stack.callback(module.register_forward_pre_hook(timings.before_forward, with_kwargs=True).remove)
            stack.callback(module.register_forward_hook(timings.after_forward, with_kwargs=True, always_call=True).remove)
        stack.callback(timings.clear_backward_hooks)
        if timings.cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        with cpu_profiler:
            for step in range(steps):
                timings.step = step
                timings.counts.clear()
                model.zero_grad(set_to_none=True)
                start = timings.now()
                output = model(*args, **kwargs)
                total_forward_ms += (timings.now() - start) / 1e6
                backward(output)
                timings.clear_backward_hooks()
                del output
        if timings.cuda:
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
        else:
            timings.read_cpu_memory(cpu_profiler)
            peak = cpu_peak(cpu_profiler)

    norms = gradient_norms(model)
    modules = {}
    call_occurrences = {}
    for call_id, (module, samples) in timings.calls.items():
        if system_graph and module is not model:
            continue
        definition = definitions[module]
        metrics = {
            "forward_ms": sum(sample["forward_ms"] for sample in samples) / steps,
            "backward_ms": sum(sample["backward_ms"] for sample in samples) / steps,
            "memory_mb": max(sample["memory_mb"] for sample in samples),
            "grad_norm": norms[module],
        }
        aggregate = modules.setdefault(definition, {**metrics, "forward_ms": 0.0, "backward_ms": 0.0})
        for metric in ("forward_ms", "backward_ms"):
            aggregate[metric] += metrics[metric]
        aggregate["memory_mb"] = max(aggregate["memory_mb"], metrics["memory_mb"])
        if show_module_call(module, module is not model, expose_root):
            call_occurrences[call_id] = {"module_definition_id": definition, **metrics}
    return total_forward_ms / steps, peak / MIB, modules, call_occurrences


def profile_model(manifest_path, device="auto", warmup=1, steps=2):
    """Profile manifest targets with real tensors and return metrics keyed by GraphIR IDs.

    Timings are inclusive and averaged per measured step. Memory is the largest
    positive forward allocation delta per call. Peak memory spans forward and
    backward (CPU allocations during profiling, CUDA total allocated memory).
    Gradient norms use the final step and include descendant parameters.
    """
    if device not in ("auto", "cpu", "cuda", "cuda:0"):
        raise ValueError("device must be auto, cpu, cuda, or cuda:0")
    if type(warmup) is not int or warmup < 0 or type(steps) is not int or steps < 1:
        raise ValueError("warmup must be a non-negative integer and steps a positive integer")
    device = torch.device("cuda:0" if device != "cpu" and torch.cuda.is_available() else "cpu")
    manifest_path = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    result = {"device": str(device), "torch_version": str(torch.__version__), "total_forward_ms": 0.0,
              "peak_memory_mb": 0.0, "modules": {}, "call_occurrences": {}}
    # Kineto's CPU profiler and CUDA peak counters are shared across calls.
    with PROFILER_LOCK, torch.inference_mode(False), torch.enable_grad(), torch.device(device):
        for view in manifest["views"]:
            system_graph = view["kind"] == "system_graph"
            endpoints = {edge[end]["node_id"] for edge in view["edges"] for end in ("source", "target")}
            for spec in view["nodes"]:
                prefix = scoped_id(quote(view["id"], safe=""), spec["id"])
                path, qualname = target_file(manifest_path.parent, spec["target"])
                with ExitStack() as stack:
                    cls = load_target(path, qualname, stack)
                    model = cls(**spec.get("init_kwargs", {})).to(device).eval()
                    forward_ms, peak, modules, calls = profile_target(
                        model, spec, prefix, device, warmup, steps, system_graph or spec["id"] in endpoints, system_graph,
                    )
                    del model
                result["total_forward_ms"] += forward_ms
                result["peak_memory_mb"] = max(result["peak_memory_mb"], peak)
                result["modules"].update(modules)
                result["call_occurrences"].update(calls)
    return result
