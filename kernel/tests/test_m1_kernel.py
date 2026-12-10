import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tensorloom_kernel.differ import diff_graphs
from tensorloom_kernel.manifest import load_manifest
from tensorloom_kernel.meta_capture import analyze_model
from tensorloom_kernel.protocol import canonical_json, digest, validate_contract

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "fixtures/models"
FIXTURES = ("tiny_conv_net", "mini_transformer", "ppo_actor_critic", "opaque_dynamic_net")


def manifest_for(name):
    return MODELS / name / "model_graph.yaml"


@pytest.mark.parametrize("name", FIXTURES)
def test_graph_ir_is_valid_and_byte_identical(name):
    first, second = (analyze_model(manifest_for(name)) for _ in range(2))
    assert validate_contract("graph-ir", first) == first
    assert canonical_json(first).encode() == canonical_json(second).encode()
    assert first["ir_hash"] == second["ir_hash"]
    assert first["ir_hash"] == digest(canonical_json({k: v for k, v in first.items() if k != "ir_hash"}))
    calls = {call["id"] for call in first["call_occurrences"]}
    definitions = {definition["id"] for definition in first["module_definitions"]}
    assert len(calls) == len(first["call_occurrences"])
    assert all(item["module_definition_id"] in definitions for item in first["call_occurrences"])
    assert all(set(view["call_occurrence_ids"]) <= calls for view in first["views"])
    assert all(edge[end]["node_id"] in calls for edge in first["edges"] for end in ("source", "target"))


def test_transformer_folds_four_blocks_and_counts_tied_weight_once():
    ir = analyze_model(manifest_for("mini_transformer"))
    assert not ir["diagnostics"]
    group, = ir["folding_groups"]
    assert group["label"] == "×4"
    assert group["node_ids"] == [f"transformer/model/blocks.{index}#1" for index in range(4)]
    calls = {call["id"]: call for call in ir["call_occurrences"]}
    assert all(calls[member]["outputs"][0]["shape"] == [2, 8, 32] for member in group["node_ids"])
    assert calls["transformer/model/lm_head#1"]["outputs"][0]["shape"] == [2, 8, 64]
    assert ir["metrics"]["parameter_count"] == sum(d["parameter_count"] for d in ir["module_definitions"]) - 64 * 32
    assert ir["metrics"]["forward_flops"] > 0
    assert ir["metrics_coverage"]["forward_flops"] == "partial"  # Functional residual adds.


def test_tiny_conv_metrics():
    ir = analyze_model(manifest_for("tiny_conv_net"))
    assert ir["metrics"] == {"parameter_count": 112, "forward_flops": 14592, "activation_bytes": 3088}
    assert ir["metrics_coverage"]["forward_flops"] == ir["metrics_coverage"]["activation_bytes"] == "exact"


def test_ppo_system_edges_and_independent_module_views():
    ir = analyze_model(manifest_for("ppo_actor_critic"))
    views = {view["id"]: view for view in ir["views"]}
    assert set(views) == {"actor", "critic", "rollout"}
    system = views["rollout"]
    assert system["kind"] == "system_graph"
    assert {f"rollout/{node}#1" for node in ("actor", "critic", "env")} == set(system["call_occurrence_ids"])
    edges = {(edge["source"]["node_id"], edge["target"]["node_id"]) for edge in ir["edges"]}
    assert {(f"rollout/{a}#1", f"rollout/{b}#1") for a, b in (
        ("env", "actor"), ("env", "critic"), ("actor", "env"), ("critic", "env"),
    )} <= edges
    rollout = analyze_model(manifest_for("ppo_actor_critic"), "rollout")
    assert rollout["views"] == [system]
    assert {call["id"] for call in rollout["call_occurrences"]} == set(system["call_occurrence_ids"])
    assert len(rollout["edges"]) == 4
    for view, container in (("actor", "policy"), ("critic", "value")):
        assert {f"{view}/{view}/{container}.{index}#1" for index in range(3)} <= set(views[view]["call_occurrence_ids"])


def test_dynamic_forward_preserves_partial_evidence():
    ir = analyze_model(manifest_for("opaque_dynamic_net"))
    projection, blackbox = ir["call_occurrences"]
    assert projection["outputs"][0]["shape"] == [2, 8]
    assert blackbox["opaque"] and blackbox["id"].endswith("/dynamic#1")
    assert blackbox["source_anchor"]["file"] == "model.py"
    anchor = blackbox["source_anchor"]
    source_line = (MODELS / "opaque_dynamic_net/model.py").read_text().splitlines()[anchor["start_line"] - 1]
    assert "self.dynamic(" in source_line
    assert blackbox["inputs"][0]["shape"] == [2, 8] and not blackbox["outputs"]
    assert ir["metrics_coverage"]["shapes"] == ir["metrics_coverage"]["forward_flops"] == "partial"
    assert ir["diagnostics"][0]["node_id"] == blackbox["id"]
    assert ir["diagnostics"][0]["code"] == "capture.forward"


def write_manifest(directory, source):
    directory.mkdir(exist_ok=True)
    (directory / "model.py").write_text(source, encoding="utf-8")
    path = directory / "model_graph.yaml"
    path.write_text("""version: 1
views:
  - id: module
    kind: module_graph
    nodes:
      - id: model
        target: model.py:Model
        dummy_inputs: [{shape: [2, 4], dtype: float32}]
    edges: []
""", encoding="utf-8")
    return path


@pytest.mark.parametrize("phase", ["import", "instantiate"])
def test_ast_only_fallback(tmp_path, phase):
    source = """from torch import nn

class Model(nn.Module):
    def __init__(self, width: int = 4, /, *, bias=True):
        super().__init__()
        raise RuntimeError('constructor failed')
"""
    if phase == "import":
        source += "\nraise ImportError('dependency unavailable')\n"
    ir = analyze_model(write_manifest(tmp_path, source))
    definition, = ir["module_definitions"]
    assert definition["source_anchor"]["start_line"] == 3
    assert definition["init_signature"] == [
        {"name": "width", "kind": "positional_only", "annotation": "int", "default": "4"},
        {"name": "bias", "kind": "keyword_only", "default": "True"},
    ]
    assert ir["call_occurrences"][0]["opaque"]
    assert ir["diagnostics"][0]["code"] == f"capture.{phase}"


def test_diff_python_and_stdio(tmp_path):
    source = """from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 4, bias=True)
        self.before = nn.Tanh()
        self.remove = nn.ReLU()
        self.repeat_one = nn.Identity()
        self.repeat_two = nn.Identity()

    def forward(self, x):
        x = self.before(self.layer(x))
        return self.repeat_two(self.repeat_one(self.remove(x)))
"""
    target = (source.replace("bias=True", "bias=False").replace("before", "after")
              .replace("remove", "add").replace("nn.ReLU()", "nn.Sigmoid()")
              .replace("repeat_one", "move_one").replace("repeat_two", "move_two"))
    base_path = write_manifest(tmp_path / "base", source)
    target_path = write_manifest(tmp_path / "target", target)
    base, updated = map(analyze_model, (base_path, target_path))
    diff = diff_graphs(base, updated)
    assert validate_contract("graph-diff", diff) == diff
    assert canonical_json(diff) == canonical_json(diff_graphs(base, updated))
    nodes = diff["nodes"]
    prefix = "module/model/"
    assert nodes["renamed"] == [{"from_id": prefix + "before#1", "to_id": prefix + "after#1"}]
    assert nodes["added"] == [prefix + name + "#1" for name in ("add", "move_one", "move_two")]
    assert nodes["removed"] == [prefix + name + "#1" for name in ("remove", "repeat_one", "repeat_two")]
    assert nodes["modified"][0]["id"] == prefix + "layer#1"
    assert "parameter_count" in nodes["modified"][0]["fields"]
    assert diff["edges"]["renamed"] == [{"from_id": prefix + "before#1:args/0", "to_id": prefix + "after#1:args/0"}]
    assert diff["summary"] == {"added": 6, "removed": 6, "modified": 1, "renamed": 2}

    requests = [
        ("load_manifest", {"manifest_path": str(base_path)}),
        ("diff_graphs", {"base": base, "target": updated}),
        ("analyze_model", {"manifest_path": str(manifest_for("opaque_dynamic_net"))}),
    ]
    completed = subprocess.run(
        [sys.executable, "-m", "tensorloom_kernel"], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "kernel/src"), "PYTHONHASHSEED": "19"},
        input="".join(canonical_json({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\n"
                      for i, (method, params) in enumerate(requests)),
        text=True, capture_output=True, timeout=60, check=True,
    )
    responses = [validate_contract("kernel-rpc", json.loads(line)) for line in completed.stdout.splitlines()]
    assert [response["id"] for response in responses] == [0, 1, 2]
    assert responses[0]["result"] == load_manifest(base_path)
    assert responses[1]["result"] == diff
    assert canonical_json(responses[2]["result"]) == canonical_json(analyze_model(manifest_for("opaque_dynamic_net")))


def test_synthetic_residual_does_not_collide_with_registered_modules(tmp_path):
    ir = analyze_model(write_manifest(tmp_path, """from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual_add_1 = nn.ReLU()
        self.add_module('$op:residual_add_1', nn.Identity())

    def forward(self, x):
        return self.residual_add_1(x) + self.get_submodule('$op:residual_add_1')(x)
"""))
    definitions = {item["id"]: item["kind"] for item in ir["module_definitions"]}
    assert definitions["module/model/residual_add_1"] == "ReLU"
    assert definitions["module/model/%24op%3Aresidual_add_1"] == "Identity"
    assert definitions["module/model/$op:residual_add_1"] == "ResidualAdd"
    call = "module/model/$op:residual_add_1#1"
    assert {edge["source"]["node_id"] for edge in ir["edges"] if edge["target"]["node_id"] == call} == {
        "module/model/residual_add_1#1", "module/model/%24op%3Aresidual_add_1#1",
    }
