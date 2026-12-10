import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorloom_kernel.meta_capture import analyze_model
from tensorloom_kernel.profiler import profile_model
from tensorloom_kernel.protocol import canonical_json, validate_contract

ROOT = Path(__file__).resolve().parents[2]


def manifest_for(model):
    return ROOT / "fixtures/models" / model / "model_graph.yaml"


@pytest.mark.parametrize(("model", "projections", "output"), [
    ("llama_gqa_moe", ("q_proj", "k_proj", "v_proj"), "o_proj"),
    ("nanogpt_real", ("c_attn", "c_attn", "c_attn"), "c_proj"),
])
def test_sdpa_capture_is_deterministic(model, projections, output):
    manifest = manifest_for(model)
    graph = analyze_model(manifest)
    assert canonical_json(graph).encode() == canonical_json(analyze_model(manifest)).encode()
    assert not graph["diagnostics"]
    definitions = {item["id"]: item for item in graph["module_definitions"]}
    calls = [call for call in graph["call_occurrences"]
             if definitions[call["module_definition_id"]]["kind"] == "ScaledDotProductAttention"]
    assert len(calls) == 4
    for call in calls:
        call_id = call["id"]
        parent, leaf = call_id.rsplit("/", 1)
        assert leaf == "$op:sdpa_1#1"
        assert {edge["target"]["port"]: edge["source"]["node_id"]
                for edge in graph["edges"] if edge["target"]["node_id"] == call_id} == {
                    port: f"{parent}.{name}#1" for port, name in zip(("q", "k", "v"), projections)
                }
        assert f"{parent}.{output}#1" in {edge["target"]["node_id"] for edge in graph["edges"]
                                          if edge["source"]["node_id"] == call_id}
    if model == "llama_gqa_moe":
        for kind, expected in {
            "GroupedQueryAttention": {"num_heads": 16, "num_kv_heads": 4, "head_dim": 16},
            "SparseMoE": {"num_experts": 8, "top_k": 2},
        }.items():
            matches = [item for item in definitions.values() if item["kind"] == kind]
            assert len(matches) == 4
            assert all(expected.items() <= item["init_kwargs"].items() for item in matches)


def test_capture_and_profile_named_inputs(tmp_path):
    (tmp_path / "model.py").write_text('''from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, x, *, bias=None, **kwargs):
        return {"value": self.proj(x + kwargs["offset"]) + bias}
''', encoding="utf-8")
    manifest = tmp_path / "model_graph.yaml"
    manifest.write_text('''version: 1
views:
  - id: named
    kind: module_graph
    nodes:
      - id: model
        target: model.py:Model
        dummy_inputs:
          - {shape: [2, 4], dtype: float32}
          - {name: bias, shape: [2, 4], dtype: float32}
          - {name: offset, shape: [2, 4], dtype: float32}
    edges: []
''', encoding="utf-8")
    graph = analyze_model(manifest)
    assert not graph["diagnostics"]
    call, = graph["call_occurrences"]
    assert call["id"] == "named/model/proj#1"
    assert call["outputs"][0]["shape"] == [2, 4]
    result = profile_model(manifest, device="cpu", warmup=0, steps=1)
    assert result["call_occurrences"][call["id"]]["grad_norm"] > 0


def assert_profile(result, manifest):
    assert result["torch_version"]
    assert math.isfinite(result["total_forward_ms"]) and result["total_forward_ms"] > 0
    assert math.isfinite(result["peak_memory_mb"]) and result["peak_memory_mb"] > 0
    graph = analyze_model(manifest)
    assert result["modules"].keys() <= {definition["id"] for definition in graph["module_definitions"]}
    assert result["call_occurrences"].keys() <= {call["id"] for call in graph["call_occurrences"]}
    for occurrence in result["call_occurrences"].values():
        assert occurrence["module_definition_id"] in result["modules"]
    modules = result["modules"]
    assert all(math.isfinite(value) for metrics in modules.values() for value in metrics.values())
    assert all(metrics["forward_ms"] > 0 and metrics["memory_mb"] >= 0 for metrics in modules.values())
    assert any(metrics["backward_ms"] > 0 for metrics in modules.values())
    assert any(metrics["memory_mb"] > 0 for metrics in modules.values())
    root = f"{graph['views'][0]['id']}/model"
    assert modules[root]["grad_norm"] > 0
    name = "conv" if manifest.parent.name == "tiny_conv_net" else "layers.0.self_attn"
    path = f"{root}/{name}"
    assert modules[path]["grad_norm"] > 0
    assert result["call_occurrences"][f"{path}#1"]["grad_norm"] > 0


@pytest.mark.parametrize("model", ["tiny_conv_net", "llama_gqa_moe"])
def test_profile_python_api(model):
    manifest = manifest_for(model)
    result = profile_model(manifest)
    assert result["device"] == ("cuda:0" if torch.cuda.is_available() else "cpu")
    assert_profile(result, manifest)


@pytest.mark.parametrize("model", ["tiny_conv_net", "llama_gqa_moe"])
def test_profile_stdio(model, tmp_path):
    manifest = manifest_for(model)
    request = {"jsonrpc": "2.0", "id": 1, "method": "profile_model",
               "params": {"manifest_path": str(manifest), "device": "cpu", "warmup": 0, "steps": 1}}
    invalid = {**request, "id": 2, "params": {**request["params"], "steps": 0}}
    completed = subprocess.run(
        [sys.executable, "-m", "tensorloom_kernel"], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "kernel/src")},
        input="\n".join(map(canonical_json, (request, invalid))) + "\n",
        capture_output=True, text=True, timeout=90, check=True,
    )
    response, error = map(json.loads, completed.stdout.splitlines())
    assert "result" in response, response
    validate_contract("kernel-rpc", response)
    assert response["result"]["device"] == "cpu"
    assert_profile(response["result"], manifest)
    assert error["error"]["code"] == -32602
