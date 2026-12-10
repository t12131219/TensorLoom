import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from yaml.constructor import ConstructorError

from tensorloom_kernel.manifest import load_manifest
from tensorloom_kernel.meta_capture import analyze_model
from tensorloom_kernel.protocol import canonical_json, digest, schema_validators, validate_contract

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "fixtures/models/tiny_conv_net/model_graph.yaml"
FIXTURES = ROOT / "fixtures/protocol"
CASES = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(FIXTURES.glob("*.json"))
}


def test_protocol_fixture_coverage():
    assert CASES.keys() == schema_validators().keys()
    for cases in CASES.values():
        assert {case["valid"] for case in cases} == {True, False}


@pytest.mark.parametrize("contract, case", [
    pytest.param(contract, case, id=f"{contract}-{case['name']}")
    for contract, cases in CASES.items()
    for case in cases
])
def test_shared_protocol_parity(contract, case):
    value, valid = case["value"], case["valid"]
    assert schema_validators()[contract].is_valid(value) == valid
    if valid:
        assert validate_contract(contract, value) == value
    else:
        with pytest.raises(ValidationError, match="protocol_schema"):
            validate_contract(contract, value)


@pytest.mark.parametrize("yaml_text, key", [
    ("version: 1\nversion: 1\n", "version"),
    ("env:\n  device: meta\n  device: cpu\n", "device"),
])
def test_duplicate_yaml_keys_are_rejected(tmp_path, yaml_text, key):
    manifest = tmp_path / "model_graph.yaml"
    manifest.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ConstructorError, match=f"duplicate key '{key}'"):
        load_manifest(manifest)


def test_manifest_schema_is_enforced(tmp_path):
    manifest = tmp_path / "model_graph.yaml"
    manifest.write_text('version: "1"\nviews: []\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_manifest(manifest)


def test_tiny_conv_net_capture_is_deterministic():
    first = analyze_model(MANIFEST)
    second = analyze_model(MANIFEST)
    assert canonical_json(first).encode("utf-8") == canonical_json(second).encode("utf-8")
    assert first["ir_hash"] == second["ir_hash"]
    assert first["ir_hash"] == digest(canonical_json({k: v for k, v in first.items() if k != "ir_hash"}))
    assert first["runtime_fingerprint"]["capture_backend"].startswith("FakeTensorMode/meta/")
    definitions = {item["id"]: item for item in first["module_definitions"]}
    calls = first["call_occurrences"]
    assert [definitions[call["module_definition_id"]]["kind"] for call in calls] == [
        "Conv2d", "ReLU", "ReLU", "AdaptiveAvgPool2d",
    ]
    assert calls[0]["outputs"][0]["shape"] == [1, 4, 8, 8]
    assert calls[-1]["outputs"][0]["shape"] == [1, 4, 1, 1]
    assert definitions[calls[0]["module_definition_id"]]["parameter_count"] == 112
    assert calls[1]["module_definition_id"] == calls[2]["module_definition_id"]
    assert calls[1]["ast_hash"] != calls[2]["ast_hash"]
    assert all(call["source_anchor"]["file"] == "model.py" for call in calls)
    assert first["views"][0]["call_occurrence_ids"] == [call["id"] for call in calls]
    assert [(edge["source"]["node_id"], edge["target"]["node_id"]) for edge in first["edges"]] == [
        (source["id"], target["id"]) for source, target in zip(calls, calls[1:])
    ]
    assert not first["diagnostics"]


def test_stdio_ping_and_analyze_model(tmp_path):
    messages = [
        {"jsonrpc": "2.0", "method": "ping", "id": 1},
        {"jsonrpc": "2.0", "method": "ping"},
        {"jsonrpc": "2.0", "method": "analyze_model", "params": {"manifest_path": str(MANIFEST)}, "id": "capture"},
        {"jsonrpc": "2.0", "method": "analyze_model", "params": {}, "id": 3},
        {"jsonrpc": "2.0", "method": "diff_graphs", "id": 4},
    ]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "kernel/src")}
    completed = subprocess.run(
        [sys.executable, "-m", "tensorloom_kernel"],
        cwd=tmp_path, env=env, input="\n".join(map(canonical_json, messages)) + "\n{\n",
        text=True, capture_output=True, timeout=60, check=True,
    )
    responses = [json.loads(line) for line in completed.stdout.splitlines()]
    for response in responses:
        validate_contract("kernel-rpc", response)
    ping, capture, invalid, invalid_diff, parse_error = responses
    assert ping == {"jsonrpc": "2.0", "id": 1, "result": {"status": "ok"}}
    assert capture["id"] == "capture"
    assert canonical_json(capture["result"]) == canonical_json(analyze_model(MANIFEST))
    assert (invalid["id"], invalid["error"]["code"]) == (3, -32602)
    assert (invalid_diff["id"], invalid_diff["error"]["code"]) == (4, -32602)
    assert (parse_error["id"], parse_error["error"]["code"]) == (None, -32700)
