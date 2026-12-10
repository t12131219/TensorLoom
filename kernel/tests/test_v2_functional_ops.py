from pathlib import Path

from tensorloom_kernel.meta_capture import analyze_model
from tensorloom_kernel.protocol import canonical_json, validate_contract


ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "fixtures/models"


def manifest_for(name):
    return MODELS / name / "model_graph.yaml"


def functional_calls(ir, kind):
    definitions = {item["id"]: item for item in ir["module_definitions"]}
    return [call for call in ir["call_occurrences"]
            if definitions[call["module_definition_id"]]["kind"] == kind]


def test_llama_functional_ops_are_deterministic_and_schema_valid():
    first = analyze_model(manifest_for("llama_gqa_moe"))
    second = analyze_model(manifest_for("llama_gqa_moe"))
    assert validate_contract("graph-ir", first) == first
    assert canonical_json(first).encode() == canonical_json(second).encode()
    assert first["ir_hash"] == second["ir_hash"]
    group, = first["folding_groups"]
    assert group["label"] == "×4"

    residuals = [call for call in functional_calls(first, "ResidualAdd")
                 if "/layers.0/" in call["id"]]
    assert [call["id"] for call in residuals] == [
        "llama_moe/model/layers.0/$op:residual_add_1#1",
        "llama_moe/model/layers.0/$op:residual_add_2#1",
    ]
    assert all(len([edge for edge in first["edges"]
                    if edge["target"]["node_id"] == call["id"]]) == 2
               for call in residuals)


def test_mini_transformer_captures_residuals_inside_each_block():
    ir = analyze_model(manifest_for("mini_transformer"))
    residuals = functional_calls(ir, "ResidualAdd")
    assert [call["id"] for call in residuals] == [
        f"transformer/model/blocks.{index}/$op:residual_add_{ordinal}#1"
        for index in range(4)
        for ordinal in (1, 2)
    ]
    assert ir["folding_groups"][0]["label"] == "×4"
