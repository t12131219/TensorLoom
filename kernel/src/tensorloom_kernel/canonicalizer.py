"""Stable graph identifiers, structural grouping, and IR finalization."""

from collections import Counter
from itertools import groupby
from urllib.parse import quote

from .protocol import canonical_json, digest, validate_contract


def scoped_id(parent, name):
    return f"{parent}/{quote(name, safe='')}"


def fingerprint(value):
    return digest(canonical_json(value))


def fold_module_lists(module_lists, definitions, calls_by_definition, groups):
    for parent_id, member_ids in module_lists:
        membership = Counter(member_ids)

        def structure(member_id):
            calls = calls_by_definition[member_id]
            if membership[member_id] != 1 or len(calls) != 1 or calls[0].get("opaque"):
                return object()  # A gap breaks a run of consecutive members.
            call = calls[0]
            return fingerprint([definitions[member_id]["structural_hash"], call["inputs"], call["outputs"]])

        for _, members in groupby(member_ids, key=structure):
            members = list(members)
            if len(members) > 1:
                groups.append({
                    "id": f"{parent_id}:fold:{members[0]}",
                    "label": f"×{len(members)}",
                    "node_ids": [calls_by_definition[member][0]["id"] for member in members],
                })


def finalize(ir):
    ir = {**ir, "ir_hash": fingerprint(ir)}
    return validate_contract("graph-ir", ir)
