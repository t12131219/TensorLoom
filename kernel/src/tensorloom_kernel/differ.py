"""Diff unfolded occurrences and edges using stable IDs and unique structural matches."""

from collections import defaultdict

from .protocol import canonical_json, validate_contract


def occurrence_fields(graph):
    definitions = {definition["id"]: definition for definition in graph["module_definitions"]}
    nodes = {}
    for occurrence in graph["call_occurrences"]:
        definition = definitions[occurrence["module_definition_id"]]
        fields = {key: definition[key] for key in (
            "kind", "target", "parameter_count", "parameter_shapes", "init_kwargs", "structural_hash",
        ) if key in definition}
        fields["definition_ast_hash"] = definition["ast_hash"]
        fields.update({key: occurrence[key] for key in ("ast_hash", "inputs", "outputs")})
        fields["opaque"] = occurrence.get("opaque", False)
        nodes[occurrence["id"]] = fields
    return nodes


def unmatched_by_structure(items, ids, normalize):
    result = defaultdict(list)
    for item_id in ids:
        result[canonical_json(normalize(items[item_id]))].append(item_id)
    return result


def changes(base, target, base_structure, target_structure):
    base_ids, target_ids = base.keys(), target.keys()
    removed, added = base_ids - target_ids, target_ids - base_ids
    before = unmatched_by_structure(base, removed, base_structure)
    after = unmatched_by_structure(target, added, target_structure)
    renamed = []
    for structure in before.keys() & after.keys():
        if len(before[structure]) == len(after[structure]) == 1:
            old_id, new_id = before[structure][0], after[structure][0]
            renamed.append({"from_id": old_id, "to_id": new_id})
            removed.remove(old_id)
            added.remove(new_id)
    modified = []
    for item_id in sorted(base_ids & target_ids):
        old, new = base[item_id], target[item_id]
        fields = sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))
        if fields:
            modified.append({"id": item_id, "fields": fields})
    return {"added": sorted(added), "removed": sorted(removed), "modified": modified,
            "renamed": sorted(renamed, key=lambda match: match["from_id"])}


def node_structure(fields):
    return {key: value for key, value in fields.items() if key not in {"ast_hash", "target"}}


def edge_fields(graph, renamed_nodes):
    return {edge["id"]: {
        end: {**edge[end], "node_id": renamed_nodes.get(edge[end]["node_id"], edge[end]["node_id"])}
        for end in ("source", "target")
    } for edge in graph["edges"]}


def diff_graphs(base_ir, target_ir):
    base, target = (validate_contract("graph-ir", graph) for graph in (base_ir, target_ir))
    nodes = changes(occurrence_fields(base), occurrence_fields(target), node_structure, node_structure)
    renames = {match["from_id"]: match["to_id"] for match in nodes["renamed"]}
    edges = changes(edge_fields(base, renames), edge_fields(target, {}), dict, dict)
    return validate_contract("graph-diff", {
        "base_ir_hash": base["ir_hash"], "target_ir_hash": target["ir_hash"],
        "nodes": nodes, "edges": edges,
        "summary": {kind: len(nodes[kind]) + len(edges[kind]) for kind in nodes},
    })
