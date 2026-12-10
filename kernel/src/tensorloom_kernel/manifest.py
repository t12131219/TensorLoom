"""Load a manifest from YAML with strict mapping keys."""

from pathlib import Path

import yaml
from yaml.constructor import ConstructorError
from yaml.nodes import MappingNode

from .protocol import validate_contract


class StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        if not isinstance(node, MappingNode):
            return super().construct_mapping(node, deep=deep)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ConstructorError(None, None, "mapping key must be a string", key_node.start_mark)
            if key in result:
                raise ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def load_manifest(path):
    with Path(path).open(encoding="utf-8") as stream:
        manifest = yaml.load(stream, Loader=StrictLoader)
    return validate_contract("manifest", manifest)
