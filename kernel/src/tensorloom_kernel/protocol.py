"""Validate JSON-compatible values with the monorepo's protocol schemas."""

import hashlib
import json
from functools import cache
from pathlib import Path
from typing import Annotated

from jsonschema import Draft202012Validator, FormatChecker
from pydantic import AfterValidator, JsonValue, TypeAdapter
from pydantic_core import PydanticCustomError
from referencing import Registry, Resource

SCHEMA_DIR = Path(__file__).resolve().parents[3] / "packages/protocol/schemas"


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@cache
def schema_validators():
    schemas = {
        path.name.removesuffix(".schema.json"): json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(SCHEMA_DIR.glob("*.schema.json"))
    }
    for schema in schemas.values():
        Draft202012Validator.check_schema(schema)
    registry = Registry().with_resources(
        (schema["$id"], Resource.from_contents(schema)) for schema in schemas.values()
    )
    return {
        name: Draft202012Validator(schema, registry=registry, format_checker=FormatChecker())
        for name, schema in schemas.items()
    }


@cache
def protocol_adapter(name):
    validator = schema_validators()[name]

    def check_schema(value):
        try:
            canonical_json(value)
        except ValueError as error:
            raise PydanticCustomError("protocol_json", "{message}", {"message": str(error)}) from error
        error = next(validator.iter_errors(value), None)
        if error is not None:
            raise PydanticCustomError(
                "protocol_schema", "{path}: {message}",
                {"path": error.json_path, "message": error.message},
            )
        return value

    return TypeAdapter(Annotated[JsonValue, AfterValidator(check_schema)])


def validate_contract(name, value):
    return protocol_adapter(name).validate_python(value, strict=True)
