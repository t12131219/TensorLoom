"""Serve newline-delimited JSON-RPC 2.0 over stdio."""

import json
import math
import sys
from contextlib import redirect_stdout

from pydantic import ValidationError

from .differ import diff_graphs
from .manifest import load_manifest
from .protocol import canonical_json, validate_contract


def error_response(request_id, code, message, **details):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message, **details}}


def analyze(params):
    from .meta_capture import analyze_model

    return analyze_model(params["manifest_path"], params.get("view_id"))


def profile(params):
    from .profiler import profile_model

    return profile_model(**params)


METHODS = {
    "ping": lambda params: {"status": "ok"},
    "load_manifest": lambda params: load_manifest(params["manifest_path"]),
    "analyze_model": analyze,
    "profile_model": profile,
    "diff_graphs": lambda params: diff_graphs(params["base"], params["target"]),
}


def handle_request(request):
    if (not isinstance(request, dict) or request.get("jsonrpc") != "2.0"
            or not isinstance(request.get("method"), str)
            or request.keys() - {"jsonrpc", "method", "id", "params"}):
        return error_response(None, -32600, "Invalid Request")
    request_id = request.get("id")
    if type(request_id) not in (str, int, float, type(None)) or (
        isinstance(request_id, float) and not math.isfinite(request_id)
    ):
        return error_response(None, -32600, "Invalid Request")

    method = METHODS.get(request["method"])
    if method is None:
        response = error_response(request_id, -32601, "Method not found")
    else:
        try:
            validate_contract("kernel-rpc", request)
        except ValidationError:
            response = error_response(request_id, -32602, "Invalid params")
        else:
            try:
                with redirect_stdout(sys.stderr):
                    result = method(request.get("params", {}))
                response = {"jsonrpc": "2.0", "id": request_id, "result": result}
                validate_contract("kernel-rpc", response)
            except Exception as error:
                response = error_response(request_id, -32603, "Internal error", data=str(error))
    return response if "id" in request else None


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def handle_line(line):
    try:
        message = json.loads(line, parse_constant=reject_constant)
    except ValueError:
        return error_response(None, -32700, "Parse error")
    if not isinstance(message, list):
        return handle_request(message)
    if not message:
        return error_response(None, -32600, "Invalid Request")
    responses = [response for item in message if (response := handle_request(item)) is not None]
    return responses or None


def main():
    for line in sys.stdin:
        response = handle_line(line)
        if response is not None:
            print(canonical_json(response), flush=True)
