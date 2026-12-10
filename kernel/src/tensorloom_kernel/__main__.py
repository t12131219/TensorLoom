import sys

from .rpc_server import main

if __name__ == "__main__":
    if sys.argv[1:] == ["--runtime-fingerprint"]:
        from .meta_capture import runtime_fingerprint
        from .protocol import canonical_json

        print(canonical_json(runtime_fingerprint()), flush=True)
    main()
