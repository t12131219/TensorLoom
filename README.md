# TensorLoom

**TensorLoom** is a **Code-First, Agent-Native Visual Model Architecture Workbench** for PyTorch developers and researchers.

Python source code remains the single source of truth. TensorLoom projects your `nn.Module` hierarchy into a **100% deterministic** interactive architecture graph (`AST + torch.device("meta") / FakeTensor + structural-hash ×N folding + deterministic ELK layout`), lets you inspect tensor shapes, metrics, and source anchors, stage visual edits & parameter tweaks with a **0-latency symbolic shape engine**, and hand off structured `GraphPatchIntent` batches to your Coding Agent (or local patcher) with automated `FakeTensor` verification, Visual Diff review, and 1-click byte-for-byte rollback.

---

## Monorepo Architecture

```text
VisualProgram/
├── packages/
│   ├── protocol/      # JSON Schema Draft 2020-12 contracts (TS Ajv + Python jsonschema/Pydantic)
│   ├── shape/         # Bounded Symbolic Shape Engine (compatible / mismatch / unknown)
│   └── widgets/       # Pluggable Parameter Widget Registry + 6 flagship SVG visual widgets
├── apps/
│   ├── server/        # Fastify HTTP/WS API, SQLite Session Authority, Apply Coordinator, Local/SSH Kernel Client, stdio MCP Server
│   ├── studio/        # Fullscreen React + React Flow + ELK Studio (Dark/Light themes, Preview/Diff & Edit modes)
│   └── mcp-app/       # Embedded SEP-1865 MCP App single-file bundle (ui://tensorloom/inspector)
├── kernel/            # Python deterministic analysis kernel (AST, meta/FakeTensor, folding, IR diff, JSON-RPC stdio)
└── fixtures/          # Protocol parity fixtures & 4 PyTorch benchmark models (Conv, Transformer, PPO Actor-Critic, Opaque Dynamic)
```

---

## Quick Start

### 1. Install Dependencies
```bash
# Node.js (v22+ / v26+)
npm install

# Python Kernel (in your PyTorch conda/venv)
pip install -e kernel --no-build-isolation --no-deps
```

### 2. Run TensorLoom Studio Locally
Start the backend server and React Studio in two terminals:
```bash
# Terminal 1: Backend Server (HTTP + WebSocket on 127.0.0.1:4780)
TENSORLOOM_PYTHON=/path/to/your/pytorch/python npm run dev -w @tensorloom/server

# Terminal 2: Fullscreen Studio (http://localhost:5173)
npm run dev -w @tensorloom/studio
```
Open **http://localhost:5173** to explore the 4 built-in benchmark models (`mini_transformer`, `tiny_conv_net`, `ppo_actor_critic`, `opaque_dynamic_net`), switch between **Dark / Light** themes, enter **Edit Mode** to use all **6 Visual Parameter Widgets**, or click **`+ New Model`** to compose a PyTorch model from scratch.

### 3. Connect the MCP Server (Claude Desktop / VS Code / Antigravity)
Build the server and embedded MCP App bundle first:
```bash
npm run build -w @tensorloom/protocol
npm run build -w @tensorloom/server
npm run build -w @tensorloom/mcp-app
```
Then register the stdio MCP server in your Agent host:
```json
{
  "mcpServers": {
    "tensorloom": {
      "command": "node",
      "args": ["/home/fzg/Projects/VisualProgram/apps/server/dist/mcp/index.js"],
      "env": {
        "TENSORLOOM_PYTHON": "/home/fzg/miniconda3/envs/model/bin/python",
        "TENSORLOOM_STUDIO_URL": "http://localhost:5173"
      }
    }
  }
}
```
Exposed MCP tools & resources:
- `tl_inspect_model` — Analyze a `model_graph.yaml` and render `ui://tensorloom/inspector`
- `tl_get_graph_snapshot` — Fetch canonical `GraphIR`, revision, and sidecar overlay staleness
- `tl_get_staging_intent` — Read pending `GraphPatchIntent` edits with source anchors & expected `ast_hash`
- `tl_verify_and_diff` — Re-run `FakeTensor` verification after edits and publish Visual Diff
- `tl_list_components` — List Preset Blocks & discovered Custom `nn.Module` blocks
- `tl_open_studio` — Deep-link handoff to Fullscreen Studio (`http://localhost:5173/?session=<id>`)

### 4. Remote Linux GPU Server via SSH
In your project's `model_graph.yaml`, declare `env.ssh_host` and `env.python`:
```yaml
version: 1
env:
  ssh_host: "user@gpu-box.lab"
  python: "/opt/conda/envs/torch/bin/python"
  device: "meta"
```
TensorLoom automatically routes JSON-RPC over SSH (`ssh -T -o BatchMode=yes`) to the remote Python kernel while running the Studio UI locally.

---

## Running All Tests
```bash
# TypeScript workspaces (protocol, shape, server, studio, mcp-app)
npm test
npm run build -w @tensorloom/mcp-app

# Python deterministic kernel tests
pytest kernel/tests -v
```
