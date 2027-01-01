# kv-engine

Engine-agnostic 3-axis KV-cache management library (Structural compression, Spatial host tiering, Temporal prefetch/routing) for long-context LLM inference on consumer GPUs.

## Quick Start

```bash
uv sync
uv run ruff check .
uv run pytest
```

## Coordination & Specs
- **Coordination Hub:** [`khemingkapat/kv_co-op_hub`](https://github.com/khemingkapat/kv_co-op_hub)
- **WP-4 Candidate Proposals:** `kv_co-op_hub/analysis/wp4_proposals/`
- **Benchmarking Harness:** [`khemingkapat/kv_bench`](https://github.com/khemingkapat/kv_bench)
