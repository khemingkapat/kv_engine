# Guidelines for Agents: kv_engine

> **Repository Role:** Execution Plane (Engine-Agnostic KV-Cache Runtime Core)
> **Master Project Board:** [GitHub Project #9: KV-Cache Co-Optimization](https://github.com/users/khemingkapat/projects/9)
> **Parent Coordination Hub:** [`khemingkapat/kv_co-op_hub`](https://github.com/khemingkapat/kv_co-op_hub)
> **Scientific Specifications:** `kv_co-op_hub/analysis/wp4_proposals/` (`TriCache-CG`, `EpiCache-3Axis`, `ShadowKV-Q4`, `SpecCache-Q4`)

---

## 1. Repository Map

```text
kv_engine/
├── src/kv_engine/        # Core library (pure PyTorch/NumPy; adapters added later)
├── tests/                # CPU-verifiable unit and invariant tests
├── docs/                 # Architecture notes and interface contracts (as added)
├── pyproject.toml        # uv project config (Python >=3.10,<3.12, torch>=2.6.0)
└── .github/workflows/    # CPU CI (ruff + pytest)
```

---

## 2. Architecture & Scientific Boundaries

- **Engine-Agnostic Core:** Keep core modules (`codecs`, `tiers`, `transfer`, `determiners`, `policies`) pure PyTorch/NumPy with no hard dependency on `vllm`, `triton`, or CUDA-only APIs. Engine bindings belong in thin adapters (`adapters/`) via optional extras.
- **CPU-Verifiable First:** Core unit and invariant tests must run deterministically on CPU without GPU hardware or model weight downloads. Heavy GPU / Slurm cluster evaluation belongs in `kv_bench`.
- **Dual-Engine Boundary:** Keep PyTorch SDPA prototype screening distinct from vLLM runtime integration; never conflate their metrics.
- **Unmodified Base Weights:** Base model weights remain FP16/BF16 — optimization scope is strictly KV-cache management.

---

## 3. Toolchain & Verification

- Always use `uv run <command>` (never `pip install` or manual venv activation).
- Keep `uv.lock` synchronized whenever `pyproject.toml` changes.
- Verify locally before opening a PR:
  ```bash
  uv run ruff check .
  uv run pytest
  uv run python -c "import kv_engine"
  ```

---

## 4. Git & Issue Conventions

- **Feature branches only:** Never push directly to `main`. Use `feat/wp<X>-<Y>-<short-description>` or `feat/issue-<N>`.
- **Cross-repo tracking:** Sub-issues link to parent epics in `khemingkapat/kv_co-op_hub` (e.g., `[WP6-1] ...`). In PR bodies, include:
  - `Closes #<LOCAL_ISSUE_NUMBER>`
  - `Part of khemingkapat/kv_co-op_hub#6`
- **Machine-local tooling:** `.agents/rules/`, `.agents/scripts/`, and `*.local` are gitignored for local-only notes.
