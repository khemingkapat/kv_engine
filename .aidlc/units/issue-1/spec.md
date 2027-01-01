# Specification: [WP6-1] Core 3-Axis `kv_engine` Contracts, Tensor Layouts & Shared Interfaces

- **Unit:** `issue-1` (`khemingkapat/kv_engine#1`, parent `khemingkapat/kv_co-op_hub#6`)
- **Branch:** `feat/issue-1`
- **Scope:** Define engine-agnostic v1 core types, `block_size = 16` tensor layout conventions, and shared Python protocols (`TierManager`, `KVCodec`, `BlockDeterminer`, `TransferEngine` + `CpuReferenceTransferEngine`) with CPU-verifiable contract tests and `docs/CORE_CONTRACTS.md`.

## 1. Design Decisions & Rationale (Decision Rubric)

1. **Close only the stated gap:** Define contracts, dataclasses, validation helpers, protocols, and the CPU reference `TransferEngine` fallback (`CpuReferenceTransferEngine`) without implementing specific WP-4 codecs (`CacheGen`, `g=32 INT4`), determiners (`AABB`, `SVD`, `Centroid`, `Proxy`), or vLLM/CUDA adapters.
2. **Modular core layout:** Split contracts into `types.py`, `tiers.py`, `codecs.py`, `determiners.py`, and `transfer.py` (matching `AGENTS.md` §1-2) and re-export public symbols in `__init__.py`.
3. **Pure PyTorch/NumPy CPU-first:** No imports or hard dependencies on `vllm`, `triton`, or CUDA-only APIs (`pin_memory()`, `torch.cuda.Stream()`). `CpuReferenceTransferEngine` performs synchronous tensor copies/clones on CPU and tracks exact `bytes_htod` / `bytes_dtoh`.
4. **Parameterized geometry:** Default `block_size = 16`, `head_dim = 128`, `num_kv_heads = 8` (Qwen3-4B Dense GQA), while keeping `num_layers`, `num_kv_heads`, `head_dim`, and `block_size` parameterized so `D=256` or hybrid models are not hardcoded out.

## 2. Public Contracts & File Boundaries

### 2.1 `src/kv_engine/types.py`
- `DEFAULT_BLOCK_SIZE: int = 16`
- `PageId`: `NamedTuple` or frozen dataclass `(session_id: str, layer_idx: int, page_idx: int)` (hashable, immutable, validates `layer_idx >= 0`, `page_idx >= 0`, non-empty `session_id`).
- `TierState(str, Enum)`: `HOT_GPU`, `ACTIVE_GPU`, `COLD_CPU`, `EVICTED`.
- `KVPayloadKind(str, Enum)`: `KV`, `V_ONLY`.
- `ModelShapeConfig`: frozen dataclass (`num_layers: int`, `num_kv_heads: int`, `head_dim: int = 128`, `block_size: int = DEFAULT_BLOCK_SIZE`, `dtype: torch.dtype = torch.bfloat16`) with validation (`> 0` for all integer dimensions).
- `PolicyConfig`: frozen dataclass (`hot_sinks: int = 4`, `hot_window: int = 512`, `pinned_early_layers: int = 0`, `active_gpu_blocks: int = 128`, `block_size: int = DEFAULT_BLOCK_SIZE`) with non-negative bounds validation (`active_gpu_blocks >= 0`, `hot_sinks >= 0`, `hot_window >= 0`, `pinned_early_layers >= 0`, `block_size > 0`).
- `BlockMetadata`: dataclass (`page_id: PageId`, `tier: TierState`, `num_tokens: int`, `block_size: int = DEFAULT_BLOCK_SIZE`, `payload_kind: KVPayloadKind = KVPayloadKind.KV`, `last_access_step: int = 0`, `is_pinned: bool = False`, `episode_id: int | None = None`) with validation (`0 <= num_tokens <= block_size`, `block_size > 0`, `last_access_step >= 0`).
- `KVBlockTensor`: dataclass (`k: torch.Tensor | None`, `v: torch.Tensor`, `metadata: BlockMetadata`, `shape_config: ModelShapeConfig | None = None`):
  - Canonical paged layout: `[num_kv_heads, block_size, head_dim]` (2D/3D unambiguous paged block per layer/page).
  - Validates `v.ndim == 3`, `v.shape[1] == metadata.block_size`.
  - If `metadata.payload_kind == KVPayloadKind.KV`, `k` must be a `torch.Tensor` with `k.shape == v.shape` and `k.dtype == v.dtype`.
  - If `metadata.payload_kind == KVPayloadKind.V_ONLY`, `k` must be `None`.
  - If `shape_config` is provided, validates `v.shape == (shape_config.num_kv_heads, shape_config.block_size, shape_config.head_dim)` and `metadata.block_size == shape_config.block_size`.

### 2.2 `src/kv_engine/tiers.py`
- `SessionTierUsage`: frozen dataclass (`session_id: str`, `hot_blocks: int`, `active_blocks: int`, `cold_blocks: int`, `total_blocks: int`).
- `TierManager(Protocol)` (runtime_checkable):
  - `register_session(session_id: str) -> None`
  - `unregister_session(session_id: str) -> list[PageId]` (frees all blocks for `session_id`, zero-leak invariant)
  - `allocate_block(page_id: PageId, tier: TierState, *, is_pinned: bool = False, step: int = 0) -> BlockMetadata`
  - `free_block(page_id: PageId) -> None`
  - `touch_block(page_id: PageId, step: int) -> None`
  - `get_metadata(page_id: PageId) -> BlockMetadata | None`
  - `select_eviction_candidates(session_id: str, count: int) -> list[PageId]` (excludes pinned hot blocks; LRU order)
  - `evict_to_cold(page_id: PageId) -> BlockMetadata`
  - `promote_to_active(page_id: PageId, step: int) -> BlockMetadata`
  - `session_usage(session_id: str) -> SessionTierUsage`
  - `active_gpu_budget(session_id: str) -> int`

### 2.3 `src/kv_engine/codecs.py`
- `EncodedKVBlock`: dataclass (`page_id: PageId`, `payload_kind: KVPayloadKind`, `layer_idx: int`, `payload: dict[str, torch.Tensor]`, `bytes_per_scalar: float`, `compressed_nbytes: int`, `original_nbytes: int`). Validates `bytes_per_scalar > 0`, `compressed_nbytes >= 0`, `original_nbytes >= 0`, `layer_idx >= 0`.
- `KVCodec(Protocol)` (runtime_checkable):
  - `payload_kind(self) -> KVPayloadKind`
  - `bytes_per_scalar(self, layer_idx: int) -> float`
  - `encode(self, block: KVBlockTensor) -> EncodedKVBlock`
  - `decode(self, encoded: EncodedKVBlock, shape_config: ModelShapeConfig) -> KVBlockTensor`

### 2.4 `src/kv_engine/determiners.py`
- `DeterminerContext`: dataclass accommodating heterogeneous inputs without leaking variant internals:
  - `session_id: str`
  - `layer_idx: int`
  - `step: int`
  - `query: torch.Tensor | None = None` (`Q_l` for `TriCache-CG`, `ShadowKV-Q4`)
  - `prev_post_attn_residual: torch.Tensor | None = None` (`X_a^(l-1)` for `SpecCache-Q4`)
  - `turn_id: int | None = None` / `turn_embedding: torch.Tensor | None = None` (turn-level centroid routing for `EpiCache-3Axis`)
  - `candidate_pages: tuple[PageId, ...] = ()`
  - `extra: dict[str, object] = field(default_factory=dict)`
- `RecallSelection`: frozen dataclass (`selected_pages: tuple[PageId, ...]`, `scores: tuple[float, ...] | None = None`).
- `BlockDeterminer(Protocol)` (runtime_checkable):
  - `select_blocks(self, ctx: DeterminerContext, budget: int) -> RecallSelection`
  - `on_blocks_resident(self, session_id: str, pages: tuple[PageId, ...]) -> None`

### 2.5 `src/kv_engine/transfer.py`
- `TransferHandle(Protocol)` (runtime_checkable):
  - `wait(self) -> None`
  - `is_ready(self) -> bool`
- `TransferStats`: dataclass (`bytes_htod: int = 0`, `bytes_dtoh: int = 0`, `htod_ops: int = 0`, `dtoh_ops: int = 0`).
- `TransferEngine(Protocol)` (runtime_checkable):
  - `htod(self, src: torch.Tensor, dst: torch.Tensor | None = None) -> tuple[torch.Tensor, TransferHandle]`
  - `dtoh(self, src: torch.Tensor, dst: torch.Tensor | None = None) -> tuple[torch.Tensor, TransferHandle]`
  - `stats(self) -> TransferStats`
  - `reset_stats(self) -> None`
- `CpuReferenceTransferEngine`: deterministic synchronous CPU reference implementation of `TransferEngine` (copies tensor on CPU, returns already-ready handle, increments `bytes_htod`/`bytes_dtoh` by `src.numel() * src.element_size()`).

### 2.6 `src/kv_engine/__init__.py` & `docs/CORE_CONTRACTS.md`
- `__init__.py` exports all public types, protocols, and `CpuReferenceTransferEngine`.
- `docs/CORE_CONTRACTS.md` documents the 5 interfaces, tensor layout `[num_kv_heads, block_size, head_dim]`, 3-axis mapping across the 4 active WP-4 variants, and 3–4 recommended next implementation units.

## 3. Verification & Test Plan (`tests/test_contracts.py`)

- **Happy Cases:**
  1. `ModelShapeConfig` (default `D=128` and parameterized `D=256`, `num_kv_heads=4`), `PolicyConfig`, `PageId`, `BlockMetadata`, `KVBlockTensor` construction for both `KV` and `V_ONLY` payloads.
  2. `KVCodec` protocol conformance with mock/reference `KV` layer-aware (`8/4/4` bitwidth) and `V_ONLY` codecs verifying `bytes_per_scalar(layer_idx)` and `compressed_nbytes`.
  3. `BlockDeterminer` protocol conformance with `query` (`Q_l`), `prev_post_attn_residual` (`X_a^(l-1)`), and `turn_embedding` inputs.
  4. `TierManager` protocol conformance: multi-session isolation, pinned hot tier exclusion from eviction, LRU eviction order, bounded active GPU budget, and zero-leak `unregister_session`.
  5. `CpuReferenceTransferEngine` HtoD/DtoH roundtrip, `TransferHandle.wait()`, and exact `bytes_htod` / `bytes_dtoh` counters.
- **Negative Cases:**
  1. Invalid `BlockMetadata` (`num_tokens > block_size`, `num_tokens < 0`, `block_size <= 0`) raises `ValueError`.
  2. `KVBlockTensor` shape mismatch, `V_ONLY` with non-None `k`, or `KV` with `k=None` or mismatched `k.shape`/`k.dtype` raises `ValueError`.
  3. `PageId` with negative `layer_idx`/`page_idx` or empty `session_id` raises `ValueError`.
  4. `EncodedKVBlock` with non-positive `bytes_per_scalar` or negative byte counts raises `ValueError`.
  5. `CpuReferenceTransferEngine` with mismatched `dst` shape/dtype raises `ValueError`.
- **Integration Cases:**
  1. End-to-end 3-axis CPU flow: encode `KVBlockTensor` -> `dtoh` to cold CPU -> `evict_to_cold` -> `BlockDeterminer.select_blocks` -> `htod` to active GPU -> `promote_to_active` -> decode `KVBlockTensor`, verifying tensor equality, zero-leak session cleanup, and exact `bytes_dtoh`/`bytes_htod` totals.
  2. Dependency boundary check: `import kv_engine` and all submodules succeed on CPU without `vllm`, `triton`, or CUDA.
