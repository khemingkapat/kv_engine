# `kv_engine` Core Contracts & 3-Axis Architecture

`kv_engine` provides an engine-agnostic, CPU-verifiable core for 3-axis KV-cache management on consumer GPUs:
1. **Tiering & Budgeting** (`TierManager`)
2. **Compression Codecs** (`KVCodec`)
3. **Sparse Block Recall** (`BlockDeterminer`)
4. **Host-Device Transfer** (`TransferEngine`)

All core modules use pure PyTorch/NumPy with no hard dependencies on `vllm`, `triton`, or CUDA-only APIs.

---

## 1. Canonical Paged Tensor Layout

Every paged KV-cache block is addressed by `PageId(session_id, layer_idx, page_idx)` and stored in canonical 3D layout:

```text
[num_kv_heads, block_size, head_dim]
```

- Default geometry (`ModelShapeConfig`): `block_size = 16` (`DEFAULT_BLOCK_SIZE`), `head_dim = 128`, `num_kv_heads = 8`, `dtype = torch.bfloat16`.
- All dimensions (`num_layers`, `num_kv_heads`, `head_dim`, `block_size`) are parameterized so `head_dim = 256` or hybrid models are supported without code changes.
- `KVPayloadKind.KV` requires both `k` and `v` tensors with matching shape and dtype; `KVPayloadKind.V_ONLY` requires `k is None` and `v` with the canonical shape.

---

## 2. Core Interfaces (5 Modules)

1. **`kv_engine.types`**
   - `PageId`: immutable, hashable `(session_id, layer_idx, page_idx)` with non-empty `session_id` and non-negative indices.
   - `TierState`: `HOT_GPU`, `ACTIVE_GPU`, `COLD_CPU`, `EVICTED`.
   - `KVPayloadKind`: `KV`, `V_ONLY`.
   - `ModelShapeConfig`, `PolicyConfig`: frozen configuration dataclasses with positive/non-negative bounds validation.
   - `BlockMetadata`: mutable per-page residency, token count (`0 <= num_tokens <= block_size`), `last_access_step`, `is_pinned`, and optional `episode_id`.
   - `KVBlockTensor`: validates canonical 3D tensor shape, `KV`/`V_ONLY` invariants, and optional `ModelShapeConfig` match.

2. **`kv_engine.tiers`**
   - `SessionTierUsage`: frozen snapshot of `hot_blocks`, `active_blocks`, `cold_blocks`, and `total_blocks` for a session.
   - `TierManager` (`Protocol`): session lifecycle (`register_session`, `unregister_session` with zero-leak cleanup), allocation/freeing (`allocate_block`, `free_block`), LRU tracking (`touch_block`, `select_eviction_candidates` excluding pinned hot blocks), tier transitions (`evict_to_cold`, `promote_to_active`), and budget queries (`session_usage`, `active_gpu_budget`).

3. **`kv_engine.codecs`**
   - `EncodedKVBlock`: compressed block container storing `payload: dict[str, torch.Tensor]`, `bytes_per_scalar`, `compressed_nbytes`, and `original_nbytes`.
   - `KVCodec` (`Protocol`): `payload_kind()`, layer-aware `bytes_per_scalar(layer_idx)`, `encode(block)`, and `decode(encoded, shape_config)`.

4. **`kv_engine.determiners`**
   - `DeterminerContext`: unified recall context carrying `session_id`, `layer_idx`, `step`, `candidate_pages`, and optional variant-specific signals (`query` for `Q_l`, `prev_post_attn_residual` for `X_a^(l-1)`, `turn_id` / `turn_embedding`, and `extra`).
   - `RecallSelection`: frozen `(selected_pages, scores)` result.
   - `BlockDeterminer` (`Protocol`): `select_blocks(ctx, budget)` and `on_blocks_resident(session_id, pages)`.

5. **`kv_engine.transfer`**
   - `TransferHandle` (`Protocol`): `wait()` and `is_ready()`.
   - `TransferStats`: cumulative `bytes_htod`, `bytes_dtoh`, `htod_ops`, `dtoh_ops`.
   - `TransferEngine` (`Protocol`): `htod(src, dst=None)`, `dtoh(src, dst=None)`, `stats()`, `reset_stats()`.
   - `CpuReferenceTransferEngine`: deterministic synchronous CPU fallback copying tensors and tracking exact byte/op counters.

---

## 3. Mapping the 4 Active WP-4 Variants

| Variant | `KVCodec` (`payload_kind` & bitwidth) | `BlockDeterminer` (signal in `DeterminerContext`) | `TierManager` (residency & pinning) |
| :--- | :--- | :--- | :--- |
| **`TriCache-CG`** | `KV`, layer-aware mixed precision (e.g., 8/4/4-bit CacheGen-style) | `query` (`Q_l`) with AABB / page-summary scoring | Pinned `HOT_GPU` sinks + window; bounded `ACTIVE_GPU` + `COLD_CPU` |
| **`EpiCache-3Axis`** | `KV`, layer-aware quantized KV blocks | `turn_id` & `turn_embedding` for episode/turn centroid routing | `episode_id` metadata on `BlockMetadata`; episode-aware cold recall |
| **`ShadowKV-Q4`** | `V_ONLY` (4-bit quantized V; K reconstructed or stored as low-rank/summary) | `query` (`Q_l`) against SVD/compressed key proxies | `HOT_GPU` sinks + `ACTIVE_GPU` recalled V blocks; `COLD_CPU` V store |
| **`SpecCache-Q4`** | `KV` (4-bit quantized KV) | `prev_post_attn_residual` (`X_a^(l-1)`) speculative proxy | Prefetch-driven `promote_to_active` overlapping compute & `TransferEngine` |

---

## 4. Recommended Next Implementation Units

1. **In-Memory `TierManager` & Policy Engine (`src/kv_engine/policies/` or `tiers.py` impl):**
   Implement the concrete multi-session `TierManager` enforcing `hot_sinks`, `hot_window`, `pinned_early_layers`, and `active_gpu_blocks` budgets with deterministic LRU eviction.
2. **Quantized `KVCodec` Implementations (`g=32` INT4 / INT8 & `V_ONLY`):**
   Implement pure-PyTorch/NumPy group-wise INT4/INT8 codecs (including layer-aware 8/4/4 bitwidth scheduling) with CPU accuracy and byte-footprint tests.
3. **Reference `BlockDeterminer` Implementations (AABB, Centroid, Speculative Proxy):**
   Implement CPU-verifiable determiners consuming `query`, `turn_embedding`, and `prev_post_attn_residual` from `DeterminerContext`.
4. **Pinned-Memory / Async CUDA `TransferEngine` Adapter (`src/kv_engine/adapters/`):**
   Add an optional GPU transfer engine using `torch.cuda.Stream` and pinned host buffers behind an optional extra, keeping the core CPU-only.
