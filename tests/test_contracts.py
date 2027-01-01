"""Contract, validation, and CPU integration tests for kv_engine core interfaces."""

from __future__ import annotations

import importlib
import sys

import pytest
import torch

from kv_engine import (
    DEFAULT_BLOCK_SIZE,
    BlockDeterminer,
    BlockMetadata,
    CpuReferenceTransferEngine,
    DeterminerContext,
    EncodedKVBlock,
    KVBlockTensor,
    KVCodec,
    KVPayloadKind,
    ModelShapeConfig,
    PageId,
    PolicyConfig,
    RecallSelection,
    SessionTierUsage,
    TierManager,
    TierState,
    TransferEngine,
    TransferHandle,
    TransferStats,
)

# ---------------------------------------------------------------------------
# Reference / mock protocol implementations for contract verification
# ---------------------------------------------------------------------------


class MockLayerAwareKVCodec:
    """Reference KV codec implementing 8/4/4 layer-aware bitwidths."""

    def __init__(self, high_precision_layers: int = 2) -> None:
        self._high_precision_layers = high_precision_layers

    def payload_kind(self) -> KVPayloadKind:
        return KVPayloadKind.KV

    def bytes_per_scalar(self, layer_idx: int) -> float:
        # 8-bit (1.0 byte) for early layers, 4-bit (0.5 byte) for later layers.
        return 1.0 if layer_idx < self._high_precision_layers else 0.5

    def encode(self, block: KVBlockTensor) -> EncodedKVBlock:
        if block.k is None:
            raise ValueError("KV codec requires non-None k tensor")
        layer_idx = block.metadata.page_id.layer_idx
        bps = self.bytes_per_scalar(layer_idx)
        orig = (
            block.k.numel() * block.k.element_size()
            + block.v.numel() * block.v.element_size()
        )
        compressed = int((block.k.numel() + block.v.numel()) * bps)
        return EncodedKVBlock(
            page_id=block.metadata.page_id,
            payload_kind=KVPayloadKind.KV,
            layer_idx=layer_idx,
            payload={"k": block.k.clone(), "v": block.v.clone()},
            bytes_per_scalar=bps,
            compressed_nbytes=compressed,
            original_nbytes=orig,
        )

    def decode(self, encoded: EncodedKVBlock, shape_config: ModelShapeConfig) -> KVBlockTensor:
        k = encoded.payload["k"].to(dtype=shape_config.dtype)
        v = encoded.payload["v"].to(dtype=shape_config.dtype)
        meta = BlockMetadata(
            page_id=encoded.page_id,
            tier=TierState.ACTIVE_GPU,
            num_tokens=shape_config.block_size,
            block_size=shape_config.block_size,
            payload_kind=KVPayloadKind.KV,
        )
        return KVBlockTensor(k=k, v=v, metadata=meta, shape_config=shape_config)


class MockVOnlyCodec:
    """Reference V-only codec (ShadowKV-style)."""

    def payload_kind(self) -> KVPayloadKind:
        return KVPayloadKind.V_ONLY

    def bytes_per_scalar(self, layer_idx: int) -> float:
        return 0.5

    def encode(self, block: KVBlockTensor) -> EncodedKVBlock:
        if block.metadata.payload_kind != KVPayloadKind.V_ONLY or block.k is not None:
            raise ValueError("VOnly codec requires V_ONLY payload with k=None")
        layer_idx = block.metadata.page_id.layer_idx
        bps = self.bytes_per_scalar(layer_idx)
        orig = block.v.numel() * block.v.element_size()
        compressed = int(block.v.numel() * bps)
        return EncodedKVBlock(
            page_id=block.metadata.page_id,
            payload_kind=KVPayloadKind.V_ONLY,
            layer_idx=layer_idx,
            payload={"v": block.v.clone()},
            bytes_per_scalar=bps,
            compressed_nbytes=compressed,
            original_nbytes=orig,
        )

    def decode(self, encoded: EncodedKVBlock, shape_config: ModelShapeConfig) -> KVBlockTensor:
        v = encoded.payload["v"].to(dtype=shape_config.dtype)
        meta = BlockMetadata(
            page_id=encoded.page_id,
            tier=TierState.ACTIVE_GPU,
            num_tokens=shape_config.block_size,
            block_size=shape_config.block_size,
            payload_kind=KVPayloadKind.V_ONLY,
        )
        return KVBlockTensor(k=None, v=v, metadata=meta, shape_config=shape_config)


class MockBlockDeterminer:
    """Reference determiner supporting query, residual, and turn-embedding contexts."""

    def __init__(self) -> None:
        self.resident: dict[str, tuple[PageId, ...]] = {}

    def select_blocks(self, ctx: DeterminerContext, budget: int) -> RecallSelection:
        if budget <= 0 or not ctx.candidate_pages:
            return RecallSelection(selected_pages=(), scores=())
        # Deterministic score from whichever signal is present.
        if ctx.query is not None:
            base = float(ctx.query.abs().mean().item())
        elif ctx.prev_post_attn_residual is not None:
            base = float(ctx.prev_post_attn_residual.abs().mean().item())
        elif ctx.turn_embedding is not None:
            base = float(ctx.turn_embedding.abs().mean().item())
        else:
            base = 1.0
        selected = ctx.candidate_pages[:budget]
        scores = tuple(base / (idx + 1) for idx in range(len(selected)))
        return RecallSelection(selected_pages=selected, scores=scores)

    def on_blocks_resident(self, session_id: str, pages: tuple[PageId, ...]) -> None:
        self.resident[session_id] = pages


class MockTierManager:
    """Reference in-memory TierManager verifying session isolation, LRU, and budget."""

    def __init__(self, policy: PolicyConfig) -> None:
        self._policy = policy
        self._sessions: set[str] = set()
        self._blocks: dict[PageId, BlockMetadata] = {}

    def register_session(self, session_id: str) -> None:
        self._sessions.add(session_id)

    def unregister_session(self, session_id: str) -> list[PageId]:
        removed = [pid for pid in self._blocks if pid.session_id == session_id]
        for pid in removed:
            del self._blocks[pid]
        self._sessions.discard(session_id)
        return removed

    def allocate_block(
        self,
        page_id: PageId,
        tier: TierState,
        *,
        is_pinned: bool = False,
        step: int = 0,
    ) -> BlockMetadata:
        if page_id.session_id not in self._sessions:
            raise KeyError(f"Unknown session {page_id.session_id}")
        if tier == TierState.ACTIVE_GPU:
            usage = self.session_usage(page_id.session_id)
            if usage.active_blocks >= self._policy.active_gpu_blocks:
                raise RuntimeError("Active GPU budget exceeded")
        meta = BlockMetadata(
            page_id=page_id,
            tier=tier,
            num_tokens=self._policy.block_size,
            block_size=self._policy.block_size,
            last_access_step=step,
            is_pinned=is_pinned,
        )
        self._blocks[page_id] = meta
        return meta

    def free_block(self, page_id: PageId) -> None:
        self._blocks.pop(page_id, None)

    def touch_block(self, page_id: PageId, step: int) -> None:
        meta = self._blocks[page_id]
        meta.last_access_step = step

    def get_metadata(self, page_id: PageId) -> BlockMetadata | None:
        return self._blocks.get(page_id)

    def select_eviction_candidates(self, session_id: str, count: int) -> list[PageId]:
        candidates = [
            meta
            for meta in self._blocks.values()
            if meta.page_id.session_id == session_id
            and meta.tier == TierState.ACTIVE_GPU
            and not meta.is_pinned
        ]
        candidates.sort(key=lambda m: (m.last_access_step, m.page_id.page_idx))
        return [m.page_id for m in candidates[:count]]

    def evict_to_cold(self, page_id: PageId) -> BlockMetadata:
        meta = self._blocks[page_id]
        if meta.is_pinned or meta.tier == TierState.HOT_GPU:
            raise ValueError("Cannot evict pinned/hot block")
        meta.tier = TierState.COLD_CPU
        return meta

    def promote_to_active(self, page_id: PageId, step: int) -> BlockMetadata:
        meta = self._blocks[page_id]
        usage = self.session_usage(page_id.session_id)
        if (
            meta.tier != TierState.ACTIVE_GPU
            and usage.active_blocks >= self._policy.active_gpu_blocks
        ):
            raise RuntimeError("Active GPU budget exceeded")
        meta.tier = TierState.ACTIVE_GPU
        meta.last_access_step = step
        return meta

    def session_usage(self, session_id: str) -> SessionTierUsage:
        metas = [m for m in self._blocks.values() if m.page_id.session_id == session_id]
        hot = sum(1 for m in metas if m.tier == TierState.HOT_GPU)
        active = sum(1 for m in metas if m.tier == TierState.ACTIVE_GPU)
        cold = sum(1 for m in metas if m.tier == TierState.COLD_CPU)
        return SessionTierUsage(
            session_id=session_id,
            hot_blocks=hot,
            active_blocks=active,
            cold_blocks=cold,
            total_blocks=len(metas),
        )

    def active_gpu_budget(self, session_id: str) -> int:
        return self._policy.active_gpu_blocks


# ---------------------------------------------------------------------------
# Happy Cases
# ---------------------------------------------------------------------------


def test_shape_policy_page_and_block_construction() -> None:
    default_cfg = ModelShapeConfig(num_layers=36, num_kv_heads=8)
    assert default_cfg.head_dim == 128
    assert default_cfg.block_size == DEFAULT_BLOCK_SIZE == 16
    assert default_cfg.dtype == torch.bfloat16

    custom_cfg = ModelShapeConfig(
        num_layers=24,
        num_kv_heads=4,
        head_dim=256,
        block_size=16,
        dtype=torch.float16,
    )
    assert custom_cfg.head_dim == 256
    assert custom_cfg.num_kv_heads == 4

    policy = PolicyConfig(
        hot_sinks=4,
        hot_window=512,
        pinned_early_layers=2,
        active_gpu_blocks=64,
    )
    assert policy.block_size == DEFAULT_BLOCK_SIZE

    pid = PageId(session_id="sess-1", layer_idx=0, page_idx=3)
    assert hash(pid) == hash(PageId("sess-1", 0, 3))

    kv_meta = BlockMetadata(
        page_id=pid,
        tier=TierState.ACTIVE_GPU,
        num_tokens=16,
        payload_kind=KVPayloadKind.KV,
        last_access_step=5,
    )
    k = torch.randn(4, 16, 256, dtype=torch.float16)
    v = torch.randn(4, 16, 256, dtype=torch.float16)
    kv_block = KVBlockTensor(k=k, v=v, metadata=kv_meta, shape_config=custom_cfg)
    assert kv_block.k is not None
    assert kv_block.v.shape == (4, 16, 256)

    v_only_meta = BlockMetadata(
        page_id=PageId("sess-1", 1, 0),
        tier=TierState.COLD_CPU,
        num_tokens=12,
        payload_kind=KVPayloadKind.V_ONLY,
    )
    v_only_block = KVBlockTensor(k=None, v=v, metadata=v_only_meta, shape_config=custom_cfg)
    assert v_only_block.k is None
    assert v_only_block.v.shape == (4, 16, 256)


def test_kv_codec_protocol_kv_and_v_only() -> None:
    cfg = ModelShapeConfig(num_layers=8, num_kv_heads=4, head_dim=128, dtype=torch.float16)
    kv_codec = MockLayerAwareKVCodec(high_precision_layers=2)
    v_codec = MockVOnlyCodec()

    assert isinstance(kv_codec, KVCodec)
    assert isinstance(v_codec, KVCodec)
    assert kv_codec.payload_kind() == KVPayloadKind.KV
    assert v_codec.payload_kind() == KVPayloadKind.V_ONLY

    assert kv_codec.bytes_per_scalar(0) == 1.0
    assert kv_codec.bytes_per_scalar(1) == 1.0
    assert kv_codec.bytes_per_scalar(2) == 0.5

    k = torch.ones(4, 16, 128, dtype=torch.float16)
    v = torch.ones(4, 16, 128, dtype=torch.float16) * 2.0

    # Early layer (8-bit = 1.0 byte/scalar) vs deep layer (4-bit = 0.5 byte/scalar)
    early_meta = BlockMetadata(PageId("s1", 0, 0), TierState.ACTIVE_GPU, 16)
    deep_meta = BlockMetadata(PageId("s1", 4, 0), TierState.ACTIVE_GPU, 16)

    enc_early = kv_codec.encode(KVBlockTensor(k=k, v=v, metadata=early_meta, shape_config=cfg))
    enc_deep = kv_codec.encode(KVBlockTensor(k=k, v=v, metadata=deep_meta, shape_config=cfg))
    assert enc_early.compressed_nbytes == (k.numel() + v.numel()) * 1
    assert enc_deep.compressed_nbytes == (k.numel() + v.numel()) // 2

    decoded = kv_codec.decode(enc_deep, cfg)
    assert decoded.k is not None
    assert torch.equal(decoded.k, k)
    assert torch.equal(decoded.v, v)

    v_meta = BlockMetadata(
        PageId("s1", 4, 1),
        TierState.ACTIVE_GPU,
        16,
        payload_kind=KVPayloadKind.V_ONLY,
    )
    enc_v = v_codec.encode(KVBlockTensor(k=None, v=v, metadata=v_meta, shape_config=cfg))
    assert enc_v.compressed_nbytes == v.numel() // 2
    dec_v = v_codec.decode(enc_v, cfg)
    assert dec_v.k is None
    assert torch.equal(dec_v.v, v)


def test_block_determiner_protocol_variants() -> None:
    determiner = MockBlockDeterminer()
    assert isinstance(determiner, BlockDeterminer)

    pages = (PageId("s1", 2, 0), PageId("s1", 2, 1), PageId("s1", 2, 2))
    q_ctx = DeterminerContext(
        session_id="s1",
        layer_idx=2,
        step=10,
        query=torch.ones(4, 1, 128),
        candidate_pages=pages,
    )
    res_ctx = DeterminerContext(
        session_id="s1",
        layer_idx=2,
        step=11,
        prev_post_attn_residual=torch.ones(1, 128) * 2.0,
        candidate_pages=pages,
    )
    turn_ctx = DeterminerContext(
        session_id="s1",
        layer_idx=2,
        step=12,
        turn_id=3,
        turn_embedding=torch.ones(128) * 3.0,
        candidate_pages=pages,
    )

    for ctx in (q_ctx, res_ctx, turn_ctx):
        selection = determiner.select_blocks(ctx, budget=2)
        assert isinstance(selection, RecallSelection)
        assert len(selection.selected_pages) == 2
        assert selection.scores is not None and len(selection.scores) == 2

    determiner.on_blocks_resident("s1", pages[:2])
    assert determiner.resident["s1"] == pages[:2]


def test_tier_manager_isolation_pinning_lru_budget_and_cleanup() -> None:
    policy = PolicyConfig(active_gpu_blocks=2)
    tm = MockTierManager(policy)
    assert isinstance(tm, TierManager)

    tm.register_session("s1")
    tm.register_session("s2")
    assert tm.active_gpu_budget("s1") == 2

    p_hot = PageId("s1", 0, 0)
    p_a1 = PageId("s1", 0, 1)
    p_a2 = PageId("s1", 0, 2)
    p_s2 = PageId("s2", 0, 0)

    tm.allocate_block(p_hot, TierState.HOT_GPU, is_pinned=True, step=1)
    tm.allocate_block(p_a1, TierState.ACTIVE_GPU, step=2)
    tm.allocate_block(p_a2, TierState.ACTIVE_GPU, step=3)
    tm.allocate_block(p_s2, TierState.ACTIVE_GPU, step=1)

    # Budget is 2 active GPU blocks for s1; allocating a 3rd must fail.
    with pytest.raises(RuntimeError):
        tm.allocate_block(PageId("s1", 0, 3), TierState.ACTIVE_GPU, step=4)

    # Touch p_a1 at step 10 so p_a2 (step 3) becomes the LRU candidate; pinned hot is excluded.
    tm.touch_block(p_a1, step=10)
    candidates = tm.select_eviction_candidates("s1", count=5)
    assert candidates == [p_a2, p_a1]
    assert p_hot not in candidates

    # Evict p_a2 -> cold, verify s1 usage, and verify s2 isolation.
    tm.evict_to_cold(p_a2)
    usage_s1 = tm.session_usage("s1")
    assert usage_s1 == SessionTierUsage(
        "s1",
        hot_blocks=1,
        active_blocks=1,
        cold_blocks=1,
        total_blocks=3,
    )
    assert tm.session_usage("s2").active_blocks == 1

    # Promote p_a2 back to active GPU.
    tm.promote_to_active(p_a2, step=11)
    assert tm.session_usage("s1").active_blocks == 2

    # Zero-leak unregister_session for s1 leaves s2 untouched.
    freed = tm.unregister_session("s1")
    assert set(freed) == {p_hot, p_a1, p_a2}
    assert tm.session_usage("s1").total_blocks == 0
    assert tm.session_usage("s2").total_blocks == 1


def test_cpu_reference_transfer_engine_roundtrip_and_counters() -> None:
    engine = CpuReferenceTransferEngine()
    assert isinstance(engine, TransferEngine)

    src = torch.arange(4 * 16 * 128, dtype=torch.float16).reshape(4, 16, 128)
    expected_bytes = src.numel() * src.element_size()

    cold, h_dtoh = engine.dtoh(src)
    assert isinstance(h_dtoh, TransferHandle)
    h_dtoh.wait()
    assert h_dtoh.is_ready()
    assert torch.equal(cold, src)
    assert cold.data_ptr() != src.data_ptr()

    gpu_dst = torch.empty_like(cold)
    hot, h_htod = engine.htod(cold, dst=gpu_dst)
    h_htod.wait()
    assert h_htod.is_ready()
    assert hot.data_ptr() == gpu_dst.data_ptr()
    assert torch.equal(hot, src)

    stats = engine.stats()
    assert isinstance(stats, TransferStats)
    assert stats.bytes_dtoh == expected_bytes
    assert stats.bytes_htod == expected_bytes
    assert stats.dtoh_ops == 1
    assert stats.htod_ops == 1

    engine.reset_stats()
    assert engine.stats() == TransferStats(0, 0, 0, 0)


# ---------------------------------------------------------------------------
# Negative Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_tokens": 17, "block_size": 16},
        {"num_tokens": -1, "block_size": 16},
        {"num_tokens": 0, "block_size": 0},
    ],
)
def test_invalid_block_metadata_raises(kwargs: dict[str, int]) -> None:
    pid = PageId("s1", 0, 0)
    with pytest.raises(ValueError):
        BlockMetadata(page_id=pid, tier=TierState.ACTIVE_GPU, **kwargs)


def test_invalid_kv_block_tensor_raises() -> None:
    cfg = ModelShapeConfig(num_layers=4, num_kv_heads=4, head_dim=128, dtype=torch.float16)
    pid = PageId("s1", 0, 0)
    meta_kv = BlockMetadata(pid, TierState.ACTIVE_GPU, 16, payload_kind=KVPayloadKind.KV)
    meta_v = BlockMetadata(pid, TierState.ACTIVE_GPU, 16, payload_kind=KVPayloadKind.V_ONLY)

    v_ok = torch.zeros(4, 16, 128, dtype=torch.float16)
    k_ok = torch.zeros(4, 16, 128, dtype=torch.float16)

    # KV with k=None
    with pytest.raises(ValueError):
        KVBlockTensor(k=None, v=v_ok, metadata=meta_kv, shape_config=cfg)

    # V_ONLY with non-None k
    with pytest.raises(ValueError):
        KVBlockTensor(k=k_ok, v=v_ok, metadata=meta_v, shape_config=cfg)

    # Mismatched k.shape
    with pytest.raises(ValueError):
        KVBlockTensor(
            k=torch.zeros(4, 16, 64, dtype=torch.float16),
            v=v_ok,
            metadata=meta_kv,
            shape_config=cfg,
        )

    # Mismatched k.dtype
    with pytest.raises(ValueError):
        KVBlockTensor(
            k=torch.zeros(4, 16, 128, dtype=torch.float32),
            v=v_ok,
            metadata=meta_kv,
            shape_config=cfg,
        )

    # Wrong v shape vs shape_config
    with pytest.raises(ValueError):
        KVBlockTensor(
            k=None,
            v=torch.zeros(2, 16, 128, dtype=torch.float16),
            metadata=meta_v,
            shape_config=cfg,
        )


@pytest.mark.parametrize(
    ("session_id", "layer_idx", "page_idx"),
    [
        ("", 0, 0),
        ("s1", -1, 0),
        ("s1", 0, -1),
    ],
)
def test_invalid_page_id_raises(session_id: str, layer_idx: int, page_idx: int) -> None:
    with pytest.raises(ValueError):
        PageId(session_id=session_id, layer_idx=layer_idx, page_idx=page_idx)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bytes_per_scalar": 0.0, "compressed_nbytes": 16, "original_nbytes": 32},
        {"bytes_per_scalar": -0.5, "compressed_nbytes": 16, "original_nbytes": 32},
        {"bytes_per_scalar": 0.5, "compressed_nbytes": -1, "original_nbytes": 32},
        {"bytes_per_scalar": 0.5, "compressed_nbytes": 16, "original_nbytes": -1},
    ],
)
def test_invalid_encoded_kv_block_raises(kwargs: dict[str, float | int]) -> None:
    with pytest.raises(ValueError):
        EncodedKVBlock(
            page_id=PageId("s1", 0, 0),
            payload_kind=KVPayloadKind.KV,
            layer_idx=0,
            payload={},
            **kwargs,
        )


def test_transfer_engine_mismatched_dst_raises() -> None:
    engine = CpuReferenceTransferEngine()
    src = torch.zeros(4, 16, 128, dtype=torch.float16)

    with pytest.raises(ValueError):
        engine.htod(src, dst=torch.zeros(4, 16, 64, dtype=torch.float16))

    with pytest.raises(ValueError):
        engine.dtoh(src, dst=torch.zeros(4, 16, 128, dtype=torch.float32))


# ---------------------------------------------------------------------------
# Integration Cases
# ---------------------------------------------------------------------------


def test_end_to_end_3_axis_cpu_flow() -> None:
    cfg = ModelShapeConfig(num_layers=4, num_kv_heads=4, head_dim=128, dtype=torch.float16)
    policy = PolicyConfig(active_gpu_blocks=2, block_size=cfg.block_size)
    tm = MockTierManager(policy)
    codec = MockLayerAwareKVCodec(high_precision_layers=1)
    determiner = MockBlockDeterminer()
    transfer = CpuReferenceTransferEngine()

    session_id = "e2e-session"
    tm.register_session(session_id)

    page_0 = PageId(session_id, layer_idx=2, page_idx=0)
    page_1 = PageId(session_id, layer_idx=2, page_idx=1)

    meta_0 = tm.allocate_block(page_0, TierState.ACTIVE_GPU, step=1)
    tm.allocate_block(page_1, TierState.ACTIVE_GPU, step=2)

    k0 = torch.randn(4, 16, 128, dtype=torch.float16)
    v0 = torch.randn(4, 16, 128, dtype=torch.float16)
    block_0 = KVBlockTensor(k=k0, v=v0, metadata=meta_0, shape_config=cfg)

    # 1. Encode on active tier and DtoH transfer to cold CPU.
    encoded = codec.encode(block_0)
    cold_k, h_k = transfer.dtoh(encoded.payload["k"])
    cold_v, h_v = transfer.dtoh(encoded.payload["v"])
    h_k.wait()
    h_v.wait()
    expected_bytes = (
        encoded.payload["k"].numel() * encoded.payload["k"].element_size()
        + encoded.payload["v"].numel() * encoded.payload["v"].element_size()
    )

    # 2. Evict page_0 to cold CPU.
    evicted_meta = tm.evict_to_cold(page_0)
    assert evicted_meta.tier == TierState.COLD_CPU
    assert tm.session_usage(session_id).active_blocks == 1
    assert tm.session_usage(session_id).cold_blocks == 1

    # 3. Determiner selects page_0 for recall.
    selection = determiner.select_blocks(
        DeterminerContext(
            session_id=session_id,
            layer_idx=2,
            step=5,
            query=torch.ones(4, 1, 128, dtype=torch.float16),
            candidate_pages=(page_0,),
        ),
        budget=1,
    )
    assert selection.selected_pages == (page_0,)

    # 4. HtoD transfer back to active GPU, promote, and decode.
    hot_k, h_hk = transfer.htod(cold_k)
    hot_v, h_hv = transfer.htod(cold_v)
    h_hk.wait()
    h_hv.wait()

    promoted_meta = tm.promote_to_active(page_0, step=5)
    assert promoted_meta.tier == TierState.ACTIVE_GPU
    determiner.on_blocks_resident(session_id, selection.selected_pages)

    reconstructed_encoded = EncodedKVBlock(
        page_id=page_0,
        payload_kind=encoded.payload_kind,
        layer_idx=encoded.layer_idx,
        payload={"k": hot_k, "v": hot_v},
        bytes_per_scalar=encoded.bytes_per_scalar,
        compressed_nbytes=encoded.compressed_nbytes,
        original_nbytes=encoded.original_nbytes,
    )
    decoded = codec.decode(reconstructed_encoded, cfg)
    assert decoded.k is not None
    assert torch.equal(decoded.k, k0)
    assert torch.equal(decoded.v, v0)

    stats = transfer.stats()
    assert stats.bytes_dtoh == expected_bytes
    assert stats.bytes_htod == expected_bytes

    # 5. Zero-leak session cleanup.
    freed = tm.unregister_session(session_id)
    assert set(freed) == {page_0, page_1}
    assert tm.session_usage(session_id).total_blocks == 0


def test_dependency_boundary_cpu_only_imports() -> None:
    forbidden = {"vllm", "triton"}
    for mod_name in (
        "kv_engine",
        "kv_engine.types",
        "kv_engine.tiers",
        "kv_engine.codecs",
        "kv_engine.determiners",
        "kv_engine.transfer",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None
    loaded_top_levels = {name.split(".")[0] for name in sys.modules}
    assert forbidden.isdisjoint(loaded_top_levels)
