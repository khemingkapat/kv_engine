"""Core data types, configurations, and tensor contracts for kv_engine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch

DEFAULT_BLOCK_SIZE: int = 16


class TierState(str, Enum):
    """Storage tier residency state for a paged KV-cache block."""

    HOT_GPU = "hot_gpu"
    ACTIVE_GPU = "active_gpu"
    COLD_CPU = "cold_cpu"
    EVICTED = "evicted"


class KVPayloadKind(str, Enum):
    """Payload layout stored in a KV-cache block."""

    KV = "kv"
    V_ONLY = "v_only"


@dataclass(frozen=True)
class PageId:
    """Immutable, hashable identifier for a paged KV-cache block."""

    session_id: str
    layer_idx: int
    page_idx: int

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("session_id must be a non-empty string")
        if self.layer_idx < 0:
            raise ValueError(f"layer_idx must be >= 0, got {self.layer_idx}")
        if self.page_idx < 0:
            raise ValueError(f"page_idx must be >= 0, got {self.page_idx}")


@dataclass(frozen=True)
class ModelShapeConfig:
    """Parameterized model KV-cache geometry."""

    num_layers: int
    num_kv_heads: int
    head_dim: int = 128
    block_size: int = DEFAULT_BLOCK_SIZE
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        for name, value in (
            ("num_layers", self.num_layers),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("block_size", self.block_size),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")


@dataclass(frozen=True)
class PolicyConfig:
    """Configuration for 3-axis tiering and active GPU budget."""

    hot_sinks: int = 4
    hot_window: int = 512
    pinned_early_layers: int = 0
    active_gpu_blocks: int = 128
    block_size: int = DEFAULT_BLOCK_SIZE

    def __post_init__(self) -> None:
        for name, value in (
            ("hot_sinks", self.hot_sinks),
            ("hot_window", self.hot_window),
            ("pinned_early_layers", self.pinned_early_layers),
            ("active_gpu_blocks", self.active_gpu_blocks),
        ):
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {self.block_size}")


@dataclass
class BlockMetadata:
    """Mutable residency and access metadata for a single KV-cache page."""

    page_id: PageId
    tier: TierState
    num_tokens: int
    block_size: int = DEFAULT_BLOCK_SIZE
    payload_kind: KVPayloadKind = KVPayloadKind.KV
    last_access_step: int = 0
    is_pinned: bool = False
    episode_id: int | None = None

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {self.block_size}")
        if not (0 <= self.num_tokens <= self.block_size):
            raise ValueError(
                f"num_tokens must be in [0, {self.block_size}], got {self.num_tokens}"
            )
        if self.last_access_step < 0:
            raise ValueError(f"last_access_step must be >= 0, got {self.last_access_step}")


@dataclass
class KVBlockTensor:
    """Paged KV-cache block tensor with canonical [num_kv_heads, block_size, head_dim] layout."""

    k: torch.Tensor | None
    v: torch.Tensor
    metadata: BlockMetadata
    shape_config: ModelShapeConfig | None = None

    def __post_init__(self) -> None:
        if self.v.ndim != 3:
            raise ValueError(
                f"v must be 3D [num_kv_heads, block_size, head_dim], got {self.v.ndim}D"
            )
        if self.v.shape[1] != self.metadata.block_size:
            raise ValueError(
                f"v.shape[1] ({self.v.shape[1]}) must match metadata.block_size "
                f"({self.metadata.block_size})"
            )

        if self.metadata.payload_kind == KVPayloadKind.KV:
            if self.k is None:
                raise ValueError("k must be a torch.Tensor when payload_kind is KV")
            if self.k.shape != self.v.shape:
                raise ValueError(f"k.shape {self.k.shape} must match v.shape {self.v.shape}")
            if self.k.dtype != self.v.dtype:
                raise ValueError(f"k.dtype {self.k.dtype} must match v.dtype {self.v.dtype}")
        elif self.metadata.payload_kind == KVPayloadKind.V_ONLY:
            if self.k is not None:
                raise ValueError("k must be None when payload_kind is V_ONLY")

        if self.shape_config is not None:
            if self.metadata.block_size != self.shape_config.block_size:
                raise ValueError(
                    f"metadata.block_size ({self.metadata.block_size}) must match "
                    f"shape_config.block_size ({self.shape_config.block_size})"
                )
            expected_shape = (
                self.shape_config.num_kv_heads,
                self.shape_config.block_size,
                self.shape_config.head_dim,
            )
            if self.v.shape != expected_shape:
                raise ValueError(f"v.shape {self.v.shape} must match expected {expected_shape}")
