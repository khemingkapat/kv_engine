"""KV-cache compression codec protocol and encoded payload container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from kv_engine.types import KVBlockTensor, KVPayloadKind, ModelShapeConfig, PageId


@dataclass
class EncodedKVBlock:
    """Compressed representation of a paged KV-cache block."""

    page_id: PageId
    payload_kind: KVPayloadKind
    layer_idx: int
    payload: dict[str, torch.Tensor]
    bytes_per_scalar: float
    compressed_nbytes: int
    original_nbytes: int

    def __post_init__(self) -> None:
        if self.layer_idx < 0:
            raise ValueError(f"layer_idx must be >= 0, got {self.layer_idx}")
        if self.bytes_per_scalar <= 0:
            raise ValueError(f"bytes_per_scalar must be > 0, got {self.bytes_per_scalar}")
        if self.compressed_nbytes < 0:
            raise ValueError(f"compressed_nbytes must be >= 0, got {self.compressed_nbytes}")
        if self.original_nbytes < 0:
            raise ValueError(f"original_nbytes must be >= 0, got {self.original_nbytes}")


@runtime_checkable
class KVCodec(Protocol):
    """Protocol for encoding and decoding paged KV-cache blocks."""

    def payload_kind(self) -> KVPayloadKind:
        """Return whether this codec operates on KV pairs or V-only payloads."""

    def bytes_per_scalar(self, layer_idx: int) -> float:
        """Return the effective compressed byte footprint per scalar for a layer."""

    def encode(self, block: KVBlockTensor) -> EncodedKVBlock:
        """Compress a paged KVBlockTensor into an EncodedKVBlock."""

    def decode(self, encoded: EncodedKVBlock, shape_config: ModelShapeConfig) -> KVBlockTensor:
        """Reconstruct a paged KVBlockTensor from an EncodedKVBlock."""
