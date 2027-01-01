"""Engine-agnostic 3-axis KV-cache management core."""

from kv_engine.codecs import EncodedKVBlock, KVCodec
from kv_engine.determiners import BlockDeterminer, DeterminerContext, RecallSelection
from kv_engine.tiers import SessionTierUsage, TierManager
from kv_engine.transfer import (
    CpuReferenceTransferEngine,
    TransferEngine,
    TransferHandle,
    TransferStats,
)
from kv_engine.types import (
    DEFAULT_BLOCK_SIZE,
    BlockMetadata,
    KVBlockTensor,
    KVPayloadKind,
    ModelShapeConfig,
    PageId,
    PolicyConfig,
    TierState,
)

__version__ = "0.1.0"

__all__ = [
    "BlockDeterminer",
    "BlockMetadata",
    "CpuReferenceTransferEngine",
    "DEFAULT_BLOCK_SIZE",
    "DeterminerContext",
    "EncodedKVBlock",
    "KVBlockTensor",
    "KVCodec",
    "KVPayloadKind",
    "ModelShapeConfig",
    "PageId",
    "PolicyConfig",
    "RecallSelection",
    "SessionTierUsage",
    "TierManager",
    "TierState",
    "TransferEngine",
    "TransferHandle",
    "TransferStats",
    "__version__",
]
