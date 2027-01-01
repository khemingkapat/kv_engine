"""Tier management protocol and session residency usage contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from kv_engine.types import BlockMetadata, PageId, TierState


@dataclass(frozen=True)
class SessionTierUsage:
    """Per-session block counts across GPU and CPU tiers."""

    session_id: str
    hot_blocks: int
    active_blocks: int
    cold_blocks: int
    total_blocks: int


@runtime_checkable
class TierManager(Protocol):
    """Protocol for managing KV-cache block placement, pinning, and LRU eviction."""

    def register_session(self, session_id: str) -> None:
        """Register a new inference session."""

    def unregister_session(self, session_id: str) -> list[PageId]:
        """Free all blocks belonging to a session and return their PageIds."""

    def allocate_block(
        self,
        page_id: PageId,
        tier: TierState,
        *,
        is_pinned: bool = False,
        step: int = 0,
    ) -> BlockMetadata:
        """Allocate a block in the specified tier and return its metadata."""

    def free_block(self, page_id: PageId) -> None:
        """Release a single block from tier tracking."""

    def touch_block(self, page_id: PageId, step: int) -> None:
        """Update the last-access step for an existing block."""

    def get_metadata(self, page_id: PageId) -> BlockMetadata | None:
        """Return metadata for a tracked block, or None if absent."""

    def select_eviction_candidates(self, session_id: str, count: int) -> list[PageId]:
        """Select up to `count` unpinned active blocks in LRU order for eviction."""

    def evict_to_cold(self, page_id: PageId) -> BlockMetadata:
        """Transition an unpinned block to the cold CPU tier."""

    def promote_to_active(self, page_id: PageId, step: int) -> BlockMetadata:
        """Promote a block into the active GPU tier at the given step."""

    def session_usage(self, session_id: str) -> SessionTierUsage:
        """Return current block counts across tiers for a session."""

    def active_gpu_budget(self, session_id: str) -> int:
        """Return the maximum number of active GPU blocks allowed for a session."""
