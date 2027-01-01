"""Block determiner protocol and recall context contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch

from kv_engine.types import PageId


@dataclass
class DeterminerContext:
    """Heterogeneous input context for block recall determiners."""

    session_id: str
    layer_idx: int
    step: int
    query: torch.Tensor | None = None
    prev_post_attn_residual: torch.Tensor | None = None
    turn_id: int | None = None
    turn_embedding: torch.Tensor | None = None
    candidate_pages: tuple[PageId, ...] = ()
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RecallSelection:
    """Selected cold pages and optional relevance scores returned by a determiner."""

    selected_pages: tuple[PageId, ...]
    scores: tuple[float, ...] | None = None


@runtime_checkable
class BlockDeterminer(Protocol):
    """Protocol for selecting cold KV-cache pages to recall into active GPU memory."""

    def select_blocks(self, ctx: DeterminerContext, budget: int) -> RecallSelection:
        """Select up to `budget` candidate pages for recall given the current context."""

    def on_blocks_resident(self, session_id: str, pages: tuple[PageId, ...]) -> None:
        """Notify the determiner that the specified pages are now resident on GPU."""
