"""Transfer engine protocol, statistics, and CPU reference implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class TransferHandle(Protocol):
    """Synchronization handle for an asynchronous or synchronous tensor transfer."""

    def wait(self) -> None:
        """Block until the transfer completes."""

    def is_ready(self) -> bool:
        """Return True if the transfer has completed."""


@dataclass
class TransferStats:
    """Cumulative byte and operation counters for host-device transfers."""

    bytes_htod: int = 0
    bytes_dtoh: int = 0
    htod_ops: int = 0
    dtoh_ops: int = 0


@runtime_checkable
class TransferEngine(Protocol):
    """Protocol for transferring KV-cache payloads between host CPU and device GPU."""

    def htod(
        self, src: torch.Tensor, dst: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, TransferHandle]:
        """Transfer a tensor from host (CPU) to device (GPU)."""

    def dtoh(
        self, src: torch.Tensor, dst: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, TransferHandle]:
        """Transfer a tensor from device (GPU) to host (CPU)."""

    def stats(self) -> TransferStats:
        """Return cumulative transfer statistics."""

    def reset_stats(self) -> None:
        """Reset all transfer statistics to zero."""


class _ImmediateTransferHandle:
    """Completed handle returned by synchronous CPU reference transfers."""

    def wait(self) -> None:
        return None

    def is_ready(self) -> bool:
        return True


class CpuReferenceTransferEngine:
    """Deterministic synchronous CPU reference implementation of TransferEngine."""

    def __init__(self) -> None:
        self._stats = TransferStats()

    def _copy_tensor(
        self, src: torch.Tensor, dst: torch.Tensor | None
    ) -> tuple[torch.Tensor, TransferHandle, int]:
        if dst is not None:
            if dst.shape != src.shape:
                raise ValueError(f"dst.shape {dst.shape} must match src.shape {src.shape}")
            if dst.dtype != src.dtype:
                raise ValueError(f"dst.dtype {dst.dtype} must match src.dtype {src.dtype}")
            dst.copy_(src)
            out = dst
        else:
            out = src.clone()
        nbytes = src.numel() * src.element_size()
        return out, _ImmediateTransferHandle(), nbytes

    def htod(
        self, src: torch.Tensor, dst: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, TransferHandle]:
        """Synchronously copy a tensor on CPU, simulating a host-to-device transfer."""
        out, handle, nbytes = self._copy_tensor(src, dst)
        self._stats.bytes_htod += nbytes
        self._stats.htod_ops += 1
        return out, handle

    def dtoh(
        self, src: torch.Tensor, dst: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, TransferHandle]:
        """Synchronously copy a tensor on CPU, simulating a device-to-host transfer."""
        out, handle, nbytes = self._copy_tensor(src, dst)
        self._stats.bytes_dtoh += nbytes
        self._stats.dtoh_ops += 1
        return out, handle

    def stats(self) -> TransferStats:
        """Return a snapshot of cumulative transfer counters."""
        return TransferStats(
            bytes_htod=self._stats.bytes_htod,
            bytes_dtoh=self._stats.bytes_dtoh,
            htod_ops=self._stats.htod_ops,
            dtoh_ops=self._stats.dtoh_ops,
        )

    def reset_stats(self) -> None:
        """Reset all transfer counters to zero."""
        self._stats = TransferStats()
