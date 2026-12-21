"""Proportional prioritized replay for an append-only transition array."""

import numpy as np


class PER:
    """Draw with replacement from a mixture of priorities and uniform replay.

    The caller owns the transitions. Supply the live prefix length on each
    sample call. New entries get the largest priority observed so far (at
    least 1, at most 4). The buffer must never wrap or shrink.
    """

    _BLOCK = 64

    def __init__(self, capacity: int, mixture: float):
        self.mixture = mixture
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._size = 0
        self._peak = 1.0
        groups = (capacity + self._BLOCK - 1) // self._BLOCK
        self._blocks = np.zeros((groups, self._BLOCK), dtype=np.float64)
        self._p = self._blocks.ravel()
        # Zero padding keeps the last partially populated block exact.
        self._prefix = np.zeros(groups + 1, dtype=np.float64)
        self._mass = np.zeros(groups, dtype=np.float64)

    def sample(self, buf: int, batch: int, rng: np.random.Generator, beta: float):
        """Return int64 indices and float32 column weights, max-normalized per batch."""
        if not (0 < buf <= self.capacity and buf >= self._size):
            raise ValueError("buf must be a positive, nondecreasing live prefix")
        if batch <= 0 or not 0 <= beta <= 1:
            raise ValueError("expected a positive batch and 0 <= beta <= 1")
        width = self._BLOCK
        stop = (buf + width - 1) // width
        if buf > self._size:
            first = self._size // width
            self._p[self._size : buf] = self._peak
            self._mass[first:stop] = self._blocks[first:stop].sum(axis=1)
            self._size = buf

        # Scan only block totals, then the selected rows of the second level.
        prefix = self._prefix[: stop + 1]
        np.cumsum(self._mass[:stop], out=prefix[1:])
        total = prefix[-1]
        u = rng.random(batch)
        idx = (u * buf).astype(np.int64)
        prop = rng.random(batch) < self.mixture
        q = u[prop] * total
        groups = np.searchsorted(prefix[1:], q, side="right")
        local = np.cumsum(self._blocks[groups], axis=1)
        offsets = (local <= (q - prefix[groups])[:, None]).sum(axis=1)
        # Roundoff in the block prefix can put the last draw at its upper edge.
        idx[prop] = groups * width + np.minimum(offsets, width - 1)
        np.minimum(idx, buf - 1, out=idx)

        # N * P(i) for the actual mixture, including the uniform draws.
        ratio = (1 - self.mixture) + (self.mixture * buf / total) * self._p[idx]
        weights = (ratio.min() / ratio) ** beta
        return idx, weights.astype(np.float32)[:, None]

    def update(self, idx, errors):
        """Use sqrt(|TD error| + 1e-3), capped at 4. Duplicates take the max."""
        idx = np.asarray(idx, dtype=np.int64)
        errors = np.asarray(errors, dtype=np.float64)
        if idx.ndim != 1 or errors.shape != idx.shape:
            raise ValueError("expected a pair of one-dimensional arrays")
        if not idx.size:
            return
        if idx.min() < 0 or idx.max() >= self._size:
            raise IndexError("priority update outside the live prefix")
        if not np.isfinite(errors).all():
            raise ValueError("non-finite TD errors")
        values = np.sqrt(np.minimum(np.abs(errors) + 1e-3, 16.0))
        self._peak = max(self._peak, values.max())
        self._p[idx] = 0.0
        np.maximum.at(self._p, idx, values)
        # Recompute touched totals to avoid accumulated drift and duplicate deltas.
        groups = idx // self._BLOCK
        self._mass[groups] = self._blocks[groups].sum(axis=1)
