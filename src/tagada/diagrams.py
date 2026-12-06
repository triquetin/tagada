"""Persistence diagrams and their featurizations.

`Diagrams` holds one diagram per homology dimension and provides summaries
(total persistence, entropy, Betti curves), landscapes and persistence images
(GUDHI), bottleneck and Wasserstein distances, and plotting shortcuts.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def _as_2col(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return np.empty((0, 2))
    return a.reshape(-1, 2)


class Diagrams:
    """Persistence diagrams indexed by homology dimension."""

    def __init__(self, diags: dict[int, np.ndarray], name: str | None = None):
        self._d = {int(k): _as_2col(v) for k, v in diags.items()}
        self.name = name

    # --- basic access ---
    @property
    def dims(self) -> list[int]:
        return sorted(self._d)

    def __getitem__(self, dim: int) -> np.ndarray:
        return self._d[dim]

    def __contains__(self, dim: int) -> bool:
        return dim in self._d

    def __repr__(self) -> str:
        parts = ", ".join(f"H{d}: {len(self._d[d])} bars" for d in self.dims)
        nm = f" {self.name!r}" if self.name else ""
        return f"<Diagrams{nm} {parts}>"

    def finite(self, dim: int, replace_inf: float | None = None) -> np.ndarray:
        """Diagram restricted to finite bars, or with inf deaths replaced."""
        dg = self._d[dim]
        if dg.size == 0:
            return dg
        isinf = np.isinf(dg[:, 1])
        if replace_inf is None:
            return dg[~isinf]
        out = dg.copy()
        out[isinf, 1] = replace_inf
        return out

    def lifetimes(self, dim: int) -> np.ndarray:
        dg = self.finite(dim)
        return dg[:, 1] - dg[:, 0] if dg.size else np.empty(0)

    # --- scalar summaries ---
    def total_persistence(self, dim: int, p: float = 1.0) -> float:
        """Sum of (finite) bar lengths to the power p."""
        lt = self.lifetimes(dim)
        return float(np.sum(lt**p))

    def entropy(self, dim: int, normalized: bool = True) -> float:
        """Persistent entropy of the (finite part of the) diagram."""
        lt = self.lifetimes(dim)
        lt = lt[lt > 0]
        if lt.size == 0:
            return 0.0
        pr = lt / lt.sum()
        h = float(-(pr * np.log(pr)).sum())
        if normalized and lt.size > 1:
            h /= np.log(lt.size)
        return h

    def betti(self, dim: int, t: float) -> int:
        """Betti number at filtration value t (bars alive at t)."""
        dg = self._d[dim]
        if dg.size == 0:
            return 0
        return int(np.sum((dg[:, 0] <= t) & (dg[:, 1] > t)))

    # --- functional featurizations ---
    def _range(self, dim: int) -> tuple[float, float]:
        dg = self.finite(dim)
        if dg.size == 0:
            return 0.0, 1.0
        return float(dg.min()), float(dg[:, 1].max())

    def landscape(
        self,
        dim: int,
        num_landscapes: int = 5,
        resolution: int = 300,
        sample_range: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Persistence landscape. Returns (grid, values[num_landscapes, resolution])."""
        from gudhi.representations import Landscape

        dg = self.finite(dim)
        lo, hi = sample_range if sample_range is not None else self._range(dim)
        ls = Landscape(
            num_landscapes=num_landscapes, resolution=resolution, sample_range=[lo, hi]
        )
        if dg.size == 0:
            return np.linspace(lo, hi, resolution), np.zeros((num_landscapes, resolution))
        vals = ls.fit_transform([dg])[0].reshape(num_landscapes, resolution)
        return np.linspace(lo, hi, resolution), vals

    def betti_curve(
        self,
        dim: int,
        resolution: int = 300,
        sample_range: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Betti curve. Returns (grid, betti_values)."""
        dg = self.finite(dim)
        lo, hi = sample_range if sample_range is not None else self._range(dim)
        grid = np.linspace(lo, hi, resolution)
        if dg.size == 0:
            return grid, np.zeros(resolution)
        alive = (dg[:, 0][None, :] <= grid[:, None]) & (dg[:, 1][None, :] > grid[:, None])
        return grid, alive.sum(axis=1).astype(float)

    def image(
        self,
        dim: int,
        bandwidth: float | None = None,
        resolution: tuple[int, int] = (40, 40),
        sample_range: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Persistence image (birth x persistence grid), weight ~ persistence."""
        from gudhi.representations import PersistenceImage

        dg = self.finite(dim)
        if dg.size == 0:
            return np.zeros(resolution)
        lo, hi = sample_range if sample_range is not None else self._range(dim)
        if bandwidth is None:
            bandwidth = max((hi - lo) / 20.0, 1e-12)
        pi = PersistenceImage(
            bandwidth=bandwidth,
            weight=lambda x: x[1],
            resolution=list(resolution),
        )
        return pi.fit_transform([dg])[0].reshape(*resolution)

    # --- diagram distances ---
    def bottleneck(self, other: "Diagrams", dim: int, e: float = 0.0) -> float:
        import gudhi

        return float(
            gudhi.bottleneck_distance(self.finite(dim), other.finite(dim), e)
        )

    def wasserstein(
        self,
        other: "Diagrams",
        dim: int,
        order: float = 1.0,
        internal_p: float = np.inf,
    ) -> float:
        from gudhi.wasserstein import wasserstein_distance

        return float(
            wasserstein_distance(
                self.finite(dim), other.finite(dim), order=order, internal_p=internal_p
            )
        )

    # --- plotting shortcuts ---
    def plot(self, dims: Iterable[int] | None = None, **kw):
        """Interactive persistence diagram (plotly Figure)."""
        from . import viz

        return viz.plot_diagram(self, dims=dims, **kw)

    def plot_barcode(self, dims: Iterable[int] | None = None, **kw):
        from . import viz

        return viz.plot_barcode(self, dims=dims, **kw)

    def plot_landscape(self, dim: int = 1, **kw):
        from . import viz

        return viz.plot_landscape(self, dim=dim, **kw)

    def plot_betti_curves(self, dims: Iterable[int] | None = None, **kw):
        from . import viz

        return viz.plot_betti_curves(self, dims=dims, **kw)

    def plot_image(self, dim: int = 1, **kw):
        from . import viz

        return viz.plot_image(self, dim=dim, **kw)
