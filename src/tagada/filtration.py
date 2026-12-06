"""Filtration construction and persistence computation.

`FiltrationSpec` describes how a filtered complex is built from a matrix:
``"full"`` (exact Vietoris-Rips), ``"sparse"`` (Sheehy sparse Rips, GUDHI),
``"dtm"`` (distance-to-measure filtration, Anai et al., robust to outliers) or
``"dtm-sparse"`` (sparse Rips on DTM values, without vertex birth values).
Backends: ripser for plain full Rips, GUDHI otherwise (with exact edge collapse).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

FiltrationKind = Literal["full", "sparse", "dtm", "dtm-sparse"]
KINDS = ("full", "sparse", "dtm", "dtm-sparse")


@dataclass(frozen=True)
class FiltrationSpec:
    """Recipe for building a filtered complex from a matrix.

    Parameters
    ----------
    kind : {"full", "sparse", "dtm", "dtm-sparse"}
    max_dim : int
        Maximal homology dimension to compute (complex is built up to
        ``max_dim + 1`` simplices).
    max_edge_length : float or None
        Truncate the filtration at this value (None = no truncation); the
        main speed lever for full Rips.
    sparse : float
        Sparse-Rips approximation parameter (relative interleaving error);
        used by "sparse" and "dtm-sparse". Typical range 0.1-0.9; larger is
        faster and coarser.
    dtm_k : int
        Number of nearest neighbors used for the DTM weights.
    dtm_q : float
        Exponent of the DTM average: dtm(x) = (mean of d^q over kNN)^(1/q).
    collapse : bool
        Edge-collapse the flag complex before expansion (non-sparse GUDHI
        builds; exact). ``False`` uses a plain ``RipsComplex`` build.
    """

    kind: FiltrationKind = "full"
    max_dim: int = 1
    max_edge_length: float | None = None
    sparse: float = 0.5
    dtm_k: int = 8
    dtm_q: float = 2.0
    collapse: bool = True

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.max_dim < 0:
            raise ValueError("max_dim must be >= 0")

    def with_(self, **kw) -> "FiltrationSpec":
        """Return a copy with some fields replaced."""
        return replace(self, **kw)

    @property
    def is_dtm(self) -> bool:
        return self.kind.startswith("dtm")

    @property
    def is_sparse(self) -> bool:
        return self.kind.endswith("sparse")


def dtm_weights(dm: np.ndarray, k: int = 8, q: float = 2.0) -> np.ndarray:
    """Distance-to-measure of each point, estimated from a distance matrix.

    dtm(x_i) = ( (1/k) * sum_{j in kNN(i)} d(i,j)^q )^(1/q), self excluded.
    """
    n = dm.shape[0]
    k = min(k, n - 1)
    # the k+1 smallest entries of each row include the 0 self-distance
    part = np.partition(dm, k, axis=1)[:, : k + 1]
    part = np.sort(part, axis=1)[:, 1:]
    return (np.mean(part**q, axis=1)) ** (1.0 / q)


def weighted_filtration_matrix(dm: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted-Rips filtration matrix for vertex weights `w` (Anai et al., p=1).

    Edge (i, j) enters at max(w_i, w_j, (d_ij + w_i + w_j) / 2)."""
    wi = np.asarray(w, float)[:, None]
    wj = wi.T
    m = np.maximum(np.maximum(wi, wj), 0.5 * (dm + wi + wj))
    np.fill_diagonal(m, 0.0)
    return m


def dtm_filtration_matrix(
    dm: np.ndarray, k: int = 8, q: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """DTM filtration values (Anai et al. 2019, p=1 convention).

    Vertex i is born at w_i = dtm(x_i); edge (i, j) at
    max(w_i, w_j, (d_ij + w_i + w_j) / 2).

    Returns (edge_value_matrix, vertex_weights).
    """
    w = dtm_weights(dm, k=k, q=q)
    return weighted_filtration_matrix(dm, w), w


def _gudhi_simplex_tree(
    matrix: np.ndarray, spec: FiltrationSpec, vertex_values: np.ndarray | None = None
):
    import gudhi

    mel = spec.max_edge_length if spec.max_edge_length is not None else float("inf")
    if spec.is_sparse:
        rips = gudhi.RipsComplex(
            distance_matrix=matrix, max_edge_length=mel, sparse=spec.sparse
        )
    else:
        rips = gudhi.RipsComplex(distance_matrix=matrix, max_edge_length=mel)
    st = rips.create_simplex_tree(max_dimension=spec.max_dim + 1)
    if vertex_values is not None:
        for i, v in enumerate(vertex_values):
            st.assign_filtration([i], float(v))
        # sparse mode can break the vertex <= edge monotonicity of the DTM convention
        st.make_filtration_non_decreasing()
    return st


COLLAPSE_ITERATIONS = 3


def _flag_simplex_tree(matrix: np.ndarray, max_dim: int,
                       max_edge_length: float | None = None,
                       vertex_values: np.ndarray | None = None,
                       n_collapse: int = COLLAPSE_ITERATIONS):
    """Build the flag complex of a filtration matrix, edge-collapsed before expansion."""
    import gudhi

    F = np.asarray(matrix, dtype=np.float64)
    n = F.shape[0]
    # mirror the lower triangle (read by RipsComplex; create_from_array reads the
    # upper one) so ulp-asymmetric inputs get the same edge values as RipsComplex
    F = np.tril(F, -1)
    F = F + F.T
    vv = (np.zeros(n) if vertex_values is None
          else np.asarray(vertex_values, dtype=np.float64))
    F[np.diag_indices(n)] = vv
    # collapse_edges ignores vertex values: exact only if each is <= its edges
    if not (np.all(F >= vv[:, None]) and np.all(F >= vv[None, :])):
        raise ValueError("edge collapse needs vertex values <= incident edge "
                         "values; build this filtration with collapse=False")
    mel = np.inf if max_edge_length is None else float(max_edge_length)
    st = gudhi.SimplexTree.create_from_array(F, max_filtration=mel)
    for i in np.flatnonzero(vv > mel):  # RipsComplex keeps late vertices too
        st.insert([int(i)], float(vv[i]))
    st.collapse_edges(nb_iterations=n_collapse)
    st.expansion(max_dim + 1)
    return st


def compute_diagrams(
    matrix: np.ndarray,
    spec: FiltrationSpec | None = None,
    backend: Literal["auto", "ripser", "gudhi"] = "auto",
    weights: np.ndarray | None = None,
    collapse: bool | None = None,
):
    """Compute persistence diagrams of `spec` on a square distance/filtration matrix.

    `weights`: external vertex weights (e.g. globally computed DTM values,
    cf. Buchet-Chazal-Oudot-Sheehy) for an exact weighted-Rips filtration,
    overriding the spec's DTM handling. `collapse` overrides ``spec.collapse``.
    Returns a :class:`tagada.diagrams.Diagrams`.
    """
    from .diagrams import Diagrams

    spec = spec or FiltrationSpec()
    matrix = np.asarray(matrix, dtype=np.float64)

    work = matrix
    vertex_values = None
    if weights is not None:
        work = weighted_filtration_matrix(matrix, weights)
        vertex_values = np.asarray(weights, float)
        spec = spec.with_(kind="full")  # exact build; sparse is not functorial here
    elif spec.is_dtm:
        work, vertex_values = dtm_filtration_matrix(matrix, k=spec.dtm_k, q=spec.dtm_q)
        if spec.is_sparse:
            # sparse Rips cannot carry vertex births (affects H0 near birth times only)
            vertex_values = None

    if backend == "auto":
        backend = "ripser" if (not spec.is_sparse and vertex_values is None) else "gudhi"

    if backend == "ripser":
        from ripser import ripser as _ripser

        thresh = spec.max_edge_length if spec.max_edge_length is not None else np.inf
        res = _ripser(work, distance_matrix=True, maxdim=spec.max_dim, thresh=thresh)
        return Diagrams({d: dg for d, dg in enumerate(res["dgms"])})

    use_collapse = spec.collapse if collapse is None else bool(collapse)
    if use_collapse and not spec.is_sparse:
        st = _flag_simplex_tree(work, spec.max_dim, spec.max_edge_length,
                                vertex_values)
    else:
        st = _gudhi_simplex_tree(work, spec, vertex_values)
    # a complex of dimension <= max_dim reports its top degree only with
    # persistence_dim_max; otherwise the unused top degree is skipped
    st.compute_persistence(persistence_dim_max=st.dimension() <= spec.max_dim)
    return Diagrams(
        {d: st.persistence_intervals_in_dimension(d) for d in range(spec.max_dim + 1)}
    )
