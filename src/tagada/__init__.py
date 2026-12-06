"""tagada: tools to analyze, visualize and compare model representations.

Core objects: ``PointCloud`` (points, metadata, metric), ``FiltrationSpec``
(Vietoris-Rips recipes: full, sparse, DTM), ``Diagrams`` (persistence diagrams
and vectorizations) and ``ComparePointClouds`` (RTD, CKA, RSA, Procrustes, CCA).
"""

from . import fiber, geo, geometry, io, viz
from .compare import (
    ComparePointClouds,
    cka,
    cross_barcode,
    cross_barcode_matrix,
    procrustes,
    pwcca,
    svcca,
)
from .diagrams import Diagrams
from .filtration import FiltrationSpec, compute_diagrams, dtm_filtration_matrix, dtm_weights
from .geometry import id_profile, intrinsic_dim
from .io import (
    discover_representations,
    load_npy,
    load_npy_dir,
    load_webdataset,
    load_webdataset_multi,
)
from .pointcloud import EARTH_RADIUS_KM, PointCloud, haversine_matrix, normalize_matrix

__all__ = [
    "PointCloud",
    "ComparePointClouds",
    "FiltrationSpec",
    "Diagrams",
    "compute_diagrams",
    "cross_barcode",
    "cross_barcode_matrix",
    "cka",
    "procrustes",
    "svcca",
    "pwcca",
    "intrinsic_dim",
    "id_profile",
    "dtm_weights",
    "dtm_filtration_matrix",
    "haversine_matrix",
    "normalize_matrix",
    "load_npy",
    "load_npy_dir",
    "load_webdataset",
    "load_webdataset_multi",
    "discover_representations",
    "EARTH_RADIUS_KM",
    "viz",
    "geo",
    "geometry",
    "io",
    "fiber",
]

__version__ = "0.1.0"
