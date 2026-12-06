"""Build a synthetic osv5m_vlm-style webdataset shard for trying `osv5m-report`.

Each sample has <id>.json (latitude/longitude/city) and three representations:
vlm_good (64-d embedding of the sphere position), vlm_half (latitude destroyed)
and noise (32-d pure noise).

  uv run python examples/make_synthetic_shard.py [n_samples]
"""

import io
import json
import sys
import tarfile

import numpy as np


def npy_bytes(a):
    buf = io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def main(n=2000, path="examples/synthetic_shard.tar", seed=0):
    rng = np.random.default_rng(seed)
    cities = np.array([
        [48.85, 2.35], [40.71, -74.0], [35.68, 139.7], [-33.87, 151.2],
        [55.75, 37.62], [-1.29, 36.82], [19.43, -99.13], [1.35, 103.82],
    ])
    which = rng.integers(len(cities), size=n)
    lat = np.clip(cities[which, 0] + rng.normal(0, 3, n), -89, 89)
    lon = cities[which, 1] + rng.normal(0, 3, n)

    la, lo = np.radians(lat), np.radians(lon)
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    proj = rng.normal(size=(3, 64)) / np.sqrt(3)
    good = xyz @ proj + rng.normal(0, 0.02, (n, 64))
    xyz_half = xyz.copy()
    xyz_half[:, 2] = rng.permutation(xyz_half[:, 2])
    half = xyz_half @ proj + rng.normal(0, 0.02, (n, 64))
    noise = rng.normal(size=(n, 32))

    with tarfile.open(path, "w") as tf:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

        for i in range(n):
            key = f"{i:08d}"
            add(f"{key}.json", json.dumps({
                "latitude": float(lat[i]), "longitude": float(lon[i]),
                "city": f"city{which[i]}"}).encode())
            add(f"{key}.vlm_good.npy", npy_bytes(good[i]))
            add(f"{key}.vlm_half.npy", npy_bytes(half[i]))
            add(f"{key}.noise.npy", npy_bytes(noise[i]))
    print(f"wrote {n} samples to {path}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
