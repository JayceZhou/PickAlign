"""GPU exact clipped nearest distances, with a collision-resolving cell hash."""

import ctypes as ct
from pathlib import Path
import numpy as np
import torch

LIB = Path(__file__).resolve().with_name("radius_hash.so")


class RadiusHash:
    def __init__(self, points, radius):
        self.radius = float(radius)
        self.cell = self.radius * 1.05
        self.lib = ct.CDLL(str(LIB))
        ptr = ct.c_void_p
        integer = ct.c_int
        f64 = ct.c_double
        self.lib.build_hash.argtypes = [ptr, integer, ptr, ptr, ptr, integer, ptr]
        self.lib.query_hash.argtypes = [
            ptr,
            ptr,
            ptr,
            ptr,
            integer,
            ptr,
            integer,
            f64,
            f64,
            ptr,
            ptr,
        ]
        a = torch.as_tensor(np.ascontiguousarray(points), device="cuda", dtype=torch.float64)
        coords = torch.floor(a / self.cell).to(torch.int64) + (1 << 20)
        # All eligible LiDAR coordinates (in meters) are far within this 21-bit cell domain.
        if len(a) and not bool(((coords > 0) & (coords < (1 << 21) - 1)).all()):
            raise ValueError("cell coordinates outside hash domain")
        key = (coords[:, 0] << 42) | (coords[:, 1] << 21) | coords[:, 2]
        sorted_key, order = torch.sort(key)
        self.target = a[order].contiguous()
        self.slots = 1 << max(1, (2 * len(a) - 1).bit_length())
        self.keys = torch.full((self.slots,), -1, device="cuda", dtype=torch.int64)
        self.starts = torch.empty(self.slots, device="cuda", dtype=torch.int32)
        self.ends = torch.empty_like(self.starts)
        err = self.lib.build_hash(
            sorted_key.data_ptr(),
            len(a),
            self.keys.data_ptr(),
            self.starts.data_ptr(),
            self.ends.data_ptr(),
            self.slots,
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"CUDA hash build error {err}")

    def query(self, points):
        a = torch.as_tensor(np.ascontiguousarray(points), device="cuda", dtype=torch.float64)
        out = torch.empty(len(a), device="cuda", dtype=torch.float64)
        err = self.lib.query_hash(
            self.target.data_ptr(),
            self.keys.data_ptr(),
            self.starts.data_ptr(),
            self.ends.data_ptr(),
            self.slots,
            a.data_ptr(),
            len(a),
            self.cell,
            self.radius,
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"CUDA hash query error {err}")
        return out.cpu().numpy()


def queries(clouds, radius):
    target = clouds[0]
    lengths = [len(x) for x in clouds[1:]]
    if not lengths:
        return []
    if not len(target):
        return [np.full(n, radius) for n in lengths]
    src = np.concatenate(clouds[1:], axis=0)
    d = RadiusHash(target, radius).query(src)
    return np.split(d, np.cumsum(lengths)[:-1])


if __name__ == "__main__":
    from scipy.spatial import cKDTree

    r = np.random.default_rng(0)
    target = r.normal(size=(15000, 3)) * 10
    source = np.concatenate(
        (r.normal(size=(20000, 3)) * 10, target[:100], target[:100] + [0.3, 0, 0])
    )
    for cap in (0.3, 1.0):
        expected = np.minimum(cKDTree(target).query(source)[0], cap)
        got = RadiusHash(target, cap).query(source)
        print(
            cap,
            np.max(np.abs(expected - got)),
            np.count_nonzero((expected < cap) != (got < cap)),
            flush=True,
        )
        assert np.array_equal(expected < cap, got < cap) and np.max(np.abs(expected - got)) < 1e-12
