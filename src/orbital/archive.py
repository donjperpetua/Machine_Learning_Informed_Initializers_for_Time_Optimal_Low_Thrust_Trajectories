"""Read MATLAB struct arrays from v5/v7 MAT files and v7.3 HDF5 archives."""

import re
import warnings
import h5py
import numpy as np
from scipy.io import loadmat


def phase_files(directory, prefix):
    pattern = re.compile(re.escape(prefix) + r"([-+]?\d*\.?\d+)\.mat$")
    pairs = [
        (float(m[1]), p)
        for p in directory.glob("*.mat")
        if (m := pattern.fullmatch(p.name))
    ]
    if not pairs:
        raise FileNotFoundError(f"No {prefix}<phase>.mat in {directory}")
    return [p for _, p in sorted(pairs)]


def decode(d):
    v = d[()]
    if d.attrs.get("MATLAB_class") == b"char":
        return "".join(chr(int(c)) for c in np.ravel(v))
    return v.item() if v.size == 1 else v.T.squeeze()


def records(file):
    if h5py.is_hdf5(file):
        with h5py.File(file) as h:
            if "dataset" not in h:
                warnings.warn(f"No dataset in {file}")
                return
            group = h["dataset"]
            if not isinstance(group, h5py.Group):
                return
            fields = {
                k: v[()].ravel()
                for k, v in group.items()
                if h5py.check_dtype(ref=v.dtype)
            }
            if not fields:
                yield {k: decode(v) for k, v in group.items()}
                return
            for i in range(len(next(iter(fields.values())))):
                yield {k: decode(h[refs[i]]) for k, refs in fields.items() if refs[i]}
    else:
        obj = loadmat(file, variable_names=["dataset"], simplify_cells=True).get(
            "dataset", []
        )
        if isinstance(obj, dict):
            obj = [obj]
        yield from obj
