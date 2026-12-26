"""Inspect MATLAB nesting without assigning any coordinate semantics."""

from pathlib import Path
import json
import numpy as np
from scipy.io import loadmat, whosmat


def describe(a, depth=0):
    if depth > 8:
        return "depth limit"
    if isinstance(a, np.void) and a.dtype.names:
        return {k: describe(a[k], depth + 1) for k in a.dtype.names}
    if not isinstance(a, np.ndarray):
        return str(a)[:120]
    result = dict(shape=a.shape, dtype=str(a.dtype)[:300])
    if a.dtype.names or a.dtype.hasobject:
        indices = sorted({0, a.size // 2, a.size - 1}) if a.size else []
        result["samples"] = {str(i): describe(a.flat[i], depth + 1) for i in indices}
    elif a.size:
        result["preview"] = str(a.ravel()[:12])
    return result


def inspect_mat(path: Path) -> dict:
    data = loadmat(path, squeeze_me=False, struct_as_record=True)
    return {
        "variables": whosmat(path),
        "structure": {
            k: describe(v) for k, v in data.items() if not k.startswith("__")
        },
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(inspect_mat(Path(sys.argv[1])), indent=2))
