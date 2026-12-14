"""Check that entropy coding preserves the compact scorer on a partial final tile."""

import argparse
from pathlib import Path

import numpy as np

from run import Native


def check(library):
    native = Native(library)
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(1093, 33)).astype(np.float32)
    queries = rows[:11].copy()
    sample = np.arange(len(rows), dtype=np.uint32)
    for l2 in (False, True):
        for bits in (33, 73, 246):
            model = native.fit(rows.ctypes.data, len(rows), rows.shape[1], sample.ctypes.data,
                               len(sample), bits, l2, 0)
            if not model:
                raise RuntimeError('training failed')
            scores = []
            try:
                for entropy in (False, True):
                    compact = native.compact_build(model, rows.ctypes.data, len(rows), entropy)
                    if not compact:
                        raise RuntimeError('packing failed')
                    try:
                        result = np.empty((len(queries), len(rows)), dtype=np.float32)
                        status = native.compact_score(compact, queries.ctypes.data, len(queries), result.ctypes.data)
                        if status:
                            raise RuntimeError('scoring failed')
                        scores.append(result)
                    finally:
                        native.compact_drop(compact)
            finally:
                native.drop(model)
            np.testing.assert_array_equal(*scores)
    print('Raw and entropy-coded PCA scores are identical for cosine and L2.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    check(parser.parse_args().library)
