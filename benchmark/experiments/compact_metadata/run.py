"""Compare full TieredQ codecs with 7-bit metadata and optional lossless PCA codes."""

import argparse
import ctypes as c
from pathlib import Path
import time

import numpy as np


def load(dataset, n, rng, root, project, query_count):
    primary = 400 if n <= 200000 else 300
    if dataset == 'landmark':
        raw = np.load(root / 'vibe' / 'landmark_base.npy', mmap_mode='r')
        raw_query = np.load(root / 'vibe' / 'landmark_q.npy', mmap_mode='r')
    elif dataset in ('glove', 'dbp', 'sift'):
        raw = np.load(root / f'{dataset}_base.npy', mmap_mode='r')
        raw_query = np.fromfile(root / f'{dataset}_q.f32', dtype=np.float32).reshape(-1, raw.shape[1])
    else:
        directory = {'dbp512': 'dbpedia-512-100k', 'clip': 'jinaclip-512-1m@100000'}[dataset]
        raw = np.load(project / directory / 'X.npy', mmap_mode='r')
        raw_query = None

    if raw_query is None:
        chosen = rng.choice(len(raw), n + primary, replace=False)
        query_ids, indices = chosen[:primary], chosen[primary:]
        excluded = chosen
        raw_query = raw
    else:
        indices = rng.choice(len(raw), n, replace=False)
        query_ids = rng.choice(len(raw_query), primary, replace=False)
        excluded = query_ids

    # Enlarging the evaluation set keeps the same base rows and codec training sample.
    if query_count and query_count > primary:
        remaining = np.setdiff1d(np.arange(len(raw_query)), excluded, assume_unique=True)
        supplemental = np.random.default_rng(128395).choice(remaining, query_count-primary, replace=False)
        query_ids = np.concatenate((query_ids, supplemental))
    queries = np.ascontiguousarray(raw_query[np.sort(query_ids)], dtype=np.float32)
    base = np.ascontiguousarray(raw[np.sort(indices)], dtype=np.float32)
    if dataset != 'sift':
        for rows in (base, queries):
            for start in range(0, len(rows), 4096):
                chunk = rows[start:start+4096]
                chunk /= np.maximum(np.linalg.norm(chunk, axis=1, keepdims=True), 1e-12)
    return base, queries


def exact(base, queries, cosine):
    expected = []
    norm = np.einsum('ij,ij->i', base, base)
    for start in range(0, len(queries), 16):
        scores = queries[start:start+16] @ base.T
        if not cosine:
            scores *= 2
            scores -= norm
        expected.extend(np.argpartition(scores, -10, axis=1)[:, -10:])
    return np.array(expected)


def recall(result, expected):
    return (result[:, :, None] == expected[:, None, :]).any(axis=2).mean(axis=1)



class Native:
    def __init__(self, path):
        ptr, size, uint = c.c_void_p, c.c_size_t, c.c_uint
        lib = c.CDLL(str(path.resolve()))
        specs = {
            'fit': (ptr, [ptr, size, uint, ptr, size, uint, c.c_int, uint]),
            'drop': (None, [ptr]),
            'vanilla_size': (size, [ptr, size]),
            'score': (c.c_int, [ptr, ptr, size, ptr, size, ptr]),
            'compact_build': (ptr, [ptr, ptr, size, c.c_int]),
            'compact_drop': (None, [ptr]),
            'compact_size': (size, [ptr]),
            'compact_score': (c.c_int, [ptr, ptr, size, ptr]),
        }
        for name, (result, arguments) in specs.items():
            function = getattr(lib, name)
            function.restype = result
            function.argtypes = arguments
            setattr(self, name, function)


def evaluate(native, handle, base, queries, expected, compact):
    scores = np.empty((len(queries), len(base)), dtype=np.float32)
    if compact:
        status = native.compact_score(handle, queries.ctypes.data, len(queries), scores.ctypes.data)
    else:
        status = native.score(handle, base.ctypes.data, len(base), queries.ctypes.data,
                              len(queries), scores.ctypes.data)
    if status or not np.isfinite(scores).all():
        raise RuntimeError('invalid native scores')
    ids = np.vstack([np.argpartition(scores[i:i+16], -10, axis=1)[:, -10:]
                     for i in range(0, len(queries), 16)])
    return recall(ids, expected)


def compare(args):
    native = Native(args.library)
    rng = np.random.default_rng(args.seed)
    base, queries = load(args.dataset, args.rows, rng, args.ann_data, args.projection_data, args.queries)
    n, d = base.shape
    l2 = args.dataset == 'sift'
    expected = exact(base, queries, not l2)
    sample = np.ascontiguousarray(rng.choice(n, min(n, 32768), replace=False), dtype=np.uint32)

    start = time.monotonic()

    def log(*parts):
        print(f'{time.monotonic()-start:.1f}s', *parts, flush=True)

    def fit(bits):
        handle = native.fit(base.ctypes.data, n, d, sample.ctypes.data, len(sample), bits, l2, args.seed)
        if not handle:
            raise RuntimeError(f'fit failed at {bits} bits')
        return handle

    log(args.dataset, f'{n=} {d=} queries={len(queries)} seed={args.seed} entropy={not args.raw}')
    out = {}
    for bits in args.bits:
        reference = fit(bits)
        cap = native.vanilla_size(reference, n)
        baseline = evaluate(native, reference, base, queries, expected, False)
        native.drop(reference)
        log(f'vanilla {bits} bits {cap/n:.4f} B/vec R@10={baseline.mean():.5f}')

        best = None
        tried = set()
        width = min(d * 8, bits + (16 if args.raw else 48))
        for _ in range(7):
            if width in tried:
                break
            tried.add(width)
            model = fit(width)
            compact = native.compact_build(model, base.ctypes.data, n, not args.raw)
            native.drop(model)
            if not compact:
                raise RuntimeError(f'compact build failed at {width} bits')
            footprint = native.compact_size(compact)
            difference = (cap - footprint) / n
            log(f'compact fit {width} bits {footprint/n:.4f} B/vec headroom={difference:.4f}')
            if footprint <= cap and (best is None or width > best[0]):
                if best:
                    native.compact_drop(best[2])
                best = (width, footprint, compact)
            else:
                native.compact_drop(compact)
            if 0 <= difference < 0.9:
                break
            width = max(8, min(d * 8, width + 8 * int(np.floor(difference))))
        if best is None:
            raise RuntimeError(f'no tested compact width fits the {cap/n:.2f} B/vec cap')

        width, footprint, compact = best
        candidate = evaluate(native, compact, base, queries, expected, True)
        native.compact_drop(compact)
        delta = candidate - baseline
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        log(f'compact {width} bits {footprint/n:.4f} B/vec R@10={candidate.mean():.5f}')
        log(f'delta {100*delta.mean():+.3f} pp CI [{100*(delta.mean()-half):.3f}, {100*(delta.mean()+half):.3f}]')
        for name, value in dict(reference_ram=cap, reference_hits=baseline, compact_bits=width,
                                compact_ram=footprint, compact_hits=candidate).items():
            out[f'{bits}_{name}'] = value
        np.savez(args.output, n=n, **out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', choices=('sift', 'glove', 'landmark', 'dbp', 'dbp512', 'clip'), required=True)
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--queries', type=int, help='Enlarge the default test query sample')
    parser.add_argument('--ann-data', type=Path, default=Path.home() / 'data' / 'ann')
    parser.add_argument('--projection-data', type=Path,
                        default=Path.home() / 'projects' / 'projection-benchmark' / 'data')
    parser.add_argument('--bits', type=int, nargs='+', required=True, help='Vanilla code bits per row')
    parser.add_argument('--raw', action='store_true', help='Use compressed metadata with the original PCA payload layout')
    compare(parser.parse_args())
