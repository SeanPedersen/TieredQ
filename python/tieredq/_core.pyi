"""Trained TieredQ flat and IVF indexes and IVFGraphIndex"""

from collections.abc import Callable
import os
from typing import Annotated, Final, overload

import numpy
from numpy.typing import NDArray


class TieredQIndex:
    """Trained exhaustive in-memory vector index."""

    def __init__(self, dimensions: int, code_bits: int, *, mode: str = 'fast', metric: str = 'ip', allocation_power: float | None = None, max_scan_bits: int = 0, fine_tiers: bool = True, max_tier_bits: int = 12, scale_search_stride: int = 1, manifolds: int = 0) -> None:
        """
        metric is 'ip', 'cosine' or 'l2' (scores are -squared distances); allocation_power overrides the
        variance power bit allocation uses (default: 1.5 for ip/cosine, 0.5 for ip on rows of varying norm, 1 for
        l2). The 0.5 default assumes queries unlike the rows (asymmetric retrieval); pass 1.5 if they follow the
        rows. Wide tiers use a prefix of up to four bits per coordinate and exact candidate rescoring.
        fine_tiers enables training with up to max_tier_bits (at most 12) in fast mode.
        scale_search_stride > 1 is a fast build: each row's scale search reads every stride-th rank of each tier
        (4: 1.7x faster encode-heavy builds for about -0.15 to -0.4 pt recall@10; not saved with the index).
        """

    def __len__(self) -> int: ...

    @property
    def dimensions(self) -> int: ...

    @property
    def fast_prefix_bits(self) -> int: ...

    @property
    def code_bits(self) -> int:
        """
        Requested code bits per vector before training; the trained model's realised bits after.
        """

    @property
    def mode(self) -> str: ...

    @property
    def metric(self) -> str: ...

    @property
    def manifolds(self) -> int: ...

    @property
    def storage_bytes(self) -> int:
        """
        Allocated vector-data bytes, excluding shared models and query scratch.
        """

    @property
    def bytes_per_vector(self) -> int: ...

    @property
    def uses_scalar_fast_scan(self) -> bool: ...

    def add(self, rows: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)]) -> None:
        """
        Adds float32 rows under the ids after the largest one ever used; the first ones train the codec.
        """

    def compact(self) -> None:
        """
        Frees the storage of deleted rows. Remaining rows keep their ids and scores.
        """

    def search(self, queries: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)], k: int = 10, *, allowlist: object | None = None) -> tuple:
        """
        (scores, uint64 ids) of the best min(k, len(index)) rows, or min(k, allowed ids) with an allowlist: uint64
        ids or a prepare_filter() result. An unknown id raises KeyError, an empty list ValueError.
        """

    def build_fast_scan(self) -> None:
        """
        Build the optional approximate full-scan cache; unsupported CPUs retain exact fallback.
        """

    @property
    def has_fast_scan(self) -> bool: ...

    def search_fast(self, queries: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)], k: int = 10, *, allowlist: object | None = None) -> tuple:
        """
        Approximate full scan; falls back to exact search when the cache is absent.
        """

    def set_query_decoder(self, basis: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], centroids: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], corr_dirs: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], scale: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)], offset: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)]) -> None:
        """
        Optional ranking-trained query projection (basis d x m, centroids and corr_dirs centroids x d,
        scale and offset length m). Stored codes, lists and tier rows stay unchanged; clear_query_decoder()
        restores the original projection. Not saved with the index. Helps at low bit budgets only.
        """

    def clear_query_decoder(self) -> None: ...

    def save(self, path: str) -> None: ...

    @staticmethod
    def load(path: str) -> TieredQIndex: ...

    def add_with_ids(self, vectors: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> None:
        """
        Adds rows under uint64 ids. An id that is in the index or repeated raises ValueError and nothing is added.
        """

    @overload
    def contains(self, id: int) -> bool: ...

    @overload
    def contains(self, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> NDArray[numpy.bool_]:
        """
        Whether each id is in the index (a bool, or a bool array for an id array).
        """

    def __contains__(self, id: int) -> bool: ...

    @overload
    def remove(self, id: int) -> bool: ...

    @overload
    def remove(self, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> int:
        """
        Deletes one id (returns whether it was there) or an id array (returns how many were). No search returns
        deleted rows; their storage stays until compact().
        """

    def prepare_filter(self, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> TieredQFilter:
        """
        An allow list for search(allowlist=) that several searches can share until the index changes.
        """

class TieredQCoarseTraining:
    """
    Coarse list training of IVF builds: Lloyd iterations, restricted assignment (assignment_supers > 0: each row's
    nearest list among the members of its assignment_probes nearest supers) and the sample rows per list that
    build() trains on; emeans_epochs > 0 trains by e-means for that many passes instead of Lloyd iterations,
    streaming its batches (no sample in RAM), its batch assignment probing emeans_probes supers (0: assignment_probes).
    assignment_bound_dimensions > 0 prunes restricted assignment by an exact lower bound on that many principal
    directions (same labels up to near-ties). The defaults are exact Lloyd; indexes use automatic(lists) (e-means) unless given one; lloyd(lists) is the Lloyd recipe.
    """

    def __init__(self, *, iterations: int = 20, assignment_supers: int = 0, assignment_probes: int = 16, sample_rows_per_list: int = 64, emeans_epochs: float = 0.0, emeans_probes: int = 0, assignment_bound_dimensions: int = 0) -> None: ...

    @property
    def iterations(self) -> int: ...

    @iterations.setter
    def iterations(self, arg: int, /) -> None: ...

    @property
    def assignment_supers(self) -> int: ...

    @assignment_supers.setter
    def assignment_supers(self, arg: int, /) -> None: ...

    @property
    def assignment_probes(self) -> int: ...

    @assignment_probes.setter
    def assignment_probes(self, arg: int, /) -> None: ...

    @property
    def sample_rows_per_list(self) -> int: ...

    @sample_rows_per_list.setter
    def sample_rows_per_list(self, arg: int, /) -> None: ...

    @property
    def emeans_epochs(self) -> float: ...

    @emeans_epochs.setter
    def emeans_epochs(self, arg: float, /) -> None: ...

    @property
    def emeans_probes(self) -> int: ...

    @emeans_probes.setter
    def emeans_probes(self, arg: int, /) -> None: ...

    @property
    def assignment_bound_dimensions(self) -> int: ...

    @assignment_bound_dimensions.setter
    def assignment_bound_dimensions(self, arg: int, /) -> None: ...

    @staticmethod
    def automatic(lists: int) -> TieredQCoarseTraining:
        """
        The training an index with this many lists uses by default: e-means, restricted from fast_lists lists on.
        """

    @staticmethod
    def lloyd(lists: int) -> TieredQCoarseTraining:
        """
        The Lloyd recipe automatic() replaced (#45): fast from fast_lists lists on, else exact.
        """

    fast_lists: Final[int] = ...
    """(arg: object, /) -> int"""

    bounded_lists: Final[int] = ...
    """(arg: object, /) -> int"""

    def __eq__(self, arg: TieredQCoarseTraining, /) -> bool: ...

    def __repr__(self) -> str: ...

class TieredQRouterConfig:
    """
    Two-level compressed coarse router settings (see the C++ notes); indexes with at least automatic_lists lists
    build it at these defaults unless router=False.
    """

    def __init__(self, *, lists_per_super: int = 128, bits_per_dimension: float = 2.0, rerank: int = 64, expansion: float = 64.0, min_super_probes: int = 32, seed: int = 0) -> None: ...

    @property
    def lists_per_super(self) -> int: ...

    @lists_per_super.setter
    def lists_per_super(self, arg: int, /) -> None: ...

    @property
    def bits_per_dimension(self) -> float: ...

    @bits_per_dimension.setter
    def bits_per_dimension(self, arg: float, /) -> None: ...

    @property
    def rerank(self) -> int: ...

    @rerank.setter
    def rerank(self, arg: int, /) -> None: ...

    @property
    def expansion(self) -> float: ...

    @expansion.setter
    def expansion(self, arg: float, /) -> None: ...

    @property
    def min_super_probes(self) -> int: ...

    @min_super_probes.setter
    def min_super_probes(self, arg: int, /) -> None: ...

    @property
    def seed(self) -> int: ...

    @seed.setter
    def seed(self, arg: int, /) -> None: ...

    automatic_lists: Final[int] = ...
    """(arg: object, /) -> int"""

class TieredQPruning:
    """
    Range-checkpoint pruning of IVF list scans (nibble scans: AVX-512, AVX2, NEON).
    confidence 0 is exact; a positive confidence bounds the suffix score at that many standard deviations:
    approximate and faster. prefix_tiers 0 (default) sizes the prefix automatically.
    """

    def __init__(self, confidence: float = 0.0, prefix_tiers: int = 0) -> None: ...

    @property
    def confidence(self) -> float: ...

    @confidence.setter
    def confidence(self, arg: float, /) -> None: ...

    @property
    def prefix_tiers(self) -> int: ...

    @prefix_tiers.setter
    def prefix_tiers(self, arg: int, /) -> None: ...

class TieredQIVFIndex:
    """
    Inverted-file vector index with its codes in RAM, or a prefix in RAM and the rest in a tier on SSD.
    """

    def __init__(self, dimensions: int, code_bits: int, *, lists: int | None = None, metric: str = 'ip', fine_tiers: bool | None = None, max_scan_bits: int = 0, coarse_training: TieredQCoarseTraining | None = None, router: object | None = None, seed: int = 0, scale_search_stride: int = 1, manifolds: int = 0, prefix_bits: int | None = None, tier: str = 'inline', tier_rows: str = 'suffix', max_tier_bits: int = 12) -> None:
        """
        lists None (default) picks the count from the first build's rows (2K at 1M rows, 64K at 8.84M; one
        list per codec centroid below about 143K rows); lists 0 makes one list per codec centroid at no extra
        storage; otherwise a coarse quantizer with that many lists is trained, by default as TieredQCoarseTraining.automatic(lists) (fast from 8,192 lists),
        and from TieredQRouterConfig.automatic_lists lists on with the two-level router: coarse_training and
        router (True, False or a TieredQRouterConfig) override them. metric is 'ip', 'cosine' or 'l2' (scores
        are -squared distances). Tiers wider than 4 bits per coordinate automatically split into a nibble
        prefix of up to 4 bits and a fine suffix for exact second-pass candidate rescoring. fine_tiers
        trains codes up to max_tier_bits (12) wide (None: only for external tiers). max_scan_bits caps scan width (0: automatic).
        train_lists, set_lists and set_coarse_training before the first build need an explicit lists. seed
        seeds the list sample and training (the partition alone moves recall@10 by up to 0.0045 at 8.84M).
        scale_search_stride > 1 is a fast build: each row's scale search reads every stride-th rank of each tier
        (4: 1.7x faster encode-heavy builds for about -0.15 to -0.4 pt recall@10; not saved with the index). See TieredQIndex.
        prefix_bits scans about that many leading bits of each code and rescores search()'s candidates with all of
        them (None: automatic). tier 'external' keeps only that prefix (None: 1 bit per dimension) in RAM; the rest
        is a tier of rows that build(tier_path=), write_tier() or encode_tier() produce and attach_tier() serves
        from RAM or SSD. tier_rows 'suffix' stores the bits past the prefix, 'prefix_and_suffix' whole codes.
        """

    def __len__(self) -> int: ...

    @property
    def dimensions(self) -> int: ...

    @property
    def code_bits(self) -> int: ...

    @property
    def metric(self) -> str: ...

    @property
    def manifolds(self) -> int: ...

    @property
    def lists(self) -> int | None: ...

    @property
    def storage_bytes(self) -> int:
        """
        Fast representation, codec, coarse centroids, router, list offsets and the id map.
        """

    def train_lists(self, sample: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)]) -> None:
        """
        Trains the codec (if untrained) and the coarse lists on sample, so later builds keep this partition.
        """

    def set_lists(self, centroids: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)]) -> None:
        """
        Fixes the coarse lists to given centroids (lists x dimensions float32; input space, normalized for cosine),
        e.g. a partition trained elsewhere; build() then only assigns rows.
        """

    def build(self, rows: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None = None, *, codes: Annotated[NDArray[numpy.int8], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None = None, scales: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None, offsets: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None, loader: Callable | None = None, count: int | None = None, tier_path: str | os.PathLike | None = None, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None) -> None:
        """
        Replaces the content with rows (float32, rows x dimensions), an SQ8 store (codes= int8 rows x dimensions,
        e.g. a numpy memmap, with float32 scales= and offsets= per dimension: vector = codes * scales + offsets,
        decoded a chunk at a time) or loader=(ids -> float32 rows) with count=; all three build the same index.
        The first training (here or in train_lists) also trains the codec. tier_path writes an external tier for
        attach_tier(path) in the same pass; building detaches the current tier and exact rows. ids (uint64, one per
        row) name the rows in search results; by default they are the row numbers.
        """

    def search(self, queries: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)], k: int = 10, *, nprobe: int, candidates: int | None = None, pruning: TieredQPruning | None = None, routing: str = 'auto', super_probes: int = 0, allowlist: object | None = None) -> tuple:
        """
        candidates (>= k): rows a split code's prefix scan passes to rescoring; None is automatic, for an external
        tier 40 or 2k beyond k = 20.
        (scores, ids) of the best min(k, len(index)) rows, or min(k, allowed ids) with an allowlist: uint64 ids or a
        prepare_filter() result. An unknown id raises KeyError, an empty list ValueError. Scans the nearest nprobe
        lists, and more for queries whose lists hold too few rows, so every slot is filled.
        routing 'auto' ranks lists through the router when one is built and exactly otherwise; 'router' and
        'exact' force either; super_probes > 0 overrides the router's probed supers.
        """

    def set_coarse_training(self, *, iterations: int = 20, assignment_supers: int = 0, assignment_probes: int = 16, sample_rows_per_list: int = 64, emeans_epochs: float = 0.0, emeans_probes: int = 0, assignment_bound_dimensions: int = 0) -> None:
        """
        Lloyd iterations (or e-means epochs when emeans_epochs > 0) of list training, restricted assignment
        (assignment_supers > 0: each row's nearest
        list among the members of its assignment_probes nearest supers) and build()'s list-training sample for
        later train_lists() and build(); overrides the automatic training (see coarse_training).
        """

    @property
    def build_stats(self) -> dict:
        """
        Wall seconds of the last build: train_s (list training), assign_s, encode_s, router_s.
        """

    @property
    def coarse_training(self) -> TieredQCoarseTraining:
        """
        The list training later builds use: the one set, else TieredQCoarseTraining.automatic(lists).
        """

    def build_router(self, *, lists_per_super: int = 128, bits_per_dimension: float = 2.0, rerank: int = 64, expansion: float = 64.0, min_super_probes: int = 32, seed: int = 0) -> None:
        """
        Builds the two-level compressed coarse router (coarse lists only) for searches over many
        lists; rebuilt by every later build() and saved with the index.
        """

    def remove_router(self) -> None:
        """
        Drops the router (also the automatic one): searches rank every list exactly, later builds add none.
        """

    def set_query_decoder(self, basis: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], centroids: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], corr_dirs: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], scale: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)], offset: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)]) -> None:
        """
        Optional ranking-trained query projection (basis d x m, centroids and corr_dirs centroids x d,
        scale and offset length m). Stored codes, lists and tier rows stay unchanged; clear_query_decoder()
        restores the original projection. Not saved with the index. Helps at low bit budgets only.
        """

    def clear_query_decoder(self) -> None: ...

    @property
    def has_router(self) -> bool: ...

    def probe_lists(self, query: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)], *, nprobe: int, routing: str = 'auto', super_probes: int = 0) -> NDArray[numpy.uint32]:
        """
        The nprobe lists a search of query scans, nearest first (empty lists skipped).
        """

    def list_assignment(self) -> NDArray[numpy.uint32]:
        """The list of every input row, in row order."""

    def save(self, path: str | os.PathLike) -> None: ...

    @staticmethod
    def load(path: str | os.PathLike, *, tier_path: str | os.PathLike | None = None) -> TieredQIVFIndex:
        """
        An external tier that was attached from a file is attached again: tier_path, or else a file of its name
        next to path or where it was. Without such a file the index loads without its tier; a file written for
        another index or build raises RuntimeError.
        """

    @property
    def tier(self) -> str: ...

    @property
    def prefix_bits(self) -> int:
        """Code bits the scan reads."""

    @property
    def max_refinement_bits(self) -> int:
        """Widest code of one coordinate, prefix plus suffix."""

    @property
    def tier_rows(self) -> str: ...

    @property
    def tier_bytes_per_vector(self) -> int: ...

    @property
    def tier_path(self) -> str | None:
        """
        File of the attached tier, or the one load() did not find; None for tiers in RAM.
        """

    @property
    def has_tier(self) -> bool: ...

    def encode_tier(self, rows: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], first: int = 0) -> NDArray[numpy.uint8]:
        """
        Tier rows (uint8, rows x tier_bytes_per_vector) of the vectors with ids first.., as given to build();
        encode a large set in chunks.
        """

    def write_tier(self, path: str | os.PathLike, rows: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None = None, *, codes: Annotated[NDArray[numpy.int8], dict(shape=(None, None), order='C', device='cpu', writable=False)] | None = None, scales: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None, offsets: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None, loader: Callable | None = None) -> None:
        """
        Encodes every vector given to build() (the same rows, SQ8 store or loader) into a row file for
        attach_tier(path), a chunk at a time.
        """

    @overload
    def attach_tier(self, rows: Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)], order: str = 'input') -> None:
        """
        Copies tier rows into RAM. Use 'input' for encode_tier() output or 'stored' for IVF document order.
        """

    @overload
    def attach_tier(self, path: str | os.PathLike, *, reads: str = 'cached', queue_depth: int | None = None, order: str = 'stored') -> None:
        """
        Use 'stored' for write_tier() files or 'input' for files in input ID order. reads 'direct' bypasses the page cache; queue_depth > 1 keeps
        that many reads in flight per query (io_uring builds), which SSDs need for throughput (default: 32 for
        direct reads, 1 for cached ones). A tier file written for another index, build or order raises RuntimeError.
        """

    @overload
    def attach_exact(self, codes: Annotated[NDArray[numpy.int8], dict(shape=(None, None), order='C', device='cpu', writable=False)], scales: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], offsets: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], *, finals: int) -> None:
        """
        Final exact stage from an SQ8 store in RAM (int8 codes, rows x dimensions, in id order; vector =
        codes * scales + offsets): each search rescores the tier's best max(k, finals) candidates exactly.
        """

    @overload
    def attach_exact(self, path: str | os.PathLike, scales: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], offsets: Annotated[NDArray[numpy.float32], dict(shape=(None,), order='C', device='cpu', writable=False)], *, finals: int, reads: str = 'cached', queue_depth: int = 1) -> None:
        """
        Final exact stage from a write_sq8_rows() file, e.g. on SSD with reads='direct' and queue_depth=32, so
        only the IVF and the tier stay in RAM.
        """

    def detach_exact(self) -> None: ...

    @property
    def has_exact(self) -> bool: ...

    @property
    def finals(self) -> int: ...

    @staticmethod
    def write_sq8_rows(path: str | os.PathLike, codes: Annotated[NDArray[numpy.int8], dict(shape=(None, None), order='C', device='cpu', writable=False)]) -> None:
        """
        Writes int8 SQ8 codes (rows x dimensions, in id order) as a row file for attach_exact(path).
        """

    def candidates(self, queries: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)], k: int, *, nprobe: int, pruning: TieredQPruning | None = None) -> NDArray[numpy.uint32]:
        """
        First step of a search over an external tier: the ids of the IVF's top k by prefix score (padded with
        2**32 - 1), whose tier rows rescore() takes.
        """

    def rescore(self, queries: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)], ids: Annotated[NDArray[numpy.uint32], dict(order='C', device='cpu', writable=False)], tier_rows: Annotated[NDArray[numpy.uint8], dict(order='C', device='cpu', writable=False)], k: int = 10) -> tuple:
        """
        Second step: rescores candidates() ids with their tier rows (one encode_tier() row per id; rows of
        padded ids are ignored). Needs no attached tier.
        """

    def serialize(self) -> bytes:
        """
        The index as save() stores it; an external tier is attached separately after deserializing.
        """

    @staticmethod
    def deserialize(data: bytes) -> TieredQIVFIndex: ...

    def add_with_ids(self, vectors: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> None:
        """
        Adds rows under uint64 ids. An id that is in the index or repeated raises ValueError and nothing is added.
        """

    @overload
    def contains(self, id: int) -> bool: ...

    @overload
    def contains(self, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> NDArray[numpy.bool_]:
        """
        Whether each id is in the index (a bool, or a bool array for an id array).
        """

    def __contains__(self, id: int) -> bool: ...

    @overload
    def remove(self, id: int) -> bool: ...

    @overload
    def remove(self, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> int:
        """
        Deletes one id (returns whether it was there) or an id array (returns how many were). No search returns
        deleted rows; their storage stays until compact().
        """

    def prepare_filter(self, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> TieredQFilter:
        """
        An allow list for search(allowlist=) that several searches can share until the index changes.
        """

    def add(self, vectors: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)]) -> None:
        """
        Adds float32 rows under the ids after the largest one ever used. The first rows train and build the index.
        Rows added later are encoded with that codec and those lists; an external tier keeps their bytes in RAM.
        """

    def compact(self, tier_path: str | os.PathLike | None = None) -> None:
        """
        Drops deleted rows and packs added ones into their lists, for the RAM and speed of a fresh build. Ids and
        scores stay. An external tier moves into RAM, or with tier_path to that file, which is then attached.
        A saved index still needs its old tier file: compact to a new one, save, then delete the old file.
        """

class TieredQFilter:
    """
    An allow list prepared by prepare_filter(), reusable across searches until the index changes.
    """

    def __len__(self) -> int: ...

class IVFGraphIndex:
    """
    Two-level IVF in PCA space (L2): coarse lists ranked on the leading PCA dims, fine cells and member
    residual sketches scored from 4-bit bit-plane codes (2-bit MSB pass, exact 4-bit for survivors), the best
    candidates reranked from SQ8 (default), FP16, or TieredQ rows, plus an optional k-NN graph expansion.
    Normalize rows and queries for cosine. Scores are -squared distances from the final store (with
    final='tieredq' and final_metric='cosine'|'ip', scores are 2*sim - 2, equal to -|q - x|^2 on unit vectors).
    """

    @staticmethod
    def build(rows: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], *, coarse_lists: int | None = None, fine_per_coarse: int = 32, pca_dims: int | None = None, coarse_dims: int = 64, final: str = 'sq8', final_code_bits: int | None = None, final_metric: str = 'l2', graph_k: int = 24, gamma: float = 0.5, seed: int = 42, projections: str | None = None) -> IVFGraphIndex:
        """
        Builds over float32 rows (rows x dimensions); row i gets id i. coarse_lists None: the
        power of two nearest sqrt(rows). pca_dims None: min(256, dimensions rounded up to 64), at least
        128. final 'sq8' (dimensions bytes per row), 'fp16', or 'tieredq' (final_code_bits / 8 + 5 bytes
        per row; final_code_bits None defaults to 2 * dimensions; final_metric 'l2' | 'cosine' | 'ip').
        graph_k 0 skips the graph (several times faster builds, slower searches at equal recall).
        projections: how the build keeps the rows' PCA projections, 'fp32', 'fp16' (half the RAM) or
        'stream' (re-projected per stage, lowest RAM); fp16 and stream give a slightly different partition.
        None: 'stream' when dimensions <= 2 x pca_dims, else 'fp16'.
        """

    @staticmethod
    def deserialize(data: bytes) -> IVFGraphIndex:
        """Index from serialize() bytes (checksummed)."""

    def serialize(self) -> bytes: ...

    def save(self, path: str) -> None:
        """
        Writes the index in pieces and replaces path once it is complete and on disk.
        """

    @staticmethod
    def load(path: str) -> IVFGraphIndex: ...

    def add(self, rows: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)]) -> None:
        """
        Adds float32 rows under the ids after the largest one ever used. Every search scores all rows added since
        the build or the last compact(), so compact once they are more than a few percent.
        """

    def compact(self) -> None:
        """
        Drops deleted rows and moves added ones into the partition and the graph, without retraining or vectors.
        Rows keep their ids and scores.
        """

    def search_params(self, effort: float = 1.0) -> dict:
        """Search widths search() uses at this effort."""

    def search(self, queries: Annotated[NDArray[numpy.float32], dict(order='C', device='cpu', writable=False)], k: int = 10, *, allowlist: object | None = None, effort: float = 1.0, shortlist: int | None = None, fine_cells: int | None = None, rerank: int | None = None, refine: int | None = None, ef: int | None = None, kernel: str = 'automatic') -> tuple:
        """
        (scores, uint64 ids) of the min(k, len(index)) nearest rows per query (float32, 1-D or rows x dimensions),
        best first, or of the min(k, allowed ids) nearest with an allowlist: uint64 ids or a prepare_filter()
        result. An unknown id raises KeyError, an empty list ValueError. effort scales the default widths (1: about the prototype's
        balanced point); any width given explicitly overrides its effort value.
        """

    def __len__(self) -> int: ...

    @property
    def dimensions(self) -> int: ...

    @property
    def lists(self) -> int: ...

    @property
    def graph_k(self) -> int: ...

    @property
    def pca_dims(self) -> int: ...

    @property
    def final(self) -> str: ...

    @property
    def final_code_bits(self) -> int: ...

    @property
    def final_metric(self) -> str: ...

    @property
    def added_rows(self) -> int:
        """
        Rows added since the build or the last compact(), deleted ones included.
        """

    @property
    def clipped_rows(self) -> int:
        """
        Added 'sq8' rows with values so far outside the trained range that their scores suffer.
        """

    @property
    def storage_bytes(self) -> int: ...

    @property
    def build_stats(self) -> dict:
        """Wall seconds per build stage (zeros once deserialized)."""

    def add_with_ids(self, vectors: Annotated[NDArray[numpy.float32], dict(shape=(None, None), order='C', device='cpu', writable=False)], ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> None:
        """
        Adds rows under uint64 ids. An id that is in the index or repeated raises ValueError and nothing is added.
        """

    @overload
    def contains(self, id: int) -> bool: ...

    @overload
    def contains(self, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> NDArray[numpy.bool_]:
        """
        Whether each id is in the index (a bool, or a bool array for an id array).
        """

    def __contains__(self, id: int) -> bool: ...

    @overload
    def remove(self, id: int) -> bool: ...

    @overload
    def remove(self, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> int:
        """
        Deletes one id (returns whether it was there) or an id array (returns how many were). No search returns
        deleted rows; their storage stays until compact().
        """

    def prepare_filter(self, ids: Annotated[NDArray[numpy.uint64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> TieredQFilter:
        """
        An allow list for search(allowlist=) that several searches can share until the index changes.
        """
