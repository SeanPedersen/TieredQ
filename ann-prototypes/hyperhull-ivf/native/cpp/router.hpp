// Combined hull router search: coarse centroids → 4-bit fine hull → 4-bit member sketch → exact rerank.
//
// All arrays are owned by the caller (Python) and viewed read-only. Vectors are stored coarse-major,
// fine-minor, so every fine cell is a contiguous row range [fine_offsets[f], fine_offsets[f+1]).
// The query is projected once into the PCA space (pca_dims); coarse centroids use its first
// coarse_dims coordinates, fine centroids its first fine_dims, member sketches all pca_dims.
// Scores drop query-only constants (they do not change any ranking):
//   fine   f : fine_bias[f]   - 2·<z_q, ẑ_f>                         (fine_bias   = ||ẑ_f||²)
//   sketch x : sketch_bias[x] - 2·<z_q, ẑ_x> - 2γ·o_q·sketch_resid[x]  (sketch_bias = ||ẑ_x||² + o_x²)
// where <z_q, ẑ> = Σ z_q·lo + Σ (z_q·step)·code is computed with int8 query weights.
// Fine cells may be ranked on only their first fine_used_dims. The member sketch can run in two passes:
// pass 1 streams the first prefix_dims of every member of the selected fine cells (the unseen sketch
// dims are folded into the residual, o_P² = o² + ||ẑ_suffix||²), pass 2 completes the score of the best
// `refine` candidates from a separate suffix store, and the best `rerank` of those are scored exactly.
//
// Batches are routed in blocks of kQueryBlock queries: projection and coarse scores are small GEMMs
// (each basis strip / centroid block is loaded once per block); the remaining stages run per query.
#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace tq { class TieredQ; class TieredQFastBlocks; class TieredQRefinement; }

namespace hh {

// Cache-line aligned storage for code rows (a 64-byte row is then exactly one line).
template <class T, size_t Align = 64>
struct AlignedAllocator {
    using value_type = T;
    template <class U>
    struct rebind {
        using other = AlignedAllocator<U, Align>;
    };
    AlignedAllocator() = default;
    template <class U>
    AlignedAllocator(const AlignedAllocator<U, Align>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{Align})); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t{Align}); }
    bool operator==(const AlignedAllocator&) const { return true; }
};
using AlignedBytes = std::vector<uint8_t, AlignedAllocator<uint8_t>>;

struct IndexView {
    size_t n_vectors, dim, pca_dims, coarse_dims, fine_dims, sketch_bits, n_coarse, fine_per_coarse;
    const float* mean;         // (dim)
    const float* proj;         // (pca_dims, dim)
    const float* proj_offset;  // (pca_dims) = proj · mean
    const float* coarse_z;     // (n_coarse, coarse_dims)
    const uint8_t* fine_codes;  // (n_coarse·m, fine_dims/2)
    const float *fine_lo, *fine_step, *fine_bias;
    const uint8_t* sketch_codes;  // (n_vectors, pca_dims·sketch_bits/8), sketch_bits ∈ {2, 4}
    const float *sketch_lo, *sketch_step, *sketch_bias, *sketch_resid;
    const float* vectors;  // (n_vectors, dim) fp32, or nullptr when vectors_f16 is provided
    const int64_t* ids;    // (n_vectors) original ids
    const int64_t* coarse_offsets;  // (n_coarse + 1)
    const int64_t* fine_offsets;    // (n_coarse·m + 1)
    float gamma;
    size_t prefix_dims = 0;     // pass-1 sketch dims (0 = all pca_dims, single pass); multiple of 64
    size_t fine_used_dims = 0;  // fine centroid dims used for ranking (0 = all fine_dims); multiple of 64
    const uint16_t* vectors_f16 = nullptr;  // optional (n_vectors, dim) fp16 rerank store (half RAM & bandwidth)
    // Optional TieredQ mixed-bit shapes (each multiple of 32 dims; bytes = n4/2 + n2/4 + n1/8):
    // When sketch_n4+sketch_n2+sketch_n1 > 0, each vector is stored in one 64 B cache-line record
    // [up to 56 B TieredQ codes | float bias | float resid] (single-pass, zero suffix / zero aux stream).
    size_t fine_n4 = 0, fine_n2 = 0, fine_n1 = 0;
    size_t sketch_n4 = 0, sketch_n2 = 0, sketch_n1 = 0;
    bool residual_sketch = false;          // sketch encodes z - ĉ_f; adds fine_score[pos] at query time
    const float* fine_rank_bias = nullptr; // optional ||ĉ_f||² + β·r² for fine-cell ranking (falls back to fine_bias)
    // Bit-plane nested TieredQ mode: splits 4-bit clipped PCA codes (fine & sketch) into 32 B 2-bit MSB
    // prefix (dims 0..127, scanned with U2Weights128 at half bandwidth) + 96 B suffix (2-bit LSBs of 0..127
    // + 4-bit dims 128..255) to recover exact 4-bit PCA-256 scores in pass 2 & expand.
    bool bitplane = false;
};

struct SearchParams {
    size_t k, shortlist, fine_cells, rerank;
    size_t refine = 0;  // pass-1 survivors that get the full sketch score (needs prefix_dims < pca_dims)
    size_t gap = 0;     // merge selected fine cells at most this many records apart into one read
    // neighbour-graph expansion (needs a graph): `hops` rounds; each takes the `expand_from` best exactly
    // scored vectors, sketch-scores their first `expand_k` graph neighbours not seen yet and scores the
    // best `expand_exact` of those exactly
    size_t hops = 0, expand_from = 0, expand_k = 0, expand_exact = 0;
    bool rows = false;  // report vector rows instead of original ids (graph build)
    // TieredQ refinement (when attached): the best tq_refine fast-scored candidates are rescored with prefix + suffix
    // codes and only they compete for the top k; 0 keeps the fast scores
    size_t tq_refine = 0;
};

enum Stage { kProject, kCoarse, kFine, kSketch, kRefine, kRerank, kExpand, kStages };

struct QueryStats {
    uint32_t sketched, reranked, expanded;  // expanded: graph neighbours sketch-scored
    uint32_t stage_ns[kStages];  // project/coarse are the query's share of its routing block
};

struct Scratch;

class Router {
   public:
#ifndef HH_QUERY_BLOCK
#define HH_QUERY_BLOCK 64
#endif
    static constexpr size_t kQueryBlock = HH_QUERY_BLOCK;

    explicit Router(const IndexView& index);
    void search_batch(const float* queries, size_t n_queries, const SearchParams& params, size_t n_threads,
                      float* out_dist, int64_t* out_ids, QueryStats* stats) const;
    // k-NN graph over the vectors (row space, self excluded), found by searching every vector with `params`
    // (expanded by the current graph when params.hops > 0)
    // reverse_edges: also offer r to every c that r found (with the same distance) before keeping the best k
    void build_graph(size_t k, const SearchParams& params, size_t n_threads, bool reverse_edges = false);
    // Same as build_graph, but reuses pre-projected z (n_vectors × pca_dims) and resid_q (n_vectors)
    // to skip the expensive 1536 -> pca_dims projection for every database vector.
    void build_graph_from_z(size_t k, const SearchParams& params, const float* z, const float* resid_q,
                            size_t n_threads, bool reverse_edges = false);
    // Exact rerank of precomputed candidates (n_vectors × n_candidates stored rows, padded with UINT32_MAX; e.g.
    // from cell_graph_candidates), keep the best k per row, then the same reverse-edge merge as build_graph.
    void build_graph_from_candidates(size_t k, const uint32_t* candidates, size_t n_candidates, size_t n_threads,
                                     bool reverse_edges = true);
    // one NN-descent round: candidates = current neighbours + the first `fanout` neighbours of the first
    // `fanout` neighbours; every candidate gets its exact distance and the best graph_k remain
    void refine_graph(size_t fanout, size_t n_threads);
    // adopt an external graph: n_vectors × k neighbour rows
    void set_graph(const uint32_t* neighbours, size_t k);
    // Final scoring (rerank + graph expansion) from TieredQ codes (n_vectors × bytes_per_vector, stored row order)
    // instead of the fp32/fp16 vectors; nullptr restores exact scoring. Both are borrowed (the caller keeps them).
    // Candidates are scored with the fast-scan kernels of `blocks` (codec's format), written into a scratch block.
    void set_tieredq(const tq::TieredQ* codec, const tq::TieredQFastBlocks* blocks, const uint8_t* codes,
                     size_t bytes_per_vector);
    // Suffix codes (n_vectors × suffix_bytes, stored row order) of `refinement`, whose prefix is the set_tieredq codec;
    // borrowed, nullptr detaches. Scores SearchParams::tq_refine candidates per query.
    void set_refinement(const tq::TieredQRefinement* refinement, const uint8_t* suffix_rows, size_t suffix_bytes);
    // Final scoring from SQ8 codes instead (n_vectors × dim uint8, stored row order; value = lo + step * code per
    // dimension); borrowed, nullptr restores exact scoring. Ignored while TieredQ codes are set.
    void set_sq8(const uint8_t* codes, const float* lo, const float* step);
    // TieredQ as stage 1 (nested IVF style): `block` holds the set_tieredq codec's codes of every row packed in sketch
    // record order (TieredQFastBlocks::pack of n_vectors rows), suffix_rows the set_refinement suffix in record order.
    // Searches then scan the selected fine cells' record ranges in place and skip the sketches and graph; borrowed,
    // nullptr detaches.
    void set_tieredq_stage1(const uint8_t* block, const uint8_t* suffix_rows);
    // Sketch record → vector row (records are grouped by fine cell).
    const std::vector<uint32_t>& record_rows() const { return record_row_; }
    size_t graph_k() const { return graph_k_; }
    const std::vector<uint32_t>& graph() const { return graph_; }

   private:
    void search_range(const float* queries, size_t n_queries, const SearchParams& params, float* out_dist,
                      int64_t* out_ids, QueryStats* stats) const;
    void route_block(const float* queries, size_t count, Scratch& s, QueryStats* stats) const;
    void route_block_z(const float* z_block, const float* resid_block, size_t count, Scratch& s, QueryStats* stats) const;
    void build_graph_impl(size_t k, const SearchParams& params, const float* z, const float* resid_q,
                          size_t n_threads, bool reverse_edges);
    // graph_ = best k of each row's found edges (n_vectors × found_k; empty slots or self are skipped)
    // [+ reverse edges], deterministic and thread-count invariant; consumes the candidate buffers
    void merge_graph(size_t k, std::vector<float> dist, std::vector<uint32_t> rows, size_t found_k, size_t n_threads,
                     bool reverse_edges);
    void build_layout();
    void finish_query(const float* q, size_t slot, const SearchParams& p, Scratch& s, float* out_dist,
                      int64_t* out_ids, QueryStats& stats) const;
    void expand(const float* q, const SearchParams& p, Scratch& s, float full_offset, float score_scale,
                float resid_weight, QueryStats& stats) const;
    // Final distances of `rows` appended to s.best: exact, or -TieredQ score (≈ squared L2) when a codec is set
    void append_final(const float* q, const uint32_t* rows, size_t count, Scratch& s) const;
    // Rescores the best p.tq_refine of s.best with the refinement codes and keeps only those
    void refine_final(const float* q, size_t slot, const SearchParams& p, Scratch& s) const;
    // Stage-1 TieredQ: scans the selected fine cells' records, refines the best p.tq_refine, writes the top k
    void finish_tieredq_stage1(const float* q, size_t slot, const SearchParams& p, Scratch& s, float* out_dist,
                               int64_t* out_ids, QueryStats& stats) const;

    const tq::TieredQ* tq_ = nullptr;
    const tq::TieredQFastBlocks* tq_blocks_ = nullptr;
    uint64_t tq_generation_ = 0;  // bumped per set_tieredq: thread scratch scanners of an older codec are rebuilt
    const uint8_t* tq_codes_ = nullptr;  // TieredQFastBlocks slot rows in stored order
    size_t tq_bytes_ = 0;
    const uint8_t* tq_stage1_block_ = nullptr;
    const uint8_t* tq_stage1_suffix_ = nullptr;
    const uint8_t* sq8_codes_ = nullptr;
    const float* sq8_lo_ = nullptr;
    const float* sq8_step_ = nullptr;
    const tq::TieredQRefinement* tq_refinement_ = nullptr;
    const uint8_t* tq_suffix_ = nullptr;
    size_t tq_suffix_bytes_ = 0;

    IndexView ix_;
    size_t fine_used_, fine_bytes_, fine_blocks_, sketch_bytes_, coarse_padded_;
    size_t prefix_dims_, prefix_bytes_, suffix_bytes_;
    bool tiered_fine_ = false, tiered_sketch_ = false, residual_sketch_ = false, bitplane_ = false;
    size_t fine_n4_ = 0, fine_n2_ = 0, fine_n1_ = 0;
    size_t sketch_n4_ = 0, sketch_n2_ = 0, sketch_n1_ = 0;
    // Search-friendly copies built once from the views (small vs. the vectors):
    std::vector<uint16_t> proj_strips_;  // projection basis as fp16, transposed in 16-output strips
    std::vector<float> coarse_blocked_;  // coarse centroids by slot, blocks of kCentroidBlock, dim-major inside a block
    std::vector<float> coarse_norm_;     // ||c||² by slot
    // Legacy sketch records (2-pass): pass-1 prefix codes, pass-2 suffix codes and kAuxFloats [bias, o_P, o]
    static constexpr size_t kAuxFloats = 3;
    AlignedBytes prefix_codes_, suffix_codes_;
    std::vector<float> record_aux_;
    // Bit-plane nested TieredQ storage (32 B 2-bit MSB pass-1 + 32 B LSB + suffix pass-2):
    static constexpr size_t kBpPrefixDims = 128;
    static constexpr size_t kBpPrefixBytes = 32;  // 128 dims × 2 bits
    size_t bp_fine_suff_bytes_ = 0, bp_sketch_suff_bytes_ = 0;
    AlignedBytes bp_fine_hi_, bp_fine_suff_;      // 32 B hi + (32 + (fine_dims-128)/2) B lo+suffix per fine cell
    std::vector<float> bp_fine_hi_bias_;          // ||ĉ_hi||² per fine pos (+inf for empty)
    AlignedBytes bp_sk_hi_, bp_sk_suff_;          // 32 B hi + (32 + (pca_dims-128)/2) B lo+suffix per record
    std::vector<float> bp_sk_p1_aux_;             // 2 floats/rec [bias_p1, o_p1]
    std::vector<float> bp_sk_full_aux_;           // 2 floats/rec [bias_full, o_full]
    // Single-pass 64 B inline-aux TieredQ records: [0..55: codes | 56..59: float bias | 60..63: float resid]
    static constexpr size_t kTieredRecordBytes = 64;
    static constexpr size_t kTieredAuxOffset = 56;
    AlignedBytes tiered_records_;
    std::vector<uint32_t> record_pos_;  // sketch record → fine layout position (for residual lookup in expand)
    // Layout: coarse cells are renumbered into slots and, inside each, fine cells into positions along
    // nearest-neighbour chains of their centroids, so cells selected together are read contiguously.
    // Search-side fine arrays are indexed by layout position pos = slot·m + k.
    std::vector<uint32_t> coarse_at_;           // slot → coarse id
    AlignedBytes fine_codes_;                   // fine_codes by layout position pos
    std::vector<float> fine_bias_;              // raw ||ĉ_f||² by pos (+inf for empty)
    std::vector<float> fine_rank_bias_;         // ||ĉ_f||² + β·r² by pos (+inf for empty)
    std::vector<uint32_t> fine_at_, fine_pos_;  // position → fine id, slot·m + i → position
    std::vector<int64_t> record_offsets_;       // position → first sketch record (n_fine + 1)
    std::vector<uint32_t> record_row_;          // sketch record → vector row
    std::vector<uint32_t> row_record_;          // vector row → sketch record
    std::vector<uint32_t> graph_;               // row → graph_k_ neighbour rows
    size_t graph_k_ = 0;
};

}  // namespace hh
