// IVFGraphIndex: PCA-space two-level IVF searched through quantized cell and member sketches with an SQ8, FP16,
// or TieredQ final rerank and an optional k-NN graph. Searches share a lock that changes take exclusively; native
// calls release the GIL.
#include "arrays.h"
#include "live_rows.h"
#include "training.h"
#include <tieredq/ivf_graph.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>

namespace tieredq_python {
using namespace nb::literals;
using OptionalWidth = std::optional<uint32_t>;

namespace {
tq::IVFGraphFinal parse_final(const std::string& name) {
  if (name == "sq8") return tq::IVFGraphFinal::sq8;
  if (name == "fp16") return tq::IVFGraphFinal::fp16;
  if (name == "tieredq") return tq::IVFGraphFinal::tieredq;
  throw std::invalid_argument("final must be 'sq8', 'fp16' or 'tieredq'");
}
const char* final_name(tq::IVFGraphFinal stage) {
  if (stage == tq::IVFGraphFinal::fp16) return "fp16";
  if (stage == tq::IVFGraphFinal::tieredq) return "tieredq";
  return "sq8";
}
tq::IVFGraphProjections parse_projections(const std::string& name) {
  if (name == "fp32") return tq::IVFGraphProjections::fp32;
  if (name == "fp16") return tq::IVFGraphProjections::fp16;
  if (name == "stream") return tq::IVFGraphProjections::stream;
  throw std::invalid_argument("projections must be 'fp32', 'fp16' or 'stream'");
}
tq::TieredQKernel parse_kernel(const std::string& name) {
  if (name == "automatic") return tq::TieredQKernel::automatic;
  if (name == "scalar") return tq::TieredQKernel::scalar;
  if (name == "avx2") return tq::TieredQKernel::avx2;
  if (name == "avx512") return tq::TieredQKernel::avx512;
  if (name == "neon") return tq::TieredQKernel::neon;
  throw std::invalid_argument("kernel must be 'automatic', 'scalar', 'avx2', 'avx512' or 'neon'");
}
nb::dict params_dict(const tq::IVFGraphSearch& p) {
  nb::dict out;
  out["shortlist"] = p.shortlist; out["fine_cells"] = p.fine_cells; out["rerank"] = p.rerank;
  out["refine"] = p.refine; out["ef"] = p.ef;
  return out;
}
}  // namespace

class PythonIVFGraphIndex {
 public:
  explicit PythonIVFGraphIndex(tq::IVFGraphIndex index) : index_(std::move(index)) {}

  static PythonIVFGraphIndex build(Matrix rows, std::optional<uint32_t> coarse_lists, uint32_t fine_per_coarse,
                                       std::optional<uint32_t> pca_dims, uint32_t coarse_dims,
                                       const std::string& final_stage, std::optional<uint32_t> final_code_bits,
                                       const std::string& final_metric, uint32_t graph_k, float gamma, uint64_t seed,
                                       const std::optional<std::string>& projections) {
    tq::IVFGraphConfig config;
    config.dimensions = uint32_t(rows.shape(1));
    config.coarse_lists = coarse_lists.value_or(0);
    config.fine_per_coarse = fine_per_coarse;
    config.pca_dims = pca_dims.value_or(0);
    config.coarse_dims = coarse_dims;
    config.final_stage = parse_final(final_stage);
    config.final_code_bits = final_code_bits.value_or(0);
    config.final_metric = parse_metric(final_metric);
    config.graph_k = graph_k;
    config.gamma = gamma;
    config.seed = seed;
    if (projections) config.projections = parse_projections(*projections);
    nb::gil_scoped_release release;
    return PythonIVFGraphIndex(tq::IVFGraphIndex::build(config, rows.data(), rows.shape(0)));
  }
  void add(const Matrix& rows, const std::optional<IdVector>& ids) {
    require_width(rows.shape(1), index_.dimensions());
    if (ids && ids->shape(0) != rows.shape(0)) throw std::invalid_argument("ids need one value per row");
    std::unique_lock lock(*mutex_);
    index_.add(rows.data(), rows.shape(0), ids ? ids->data() : nullptr);
  }
  void compact(const std::optional<Matrix>& rows, const std::optional<IdVector>& ids) {
    if (ids && (!rows || ids->shape(0) != rows->shape(0))) throw std::invalid_argument("ids need one value per row");
    if (rows) require_width(rows->shape(1), index_.dimensions());
    std::unique_lock lock(*mutex_);
    index_.compact(rows ? rows->data() : nullptr, ids ? ids->data() : nullptr, rows ? rows->shape(0) : 0);
  }
  template<class Read> auto read(Read action) const {
    std::shared_lock lock(*mutex_);
    return action(index_);
  }
  template<class Change> void change(Change action) {
    std::unique_lock lock(*mutex_);
    action(index_);
  }
  static PythonIVFGraphIndex deserialize(nb::bytes data) {
    const auto* begin = static_cast<const uint8_t*>(data.data());
    std::vector<uint8_t> bytes(begin, begin + data.size());
    nb::gil_scoped_release release;
    return PythonIVFGraphIndex(tq::IVFGraphIndex::deserialize(bytes));
  }

  tq::IVFGraphSearch params(double effort, OptionalWidth shortlist, OptionalWidth fine_cells,
                                OptionalWidth rerank, OptionalWidth refine,
                                OptionalWidth ef, const std::string& kernel) const {
    auto p = index_.search_params(effort);
    p.shortlist = shortlist.value_or(p.shortlist);
    p.fine_cells = fine_cells.value_or(p.fine_cells);
    p.rerank = rerank.value_or(p.rerank);
    p.refine = refine.value_or(p.refine);
    p.ef = ef.value_or(p.ef);
    p.kernel = parse_kernel(kernel);
    return p;
  }
  // params: the search widths, given the locked index.
  template<class Params> nb::tuple search(const FloatArray& queries, size_t k, const nb::object& allowlist,
                                          Params params) const {
    const AllowList allowed(allowlist);
    return with_key_errors([&] {
      const auto shape = query_rows(queries, index_.dimensions());
      IdResult result;
      {
        nb::gil_scoped_release release;
        std::shared_lock lock(*mutex_);
        std::optional<tq::TieredQFilter> own;
        const auto* filter = allowed.filter(index_, own);
        result = empty_result<uint64_t>(shape, index_.result_width(k, filter));
        index_.search(queries.data(), shape.rows, k, params(), result.scores.data(), result.ids.data(), filter);
      }
      return result_tuple(std::move(result));
    });
  }
  nb::bytes serialize() const {
    std::vector<uint8_t> bytes;
    {
      nb::gil_scoped_release release;
      std::shared_lock lock(*mutex_);
      bytes = index_.serialize();
    }
    return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  }
  nb::dict build_stats() const {
    const auto s = read([](const auto& i) { return i.build_stats(); });
    nb::dict out;
    out["pca_s"] = s.pca_s; out["project_s"] = s.project_s; out["coarse_s"] = s.coarse_s;
    out["fine_s"] = s.fine_s; out["encode_s"] = s.encode_s; out["graph_s"] = s.graph_s;
    return out;
  }

 private:
  tq::IVFGraphIndex index_;
  std::unique_ptr<std::shared_mutex> mutex_ = std::make_unique<std::shared_mutex>();
};

void bind_ivf_graph(nb::module_& module) {
  const tq::IVFGraphConfig defaults;
  nb::class_<PythonIVFGraphIndex> index(module, "IVFGraphIndex",
      "Two-level IVF in PCA space (L2): coarse lists ranked on the leading PCA dims, fine cells and member\n"
      "residual sketches scored from 4-bit bit-plane codes (2-bit MSB pass, exact 4-bit for survivors), the best\n"
      "candidates reranked from SQ8 (default), FP16, or TieredQ rows, plus an optional k-NN graph expansion.\n"
      "Normalize rows and queries for cosine. Scores are -squared distances from the final store (with\n"
      "final='tieredq' and final_metric='cosine'|'ip', scores are 2*sim - 2, equal to -|q - x|^2 on unit vectors).");
  index
      .def_static("build", &PythonIVFGraphIndex::build, "rows"_a.noconvert(), nb::kw_only(),
                  "coarse_lists"_a = nb::none(), "fine_per_coarse"_a = defaults.fine_per_coarse,
                  "pca_dims"_a = nb::none(), "coarse_dims"_a = defaults.coarse_dims, "final"_a = "sq8",
                  "final_code_bits"_a = nb::none(), "final_metric"_a = "l2",
                  "graph_k"_a = defaults.graph_k, "gamma"_a = defaults.gamma, "seed"_a = defaults.seed,
                  "projections"_a = nb::none(),
                  "Builds over float32 rows (rows x dimensions); row i gets id i. coarse_lists None: the\n"
                  "power of two nearest sqrt(rows). pca_dims None: min(256, dimensions rounded up to 64), at least\n"
                  "128. final 'sq8' (dimensions bytes per row), 'fp16', or 'tieredq' (final_code_bits / 8 + 5 bytes\n"
                  "per row; final_code_bits None defaults to 2 * dimensions; final_metric 'l2' | 'cosine' | 'ip').\n"
                  "graph_k 0 skips the graph (several times faster builds, slower searches at equal recall).\n"
                  "projections: how the build keeps the rows' PCA projections, 'fp32', 'fp16' (half the RAM) or\n"
                  "'stream' (re-projected per stage, lowest RAM); fp16 and stream give a slightly different partition.\n"
                  "None: 'stream' when dimensions <= 2 x pca_dims, else 'fp16'.")
      .def_static("deserialize", &PythonIVFGraphIndex::deserialize, "data"_a,
                  "Index from serialize() bytes (checksummed).")
      .def("serialize", &PythonIVFGraphIndex::serialize)
      .def("save", [](const PythonIVFGraphIndex& self, const std::string& path) {
        self.read([&](const auto& i) { i.save(path); });
      }, "path"_a, "Writes the index in pieces and replaces path once it is complete and on disk.",
         nb::call_guard<nb::gil_scoped_release>())
      .def_static("load", [](const std::string& path) { return PythonIVFGraphIndex(tq::IVFGraphIndex::load(path)); },
                  "path"_a, nb::call_guard<nb::gil_scoped_release>())
      .def("add", [](PythonIVFGraphIndex& self, const Matrix& rows) { self.add(rows, std::nullopt); },
           "rows"_a.noconvert(),
           "Adds float32 rows under the ids after the largest one ever used. Every search scores all rows added since\n"
           "the build or the last compact(), so compact once they are more than a few percent.",
           nb::call_guard<nb::gil_scoped_release>())
      .def("compact", &PythonIVFGraphIndex::compact, "vectors"_a.noconvert() = nb::none(), "ids"_a = nb::none(),
           "Rebuilds the index over its live rows, which keep their ids. Their final codes and so their scores stay; the\n"
           "partition and graph are built from the decoded codes. Given float32 vectors with their ids (None: row i has\n"
           "id i) that cover every live id, everything is trained and encoded anew. Below 256 live rows the trained\n"
           "model is kept.",
           nb::call_guard<nb::gil_scoped_release>())
      .def("search_params", [](const PythonIVFGraphIndex& self, double effort) {
        return params_dict(self.read([&](const auto& i) { return i.search_params(effort); }));
      }, "effort"_a = 1.0, "Search widths search() uses at this effort.")
      .def("search", [](const PythonIVFGraphIndex& self, const FloatArray& queries, size_t k,
                        const nb::object& allowlist, double effort,
                        OptionalWidth shortlist, OptionalWidth fine_cells, OptionalWidth rerank, OptionalWidth refine,
                        OptionalWidth ef, const std::string& kernel) {
        return self.search(queries, k, allowlist, [&] {
          return self.params(effort, shortlist, fine_cells, rerank, refine, ef, kernel);
        });
      }, "queries"_a.noconvert(), "k"_a = 10, nb::kw_only(), "allowlist"_a = nb::none(), "effort"_a = 1.0, "shortlist"_a = nb::none(),
         "fine_cells"_a = nb::none(), "rerank"_a = nb::none(), "refine"_a = nb::none(), "ef"_a = nb::none(),
         "kernel"_a = "automatic",
         "(scores, uint64 ids) of the min(k, len(index)) nearest rows per query (float32, 1-D or rows x dimensions),\n"
         "best first, or of the min(k, allowed ids) nearest with an allowlist: uint64 ids or a prepare_filter()\n"
         "result. An unknown id raises KeyError, an empty list ValueError. effort scales the default widths (1: about the prototype's\n"
         "balanced point); any width given explicitly overrides its effort value.")
      .def("__len__", [](const PythonIVFGraphIndex& self) { return self.read([](const auto& i) { return i.live_size(); }); })
      .def_prop_ro("dimensions", [](const PythonIVFGraphIndex& self) { return self.read([](const auto& i) { return i.dimensions(); }); })
      .def_prop_ro("lists", [](const PythonIVFGraphIndex& self) { return self.read([](const auto& i) { return i.lists(); }); })
      .def_prop_ro("graph_k", [](const PythonIVFGraphIndex& self) { return self.read([](const auto& i) { return i.graph_k(); }); })
      .def_prop_ro("pca_dims", [](const PythonIVFGraphIndex& self) { return self.read([](const auto& i) { return i.config().pca_dims; }); })
      .def_prop_ro("final", [](const PythonIVFGraphIndex& self) { return final_name(self.read([](const auto& i) { return i.config().final_stage; })); })
      .def_prop_ro("final_code_bits", [](const PythonIVFGraphIndex& self) { return self.read([](const auto& i) { return i.config().final_code_bits; }); })
      .def_prop_ro("final_metric", [](const PythonIVFGraphIndex& self) { return metric_name(self.read([](const auto& i) { return i.config().final_metric; })); })
      .def_prop_ro("added_rows", [](const PythonIVFGraphIndex& self) { return self.read([](const auto& i) { return i.added_rows(); }); },
                   "Rows added since the build or the last compact(), deleted ones included.")
      .def_prop_ro("clipped_rows", [](const PythonIVFGraphIndex& self) { return self.read([](const auto& i) { return i.clipped_rows(); }); },
                   "Added 'sq8' rows with values so far outside the trained range that their scores suffer.")
      .def_prop_ro("storage_bytes", [](const PythonIVFGraphIndex& self) { return self.read([](const auto& i) { return i.storage_bytes(); }); })
      .def_prop_ro("build_stats", &PythonIVFGraphIndex::build_stats,
                   "Wall seconds per build stage (zeros once deserialized).");
  bind_live_rows(index);
}
}  // namespace tieredq_python
