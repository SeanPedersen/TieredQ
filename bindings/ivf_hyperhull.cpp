// IVFHyperHullIndex: PCA-space two-level IVF searched through quantized cell and member sketches with an SQ8, FP16,
// or TieredQ final rerank and an optional k-NN graph. Immutable once built, so concurrent searches need no lock;
// native calls release the GIL.
#include "arrays.h"
#include "training.h"
#include <tieredq/ivf_hyperhull.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <optional>
#include <stdexcept>
#include <string>

namespace tieredq_python {
using namespace nb::literals;
using OptionalWidth = std::optional<uint32_t>;

namespace {
tq::IVFHyperHullFinal parse_final(const std::string& name) {
  if (name == "sq8") return tq::IVFHyperHullFinal::sq8;
  if (name == "fp16") return tq::IVFHyperHullFinal::fp16;
  if (name == "tieredq") return tq::IVFHyperHullFinal::tieredq;
  throw std::invalid_argument("final must be 'sq8', 'fp16' or 'tieredq'");
}
const char* final_name(tq::IVFHyperHullFinal stage) {
  if (stage == tq::IVFHyperHullFinal::fp16) return "fp16";
  if (stage == tq::IVFHyperHullFinal::tieredq) return "tieredq";
  return "sq8";
}
tq::IVFHyperHullProjections parse_projections(const std::string& name) {
  if (name == "fp32") return tq::IVFHyperHullProjections::fp32;
  if (name == "fp16") return tq::IVFHyperHullProjections::fp16;
  if (name == "stream") return tq::IVFHyperHullProjections::stream;
  throw std::invalid_argument("projections must be 'fp32', 'fp16' or 'stream'");
}
tq::TieredQKernel parse_kernel(const std::string& name) {
  if (name == "automatic") return tq::TieredQKernel::automatic;
  if (name == "scalar") return tq::TieredQKernel::scalar;
  if (name == "avx2") return tq::TieredQKernel::avx2;
  throw std::invalid_argument("kernel must be 'automatic', 'scalar' or 'avx2'");
}
nb::dict params_dict(const tq::IVFHyperHullSearch& p) {
  nb::dict out;
  out["shortlist"] = p.shortlist; out["fine_cells"] = p.fine_cells; out["rerank"] = p.rerank;
  out["refine"] = p.refine; out["hops"] = p.hops; out["expand_from"] = p.expand_from;
  out["expand_k"] = p.expand_k; out["expand_exact"] = p.expand_exact; out["ef"] = p.ef;
  return out;
}
}  // namespace

class PythonIVFHyperHullIndex {
 public:
  explicit PythonIVFHyperHullIndex(tq::IVFHyperHullIndex index) : index_(std::move(index)) {}

  static PythonIVFHyperHullIndex build(Matrix rows, std::optional<uint32_t> coarse_lists, uint32_t fine_per_coarse,
                                       std::optional<uint32_t> pca_dims, uint32_t coarse_dims,
                                       const std::string& final_stage, std::optional<uint32_t> final_code_bits,
                                       const std::string& final_metric, uint32_t graph_k, float gamma, uint64_t seed,
                                       const std::optional<std::string>& projections) {
    tq::IVFHyperHullConfig config;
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
    return PythonIVFHyperHullIndex(tq::IVFHyperHullIndex::build(config, rows.data(), rows.shape(0)));
  }
  static PythonIVFHyperHullIndex deserialize(nb::bytes data) {
    const auto* begin = static_cast<const uint8_t*>(data.data());
    std::vector<uint8_t> bytes(begin, begin + data.size());
    nb::gil_scoped_release release;
    return PythonIVFHyperHullIndex(tq::IVFHyperHullIndex::deserialize(bytes));
  }

  tq::IVFHyperHullSearch params(double effort, OptionalWidth shortlist, OptionalWidth fine_cells,
                                OptionalWidth rerank, OptionalWidth refine, OptionalWidth hops,
                                OptionalWidth expand_from, OptionalWidth expand_k, OptionalWidth expand_exact,
                                OptionalWidth ef, const std::string& kernel) const {
    auto p = index_.search_params(effort);
    p.shortlist = shortlist.value_or(p.shortlist);
    p.fine_cells = fine_cells.value_or(p.fine_cells);
    p.rerank = rerank.value_or(p.rerank);
    p.refine = refine.value_or(p.refine);
    p.hops = hops.value_or(p.hops);
    p.expand_from = expand_from.value_or(p.expand_from);
    p.expand_k = expand_k.value_or(p.expand_k);
    p.expand_exact = expand_exact.value_or(p.expand_exact);
    p.ef = ef.value_or(p.ef);
    p.kernel = parse_kernel(kernel);
    return p;
  }
  nb::tuple search(const FloatArray& queries, size_t k, const tq::IVFHyperHullSearch& params) const {
    const auto shape = query_rows(queries, index_.dimensions());
    auto result = empty_result(shape, k);
    {
      nb::gil_scoped_release release;
      index_.search(queries.data(), shape.rows, k, params, result.scores.data(), result.ids.data());
    }
    return result_tuple(std::move(result));
  }
  nb::bytes serialize() const {
    std::vector<uint8_t> bytes;
    {
      nb::gil_scoped_release release;
      bytes = index_.serialize();
    }
    return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  }
  nb::dict build_stats() const {
    const auto s = index_.build_stats();
    nb::dict out;
    out["pca_s"] = s.pca_s; out["project_s"] = s.project_s; out["coarse_s"] = s.coarse_s;
    out["fine_s"] = s.fine_s; out["encode_s"] = s.encode_s; out["graph_s"] = s.graph_s;
    return out;
  }
  const tq::IVFHyperHullIndex& index() const { return index_; }

 private:
  tq::IVFHyperHullIndex index_;
};

void bind_ivf_hyperhull(nb::module_& module) {
  const tq::IVFHyperHullConfig defaults;
  nb::class_<PythonIVFHyperHullIndex>(module, "IVFHyperHullIndex",
      "Two-level IVF in PCA space (L2): coarse lists ranked on the leading PCA dims, fine cells and member\n"
      "residual sketches scored from 4-bit bit-plane codes (2-bit MSB pass, exact 4-bit for survivors), the best\n"
      "candidates reranked from SQ8 (default), FP16, or TieredQ rows, plus an optional k-NN graph expansion.\n"
      "Normalize rows and queries for cosine. Scores are -squared distances from the final store (with\n"
      "final='tieredq' and final_metric='cosine'|'ip', scores are 2*sim - 2, equal to -|q - x|^2 on unit vectors).")
      .def_static("build", &PythonIVFHyperHullIndex::build, "rows"_a.noconvert(), nb::kw_only(),
                  "coarse_lists"_a = nb::none(), "fine_per_coarse"_a = defaults.fine_per_coarse,
                  "pca_dims"_a = nb::none(), "coarse_dims"_a = defaults.coarse_dims, "final"_a = "sq8",
                  "final_code_bits"_a = nb::none(), "final_metric"_a = "l2",
                  "graph_k"_a = defaults.graph_k, "gamma"_a = defaults.gamma, "seed"_a = defaults.seed,
                  "projections"_a = nb::none(),
                  "Builds over float32 rows (rows x dimensions); row i is answered as id i. coarse_lists None: the\n"
                  "power of two nearest sqrt(rows). pca_dims None: min(256, dimensions rounded up to 64), at least\n"
                  "128. final 'sq8' (dimensions bytes per row), 'fp16', or 'tieredq' (final_code_bits / 8 + 5 bytes\n"
                  "per row; final_code_bits None defaults to 2 * dimensions; final_metric 'l2' | 'cosine' | 'ip').\n"
                  "graph_k 0 skips the graph (several times faster builds, slower searches at equal recall).\n"
                  "projections: how the build keeps the rows' PCA projections, 'fp32', 'fp16' (half the RAM) or\n"
                  "'stream' (re-projected per stage, lowest RAM); fp16 and stream give a slightly different partition.\n"
                  "None: 'stream' when dimensions <= 2 x pca_dims, else 'fp16'.")
      .def_static("deserialize", &PythonIVFHyperHullIndex::deserialize, "data"_a,
                  "Index from serialize() bytes (checksummed).")
      .def("serialize", &PythonIVFHyperHullIndex::serialize)
      .def("search_params", [](const PythonIVFHyperHullIndex& self, double effort) {
        return params_dict(self.index().search_params(effort));
      }, "effort"_a = 1.0, "Search widths search() uses at this effort.")
      .def("search", [](const PythonIVFHyperHullIndex& self, const FloatArray& queries, size_t k, double effort,
                        OptionalWidth shortlist, OptionalWidth fine_cells, OptionalWidth rerank, OptionalWidth refine,
                        OptionalWidth hops, OptionalWidth expand_from, OptionalWidth expand_k,
                        OptionalWidth expand_exact, OptionalWidth ef, const std::string& kernel) {
        return self.search(queries, k, self.params(effort, shortlist, fine_cells, rerank, refine, hops, expand_from,
                                                   expand_k, expand_exact, ef, kernel));
      }, "queries"_a.noconvert(), "k"_a = 10, nb::kw_only(), "effort"_a = 1.0, "shortlist"_a = nb::none(),
         "fine_cells"_a = nb::none(), "rerank"_a = nb::none(), "refine"_a = nb::none(), "hops"_a = nb::none(),
         "expand_from"_a = nb::none(), "expand_k"_a = nb::none(), "expand_exact"_a = nb::none(), "ef"_a = nb::none(),
         "kernel"_a = "automatic",
         "(scores, ids) of the k nearest rows per query (float32, 1-D or rows x dimensions), best first; missing\n"
         "slots hold id 2**32-1 and score -inf. effort scales the default widths (1: about the prototype's\n"
         "balanced point); any width given explicitly overrides its effort value.")
      .def("__len__", [](const PythonIVFHyperHullIndex& self) { return self.index().size(); })
      .def_prop_ro("dimensions", [](const PythonIVFHyperHullIndex& self) { return self.index().dimensions(); })
      .def_prop_ro("lists", [](const PythonIVFHyperHullIndex& self) { return self.index().lists(); })
      .def_prop_ro("graph_k", [](const PythonIVFHyperHullIndex& self) { return self.index().graph_k(); })
      .def_prop_ro("pca_dims", [](const PythonIVFHyperHullIndex& self) { return self.index().config().pca_dims; })
      .def_prop_ro("final", [](const PythonIVFHyperHullIndex& self) { return final_name(self.index().config().final_stage); })
      .def_prop_ro("final_code_bits", [](const PythonIVFHyperHullIndex& self) { return self.index().config().final_code_bits; })
      .def_prop_ro("final_metric", [](const PythonIVFHyperHullIndex& self) { return metric_name(self.index().config().final_metric); })
      .def_prop_ro("storage_bytes", [](const PythonIVFHyperHullIndex& self) { return self.index().storage_bytes(); })
      .def_prop_ro("build_stats", &PythonIVFHyperHullIndex::build_stats,
                   "Wall seconds per build stage (zeros once deserialized).");
}
}  // namespace tieredq_python
