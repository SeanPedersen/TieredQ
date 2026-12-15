// Trained exhaustive index with turbovec-style ergonomics: construct with a
// budget, then add/search/save/load. The first non-empty add() trains the
// codec on that batch, or on a seeded sample of training_sample_rows of it
// read in place. Mutations and searches may run concurrently; the GIL is
// released for every native call.
#include "arrays.h"
#include "search.h"
#include "training.h"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>

namespace tieredq_python {
using namespace nb::literals;
namespace {
tq::TieredQIndexMode parse_index_mode(const std::string& mode) {
  if (mode=="fast") return tq::TieredQIndexMode::fast;
  if (mode=="full") return tq::TieredQIndexMode::full;
  throw std::invalid_argument("mode must be 'fast' or 'full'");
}
}  // namespace

class PythonIndex {
 public:
  PythonIndex(uint32_t dimensions, uint32_t code_bits, const std::string& mode, const std::string& metric,
              std::optional<double> allocation_power, bool exact_fast_scores, uint32_t max_scan_bits,
              bool fine_tiers, uint32_t max_tier_bits, uint32_t scale_search_stride, uint32_t manifolds)
      : config_(tq::TieredQConfig::target_code_bits(dimensions, code_bits)), mode_(parse_index_mode(mode)) {
    // Full-target training keeps Lloyd-Max books, whose fast scan is bit-exact with the codec but slower (#13).
    config_.target_mode = exact_fast_scores ? tq::TieredQIndexMode::full : mode_;
    config_.metric = parse_metric(metric);
    config_.max_scan_bits = max_scan_bits;
    // Full mode scores wide fine-tier codes only through its scalar scan, so it keeps codes at 8 bits.
    config_.fine_tiers = fine_tiers && mode_ != tq::TieredQIndexMode::full;
    config_.max_tier_bits = max_tier_bits;
    config_.scale_search_stride = scale_search_stride;
    config_.manifolds = manifolds;
    if (allocation_power) {
      if (!(*allocation_power > 0)) throw std::invalid_argument("allocation_power must be positive");
      config_.allocation_power = *allocation_power;
    }
    config_.validate();
  }

  size_t size() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->size() : 0;
  }
  uint32_t dimensions() const { return config_.dimensions; }
  // The requested budget until add() trains; then the model's realised bits, which fast nibble targets may round
  // to their padded storage (#9).
  uint32_t code_bits() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->codec().config().code_bits : config_.code_bits;
  }
  // Scan prefix width of a trained fine-tier model (#26); 0 before training and for models without fine tiers.
  uint32_t fast_prefix_bits() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->codec().fast_prefix_bits() : 0;
  }
  const char* mode() const { return mode_==tq::TieredQIndexMode::fast ? "fast" : "full"; }
  const char* metric() const { return metric_name(config_.metric); }
  size_t manifolds() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->codec().manifolds() : size_t(config_.manifolds);
  }
  size_t storage_bytes() const {
    std::shared_lock lock(mutex_);
    return index_ ? index_->storage_bytes() : 0;
  }
  size_t bytes_per_vector() const {
    std::shared_lock lock(mutex_);
    return trained().bytes_per_vector();
  }
  void add(Matrix rows) {
    require_width(rows.shape(1), config_.dimensions);
    std::unique_lock lock(mutex_);
    if (!index_) {
      if (!rows.shape(0)) return;
      if (rows.shape(0) < 2)
        throw std::runtime_error("the first add() needs at least 2 rows to train");
      index_.emplace(train_codec(config_, rows.data(), rows.shape(0)), mode_);
    }
    index_->add(rows.data(), rows.shape(0));
  }
  void build_fast_scan() {
    std::unique_lock lock(mutex_);
    trained().build_fast_scan();
  }
  bool has_fast_scan() const {
    std::shared_lock lock(mutex_);
    return index_ && index_->has_fast_scan();
  }
  bool uses_scalar_fast_scan() const {
    std::shared_lock lock(mutex_);
    return index_ && index_->uses_scalar_fast_scan();
  }
  void warn_if_scalar() {
    if (scalar_warning_emitted_ || !uses_scalar_fast_scan()) return;
    const char* message=tq::TieredQIndex::native_fast_scan_available()
        ? "TieredQ fast search is using the portable scalar scorer because this index's representation has no compatible SIMD kernel on this CPU. Rebuild the index from the original vectors on this machine to use its native fast representation."
        : "TieredQ fast search is using the portable scalar scorer because this CPU has no supported native fast kernel. Rebuilding on this CPU will not enable SIMD acceleration.";
    scalar_warning_emitted_=true;
    if (PyErr_WarnEx(PyExc_RuntimeWarning,message,1)<0) {
      scalar_warning_emitted_=false;
      throw nb::python_error();
    }
  }
  SearchResult search(FloatArray queries, size_t k, SearchMode mode) const {
    const size_t rank = queries.ndim();
    if (rank != 1 && rank != 2)
      throw std::invalid_argument("queries must be a 1-D or 2-D float32 array");
    const size_t rows = rank == 1 ? 1 : queries.shape(0);
    const size_t width = rank == 1 ? queries.shape(0) : queries.shape(1);
    require_width(width, config_.dimensions);
    std::shared_lock lock(mutex_);
    const tq::TieredQIndex& index = trained();
    const size_t found = std::min(k, index.size());
    SearchResult result{std::vector<float>(array_elements(rows, found), 0.0f),
                        std::vector<uint32_t>(array_elements(rows, found), 0),
                        rank == 1 ? std::vector<size_t>{found} : std::vector<size_t>{rows, found}};
    search_rows(index, queries.data(), rows, width, k,
                result.scores.data(), result.ids.data(), mode);
    return result;
  }
  void save(const std::string& path) const {
    std::shared_lock lock(mutex_);
    trained().save(path);
  }
  static std::unique_ptr<PythonIndex> load(const std::string& path) {
    return std::unique_ptr<PythonIndex>(new PythonIndex(tq::TieredQIndex::load(path)));
  }
  void set_query_decoder(Matrix basis, Matrix centroids, Matrix corr_dirs, FloatArray scale, FloatArray offset) {
    std::unique_lock lock(mutex_);
    trained().codec().set_query_decoder(make_query_decoder(basis, centroids, corr_dirs, scale, offset));
  }
  void clear_query_decoder() {
    std::unique_lock lock(mutex_);
    trained().codec().clear_query_decoder();
  }

 private:
  explicit PythonIndex(tq::TieredQIndex index)
      : config_(index.codec().config()), mode_(index.mode()), index_(std::move(index)) {}
  const tq::TieredQIndex& trained() const {
    if (!index_) throw std::runtime_error("add() at least 2 rows before searching");
    return *index_;
  }
  tq::TieredQIndex& trained() {
    if (!index_) throw std::runtime_error("add() at least 2 rows before searching");
    return *index_;
  }

  tq::TieredQConfig config_;
  tq::TieredQIndexMode mode_;
  bool scalar_warning_emitted_ = false;
  std::optional<tq::TieredQIndex> index_;
  mutable std::shared_mutex mutex_;
};

namespace {
nb::tuple search_result(const PythonIndex& index, FloatArray queries, size_t k, SearchMode mode) {
  SearchResult result;
  { nb::gil_scoped_release release; result = index.search(queries, k, mode); }
  return nb::make_tuple(owned_array(std::move(result.scores), result.shape),
                        owned_array(std::move(result.ids), result.shape));
}
}  // namespace

void bind_index(nb::module_& module) {
  nb::class_<PythonIndex>(module, "TieredQIndex", "Trained exhaustive in-memory vector index.")
      .def(nb::init<uint32_t, uint32_t, const std::string&, const std::string&, std::optional<double>, bool, uint32_t,
                    bool, uint32_t, uint32_t, uint32_t>(),
           "dimensions"_a, "code_bits"_a, nb::kw_only(), "mode"_a = "fast", "metric"_a = "ip",
           "allocation_power"_a = nb::none(), "exact_fast_scores"_a = false, "max_scan_bits"_a = 0, "fine_tiers"_a = true,
           "max_tier_bits"_a = 12, "scale_search_stride"_a = 1, "manifolds"_a = 0,
           "metric is 'ip', 'cosine' or 'l2' (scores are -squared distances); allocation_power overrides the\n"
           "variance power bit allocation uses (default: 1.5 for ip/cosine, 0.5 for ip on rows of varying norm, 1 for\n"
           "l2). The 0.5 default assumes queries unlike the rows (asymmetric retrieval); pass 1.5 if they follow the\n"
           "rows. exact_fast_scores trains\n"
           "Lloyd-Max books scanned in exact FP32 instead of approximate byte tables: faster batch search at 6-8\n"
           "bits/dim, slower single queries.\n"
           "max_scan_bits caps the bits per coordinate the scan reads (0: automatic, at most 8). fine_tiers lets fast\n"
           "ip/cosine indexes code ranks with up to max_tier_bits (at most 12) at the same bytes: the scan reads each\n"
           "code's top max_scan_bits (8 with exact_fast_scores) and rescores its candidates exactly. Full mode and l2\n"
           "ignore it. scale_search_stride > 1 is a fast build: each row's scale search reads every stride-th rank of each tier\n"
           "(4: 1.7x faster encode-heavy builds for about -0.15 to -0.4 pt recall@10; not saved with the index).")
      .def("__len__", &PythonIndex::size, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("dimensions", &PythonIndex::dimensions)
      .def_prop_ro("fast_prefix_bits", &PythonIndex::fast_prefix_bits, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("code_bits", &PythonIndex::code_bits,
                   "Requested code bits per vector before training; the trained model's realised bits after.",
                   nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("mode", &PythonIndex::mode)
      .def_prop_ro("metric", &PythonIndex::metric)
      .def_prop_ro("manifolds", &PythonIndex::manifolds, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("storage_bytes", &PythonIndex::storage_bytes,
                   "Allocated vector-data bytes, excluding shared models and query scratch.",
                   nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("bytes_per_vector", &PythonIndex::bytes_per_vector,
                   nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("uses_scalar_fast_scan", &PythonIndex::uses_scalar_fast_scan,
                   nb::call_guard<nb::gil_scoped_release>())
      .def("add", [](PythonIndex& self,Matrix rows) {
        { nb::gil_scoped_release release; self.add(rows); }
        self.warn_if_scalar();
      }, "rows"_a.noconvert())
      .def("search", [](const PythonIndex& self, FloatArray queries, size_t k) {
        return search_result(self, queries, k, SearchMode::configured);
      }, "queries"_a.noconvert(), "k"_a = 10)
      .def("build_fast_scan", &PythonIndex::build_fast_scan,
           "Build the optional approximate full-scan cache; unsupported CPUs retain exact fallback.",
           nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("has_fast_scan", &PythonIndex::has_fast_scan,
                   nb::call_guard<nb::gil_scoped_release>())
      .def("search_fast", [](const PythonIndex& self, FloatArray queries, size_t k) {
        return search_result(self, queries, k, SearchMode::fast);
      }, "queries"_a.noconvert(), "k"_a = 10,
         "Approximate full scan; falls back to exact search when the cache is absent.")
      .def("set_query_decoder", &PythonIndex::set_query_decoder, "basis"_a.noconvert(), "centroids"_a.noconvert(),
           "corr_dirs"_a.noconvert(), "scale"_a.noconvert(), "offset"_a.noconvert(),
           nb::call_guard<nb::gil_scoped_release>(), query_decoder_doc)
      .def("clear_query_decoder", &PythonIndex::clear_query_decoder, nb::call_guard<nb::gil_scoped_release>())
      .def("save", &PythonIndex::save, "path"_a, nb::call_guard<nb::gil_scoped_release>())
      .def_static("load", [](const std::string& path) {
        std::unique_ptr<PythonIndex> index;
        { nb::gil_scoped_release release; index=PythonIndex::load(path); }
        index->warn_if_scalar();
        return index;
      }, "path"_a);
}
}  // namespace tieredq_python
