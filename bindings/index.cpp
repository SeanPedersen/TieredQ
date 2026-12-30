// Trained exhaustive index with turbovec-style ergonomics: construct with a
// budget, then add/search/save/load. The first non-empty add() trains the
// codec on that batch, or on a seeded sample of training_sample_rows of it
// read in place. Mutations and searches may run concurrently; the GIL is
// released for every native call.
#include "arrays.h"
#include "live_rows.h"
#include "training.h"
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <algorithm>
#include <filesystem>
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
  using Index = tq::TieredQIndex;
  explicit PythonIndex(tq::TieredQIndex index)
      : config_(index.codec().config()), mode_(index.mode()), index_(std::move(index)) {}
  PythonIndex(uint32_t dimensions, uint32_t code_bits, const std::string& mode, const std::string& metric,
              std::optional<double> allocation_power, uint32_t max_scan_bits,
              bool fine_tiers, uint32_t max_tier_bits, uint32_t scale_search_stride, uint32_t manifolds)
      : config_(tq::TieredQConfig::target_code_bits(dimensions, code_bits)), mode_(parse_index_mode(mode)) {
    config_.target_mode = mode_;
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
    return index_ ? index_->live_size() : 0;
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
  void add(const Matrix& rows, const std::optional<IdVector>& ids) {
    require_width(rows.shape(1), config_.dimensions);
    if (ids && ids->shape(0) != rows.shape(0)) throw std::invalid_argument("ids need one value per row");
    std::unique_lock lock(mutex_);
    if (ids && !index_) tq::tieredq_detail::LiveRows{}.check_new(ids->data(), rows.shape(0));
    if (!index_) {
      if (!rows.shape(0)) return;
      if (rows.shape(0) < 2)
        throw std::runtime_error("the first add() needs at least 2 rows to train");
      index_.emplace(train_codec(config_, rows.data(), rows.shape(0)), mode_);
    }
    index_->add(rows.data(), rows.shape(0), ids ? ids->data() : nullptr);
  }
  // The trained index under a shared lock, or under the exclusive one that changes take.
  template<class Read> auto read(Read action) const {
    std::shared_lock lock(mutex_);
    return action(trained());
  }
  template<class Change> void change(Change action) {
    std::unique_lock lock(mutex_);
    action(trained());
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
  // One query searches on the calling thread; batches use the library's workers.
  IdResult search(FloatArray queries, size_t k, const AllowList& allowed, bool fast) const {
    const auto shape = query_rows(queries, config_.dimensions);
    std::shared_lock lock(mutex_);
    const tq::TieredQIndex& index = trained();
    std::optional<tq::TieredQFilter> own;
    const tq::TieredQSearch options{allowed.filter(index, own), fast};
    auto result = empty_result<uint64_t>(shape, index.result_width(k, options.filter));
    index.search_batch(queries.data(), shape.rows, k, result.scores.data(), result.ids.data(), options);
    return result;
  }
  void save(const std::filesystem::path& path) const {
    std::shared_lock lock(mutex_);
    trained().save(path.string());
  }
  static std::unique_ptr<PythonIndex> load(const std::filesystem::path& path) {
    return std::unique_ptr<PythonIndex>(new PythonIndex(tq::TieredQIndex::load(path.string())));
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
nb::tuple search_result(const PythonIndex& index, FloatArray queries, size_t k, const nb::object& allowlist, bool fast) {
  const AllowList allowed(allowlist);
  return with_key_errors([&] {
    IdResult result;
    { nb::gil_scoped_release release; result = index.search(queries, k, allowed, fast); }
    return result_tuple(std::move(result));
  });
}
}  // namespace

void bind_index(nb::module_& module) {
  nb::class_<PythonIndex> index(module, "TieredQIndex", "Trained exhaustive in-memory vector index.");
  index
      .def(nb::init<uint32_t, uint32_t, const std::string&, const std::string&, std::optional<double>, uint32_t,
                    bool, uint32_t, uint32_t, uint32_t>(),
           "dimensions"_a, "code_bits"_a, nb::kw_only(), "mode"_a = "fast", "metric"_a = "ip",
           "allocation_power"_a = nb::none(), "max_scan_bits"_a = 0, "fine_tiers"_a = true,
           "max_tier_bits"_a = 12, "scale_search_stride"_a = 1, "manifolds"_a = 0,
           "metric is 'ip', 'cosine' or 'l2' (scores are -squared distances); allocation_power overrides the\n"
           "variance power bit allocation uses (default: 1.5 for ip/cosine, 0.5 for ip on rows of varying norm, 1 for\n"
           "l2). The 0.5 default assumes queries unlike the rows (asymmetric retrieval); pass 1.5 if they follow the\n"
           "rows. Wide tiers use a prefix of up to four bits per coordinate and exact candidate rescoring.\n"
           "fine_tiers enables training with up to max_tier_bits (at most 12) in fast mode.\n"
           "scale_search_stride > 1 is a fast build: each row's scale search reads every stride-th rank of each tier\n"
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
        { nb::gil_scoped_release release; self.add(rows, std::nullopt); }
        self.warn_if_scalar();
      }, "rows"_a.noconvert(), "Adds float32 rows under the ids after the largest one ever used; the first ones train the codec.")
      .def("compact", [](PythonIndex& self) { self.change([](tq::TieredQIndex& i) { i.compact(); }); },
           "Frees the storage of deleted rows. Remaining rows keep their ids and scores.",
           nb::call_guard<nb::gil_scoped_release>())
      .def("search", [](const PythonIndex& self, FloatArray queries, size_t k, nb::object allowlist) {
        return search_result(self, queries, k, allowlist, false);
      }, "queries"_a.noconvert(), "k"_a = 10, nb::kw_only(), "allowlist"_a = nb::none(),
         "(scores, uint64 ids) of the best min(k, len(index)) rows, or min(k, allowed ids) with an allowlist: uint64\n"
         "ids or a prepare_filter() result. An unknown id raises KeyError, an empty list ValueError.")
      .def("build_fast_scan", &PythonIndex::build_fast_scan,
           "Build the optional approximate full-scan cache; unsupported CPUs retain exact fallback.",
           nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("has_fast_scan", &PythonIndex::has_fast_scan,
                   nb::call_guard<nb::gil_scoped_release>())
      .def("search_fast", [](const PythonIndex& self, FloatArray queries, size_t k, nb::object allowlist) {
        return search_result(self, queries, k, allowlist, true);
      }, "queries"_a.noconvert(), "k"_a = 10, nb::kw_only(), "allowlist"_a = nb::none(),
         "Approximate full scan; falls back to exact search when the cache is absent.")
      .def("set_query_decoder", &PythonIndex::set_query_decoder, "basis"_a.noconvert(), "centroids"_a.noconvert(),
           "corr_dirs"_a.noconvert(), "scale"_a.noconvert(), "offset"_a.noconvert(),
           nb::call_guard<nb::gil_scoped_release>(), query_decoder_doc)
      .def("clear_query_decoder", &PythonIndex::clear_query_decoder, nb::call_guard<nb::gil_scoped_release>())
      .def("save", &PythonIndex::save, "path"_a, nb::call_guard<nb::gil_scoped_release>())
      .def_static("load", [](const std::filesystem::path& path) {
        std::unique_ptr<PythonIndex> index;
        { nb::gil_scoped_release release; index=PythonIndex::load(path); }
        index->warn_if_scalar();
        return index;
      }, "path"_a)
      .def_static("from_bytes", [](const nb::bytes& data) {
        const auto bytes = byte_vector(data);
        std::unique_ptr<PythonIndex> index;
        { nb::gil_scoped_release release; index = std::make_unique<PythonIndex>(tq::TieredQIndex::deserialize(bytes)); }
        index->warn_if_scalar();
        return index;
      }, "data"_a);
  bind_bytes(index, "The bytes save() writes, for from_bytes(). Pickling uses them.");
  bind_live_rows(index);
}
}  // namespace tieredq_python
