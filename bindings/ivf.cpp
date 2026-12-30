// Fast-mode inverted-file index: construct with a budget and a list count, then build/search/save/load. The codec
// trains on a seeded sample of the first training rows (train_lists' sample, else build()'s rows), as the flat index
// does. build() takes float rows, an SQ8 store or a row callable and replaces the content; searches may run
// concurrently with it. Many lists get the library's fast list training and router unless told otherwise. The GIL is
// released for every native call.
#include "ivf_index.h"
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <filesystem>
#include <memory>
#include <optional>

namespace tieredq_python {
using namespace nb::literals;

tq::TieredQRouting::Mode parse_routing(const std::string& name) {
  if (name == "auto") return tq::TieredQRouting::Mode::automatic;
  if (name == "router") return tq::TieredQRouting::Mode::router;
  if (name == "exact") return tq::TieredQRouting::Mode::exact;
  throw std::invalid_argument("routing must be 'auto', 'router' or 'exact'");
}

void bind_ivf(nb::module_& module) {
  nb::class_<tq::TieredQPruning>(module, "TieredQPruning",
      "Range-checkpoint pruning of IVF list scans (nibble scans: AVX-512, AVX2, NEON).\n"
      "confidence 0 is exact; a positive confidence bounds the suffix score at that many standard deviations:\n"
      "approximate and faster. prefix_tiers 0 (default) sizes the prefix automatically.")
      .def("__init__", [](tq::TieredQPruning* pruning, double confidence, uint32_t prefix_tiers) {
        new (pruning) tq::TieredQPruning{confidence, prefix_tiers};
      }, "confidence"_a = tq::TieredQPruning{}.confidence, "prefix_tiers"_a = tq::TieredQPruning{}.prefix_tiers)
      .def_rw("confidence", &tq::TieredQPruning::confidence)
      .def_rw("prefix_tiers", &tq::TieredQPruning::prefix_tiers);

  nb::class_<PythonIVFIndex> index(module, "TieredQIVFIndex",
      "Inverted-file vector index with its codes in RAM, or a prefix in RAM and the rest in a tier on SSD.");
  index
      .def("__init__", [](PythonIVFIndex* self, uint32_t dimensions, uint32_t code_bits, std::optional<uint32_t> lists,
                          const std::string& metric, std::optional<bool> fine_tiers, uint32_t max_scan_bits,
                          std::optional<tq::TieredQCoarseTraining> coarse_training, nb::handle router, uint64_t seed,
                          uint32_t scale_search_stride, uint32_t manifolds, std::optional<uint32_t> scan_bits,
                          const std::optional<std::filesystem::path>& refine_path, bool store_refine,
                          const std::string& refine_rows, uint32_t max_tier_bits) {
        if (refine_path && !store_refine) throw std::invalid_argument("refine_path needs store_refine=True");
        TierChoice choice{refine_path || !store_refine, scan_bits.value_or(0), parse_tier_rows(refine_rows), max_tier_bits};
        if (refine_path) choice.path = refine_path->string();
        new (self) PythonIVFIndex(dimensions, code_bits, lists, metric, fine_tiers.value_or(choice.external),
                                  max_scan_bits, coarse_training, parse_router(router), seed, scale_search_stride,
                                  manifolds, choice);
      }, "dimensions"_a, "code_bits"_a, nb::kw_only(), "lists"_a = nb::none(), "metric"_a = "ip", "fine_tiers"_a = nb::none(),
           "max_scan_bits"_a = 0, "coarse_training"_a = nb::none(),
           "router"_a = nb::none(), "seed"_a = training_seed, "scale_search_stride"_a = 1, "manifolds"_a = 0,
           "scan_bits"_a = nb::none(), "refine_path"_a = nb::none(), "store_refine"_a = true,
           "refine_rows"_a = "suffix", "max_tier_bits"_a = 12,
           "lists None (default) picks the count from the first build's rows (2K at 1M rows, 64K at 8.84M; one\n"
           "list per codec centroid below about 143K rows); lists 0 makes one list per codec centroid at no extra\n"
           "storage; otherwise a coarse quantizer with that many lists is trained, by default as TieredQCoarseTraining.automatic(lists) (fast from 8,192 lists),\n"
           "and from TieredQRouterConfig.automatic_lists lists on with the two-level router: coarse_training and\n"
           "router (True, False or a TieredQRouterConfig) override them. metric is 'ip', 'cosine' or 'l2' (scores\n"
           "are -squared distances). Tiers wider than 4 bits per coordinate automatically split into a nibble\n"
           "prefix of up to 4 bits and a fine suffix for exact second-pass candidate rescoring. fine_tiers\n"
           "trains codes up to max_tier_bits (12) wide (None: only when the refine rows are kept outside the index). max_scan_bits caps scan width (0: automatic).\n"
           "train_lists, set_lists and set_coarse_training before the first build need an explicit lists. seed\n"
           "seeds the list sample and training (the partition alone moves recall@10 by up to 0.0045 at 8.84M).\n"
           "scale_search_stride > 1 is a fast build: each row's scale search reads every stride-th rank of each tier\n"
           "(4: 1.7x faster encode-heavy builds for about -0.15 to -0.4 pt recall@10; not saved with the index). See TieredQIndex.\n"
           "Searches scan about scan_bits leading bits of each code and refine the best candidates with the rest (None:\n"
           "automatic, a good choice in RAM). refine_path keeps that rest in a file, e.g. on SSD, and only the scanned\n"
           "bits (None: 1 per dimension) in RAM: build() and the first add() write and attach it. store_refine=False\n"
           "leaves it to the caller: encode_refine() or write_refine(), then attach_refine(), or candidates() and\n"
           "rescore() with rows from a database. refine_rows 'suffix' holds the bits past the scanned ones there,\n"
           "'prefix_and_suffix' whole codes.")
      .def("__len__", &PythonIVFIndex::size, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("dimensions", &PythonIVFIndex::dimensions)
      .def_prop_ro("code_bits", &PythonIVFIndex::code_bits, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("metric", &PythonIVFIndex::metric)
      .def_prop_ro("manifolds", &PythonIVFIndex::manifolds, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("lists", &PythonIVFIndex::lists, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("storage_bytes", &PythonIVFIndex::storage_bytes,
                   "Fast representation, codec, coarse centroids, router, list offsets and the id map.",
                   nb::call_guard<nb::gil_scoped_release>())
      .def("train_lists", &PythonIVFIndex::train_lists, "sample"_a.noconvert(),
           "Trains the codec (if untrained) and the coarse lists on sample, so later builds keep this partition.",
           nb::call_guard<nb::gil_scoped_release>())
      .def("set_lists", &PythonIVFIndex::set_lists, "centroids"_a.noconvert(),
           "Fixes the coarse lists to given centroids (lists x dimensions float32; input space, normalized for cosine),\n"
           "e.g. a partition trained elsewhere; build() then only assigns rows.",
           nb::call_guard<nb::gil_scoped_release>())
      .def("build", [](PythonIVFIndex& self, OptionalMatrix rows, OptionalCodes codes, OptionalVector scales,
                       OptionalVector offsets, OptionalLoader loader, OptionalCount count,
                       const nb::object& given_ids) {
        const auto ids = given_ids.is_none() ? std::nullopt : std::optional(id_vector(given_ids));
        const auto input = row_input(rows, codes, scales, offsets, loader, count, self.dimensions());
        nb::gil_scoped_release release;
        self.build(input, ids);
      }, "rows"_a.noconvert() = nb::none(), nb::kw_only(), "codes"_a.noconvert() = nb::none(),
         "scales"_a.noconvert() = nb::none(), "offsets"_a.noconvert() = nb::none(), "loader"_a = nb::none(),
         "count"_a = nb::none(), "ids"_a = nb::none(),
         "Replaces the content with rows (float32, rows x dimensions), an SQ8 store (codes= int8 rows x dimensions,\n"
         "e.g. a numpy memmap, with float32 scales= and offsets= per dimension: vector = codes * scales + offsets,\n"
         "decoded a chunk at a time) or loader=(ids -> float32 rows) with count=; all three build the same index.\n"
         "The first training (here or in train_lists) also trains the codec. With refine_path,\n"
         "the refine rows are written there; a later build writes a new file next to it, as a saved index may need the\n"
         "old one. Building detaches attached refine and exact rows. ids (integers, one per\n"
         "row) name the rows in search results; by default they are the row numbers.")
      .def("search", [](const PythonIVFIndex& self, FloatArray queries, size_t k, size_t nprobe,
                        std::optional<size_t> candidates, Pruning pruning, const std::string& routing,
                        uint32_t super_probes, nb::object allowlist) {
        if (candidates && *candidates < k) throw std::invalid_argument("candidates must be at least k");
        tq::TieredQIVFSearch options;
        options.candidates = candidates.value_or(0);
        options.pruning = pruning.value_or(tq::TieredQPruning{});
        options.routing = {parse_routing(routing), super_probes};
        const AllowList allowed(allowlist);
        return with_key_errors([&] {
          IdResult result;
          { nb::gil_scoped_release release; result = self.search(queries, k, nprobe, options, allowed); }
          return result_tuple(std::move(result));
        });
      }, "queries"_a.noconvert(), "k"_a = 10, nb::kw_only(), "nprobe"_a, "candidates"_a = nb::none(),
         "pruning"_a = nb::none(), "routing"_a = "auto", "super_probes"_a = 0,
         "allowlist"_a = nb::none(),
         "candidates (>= k): rows a split code's prefix scan passes to rescoring; None is automatic, 40 or 2k beyond\n"
         "k = 20 with refine rows outside the index.\n"
         "(scores, ids) of the best min(k, len(index)) rows, or min(k, allowed ids) with an allowlist: uint64 ids or a\n"
         "prepare_filter() result. An unknown id raises KeyError, an empty list ValueError. Scans the nearest nprobe\n"
         "lists; with an allowlist also further ones, until they hold enough allowed rows for about the recall of an\n"
         "unfiltered search.\n"
         "routing 'auto' ranks lists through the router when one is built and exactly otherwise; 'router' and\n"
         "'exact' force either; super_probes > 0 overrides the router's probed supers.")
      .def("set_coarse_training", [](PythonIVFIndex& self, uint32_t iterations, uint32_t assignment_supers,
                                     uint32_t assignment_probes, uint32_t sample_rows_per_list, double emeans_epochs,
                                     uint32_t emeans_probes, uint32_t assignment_bound_dimensions) {
        self.set_coarse_training({iterations, assignment_supers, assignment_probes, sample_rows_per_list,
                                  emeans_epochs, emeans_probes, assignment_bound_dimensions});
      }, nb::kw_only(), "iterations"_a = tq::TieredQCoarseTraining{}.iterations,
         "assignment_supers"_a = tq::TieredQCoarseTraining{}.assignment_supers,
         "assignment_probes"_a = tq::TieredQCoarseTraining{}.assignment_probes,
         "sample_rows_per_list"_a = tq::TieredQCoarseTraining{}.sample_rows_per_list,
         "emeans_epochs"_a = tq::TieredQCoarseTraining{}.emeans_epochs,
         "emeans_probes"_a = tq::TieredQCoarseTraining{}.emeans_probes,
         "assignment_bound_dimensions"_a = tq::TieredQCoarseTraining{}.assignment_bound_dimensions,
         "Lloyd iterations (or e-means epochs when emeans_epochs > 0) of list training, restricted assignment\n"
         "(assignment_supers > 0: each row's nearest\n"
         "list among the members of its assignment_probes nearest supers) and build()'s list-training sample for\n"
         "later train_lists() and build(); overrides the automatic training (see coarse_training).",
         nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("build_stats", [](const PythonIVFIndex& self) {
        tq::TieredQBuildStats stats;
        { nb::gil_scoped_release release; stats = self.build_stats(); }
        nb::dict out;
        out["train_s"] = stats.train_s; out["assign_s"] = stats.assign_s; out["encode_s"] = stats.encode_s;
        out["router_s"] = stats.router_s;
        return out;
      }, "Wall seconds of the last build: train_s (list training), assign_s, encode_s, router_s.")
      .def_prop_ro("coarse_training", &PythonIVFIndex::coarse_training,
                   "The list training later builds use: the one set, else TieredQCoarseTraining.automatic(lists).",
                   nb::call_guard<nb::gil_scoped_release>())
      .def("build_router", [](PythonIVFIndex& self, uint32_t lists_per_super, double bits_per_dimension, uint32_t rerank,
                              double expansion, uint32_t min_super_probes, uint64_t seed) {
        self.build_router({lists_per_super, bits_per_dimension, rerank, expansion, min_super_probes, seed});
      }, nb::kw_only(), "lists_per_super"_a = tq::TieredQRouterConfig{}.lists_per_super,
         "bits_per_dimension"_a = tq::TieredQRouterConfig{}.bits_per_dimension, "rerank"_a = tq::TieredQRouterConfig{}.rerank,
         "expansion"_a = tq::TieredQRouterConfig{}.expansion, "min_super_probes"_a = tq::TieredQRouterConfig{}.min_super_probes,
         "seed"_a = tq::TieredQRouterConfig{}.seed,
         "Builds the two-level compressed coarse router (coarse lists only) for searches over many\n"
         "lists; rebuilt by every later build() and saved with the index.",
         nb::call_guard<nb::gil_scoped_release>())
      .def("remove_router", &PythonIVFIndex::remove_router,
           "Drops the router (also the automatic one): searches rank every list exactly, later builds add none.",
           nb::call_guard<nb::gil_scoped_release>())
      .def("set_query_decoder", &PythonIVFIndex::set_query_decoder, "basis"_a.noconvert(), "centroids"_a.noconvert(),
           "corr_dirs"_a.noconvert(), "scale"_a.noconvert(), "offset"_a.noconvert(),
           nb::call_guard<nb::gil_scoped_release>(), query_decoder_doc)
      .def("clear_query_decoder", &PythonIVFIndex::clear_query_decoder, nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("has_router", &PythonIVFIndex::has_router, nb::call_guard<nb::gil_scoped_release>())
      .def("probe_lists", [](const PythonIVFIndex& self, FloatArray query, size_t nprobe, const std::string& routing,
                             uint32_t super_probes) {
        const tq::TieredQRouting route{parse_routing(routing), super_probes};
        std::vector<uint32_t> lists;
        { nb::gil_scoped_release release; lists = self.probe_lists(query, nprobe, route); }
        const size_t count = lists.size();
        return owned_array(std::move(lists), {count});
      }, "query"_a.noconvert(), nb::kw_only(), "nprobe"_a, "routing"_a = "auto", "super_probes"_a = 0,
         "The nprobe lists a search of query scans, nearest first (empty lists skipped).")
      .def("list_assignment", [](const PythonIVFIndex& self) {
        std::vector<uint32_t> lists;
        { nb::gil_scoped_release release; lists = self.list_assignment(); }
        const size_t rows = lists.size();
        return owned_array(std::move(lists), {rows});
      }, "The list of every input row, in row order.")
      .def("save", &PythonIVFIndex::save, "path"_a, nb::call_guard<nb::gil_scoped_release>())
      .def_static("load", &PythonIVFIndex::load, "path"_a, nb::kw_only(), "refine_path"_a = nb::none(),
                  "Refine rows that were attached from a file are attached again: refine_path, or else a file of its name\n"
                  "next to path or where it was. Without such a file the index loads without them; a file written for\n"
                  "another index or build raises RuntimeError.",
                  nb::call_guard<nb::gil_scoped_release>());
  index.def_static("from_bytes", [](const nb::bytes& data, const std::optional<std::filesystem::path>& refine_path) {
    const auto bytes = byte_vector(data);
    nb::gil_scoped_release release;
    return std::make_unique<PythonIVFIndex>(
        tq::TieredQIVFIndex::load_bytes(bytes, refine_path ? refine_path->string() : std::string()));
  }, "data"_a, nb::kw_only(), "refine_path"_a = nb::none(),
     "Index from to_bytes(). A refine file is attached again from where it was, or from refine_path.");
  bind_bytes(index, "The bytes save() writes, for from_bytes(). A refine_path file is named in them, not included, and\n"
                    "refine rows attached from RAM are left out. Pickling uses the same bytes.");
  bind_ivf_tier(index);
  bind_ivf_live(module, index);
}
}  // namespace tieredq_python
