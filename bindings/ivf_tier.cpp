// TieredQIVFIndex's external tier in Python: writing and attaching tier rows and exact rows, and the two-step search
// over a tier the caller stores.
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
namespace {
using IdArray = nb::ndarray<nb::numpy, const uint32_t, nb::c_contig, nb::device::cpu>;
using ByteArray = nb::ndarray<nb::numpy, const uint8_t, nb::c_contig, nb::device::cpu>;
using ByteMatrix = nb::ndarray<nb::numpy, const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
// SQ8 rows copied per write_sq8_rows() step, bounding its buffer.
constexpr size_t sq8_write_chunk_rows = 16384;
// Reads in flight for direct-I/O tiers unless given: the NVMe tier's measured setting (#49).
constexpr size_t direct_queue_depth = 32;

tq::TieredQTierOrder parse_order(const std::string& order) {
  if (order == "stored") return tq::TieredQTierOrder::stored;
  if (order == "input") return tq::TieredQTierOrder::input;
  throw std::invalid_argument("order must be 'stored' or 'input'");
}

const char* tier_rows_name(tq::TieredQTierRows layout) {
  return layout==tq::TieredQTierRows::suffix ? "suffix" : "prefix_and_suffix";
}
tq::TieredQFileReads parse_reads(const std::string& reads) {
  if (reads=="cached") return tq::TieredQFileReads::cached;
  if (reads=="direct") return tq::TieredQFileReads::direct;
  throw std::invalid_argument("reads must be 'cached' or 'direct'");
}

nb::ndarray<nb::numpy, uint8_t> tier_array(std::vector<uint8_t> tier, size_t stride) {
  const size_t rows = tier.size() / stride;
  return owned_array(std::move(tier), {rows, stride});
}
void attach_exact(PythonIVFIndex& self, std::shared_ptr<const tq::TieredQRowSource> codes, const FloatVector& scales,
                  const FloatVector& offsets, size_t finals) {
  auto exact = std::make_shared<tq::TieredQSQ8Rows>(std::move(codes), float_values(scales), float_values(offsets));
  self.change([&](tq::TieredQIVFIndex& index) { index.attach_exact(std::move(exact), finals); });
}
// Candidate ids are queries x depth (depth for a 1-D query); their tier rows add a trailing row-bytes axis.
size_t check_candidates(QueryRows queries, const IdArray& ids, const ByteArray& tier_rows, size_t row_bytes) {
  const size_t id_rank = queries.single ? 1 : 2;
  if (ids.ndim() != id_rank || tier_rows.ndim() != id_rank + 1)
    throw std::invalid_argument("ids and tier_rows must add one and two axes to each query");
  if (!queries.single && (ids.shape(0) != queries.rows || tier_rows.shape(0) != queries.rows))
    throw std::invalid_argument("ids and tier_rows need one row per query");
  const size_t depth = ids.shape(id_rank - 1);
  if (tier_rows.shape(id_rank - 1) != depth) throw std::invalid_argument("tier_rows need one row per candidate id");
  if (tier_rows.shape(id_rank) != row_bytes) throw std::invalid_argument("tier row width does not match the index");
  return depth;
}
template<class T, class Get> auto released_read(Get get) {
  return [get](const PythonIVFIndex& self) -> T {
    nb::gil_scoped_release release;
    return self.read(get);
  };
}
}  // namespace

tq::TieredQTierRows parse_tier_rows(const std::string& layout) {
  if (layout=="prefix_and_suffix") return tq::TieredQTierRows::prefix_and_suffix;
  if (layout=="suffix") return tq::TieredQTierRows::suffix;
  throw std::invalid_argument("tier_rows must be 'prefix_and_suffix' or 'suffix'");
}

void bind_ivf_tier(nb::class_<PythonIVFIndex>& index) {
  using Index = tq::TieredQIVFIndex;
  index
      .def_prop_ro("tier", [](const PythonIVFIndex& self) { return self.external() ? "external" : "inline"; })
      .def_prop_ro("prefix_bits", released_read<uint32_t>([](const Index& i) { return i.prefix_bits(); }),
                   "Code bits the scan reads.")
      .def_prop_ro("max_refinement_bits", released_read<uint32_t>([](const Index& i) { return i.max_refinement_bits(); }),
                   "Widest code of one coordinate, prefix plus suffix.")
      .def_prop_ro("tier_rows", [](const PythonIVFIndex& self) {
        return tier_rows_name(self.read([](const Index& i) { return i.tier_rows(); }));
      })
      .def_prop_ro("tier_bytes_per_vector", released_read<size_t>([](const Index& i) { return i.tier_bytes_per_vector(); }))
      .def_prop_ro("tier_path", [](const PythonIVFIndex& self) -> std::optional<std::string> {
        const auto path = self.read([](const Index& i) { return i.tier_path(); });
        return path.empty() ? std::nullopt : std::optional(path);
      }, "File of the attached tier, or the one load() did not find; None for tiers in RAM.")
      .def_prop_ro("has_tier", released_read<bool>([](const Index& i) { return i.has_tier(); }))
      .def("encode_tier", [](const PythonIVFIndex& self, Matrix rows, size_t first) {
        require_width(rows.shape(1), self.dimensions());
        std::vector<uint8_t> tier;
        size_t stride = 0;
        {
          nb::gil_scoped_release release;
          self.read([&](const Index& i) {
            stride = i.tier_bytes_per_vector();
            tier.resize(array_elements(rows.shape(0), stride));
            i.encode_tier(rows.data(), first, rows.shape(0), tier.data());
          });
        }
        return tier_array(std::move(tier), stride);
      }, "rows"_a.noconvert(), "first"_a = 0,
         "Tier rows (uint8, rows x tier_bytes_per_vector) of the vectors with ids first.., as given to build();\n"
         "encode a large set in chunks.")
      .def("write_tier", [](const PythonIVFIndex& self, const std::filesystem::path& path, OptionalMatrix rows,
                            OptionalCodes codes, OptionalVector scales, OptionalVector offsets, OptionalLoader loader) {
        const auto input = row_input(rows, codes, scales, offsets, loader,
                                     loader ? OptionalCount(self.built()) : std::nullopt, self.dimensions());
        if (input.count != self.built()) throw std::invalid_argument("write_tier needs one row per indexed vector");
        nb::gil_scoped_release release;
        self.read([&](const Index& i) { i.write_tier(path.string(), input.loader); });
      }, "path"_a, "rows"_a.noconvert() = nb::none(), nb::kw_only(), "codes"_a.noconvert() = nb::none(),
         "scales"_a.noconvert() = nb::none(), "offsets"_a.noconvert() = nb::none(), "loader"_a = nb::none(),
         "Encodes every vector given to build() (the same rows, SQ8 store or loader) into a row file for\n"
         "attach_tier(path), a chunk at a time.")
      .def("attach_tier", [](PythonIVFIndex& self, ByteMatrix rows, const std::string& order) {
        const auto input = parse_order(order);
        nb::gil_scoped_release release;
        self.change([&](Index& i) {
          if (rows.shape(1) != i.tier_bytes_per_vector() || rows.shape(0) != i.built_rows())
            throw std::runtime_error("expected (size, tier_bytes_per_vector) tier rows");
          auto data = input == tq::TieredQTierOrder::input
              ? i.reorder_tier_to_stored(rows.data(), rows.shape(0))
              : std::vector<uint8_t>(rows.data(), rows.data() + array_elements(rows.shape(0), rows.shape(1)));
          i.attach_tier(std::make_shared<tq::TieredQMemoryRows>(std::move(data), rows.shape(1)));
        });
      }, "rows"_a.noconvert(), "order"_a = "input",
         "Copies tier rows into RAM. Use 'input' for encode_tier() output or 'stored' for IVF document order.")
      .def("attach_tier", [](PythonIVFIndex& self, const std::filesystem::path& path, const std::string& reads,
                             OptionalCount queue_depth, const std::string& order) {
        const auto layout = parse_order(order);
        const auto mode = parse_reads(reads);
        const size_t depth = queue_depth.value_or(mode == tq::TieredQFileReads::direct ? direct_queue_depth : 1);
        nb::gil_scoped_release release;
        auto rows = std::make_shared<tq::TieredQFileRows>(path.string(), mode, depth);
        self.change([&](tq::TieredQIVFIndex& index) { index.attach_tier(std::move(rows), layout); });
      }, "path"_a, nb::kw_only(), "reads"_a = "cached", "queue_depth"_a = nb::none(), "order"_a = "stored",
         "Use 'stored' for write_tier() files or 'input' for files in input ID order. reads 'direct' bypasses the page cache; queue_depth > 1 keeps\n"
         "that many reads in flight per query (io_uring builds), which SSDs need for throughput (default: 32 for\n"
         "direct reads, 1 for cached ones). A tier file written for another index, build or order raises RuntimeError.")
      .def("attach_exact", [](PythonIVFIndex& self, CodeMatrix codes, FloatVector scales, FloatVector offsets,
                              size_t finals) {
        nb::gil_scoped_release release;
        const auto* begin = reinterpret_cast<const uint8_t*>(codes.data());
        std::vector<uint8_t> data(begin, begin + array_elements(codes.shape(0), codes.shape(1)));
        attach_exact(self, std::make_shared<tq::TieredQMemoryRows>(std::move(data), codes.shape(1)), scales, offsets, finals);
      }, "codes"_a.noconvert(), "scales"_a.noconvert(), "offsets"_a.noconvert(), nb::kw_only(), "finals"_a,
         "Final exact stage from an SQ8 store in RAM (int8 codes, rows x dimensions, in id order; vector =\n"
         "codes * scales + offsets): each search rescores the tier's best max(k, finals) candidates exactly.")
      .def("attach_exact", [](PythonIVFIndex& self, const std::filesystem::path& path, FloatVector scales,
                              FloatVector offsets, size_t finals, const std::string& reads, size_t queue_depth) {
        const auto mode = parse_reads(reads);
        nb::gil_scoped_release release;
        attach_exact(self, std::make_shared<tq::TieredQFileRows>(path.string(), mode, queue_depth), scales, offsets, finals);
      }, "path"_a, "scales"_a.noconvert(), "offsets"_a.noconvert(), nb::kw_only(), "finals"_a, "reads"_a = "cached",
         "queue_depth"_a = 1,
         "Final exact stage from a write_sq8_rows() file, e.g. on SSD with reads='direct' and queue_depth=32, so\n"
         "only the IVF and the tier stay in RAM.")
      .def("detach_exact", [](PythonIVFIndex& self) {
        nb::gil_scoped_release release;
        self.change([](Index& i) { i.attach_exact(nullptr, 0); });
      })
      .def_prop_ro("has_exact", released_read<bool>([](const Index& i) { return i.has_exact(); }))
      .def_prop_ro("finals", released_read<size_t>([](const Index& i) { return i.finals(); }))
      .def_static("write_sq8_rows", [](const std::filesystem::path& path, CodeMatrix codes) {
        nb::gil_scoped_release release;
        tq::TieredQRowFileWriter writer(path.string(), codes.shape(1));
        const auto* rows = reinterpret_cast<const uint8_t*>(codes.data());
        for (size_t first = 0; first < codes.shape(0); first += sq8_write_chunk_rows) {
          const size_t count = std::min(sq8_write_chunk_rows, size_t(codes.shape(0)) - first);
          writer.append(rows + first * codes.shape(1), count);
        }
        writer.finish();
      }, "path"_a, "codes"_a.noconvert(), "Writes int8 SQ8 codes (rows x dimensions, in id order) as a row file for attach_exact(path).")
      .def("candidates", [](const PythonIVFIndex& self, FloatArray queries, size_t k, size_t nprobe, Pruning pruning) {
        const auto shape = query_rows(queries, self.dimensions());
        auto result = empty_result(shape, std::min(k, self.stored()));
        {
          nb::gil_scoped_release release;
          self.read([&](const Index& i) {
            i.candidates_batch(queries.data(), shape.rows, k, nprobe, result.scores.data(), result.ids.data(),
                               pruning.value_or(tq::TieredQPruning{}));
          });
        }
        return owned_array(std::move(result.ids), result.shape);
      }, "queries"_a.noconvert(), "k"_a, nb::kw_only(), "nprobe"_a, "pruning"_a = nb::none(),
         "First step of a search over an external tier: the ids of the IVF's top k by prefix score (padded with\n"
         "2**32 - 1), whose tier rows rescore() takes.")
      .def("rescore", [](const PythonIVFIndex& self, FloatArray queries, IdArray ids, ByteArray tier_rows, size_t k) {
        const auto shape = query_rows(queries, self.dimensions());
        auto result = empty_result(shape, std::min(k, self.stored()));
        {
          nb::gil_scoped_release release;
          self.read([&](const Index& i) {
            const size_t depth = check_candidates(shape, ids, tier_rows, i.tier_bytes_per_vector());
            i.rescore_batch(queries.data(), shape.rows, ids.data(), depth, tier_rows.data(), k, result.scores.data(),
                            result.ids.data());
          });
        }
        return result_tuple(std::move(result));
      }, "queries"_a.noconvert(), "ids"_a.noconvert(), "tier_rows"_a.noconvert(), "k"_a = 10,
         "Second step: rescores candidates() ids with their tier rows (one encode_tier() row per id; rows of\n"
         "padded ids are ignored). Needs no attached tier.")
      .def("serialize", [](const PythonIVFIndex& self) {
        std::vector<uint8_t> bytes;
        { nb::gil_scoped_release release; bytes = self.serialize(); }
        return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
      }, "The index as save() stores it; an external tier is attached separately after deserializing.")
      .def_static("deserialize", [](nb::bytes data) {
        const auto* begin = reinterpret_cast<const uint8_t*>(data.c_str());
        const std::vector<uint8_t> bytes(begin, begin + data.size());
        nb::gil_scoped_release release;
        return PythonIVFIndex::deserialize(bytes);
      }, "data"_a);
}
}  // namespace tieredq_python
