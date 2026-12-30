// What indexes share in Python: to_bytes and pickling, and the id API add_with_ids, contains, remove and prepare_filter. Self offers
// add(rows, ids), read(action) and change(action) over an index with that API.
#pragma once
#include "arrays.h"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace tieredq_python {
using IdVector = nb::ndarray<nb::numpy, const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Caller ids from a NumPy integer array or any iterable of ints. Floats raise TypeError and negative ids an error, where
// NumPy's own conversion would round or wrap them to other ids.
inline IdVector id_vector(const nb::object& ids) {
  if (nb::isinstance<IdVector>(ids)) return nb::cast<IdVector>(ids);
  const auto numpy = nb::module_::import_("numpy");
  if (!nb::isinstance(ids, numpy.attr("ndarray"))) {
    const auto integers = nb::module_::import_("builtins").attr("map")(nb::module_::import_("operator").attr("index"), ids);
    return nb::cast<IdVector>(numpy.attr("fromiter")(integers, "uint64"));
  }
  if (nb::cast<size_t>(ids.attr("ndim")) != 1) throw std::invalid_argument("ids must be one-dimensional");
  if (nb::cast<size_t>(ids.attr("size")) != 0) {
    const auto kind = nb::cast<std::string>(ids.attr("dtype").attr("kind"));
    if (kind != "i" && kind != "u") throw nb::type_error("ids must be integers");
    if (kind == "i" && nb::cast<int64_t>(ids.attr("min")()) < 0) throw std::invalid_argument("ids must not be negative");
  }
  return nb::cast<IdVector>(numpy.attr("ascontiguousarray")(ids, "uint64"));
}

// Unknown ids reach Python as KeyError, as from a dict.
template<class Action> auto with_key_errors(Action action) {
  try {
    return action();
  } catch (const std::out_of_range& error) {
    throw nb::key_error(error.what());
  }
}

// An allowlist= argument: a prepared filter, ids, or None.
struct AllowList {
  const tq::TieredQFilter* prepared = nullptr;
  std::optional<IdVector> ids;
  explicit AllowList(const nb::object& argument) {
    if (nb::isinstance<tq::TieredQFilter>(argument)) prepared = nb::cast<const tq::TieredQFilter*>(argument);
    else if (!argument.is_none()) ids = id_vector(argument);
  }
  // The filter to search index with; own keeps one that is made for this search.
  template<class Index> const tq::TieredQFilter* filter(const Index& index, std::optional<tq::TieredQFilter>& own) const {
    return ids ? &own.emplace(index.make_filter(ids->data(), ids->shape(0))) : prepared;
  }
};

inline std::vector<uint8_t> byte_vector(const nb::bytes& data) {
  const auto* begin = static_cast<const uint8_t*>(data.data());
  return {begin, begin + data.size()};
}

// The bytes save() writes, which serialize() returns except for IVF indexes.
template<class Index> std::vector<uint8_t> saved_bytes(const Index& index) { return index.serialize(); }
inline std::vector<uint8_t> saved_bytes(const tq::TieredQIVFIndex& index) { return index.save_bytes(); }
template<class Index> Index from_saved_bytes(const std::vector<uint8_t>& bytes) {
  if constexpr (std::is_same_v<Index, tq::TieredQIVFIndex>) return Index::load_bytes(bytes);
  else return Index::deserialize(bytes);
}

// to_bytes and pickling. Self names its library Index and is constructible from one.
template<class Self> void bind_bytes(nb::class_<Self>& index, const char* doc) {
  const auto to_bytes = [](const Self& self) {
    std::vector<uint8_t> bytes;
    {
      nb::gil_scoped_release release;
      bytes = self.read([](const auto& i) { return saved_bytes(i); });
    }
    return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  };
  index.def("to_bytes", to_bytes, doc)
      .def("__getstate__", to_bytes)
      .def("__setstate__", [](Self& self, const nb::bytes& data) {
        const auto bytes = byte_vector(data);
        nb::gil_scoped_release release;
        new (&self) Self(from_saved_bytes<typename Self::Index>(bytes));
      });
}

template<class Self> void bind_live_rows(nb::class_<Self>& index) {
  using namespace nb::literals;
  const auto contains = [](const Self& self, uint64_t id) {
    nb::gil_scoped_release release;
    return self.read([id](const auto& i) { return i.contains(id); });
  };
  index
      .def("drift", [](const Self& self) {
        tq::TieredQDrift drift;
        {
          nb::gil_scoped_release release;
          drift = self.read([](const auto& i) { return i.drift(); });
        }
        const auto known = [&](double value) { return drift.known ? nb::cast(value) : nb::none(); };
        nb::dict out;
        out["pending_share"] = drift.pending_share;
        out["deleted_share"] = drift.deleted_share;
        out["grown_share"] = known(drift.grown_share);
        out["distance_ratio"] = known(drift.distance_ratio);
        out["imbalance"] = drift.imbalance;
        out["built_imbalance"] = known(drift.built_imbalance);
        return out;
      }, "Whether the index still fits its rows. compact() clears pending_share (rows added since the build or the last\n"
         "compact(), which searches scan apart) and deleted_share. Only a build on the vectors changes the rest:\n"
         "grown_share, the rows added since the build over the rows built; distance_ratio, the mean squared distance of\n"
         "added rows to the trained model over that of the built rows (1: they fit as well); imbalance and\n"
         "built_imbalance, a list's expected scan over that of equal lists (0: no lists). None: a file from before\n"
         "these were kept.")
      .def("add_with_ids", [](Self& self, Matrix rows, const nb::object& given) {
        const auto ids = id_vector(given);
        nb::gil_scoped_release release;
        self.add(rows, ids);
      }, "vectors"_a.noconvert(), "ids"_a,
         "Adds rows under uint64 ids: an integer array or any iterable of ints. An id that is in the index or repeated raises ValueError and nothing is added.")
      .def("contains", contains, "id"_a)
      .def("contains", [](const Self& self, const nb::object& given) {
        const auto ids = id_vector(given);
        std::vector<uint8_t> found(ids.shape(0));
        {
          nb::gil_scoped_release release;
          self.read([&](const auto& i) {
            for (size_t row = 0; row < found.size(); ++row) found[row] = i.contains(ids.data()[row]);
          });
        }
        const std::vector<size_t> shape{found.size()};
        auto* storage = new std::vector<uint8_t>(std::move(found));
        nb::capsule owner(storage, [](void* pointer) noexcept { delete static_cast<std::vector<uint8_t>*>(pointer); });
        return nb::ndarray<nb::numpy, bool>(storage->data(), 1, shape.data(), owner);
      }, "ids"_a, "Whether each id is in the index (a bool, or a bool array for several).")
      .def("__contains__", contains, "id"_a)
      .def("remove", [](Self& self, uint64_t id) {
        nb::gil_scoped_release release;
        bool removed = false;
        self.change([&](auto& i) { removed = i.remove(id); });
        return removed;
      }, "id"_a)
      .def("remove", [](Self& self, const nb::object& given) {
        const auto ids = id_vector(given);
        nb::gil_scoped_release release;
        size_t removed = 0;
        self.change([&](auto& i) { removed = i.remove(ids.data(), ids.shape(0)); });
        return removed;
      }, "ids"_a, "Deletes one id (returns whether it was there) or several (returns how many were). No search returns\n"
         "deleted rows; their storage stays until compact().")
      .def("prepare_filter", [](const Self& self, const nb::object& given) {
        const auto ids = id_vector(given);
        return with_key_errors([&] {
          nb::gil_scoped_release release;
          return self.read([&](const auto& i) { return i.make_filter(ids.data(), ids.shape(0)); });
        });
      }, "ids"_a, "An allow list for search(allowlist=) that several searches can share until the index changes.");
}
}  // namespace tieredq_python
