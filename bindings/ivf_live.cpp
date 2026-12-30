// TieredQIVFIndex's added rows, caller ids, deletion and prepared allow lists in Python.
#include "ivf_index.h"
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <filesystem>
#include <memory>

namespace tieredq_python {
using namespace nb::literals;

void bind_ivf_live(nb::module_& module, nb::class_<PythonIVFIndex>& index) {
  using Index = tq::TieredQIVFIndex;
  nb::class_<tq::TieredQFilter>(module, "TieredQFilter",
      "An allow list prepared by prepare_filter(), reusable across searches until the index changes.")
      .def("__len__", &tq::TieredQFilter::size);
  const auto contains = [](const PythonIVFIndex& self, uint64_t id) {
    nb::gil_scoped_release release;
    return self.read([id](const Index& i) { return i.contains(id); });
  };
  index
      .def("add", [](PythonIVFIndex& self, Matrix rows) {
        nb::gil_scoped_release release;
        self.add(rows, std::nullopt);
      }, "vectors"_a.noconvert(), "Adds float32 rows under the ids after the largest one ever used. The first rows train and build the index.\n"
         "Rows added later are encoded with that codec and those lists; an external tier keeps their bytes in RAM.")
      .def("add_with_ids", [](PythonIVFIndex& self, Matrix rows, IdVector ids) {
        nb::gil_scoped_release release;
        self.add(rows, ids);
      }, "vectors"_a.noconvert(), "ids"_a,
         "Adds rows under uint64 ids. An id that is in the index or repeated raises ValueError and nothing is added.")
      .def("contains", contains, "id"_a)
      .def("contains", [](const PythonIVFIndex& self, IdVector ids) {
        std::vector<uint8_t> found(ids.shape(0));
        {
          nb::gil_scoped_release release;
          self.read([&](const Index& i) {
            for (size_t row = 0; row < found.size(); ++row) found[row] = i.contains(ids.data()[row]);
          });
        }
        const std::vector<size_t> shape{found.size()};
        auto* storage = new std::vector<uint8_t>(std::move(found));
        nb::capsule owner(storage, [](void* pointer) noexcept { delete static_cast<std::vector<uint8_t>*>(pointer); });
        return nb::ndarray<nb::numpy, bool>(storage->data(), 1, shape.data(), owner);
      }, "ids"_a, "Whether each id is in the index (a bool, or a bool array for an id array).")
      .def("__contains__", contains, "id"_a)
      .def("remove", [](PythonIVFIndex& self, uint64_t id) {
        nb::gil_scoped_release release;
        bool removed = false;
        self.change([&](Index& i) { removed = i.remove(id); });
        return removed;
      }, "id"_a)
      .def("remove", [](PythonIVFIndex& self, IdVector ids) {
        nb::gil_scoped_release release;
        size_t removed = 0;
        self.change([&](Index& i) { removed = i.remove(ids.data(), ids.shape(0)); });
        return removed;
      }, "ids"_a, "Deletes one id (returns whether it was there) or an id array (returns how many were). No search returns\n"
         "deleted rows; their storage stays until compact().")
      .def("compact", [](PythonIVFIndex& self, const std::optional<std::filesystem::path>& tier_path) {
        nb::gil_scoped_release release;
        self.change([&](Index& i) { i.compact(tier_path ? tier_path->string() : std::string()); });
      }, "tier_path"_a = nb::none(),
         "Drops deleted rows and packs added ones into their lists, for the RAM and speed of a fresh build. Ids and\n"
         "scores stay. An external tier moves into RAM, or with tier_path to that file, for attach_tier(tier_path).")
      .def("prepare_filter", [](const PythonIVFIndex& self, IdVector ids) {
        return with_key_errors([&] {
          nb::gil_scoped_release release;
          return self.read([&](const Index& i) { return i.make_filter(ids.data(), ids.shape(0)); });
        });
      }, "ids"_a, "An allow list for search(allowlist=) that several searches can share.");
}
}  // namespace tieredq_python
