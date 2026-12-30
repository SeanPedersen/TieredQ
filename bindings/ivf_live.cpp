// TieredQIVFIndex's added rows, compaction and prepared allow lists in Python.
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
  bind_live_rows(index);
  index
      .def("add", [](PythonIVFIndex& self, Matrix rows) {
        nb::gil_scoped_release release;
        self.add(rows, std::nullopt);
      }, "vectors"_a.noconvert(), "Adds float32 rows under the ids after the largest one ever used. The first rows train and build the index.\n"
         "Rows added later are encoded with that codec and those lists; an external tier keeps their bytes in RAM.")
      .def("compact", [](PythonIVFIndex& self, const std::optional<std::filesystem::path>& tier_path) {
        nb::gil_scoped_release release;
        self.change([&](Index& i) { i.compact(tier_path ? tier_path->string() : std::string()); });
      }, "tier_path"_a = nb::none(),
         "Drops deleted rows and packs added ones into their lists, for the RAM and speed of a fresh build. Ids and\n"
         "scores stay. An external tier moves into RAM, or with tier_path to that file, which is then attached.\n"
         "A saved index still needs its old tier file: compact to a new one, save, then delete the old file.");
}
}  // namespace tieredq_python
