// Python binding for the per-element mesh quality inspector (mesh_quality.h): the same code the
// standalone adacpp_meshq wasm module runs in the browser.
#include "meshq_py_wrap.h"

#include <cstdint>
#include <string>

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "mesh_quality.h"

void meshq_module(nb::module_ &m) {
    m.def(
        "mesh_quality",
        [](nb::ndarray<const double, nb::c_contig, nb::device::cpu> nodes,
           nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> conn, const std::string &etype) {
            if (nodes.size() % 3)
                throw std::invalid_argument("nodes size is not a multiple of 3");
            auto *q = new adacpp::meshq::Quality(
                adacpp::meshq::mesh_quality(nodes.data(), nodes.size() / 3, conn.data(), conn.size(), etype));
            nb::capsule owner(q, [](void *p) noexcept { delete static_cast<adacpp::meshq::Quality *>(p); });
            nb::dict d;
            d["sj"] = nb::ndarray<nb::numpy, double, nb::ndim<1>>(q->sj.data(), {q->sj.size()}, owner);
            d["ar"] = nb::ndarray<nb::numpy, double, nb::ndim<1>>(q->ar.data(), {q->ar.size()}, owner);
            d["inverted"] =
                nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(q->inverted.data(), {q->inverted.size()}, owner);
            return d;
        },
        "nodes"_a, "conn"_a, "etype"_a,
        "Per-element quality of one element block: nodes (n, 3) float64, conn (n_el, npe) int32 0-based "
        "indices into nodes (gmsh node order), etype hex8|hex20|wedge6|wedge15|tet4|tet10. Returns "
        "{sj, ar, inverted}: min corner scaled Jacobian, longest/shortest corner edge, sj <= 0. The "
        "same code as the adacpp_meshq wasm module.");
}
