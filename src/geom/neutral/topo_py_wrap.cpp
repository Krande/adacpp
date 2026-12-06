// Python bindings for ada.topo@1 (ngeom_topo.h): locator resolution and the topology GLB writer.
//
// Both take a backend's `cells_topology` dict -- the structure adapy's reference writer
// (ada.cadit.topo_glb) takes -- so the worker, Pyodide and the reference resolve the same locator
// to the same id, and report the same ambiguity.
#include "topo_py_wrap.h"

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "ngeom_topo.h"

using namespace adacpp::topo;

namespace {

std::vector<double> flat(nb::handle seq) {
    std::vector<double> out;
    for (nb::handle item : nb::iter(seq)) {
        if (nb::isinstance<nb::float_>(item) || nb::isinstance<nb::int_>(item))
            out.push_back(nb::cast<double>(item));
        else
            for (nb::handle x : nb::iter(item))
                out.push_back(nb::cast<double>(x));
    }
    return out;
}

V3 v3(nb::handle h) {
    std::vector<double> v = flat(h);
    if (v.size() != 3)
        throw std::invalid_argument("expected a 3D point");
    return {v[0], v[1], v[2]};
}

bool has(nb::handle d, const char *key) {
    return nb::borrow<nb::dict>(d).contains(key);
}

std::vector<long> ids(nb::handle h) {
    std::vector<long> out;
    for (nb::handle x : nb::iter(h))
        out.push_back(nb::cast<long>(x));
    return out;
}

Topo topo_from(nb::handle d) {
    Topo t;
    for (nb::handle c : nb::iter(d["cells"])) {
        TopoCell cell;
        cell.point = v3(c["point"]);
        if (has(c, "centroid"))
            cell.centroid = v3(c["centroid"]);
        if (has(c, "volume"))
            cell.volume = nb::cast<double>(c["volume"]);
        for (nb::handle f : nb::iter(c["faces"])) {
            nb::sequence fs = nb::borrow<nb::sequence>(f);
            cell.faces.emplace_back(nb::cast<long>(fs[0]), flat(fs[1]));
        }
        t.cells.push_back(std::move(cell));
    }
    for (nb::handle f : nb::iter(d["faces"])) {
        TopoFace face;
        face.id = nb::cast<long>(f["id"]);
        face.cells = ids(f["cells"]);
        if (has(f, "edges"))
            face.edges = ids(f["edges"]);
        if (has(f, "normal") && !f["normal"].is_none())
            face.normal = v3(f["normal"]);
        t.faces.push_back(std::move(face));
    }
    for (nb::handle e : nb::iter(d["edges"])) {
        TopoEdge edge;
        edge.id = nb::cast<long>(e["id"]);
        edge.faces = ids(e["faces"]);
        if (has(e, "polyline"))
            edge.polyline = flat(e["polyline"]);
        t.edges.push_back(std::move(edge));
    }
    for (nb::handle v : nb::iter(d["vertices"]))
        t.vertices.push_back({nb::cast<long>(v["id"]), v3(v["p"])});
    return t;
}

nb::dict result(const LocateResult &r) {
    nb::dict d;
    d["status"] = r.status;
    d["id"] = r.status == "ok" ? nb::object(nb::int_(r.id)) : nb::none();
    nb::list c;
    for (long x : r.candidates)
        c.append(x);
    d["candidates"] = c;
    return d;
}

} // namespace

void topo_module(nb::module_ &m) {
    nb::class_<TopoIndex>(m, "TopoIndex",
                          "Locator resolution over one ada.topo@1 topology (a cells_topology dict). "
                          "locate(kind, point, tol=None, normal=None) -> {status: ok|ambiguous|none, id, "
                          "candidates}; more than one match is ambiguous, never the nearest.")
        .def(
            "__init__", [](TopoIndex *self, nb::handle topo) { new (self) TopoIndex(topo_from(topo)); }, "topo"_a)
        .def(
            "locate",
            [](const TopoIndex &ix, const std::string &kind, nb::handle point, std::optional<double> tol,
               nb::handle normal) {
                if (point.is_none())
                    return result({"none", -1, {}});
                std::optional<V3> n;
                if (!normal.is_none())
                    n = v3(normal);
                return result(ix.locate(kind, v3(point), tol ? *tol : model_tolerance(ix.topo()), n));
            },
            "kind"_a, "point"_a.none(), "tol"_a = nb::none(), "normal"_a = nb::none())
        .def_prop_ro(
            "tolerance", [](const TopoIndex &ix) { return model_tolerance(ix.topo()); },
            "The default tolerance: 1e-4 of the extent of the cell centroids and vertices.");

    m.def(
        "write_topo_glb",
        [](nb::handle topo, const std::string &out_path, const std::string &table_json) {
            TopoGlbStats s = write_topo_glb(topo_from(topo), out_path, table_json);
            nb::dict d;
            d["cells"] = s.cells;
            d["triangles"] = s.triangles;
            d["face_ranges"] = s.face_ranges;
            d["edges"] = s.edges;
            d["line_segments"] = s.line_segments;
            return d;
        },
        "topo"_a, "out_path"_a, "table_json"_a = "",
        "Write the ada.topo@1 topology GLB of a cells_topology dict: root 'partition' -> 'node0' "
        "(every cell's faces, wound outward per cell, one material) and 'edges' (LINES, each edge once "
        "under the lowest cell id of its faces), with scenes[0].extras id_hierarchy, draw_ranges_node0, "
        "face_ranges_node0, edge_ranges and ADA_topology = table_json (verbatim). Returns counts.");
}
