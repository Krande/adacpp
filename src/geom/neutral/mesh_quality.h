// Per-element mesh quality: scaled Jacobian at the corners, edge aspect ratio, inverted flag.
//
// One implementation for the worker (Python binding `adacpp.cad.mesh_quality`) and the browser
// (the standalone `adacpp_meshq` wasm module), so the inspector and the mesher's own report agree.
// It follows the hex-sweep mesher's numpy reference element by element:
//  * sj  = min over the corners of det[e1 e2 e3] / (|e1| |e2| |e3|), each corner's three edges taken
//          in the order that gives det > 0 on a valid element (the Verdict "scaled Jacobian":
//          1 for a perfect element, <= 0 inverted). Serendipity elements (hex20, wedge15, tet10)
//          are measured on their corner nodes, which straight-sided elements share with the linear
//          element; tets use corner 0 only, as the reference does.
//  * ar  = longest / shortest corner edge (the shortest floored at 1e-30).
//  * inverted = sj <= 0.
// Node order is gmsh's. `conn` holds 0-based indices into `nodes` (xyz per node), nodes_per_element
// per element.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace adacpp::meshq {

struct ElementType {
    std::string name;
    int nodes_per_element = 0;
    int corners = 0;
    std::vector<std::array<int, 3>> corner_edges; // per measured corner: its three edge ends
    std::vector<std::array<int, 2>> edges;        // corner-node edges
};

inline ElementType element_type(const std::string &etype) {
    static const std::vector<std::array<int, 3>> HEX = {{1, 3, 4}, {2, 0, 5}, {3, 1, 6}, {0, 2, 7},
                                                        {7, 5, 0}, {4, 6, 1}, {5, 7, 2}, {6, 4, 3}};
    static const std::vector<std::array<int, 3>> WEDGE = {{1, 2, 3}, {2, 0, 4}, {0, 1, 5},
                                                          {5, 4, 0}, {3, 5, 1}, {4, 3, 2}};
    static const std::vector<std::array<int, 3>> TET = {{1, 2, 3}};
    static const std::vector<std::array<int, 2>> HEX_E = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
                                                          {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    static const std::vector<std::array<int, 2>> WEDGE_E = {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5},
                                                            {5, 3}, {0, 3}, {1, 4}, {2, 5}};
    static const std::vector<std::array<int, 2>> TET_E = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};
    if (etype == "hex8" || etype == "hex20")
        return {etype, etype == "hex8" ? 8 : 20, 8, HEX, HEX_E};
    if (etype == "wedge6" || etype == "wedge15")
        return {etype, etype == "wedge6" ? 6 : 15, 6, WEDGE, WEDGE_E};
    if (etype == "tet4" || etype == "tet10")
        return {etype, etype == "tet4" ? 4 : 10, 4, TET, TET_E};
    throw std::invalid_argument("unknown element type '" + etype + "' (hex8, hex20, wedge6, wedge15, tet4, tet10)");
}

struct Quality {
    std::vector<double> sj, ar;
    std::vector<uint8_t> inverted;
};

// `nodes`: 3 doubles per node; `conn`: nodes_per_element indices per element (0-based).
inline Quality mesh_quality(const double *nodes, size_t n_nodes, const int32_t *conn, size_t n_conn,
                            const std::string &etype) {
    const ElementType t = element_type(etype);
    if (n_conn % (size_t) t.nodes_per_element)
        throw std::invalid_argument("conn length is not a multiple of " + std::to_string(t.nodes_per_element) + " (" +
                                    etype + ")");
    const size_t ne = n_conn / (size_t) t.nodes_per_element;
    Quality q;
    q.sj.resize(ne);
    q.ar.resize(ne);
    q.inverted.resize(ne);
    std::array<std::array<double, 3>, 8> P{};
    for (size_t e = 0; e < ne; ++e) {
        const int32_t *c = conn + e * (size_t) t.nodes_per_element;
        for (int k = 0; k < t.corners; ++k) {
            const int32_t i = c[k];
            if (i < 0 || (size_t) i >= n_nodes)
                throw std::out_of_range("element " + std::to_string(e) + " names node " + std::to_string(i) + " of " +
                                        std::to_string(n_nodes));
            P[k] = {nodes[3 * (size_t) i], nodes[3 * (size_t) i + 1], nodes[3 * (size_t) i + 2]};
        }
        double sj = std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < t.corner_edges.size(); ++k) {
            const auto &o = P[k];
            const auto &[a, b, cc] = t.corner_edges[k];
            const double e1[3] = {P[a][0] - o[0], P[a][1] - o[1], P[a][2] - o[2]};
            const double e2[3] = {P[b][0] - o[0], P[b][1] - o[1], P[b][2] - o[2]};
            const double e3[3] = {P[cc][0] - o[0], P[cc][1] - o[1], P[cc][2] - o[2]};
            const double x[3] = {e2[1] * e3[2] - e2[2] * e3[1], e2[2] * e3[0] - e2[0] * e3[2],
                                 e2[0] * e3[1] - e2[1] * e3[0]};
            const double det = e1[0] * x[0] + e1[1] * x[1] + e1[2] * x[2];
            const double nrm = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]) *
                               std::sqrt(e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]) *
                               std::sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
            sj = std::min(sj, det / std::max(nrm, 1e-300));
        }
        double lmin = std::numeric_limits<double>::infinity(), lmax = 0;
        for (const auto &[a, b] : t.edges) {
            const double d[3] = {P[a][0] - P[b][0], P[a][1] - P[b][1], P[a][2] - P[b][2]};
            const double l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            lmin = std::min(lmin, l);
            lmax = std::max(lmax, l);
        }
        q.sj[e] = sj;
        q.ar[e] = lmax / std::max(lmin, 1e-30);
        q.inverted[e] = sj <= 0 ? 1 : 0;
    }
    return q;
}

} // namespace adacpp::meshq
