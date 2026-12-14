#ifndef ADACPP_CAD_MESH_KERNELS_H
#define ADACPP_CAD_MESH_KERNELS_H

// OCC-free mesh acceleration kernels: skin extraction, harmonic Laplace solver, and 2D cap repair.
// Pure C++20, no OpenMP, compiled identically on native and Emscripten/WASM targets.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace adacpp::mesh_kernels {

struct MeshSkinResult {
    std::vector<double> centres; // M * 3
    std::vector<double> normals; // M * 3
    std::vector<int64_t> owners; // M
    double skin_area = 0.0;
};

struct CapRepairResult {
    std::vector<int32_t> quads; // Nq_out * 4
    std::vector<int32_t> tris;  // Nt_out * 3
    std::vector<double> xy;     // Nn * 2
    std::vector<int32_t> moved; // sorted 0-based indices of moved nodes
    int nsplit = 0;
};

namespace detail {

inline std::array<int64_t, 3> sort3(int64_t a, int64_t b, int64_t c) noexcept {
    if (a > b)
        std::swap(a, b);
    if (b > c)
        std::swap(b, c);
    if (a > b)
        std::swap(a, b);
    return {a, b, c};
}

inline std::array<int64_t, 4> sort4(int64_t a, int64_t b, int64_t c, int64_t d) noexcept {
    if (a > b)
        std::swap(a, b);
    if (c > d)
        std::swap(c, d);
    if (a > c)
        std::swap(a, c);
    if (b > d)
        std::swap(b, d);
    if (b > c)
        std::swap(b, c);
    return {a, b, c, d};
}

struct QuadFace {
    std::array<int64_t, 4> key;
    std::array<int64_t, 4> orig;
    int64_t owner_cid;
    size_t elem_idx;
    uint8_t is_wedge;
};

struct TriFace {
    std::array<int64_t, 3> key;
    std::array<int64_t, 3> orig;
    int64_t owner_cid;
    size_t elem_idx;
};

inline void cross3(double ax, double ay, double az, double bx, double by, double bz, double &cx, double &cy,
                   double &cz) noexcept {
    cx = ay * bz - az * by;
    cy = az * bx - ax * bz;
    cz = ax * by - ay * bx;
}

inline double norm3(double x, double y, double z) noexcept {
    return std::sqrt(x * x + y * y + z * z);
}

inline double q2_poly(const int32_t *el, int m, const double *px, const double *py) noexcept {
    double csum = 0.0;
    double vals[4];
    for (int i = 0; i < m; ++i) {
        const int ip = (i == 0) ? (m - 1) : (i - 1);
        const int in = (i + 1 == m) ? 0 : (i + 1);
        const int32_t ni = el[i];
        const int32_t np = el[ip];
        const int32_t nn = el[in];
        const double ax = px[ni] - px[np];
        const double ay = py[ni] - py[np];
        const double bx = px[nn] - px[ni];
        const double by = py[nn] - py[ni];
        const double cr = ax * by - ay * bx;
        csum += cr;
        const double den = std::hypot(ax, ay) * std::hypot(bx, by);
        vals[i] = cr / (den > 1e-300 ? den : 1e-300);
    }
    const double sgn = (csum >= 0.0) ? 1.0 : -1.0;
    double mn = sgn * vals[0];
    for (int i = 1; i < m; ++i) {
        const double v = sgn * vals[i];
        if (v < mn)
            mn = v;
    }
    return mn;
}

} // namespace detail

// ----------------------------------------------------------------------------
// 1. Mesh skin extraction for hexahedral (8-node) and wedge (6-node) elements
// ----------------------------------------------------------------------------

inline MeshSkinResult extract_mesh_skin(const double *nodes, size_t n_nodes, const int64_t *hex_conn,
                                        const int64_t *hex_cids, size_t n_hex, const int64_t *wedge_conn,
                                        const int64_t *wedge_cids, size_t n_wedge) {
    static constexpr int kHexQuads[6][4] = {
        {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7},
    };
    static constexpr int kWedgeTris[2][3] = {
        {0, 2, 1},
        {3, 4, 5},
    };
    static constexpr int kWedgeQuads[3][4] = {
        {0, 1, 4, 3},
        {1, 2, 5, 4},
        {2, 0, 3, 5},
    };

    const int64_t n_nodes_i64 = static_cast<int64_t>(n_nodes);

    // Validate all element node indices before accessing coordinates.
    for (size_t e = 0; e < n_hex; ++e) {
        const int64_t *c = hex_conn + e * 8;
        for (int k = 0; k < 8; ++k) {
            if (c[k] < 0 || c[k] >= n_nodes_i64)
                throw std::out_of_range("extract_mesh_skin: hex node index out of range");
        }
    }
    for (size_t e = 0; e < n_wedge; ++e) {
        const int64_t *c = wedge_conn + e * 6;
        for (int k = 0; k < 6; ++k) {
            if (c[k] < 0 || c[k] >= n_nodes_i64)
                throw std::out_of_range("extract_mesh_skin: wedge node index out of range");
        }
    }

    MeshSkinResult out;
    if (n_hex == 0 && n_wedge == 0)
        return out;

    std::vector<detail::QuadFace> quads;
    quads.reserve(n_hex * 6 + n_wedge * 3);

    for (size_t e = 0; e < n_hex; ++e) {
        const int64_t *c = hex_conn + e * 8;
        const int64_t cid = hex_cids[e];
        for (int f = 0; f < 6; ++f) {
            const int64_t v0 = c[kHexQuads[f][0]];
            const int64_t v1 = c[kHexQuads[f][1]];
            const int64_t v2 = c[kHexQuads[f][2]];
            const int64_t v3 = c[kHexQuads[f][3]];
            quads.push_back({detail::sort4(v0, v1, v2, v3), {v0, v1, v2, v3}, cid, e, 0});
        }
    }

    std::vector<detail::TriFace> tris;
    tris.reserve(n_wedge * 2);

    for (size_t e = 0; e < n_wedge; ++e) {
        const int64_t *c = wedge_conn + e * 6;
        const int64_t cid = wedge_cids[e];
        for (int f = 0; f < 3; ++f) {
            const int64_t v0 = c[kWedgeQuads[f][0]];
            const int64_t v1 = c[kWedgeQuads[f][1]];
            const int64_t v2 = c[kWedgeQuads[f][2]];
            const int64_t v3 = c[kWedgeQuads[f][3]];
            quads.push_back({detail::sort4(v0, v1, v2, v3), {v0, v1, v2, v3}, cid, e, 1});
        }
        for (int f = 0; f < 2; ++f) {
            const int64_t v0 = c[kWedgeTris[f][0]];
            const int64_t v1 = c[kWedgeTris[f][1]];
            const int64_t v2 = c[kWedgeTris[f][2]];
            tris.push_back({detail::sort3(v0, v1, v2), {v0, v1, v2}, cid, e});
        }
    }

    std::sort(quads.begin(), quads.end(),
              [](const detail::QuadFace &a, const detail::QuadFace &b) noexcept { return a.key < b.key; });
    std::sort(tris.begin(), tris.end(),
              [](const detail::TriFace &a, const detail::TriFace &b) noexcept { return a.key < b.key; });

    auto elem_centroid = [&](size_t elem_idx, uint8_t is_wedge, double &ex, double &ey, double &ez) noexcept {
        ex = 0.0;
        ey = 0.0;
        ez = 0.0;
        if (!is_wedge) {
            const int64_t *c = hex_conn + elem_idx * 8;
            for (int k = 0; k < 8; ++k) {
                const double *p = nodes + static_cast<size_t>(c[k]) * 3;
                ex += p[0];
                ey += p[1];
                ez += p[2];
            }
            ex *= 0.125;
            ey *= 0.125;
            ez *= 0.125;
        } else {
            const int64_t *c = wedge_conn + elem_idx * 6;
            for (int k = 0; k < 6; ++k) {
                const double *p = nodes + static_cast<size_t>(c[k]) * 3;
                ex += p[0];
                ey += p[1];
                ez += p[2];
            }
            constexpr double kInv6 = 1.0 / 6.0;
            ex *= kInv6;
            ey *= kInv6;
            ez *= kInv6;
        }
    };

    double skin_area = 0.0;

    // Scan quads for faces occurring exactly once.
    size_t i = 0;
    while (i < quads.size()) {
        size_t j = i + 1;
        while (j < quads.size() && quads[j].key == quads[i].key)
            ++j;
        if (j == i + 1) {
            const detail::QuadFace &qf = quads[i];
            const double *p0 = nodes + static_cast<size_t>(qf.orig[0]) * 3;
            const double *p1 = nodes + static_cast<size_t>(qf.orig[1]) * 3;
            const double *p2 = nodes + static_cast<size_t>(qf.orig[2]) * 3;
            const double *p3 = nodes + static_cast<size_t>(qf.orig[3]) * 3;

            const double cfx = 0.25 * (p0[0] + p1[0] + p2[0] + p3[0]);
            const double cfy = 0.25 * (p0[1] + p1[1] + p2[1] + p3[1]);
            const double cfz = 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]);

            const double d1x = p1[0] - p0[0], d1y = p1[1] - p0[1], d1z = p1[2] - p0[2];
            const double d2x = p2[0] - p0[0], d2y = p2[1] - p0[1], d2z = p2[2] - p0[2];
            const double d3x = p3[0] - p0[0], d3y = p3[1] - p0[1], d3z = p3[2] - p0[2];

            double a1x, a1y, a1z, a2x, a2y, a2z;
            detail::cross3(d1x, d1y, d1z, d2x, d2y, d2z, a1x, a1y, a1z);
            detail::cross3(d2x, d2y, d2z, d3x, d3y, d3z, a2x, a2y, a2z);

            skin_area += 0.5 * (detail::norm3(a1x, a1y, a1z) + detail::norm3(a2x, a2y, a2z));

            double nx = a1x + a2x;
            double ny = a1y + a2y;
            double nz = a1z + a2z;
            const double nlen = std::max(detail::norm3(nx, ny, nz), 1e-300);
            nx /= nlen;
            ny /= nlen;
            nz /= nlen;

            double ex, ey, ez;
            elem_centroid(qf.elem_idx, qf.is_wedge, ex, ey, ez);
            if ((cfx - ex) * nx + (cfy - ey) * ny + (cfz - ez) * nz < 0.0) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }

            out.centres.push_back(cfx);
            out.centres.push_back(cfy);
            out.centres.push_back(cfz);
            out.normals.push_back(nx);
            out.normals.push_back(ny);
            out.normals.push_back(nz);
            out.owners.push_back(qf.owner_cid);
        }
        i = j;
    }

    // Scan tris for faces occurring exactly once.
    i = 0;
    while (i < tris.size()) {
        size_t j = i + 1;
        while (j < tris.size() && tris[j].key == tris[i].key)
            ++j;
        if (j == i + 1) {
            const detail::TriFace &tf = tris[i];
            const double *p0 = nodes + static_cast<size_t>(tf.orig[0]) * 3;
            const double *p1 = nodes + static_cast<size_t>(tf.orig[1]) * 3;
            const double *p2 = nodes + static_cast<size_t>(tf.orig[2]) * 3;

            constexpr double kInv3 = 1.0 / 3.0;
            const double cfx = kInv3 * (p0[0] + p1[0] + p2[0]);
            const double cfy = kInv3 * (p0[1] + p1[1] + p2[1]);
            const double cfz = kInv3 * (p0[2] + p1[2] + p2[2]);

            const double d1x = p1[0] - p0[0], d1y = p1[1] - p0[1], d1z = p1[2] - p0[2];
            const double d2x = p2[0] - p0[0], d2y = p2[1] - p0[1], d2z = p2[2] - p0[2];

            double nx, ny, nz;
            detail::cross3(d1x, d1y, d1z, d2x, d2y, d2z, nx, ny, nz);
            const double nlen_raw = detail::norm3(nx, ny, nz);
            skin_area += 0.5 * nlen_raw;

            const double nlen = std::max(nlen_raw, 1e-300);
            nx /= nlen;
            ny /= nlen;
            nz /= nlen;

            double ex, ey, ez;
            elem_centroid(tf.elem_idx, 1, ex, ey, ez);
            if ((cfx - ex) * nx + (cfy - ey) * ny + (cfz - ez) * nz < 0.0) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }

            out.centres.push_back(cfx);
            out.centres.push_back(cfy);
            out.centres.push_back(cfz);
            out.normals.push_back(nx);
            out.normals.push_back(ny);
            out.normals.push_back(nz);
            out.owners.push_back(tf.owner_cid);
        }
        i = j;
    }

    out.skin_area = skin_area;
    return out;
}

// ----------------------------------------------------------------------------
// 2. Discrete harmonic Laplace solver (dense Cholesky for small, Jacobi-PCG for large)
// ----------------------------------------------------------------------------

inline std::vector<double> solve_laplace(size_t n_int, const int64_t *edges_ii, size_t n_eii, const int64_t *edges_ib,
                                         size_t n_eib, const double *deg, const double *rhs_b, size_t n_b,
                                         size_t n_cols, double tol = 1e-10, int max_iter = 0) {
    if (!(tol > 0.0) || !std::isfinite(tol))
        throw std::invalid_argument("solve_laplace: tol must be a positive finite number");

    const int64_t n_int_i64 = static_cast<int64_t>(n_int);
    const int64_t n_b_i64 = static_cast<int64_t>(n_b);

    for (size_t i = 0; i < n_int; ++i) {
        if (!(deg[i] > 0.0) || !std::isfinite(deg[i]))
            throw std::invalid_argument("solve_laplace: deg entries must be positive and finite");
    }
    for (size_t e = 0; e < n_eii; ++e) {
        const int64_t u = edges_ii[e * 2];
        const int64_t v = edges_ii[e * 2 + 1];
        if (u < 0 || u >= n_int_i64 || v < 0 || v >= n_int_i64)
            throw std::out_of_range("solve_laplace: edges_ii index out of range");
    }
    for (size_t e = 0; e < n_eib; ++e) {
        const int64_t u = edges_ib[e * 2];
        const int64_t bi = edges_ib[e * 2 + 1];
        if (u < 0 || u >= n_int_i64 || bi < 0 || bi >= n_b_i64)
            throw std::out_of_range("solve_laplace: edges_ib index out of range");
    }

    if (n_int == 0 || n_cols == 0)
        return {};

    // Assemble right-hand side b (n_int x n_cols, row-major).
    std::vector<double> b(n_int * n_cols, 0.0);
    for (size_t e = 0; e < n_eib; ++e) {
        const size_t u = static_cast<size_t>(edges_ib[e * 2]);
        const size_t bi = static_cast<size_t>(edges_ib[e * 2 + 1]);
        double *bu = b.data() + u * n_cols;
        const double *rb = rhs_b + bi * n_cols;
        for (size_t c = 0; c < n_cols; ++c)
            bu[c] += rb[c];
    }

    // Small-system fast path: dense in-place Cholesky (L * L^T).
    if (n_int <= 64) {
        std::vector<double> L(n_int * n_int, 0.0);
        for (size_t i = 0; i < n_int; ++i)
            L[i * n_int + i] = deg[i];
        for (size_t e = 0; e < n_eii; ++e) {
            const size_t u = static_cast<size_t>(edges_ii[e * 2]);
            const size_t v = static_cast<size_t>(edges_ii[e * 2 + 1]);
            L[u * n_int + v] -= 1.0;
            L[v * n_int + u] -= 1.0;
        }

        bool cholesky_ok = true;
        for (size_t i = 0; i < n_int; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double sum = L[i * n_int + j];
                const double *li = L.data() + i * n_int;
                const double *lj = L.data() + j * n_int;
                for (size_t k = 0; k < j; ++k)
                    sum -= li[k] * lj[k];
                if (i == j) {
                    if (!(sum > 0.0)) {
                        cholesky_ok = false;
                        break;
                    }
                    L[i * n_int + j] = std::sqrt(sum);
                } else {
                    L[i * n_int + j] = sum / L[j * n_int + j];
                }
            }
            if (!cholesky_ok)
                break;
        }

        if (cholesky_ok) {
            std::vector<double> x = b;
            // Forward substitution: L * y = b
            for (size_t i = 0; i < n_int; ++i) {
                double *xi = x.data() + i * n_cols;
                const double *li = L.data() + i * n_int;
                for (size_t k = 0; k < i; ++k) {
                    const double lik = li[k];
                    if (lik != 0.0) {
                        const double *xk = x.data() + k * n_cols;
                        for (size_t c = 0; c < n_cols; ++c)
                            xi[c] -= lik * xk[c];
                    }
                }
                const double inv_d = 1.0 / li[i];
                for (size_t c = 0; c < n_cols; ++c)
                    xi[c] *= inv_d;
            }
            // Back substitution: L^T * x = y
            for (size_t i = n_int; i-- > 0;) {
                double *xi = x.data() + i * n_cols;
                for (size_t k = i + 1; k < n_int; ++k) {
                    const double lki = L[k * n_int + i];
                    if (lki != 0.0) {
                        const double *xk = x.data() + k * n_cols;
                        for (size_t c = 0; c < n_cols; ++c)
                            xi[c] -= lki * xk[c];
                    }
                }
                const double inv_d = 1.0 / L[i * n_int + i];
                for (size_t c = 0; c < n_cols; ++c)
                    xi[c] *= inv_d;
            }
            return x;
        }
    }

    // Large-system (or Cholesky fallback) path: compact CSR adjacency + Jacobi-PCG.
    std::vector<size_t> row_ptr(n_int + 1, 0);
    for (size_t e = 0; e < n_eii; ++e) {
        const size_t u = static_cast<size_t>(edges_ii[e * 2]);
        const size_t v = static_cast<size_t>(edges_ii[e * 2 + 1]);
        row_ptr[u + 1] += 1;
        row_ptr[v + 1] += 1;
    }
    for (size_t i = 0; i < n_int; ++i)
        row_ptr[i + 1] += row_ptr[i];

    std::vector<uint32_t> col_idx(row_ptr[n_int]);
    std::vector<size_t> cursor = row_ptr;
    for (size_t e = 0; e < n_eii; ++e) {
        const size_t u = static_cast<size_t>(edges_ii[e * 2]);
        const size_t v = static_cast<size_t>(edges_ii[e * 2 + 1]);
        col_idx[cursor[u]++] = static_cast<uint32_t>(v);
        col_idx[cursor[v]++] = static_cast<uint32_t>(u);
    }

    auto mv = [&](const std::vector<double> &in, std::vector<double> &out) {
        for (size_t i = 0; i < n_int; ++i) {
            const double d = deg[i];
            const double *xi = in.data() + i * n_cols;
            double *yi = out.data() + i * n_cols;
            for (size_t c = 0; c < n_cols; ++c)
                yi[c] = d * xi[c];
            const size_t r0 = row_ptr[i];
            const size_t r1 = row_ptr[i + 1];
            for (size_t k = r0; k < r1; ++k) {
                const double *xj = in.data() + static_cast<size_t>(col_idx[k]) * n_cols;
                for (size_t c = 0; c < n_cols; ++c)
                    yi[c] -= xj[c];
            }
        }
    };

    std::vector<double> inv_deg(n_int);
    for (size_t i = 0; i < n_int; ++i)
        inv_deg[i] = 1.0 / deg[i];

    const size_t total = n_int * n_cols;
    std::vector<double> x(total);
    double bmax = 0.0;
    for (size_t i = 0; i < n_int; ++i) {
        const double inv_d = inv_deg[i];
        const double *bi = b.data() + i * n_cols;
        double *xi = x.data() + i * n_cols;
        for (size_t c = 0; c < n_cols; ++c) {
            const double v = bi[c];
            const double av = std::abs(v);
            if (av > bmax)
                bmax = av;
            xi[c] = v * inv_d;
        }
    }

    const double stop_tol = tol * (bmax + 1e-300);

    std::vector<double> Ap(total);
    mv(x, Ap);

    std::vector<double> r(total);
    std::vector<double> z(total);
    std::vector<double> p(total);
    std::vector<double> rz(n_cols, 0.0);
    double rmax = 0.0;
    for (size_t i = 0; i < n_int; ++i) {
        const double inv_d = inv_deg[i];
        const size_t base = i * n_cols;
        for (size_t c = 0; c < n_cols; ++c) {
            const double ri = b[base + c] - Ap[base + c];
            r[base + c] = ri;
            const double ari = std::abs(ri);
            if (ari > rmax)
                rmax = ari;
            const double zi = ri * inv_d;
            z[base + c] = zi;
            p[base + c] = zi;
            rz[c] += ri * zi;
        }
    }

    if (rmax < stop_tol)
        return x;

    const int n_iters = (max_iter > 0) ? max_iter : std::max(500, 6 * static_cast<int>(n_int));
    std::vector<double> pAp(n_cols);
    std::vector<double> alpha(n_cols);
    std::vector<double> rz2(n_cols);
    std::vector<double> beta(n_cols);

    for (int it = 0; it < n_iters; ++it) {
        mv(p, Ap);

        std::fill(pAp.begin(), pAp.end(), 0.0);
        for (size_t i = 0; i < n_int; ++i) {
            const size_t base = i * n_cols;
            for (size_t c = 0; c < n_cols; ++c)
                pAp[c] += p[base + c] * Ap[base + c];
        }
        for (size_t c = 0; c < n_cols; ++c)
            alpha[c] = (pAp[c] > 1e-300) ? (rz[c] / pAp[c]) : 0.0;

        rmax = 0.0;
        for (size_t i = 0; i < n_int; ++i) {
            const size_t base = i * n_cols;
            for (size_t c = 0; c < n_cols; ++c) {
                x[base + c] += alpha[c] * p[base + c];
                const double ri = r[base + c] - alpha[c] * Ap[base + c];
                r[base + c] = ri;
                const double ari = std::abs(ri);
                if (ari > rmax)
                    rmax = ari;
            }
        }

        if (rmax < stop_tol)
            break;

        std::fill(rz2.begin(), rz2.end(), 0.0);
        for (size_t i = 0; i < n_int; ++i) {
            const double inv_d = inv_deg[i];
            const size_t base = i * n_cols;
            for (size_t c = 0; c < n_cols; ++c) {
                const double ri = r[base + c];
                const double zi = ri * inv_d;
                z[base + c] = zi;
                rz2[c] += ri * zi;
            }
        }

        for (size_t c = 0; c < n_cols; ++c) {
            beta[c] = (rz[c] > 1e-300) ? (rz2[c] / rz[c]) : 0.0;
            rz[c] = rz2[c];
        }

        for (size_t i = 0; i < n_int; ++i) {
            const size_t base = i * n_cols;
            for (size_t c = 0; c < n_cols; ++c)
                p[base + c] = z[base + c] + beta[c] * p[base + c];
        }
    }

    return x;
}

// ----------------------------------------------------------------------------
// 3. 2D cap mesh repair (pattern-search smoothing + bad-quad diagonal splitting)
// ----------------------------------------------------------------------------

inline CapRepairResult cap_repair(const int32_t *quads, size_t n_quads, const int32_t *tris, size_t n_tris,
                                  const double *xy, size_t n_nodes, const uint8_t *fixed_mask, double qmin) {
    const int32_t n_nodes_i32 = static_cast<int32_t>(n_nodes);

    for (size_t i = 0; i < n_quads * 4; ++i) {
        if (quads[i] < 0 || quads[i] >= n_nodes_i32)
            throw std::out_of_range("cap_repair: quad node index out of range");
    }
    for (size_t i = 0; i < n_tris * 3; ++i) {
        if (tris[i] < 0 || tris[i] >= n_nodes_i32)
            throw std::out_of_range("cap_repair: tri node index out of range");
    }

    const size_t n_elems = n_quads + n_tris;

    std::vector<double> px(n_nodes);
    std::vector<double> py(n_nodes);
    for (size_t n = 0; n < n_nodes; ++n) {
        px[n] = xy[n * 2];
        py[n] = xy[n * 2 + 1];
    }

    // Build node -> incident element list (quads: 0..n_quads-1, tris: n_quads..n_elems-1).
    std::vector<std::vector<size_t>> inc(n_nodes);
    for (size_t k = 0; k < n_quads; ++k) {
        const int32_t *el = quads + k * 4;
        for (int j = 0; j < 4; ++j)
            inc[static_cast<size_t>(el[j])].push_back(k);
    }
    for (size_t t = 0; t < n_tris; ++t) {
        const size_t k = n_quads + t;
        const int32_t *el = tris + t * 3;
        for (int j = 0; j < 3; ++j)
            inc[static_cast<size_t>(el[j])].push_back(k);
    }

    auto elem_ptr = [&](size_t k) noexcept -> const int32_t * {
        return (k < n_quads) ? (quads + k * 4) : (tris + (k - n_quads) * 3);
    };
    auto elem_len = [&](size_t k) noexcept -> int { return (k < n_quads) ? 4 : 3; };
    auto eval_q = [&](size_t k) noexcept -> double {
        return detail::q2_poly(elem_ptr(k), elem_len(k), px.data(), py.data());
    };

    std::vector<size_t> bad;
    std::vector<uint8_t> is_bad(n_elems, 0);
    for (size_t k = 0; k < n_elems; ++k) {
        if (eval_q(k) < qmin) {
            bad.push_back(k);
            is_bad[k] = 1;
        }
    }

    std::vector<uint8_t> moved_flag(n_nodes, 0);

    if (!bad.empty()) {
        std::vector<uint8_t> in_bad_elem(n_nodes, 0);
        for (size_t k : bad) {
            const int32_t *el = elem_ptr(k);
            const int m = elem_len(k);
            for (int j = 0; j < m; ++j)
                in_bad_elem[static_cast<size_t>(el[j])] = 1;
        }

        std::vector<uint8_t> in_todo = in_bad_elem;
        for (size_t n = 0; n < n_nodes; ++n) {
            if (!in_bad_elem[n])
                continue;
            for (size_t k : inc[n]) {
                const int32_t *el = elem_ptr(k);
                const int m = elem_len(k);
                for (int j = 0; j < m; ++j)
                    in_todo[static_cast<size_t>(el[j])] = 1;
            }
        }

        std::vector<int32_t> todo;
        for (size_t n = 0; n < n_nodes; ++n) {
            if (in_todo[n] && fixed_mask[n] == 0)
                todo.push_back(static_cast<int32_t>(n));
        }

        constexpr double kPi4 = 0.78539816339744830962;
        std::array<std::pair<double, double>, 8> dirs;
        for (int d = 0; d < 8; ++d) {
            const double a = static_cast<double>(d) * kPi4;
            dirs[static_cast<size_t>(d)] = {std::cos(a), std::sin(a)};
        }
        static constexpr double kSteps[3] = {0.3, 0.14, 0.05};

        std::vector<int> nb_stamp(n_nodes, 0);
        int cur_stamp = 0;
        std::vector<int32_t> nb_list;
        nb_list.reserve(32);

        for (int pass = 0; pass < 4; ++pass) {
            bool any_moved = false;
            for (int32_t n : todo) {
                const auto &inc_n = inc[static_cast<size_t>(n)];
                if (inc_n.empty())
                    continue;

                double q0 = std::numeric_limits<double>::infinity();
                for (size_t k : inc_n) {
                    const double qk = eval_q(k);
                    if (qk < q0)
                        q0 = qk;
                }
                if (q0 >= 2.0 * qmin)
                    continue;

                nb_list.clear();
                ++cur_stamp;
                nb_stamp[static_cast<size_t>(n)] = cur_stamp;
                for (size_t k : inc_n) {
                    const int32_t *el = elem_ptr(k);
                    const int m = elem_len(k);
                    for (int j = 0; j < m; ++j) {
                        const int32_t v = el[j];
                        if (nb_stamp[static_cast<size_t>(v)] != cur_stamp) {
                            nb_stamp[static_cast<size_t>(v)] = cur_stamp;
                            nb_list.push_back(v);
                        }
                    }
                }
                if (nb_list.empty())
                    continue;

                const double x0 = px[static_cast<size_t>(n)];
                const double y0 = py[static_cast<size_t>(n)];
                const double inv_nb = 1.0 / static_cast<double>(nb_list.size());
                double h_sum = 0.0;
                double cx_sum = 0.0;
                double cy_sum = 0.0;
                for (int32_t v : nb_list) {
                    const double vx = px[static_cast<size_t>(v)];
                    const double vy = py[static_cast<size_t>(v)];
                    h_sum += std::hypot(vx - x0, vy - y0);
                    cx_sum += vx;
                    cy_sum += vy;
                }
                const double h = h_sum * inv_nb;

                double best = q0;
                double bx = x0;
                double by = y0;

                auto try_cand = [&](double cx, double cy) noexcept {
                    px[static_cast<size_t>(n)] = cx;
                    py[static_cast<size_t>(n)] = cy;
                    double qn = std::numeric_limits<double>::infinity();
                    for (size_t k : inc_n) {
                        const double qk = eval_q(k);
                        if (qk < qn) {
                            qn = qk;
                            if (qn <= best + 1e-9)
                                break;
                        }
                    }
                    if (qn > best + 1e-9) {
                        best = qn;
                        bx = cx;
                        by = cy;
                    }
                };

                try_cand(cx_sum * inv_nb, cy_sum * inv_nb);
                for (double step : kSteps) {
                    const double sh = step * h;
                    for (const auto &[ux, uy] : dirs) {
                        try_cand(x0 + sh * ux, y0 + sh * uy);
                    }
                }

                px[static_cast<size_t>(n)] = bx;
                py[static_cast<size_t>(n)] = by;
                if (best > q0 + 1e-9) {
                    moved_flag[static_cast<size_t>(n)] = 1;
                    any_moved = true;
                }
            }
            if (!any_moved)
                break;
        }
    }

    CapRepairResult res;
    res.quads.reserve(n_quads * 4);
    res.tris.reserve(n_tris * 3);
    for (size_t i = 0; i < n_tris * 3; ++i)
        res.tris.push_back(tris[i]);

    int nsplit = 0;
    for (size_t k = 0; k < n_quads; ++k) {
        const int32_t *el = quads + k * 4;
        if (is_bad[k]) {
            const double q0 = detail::q2_poly(el, 4, px.data(), py.data());
            if (q0 < qmin) {
                const int32_t s0_t1[3] = {el[0], el[1], el[2]};
                const int32_t s0_t2[3] = {el[0], el[2], el[3]};
                const double qt0 = std::min(detail::q2_poly(s0_t1, 3, px.data(), py.data()),
                                            detail::q2_poly(s0_t2, 3, px.data(), py.data()));

                const int32_t s1_t1[3] = {el[1], el[2], el[3]};
                const int32_t s1_t2[3] = {el[1], el[3], el[0]};
                const double qt1 = std::min(detail::q2_poly(s1_t1, 3, px.data(), py.data()),
                                            detail::q2_poly(s1_t2, 3, px.data(), py.data()));

                const bool pick0 = (qt0 >= qt1);
                const double qt = pick0 ? qt0 : qt1;
                if (qt > q0 + 1e-9) {
                    const int32_t *t1 = pick0 ? s0_t1 : s1_t1;
                    const int32_t *t2 = pick0 ? s0_t2 : s1_t2;
                    res.tris.push_back(t1[0]);
                    res.tris.push_back(t1[1]);
                    res.tris.push_back(t1[2]);
                    res.tris.push_back(t2[0]);
                    res.tris.push_back(t2[1]);
                    res.tris.push_back(t2[2]);
                    ++nsplit;
                    continue;
                }
            }
        }
        res.quads.push_back(el[0]);
        res.quads.push_back(el[1]);
        res.quads.push_back(el[2]);
        res.quads.push_back(el[3]);
    }

    res.xy.resize(n_nodes * 2);
    for (size_t n = 0; n < n_nodes; ++n) {
        res.xy[n * 2] = px[n];
        res.xy[n * 2 + 1] = py[n];
        if (moved_flag[n])
            res.moved.push_back(static_cast<int32_t>(n));
    }
    res.nsplit = nsplit;
    return res;
}

} // namespace adacpp::mesh_kernels

#endif // ADACPP_CAD_MESH_KERNELS_H
