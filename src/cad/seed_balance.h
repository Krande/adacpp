#ifndef ADACPP_CAD_SEED_BALANCE_H
#define ADACPP_CAD_SEED_BALANCE_H

// OCC-free kernels for hex-sweep seed balancing and batched segment-vertex incidence queries.
// Pure C++20, compiled identically on native and Emscripten/WASM targets.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace adacpp::seed_balance {

struct BalanceResult {
    std::vector<int> ndiv;
    std::vector<int> dropped_cells;
    std::vector<std::vector<int>> dropped_sides;
    std::vector<std::vector<std::vector<int>>> dropped_rails;
    int iterations = 0;
};

namespace detail {

struct Link {
    int es = 0;
    int ed = 0;
    int ci = 0; // index into input cell arrays
    int al = 0; // 2: strict amp (len(src) > len(dst)), 1: multi-edge (len(src) >= 2), 0: 1:1
};

inline std::vector<int> hot_scc_culprits(int n_edges, const std::vector<Link> &links,
                                         const std::vector<uint8_t> &hot_edges, const std::vector<int> &cell_ids) {
    if (links.empty() || n_edges <= 0)
        return {};

    std::vector<std::vector<int>> adj(static_cast<size_t>(n_edges));
    std::vector<std::vector<int>> radj(static_cast<size_t>(n_edges));
    std::vector<uint8_t> in_graph(static_cast<size_t>(n_edges), 0);
    std::vector<uint8_t> self_loop(static_cast<size_t>(n_edges), 0);

    for (const Link &lnk : links) {
        adj[static_cast<size_t>(lnk.es)].push_back(lnk.ed);
        radj[static_cast<size_t>(lnk.ed)].push_back(lnk.es);
        in_graph[static_cast<size_t>(lnk.es)] = 1;
        in_graph[static_cast<size_t>(lnk.ed)] = 1;
        if (lnk.es == lnk.ed)
            self_loop[static_cast<size_t>(lnk.es)] = 1;
    }

    std::vector<int> nodes;
    for (int u = 0; u < n_edges; ++u) {
        if (!in_graph[static_cast<size_t>(u)])
            continue;
        nodes.push_back(u);
        auto &a = adj[static_cast<size_t>(u)];
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
        auto &ra = radj[static_cast<size_t>(u)];
        std::sort(ra.begin(), ra.end());
        ra.erase(std::unique(ra.begin(), ra.end()), ra.end());
    }
    if (nodes.empty())
        return {};

    // Kosaraju pass 1: iterative DFS post-order on adj.
    std::vector<uint8_t> seen(static_cast<size_t>(n_edges), 0);
    std::vector<int> order;
    order.reserve(nodes.size());
    std::vector<std::pair<int, size_t>> stack;
    for (int start : nodes) {
        if (seen[static_cast<size_t>(start)])
            continue;
        seen[static_cast<size_t>(start)] = 1;
        stack.emplace_back(start, 0);
        while (!stack.empty()) {
            auto &[u, idx] = stack.back();
            const auto &nb = adj[static_cast<size_t>(u)];
            if (idx < nb.size()) {
                const int nxt = nb[idx++];
                if (!seen[static_cast<size_t>(nxt)]) {
                    seen[static_cast<size_t>(nxt)] = 1;
                    stack.emplace_back(nxt, 0);
                }
            } else {
                order.push_back(u);
                stack.pop_back();
            }
        }
    }

    // Kosaraju pass 2: iterative DFS on radj in reverse finish order.
    std::vector<int> comp_id(static_cast<size_t>(n_edges), -1);
    std::vector<uint8_t> hot_scc;
    std::vector<int> rstack;
    int cid = 0;
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const int start = *it;
        if (comp_id[static_cast<size_t>(start)] >= 0)
            continue;
        comp_id[static_cast<size_t>(start)] = cid;
        rstack.push_back(start);
        size_t comp_size = 0;
        bool has_hot = false;
        while (!rstack.empty()) {
            const int u = rstack.back();
            rstack.pop_back();
            ++comp_size;
            if (hot_edges[static_cast<size_t>(u)])
                has_hot = true;
            for (int nxt : radj[static_cast<size_t>(u)]) {
                if (comp_id[static_cast<size_t>(nxt)] < 0) {
                    comp_id[static_cast<size_t>(nxt)] = cid;
                    rstack.push_back(nxt);
                }
            }
        }
        const bool non_trivial = (comp_size >= 2) || (self_loop[static_cast<size_t>(start)] != 0);
        hot_scc.push_back((non_trivial && has_hot) ? 1 : 0);
        ++cid;
    }

    bool any_hot_scc = false;
    for (uint8_t h : hot_scc) {
        if (h) {
            any_hot_scc = true;
            break;
        }
    }
    if (!any_hot_scc)
        return {};

    std::array<std::vector<int>, 3> by_level;
    for (const Link &lnk : links) {
        const int cs = comp_id[static_cast<size_t>(lnk.es)];
        const int cd = comp_id[static_cast<size_t>(lnk.ed)];
        if (cs >= 0 && cs == cd && hot_scc[static_cast<size_t>(cs)]) {
            if (lnk.al >= 0 && lnk.al <= 2)
                by_level[static_cast<size_t>(lnk.al)].push_back(lnk.ci);
        }
    }

    for (int lvl = 2; lvl >= 0; --lvl) {
        auto &vec = by_level[static_cast<size_t>(lvl)];
        if (!vec.empty()) {
            std::sort(vec.begin(), vec.end(), [&](int a, int b) {
                return cell_ids[static_cast<size_t>(a)] < cell_ids[static_cast<size_t>(b)];
            });
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
            return vec;
        }
    }
    return {};
}

inline bool is_strict_subset(const std::vector<int> &a_sorted, const std::vector<int> &b_sorted) noexcept {
    if (a_sorted.size() >= b_sorted.size())
        return false;
    return std::includes(b_sorted.begin(), b_sorted.end(), a_sorted.begin(), a_sorted.end());
}

} // namespace detail

inline BalanceResult
balance_sweep_seeds(int n_edges, const std::vector<int> &base_ndiv, const std::vector<double> &edge_len,
                    const std::vector<int> &cell_ids, const std::vector<double> &cell_vols,
                    const std::vector<std::vector<std::vector<int>>> &cell_rails,
                    const std::vector<std::vector<std::pair<std::vector<int>, std::vector<int>>>> &cell_rail_pairs,
                    const std::vector<std::vector<std::tuple<int, std::vector<int>, std::vector<int>>>> &cell_sides,
                    const std::vector<int> &cell_nlmin, int max_rounds = 80, int max_cap = 600, int step = 2) {

    if (n_edges < 0)
        throw std::invalid_argument("balance_sweep_seeds: n_edges must be >= 0");
    if (step != 1 && step != 2)
        throw std::invalid_argument("balance_sweep_seeds: step must be 1 or 2");
    if (static_cast<int>(base_ndiv.size()) != n_edges || static_cast<int>(edge_len.size()) != n_edges)
        throw std::invalid_argument("balance_sweep_seeds: base_ndiv and edge_len must have length n_edges");

    const size_t n_cells = cell_ids.size();
    if (cell_vols.size() != n_cells || cell_rails.size() != n_cells || cell_rail_pairs.size() != n_cells ||
        cell_sides.size() != n_cells || cell_nlmin.size() != n_cells) {
        throw std::invalid_argument("balance_sweep_seeds: all cell arrays must have the same length");
    }

    auto check_chain = [&](const std::vector<int> &ch) {
        for (int e : ch) {
            if (e < 0 || e >= n_edges)
                throw std::out_of_range("balance_sweep_seeds: edge id out of range");
        }
    };
    for (size_t ci = 0; ci < n_cells; ++ci) {
        for (const auto &r : cell_rails[ci])
            check_chain(r);
        for (const auto &rp : cell_rail_pairs[ci]) {
            check_chain(rp.first);
            check_chain(rp.second);
        }
        for (const auto &sd : cell_sides[ci]) {
            check_chain(std::get<1>(sd));
            check_chain(std::get<2>(sd));
        }
    }

    BalanceResult res;
    res.ndiv = base_ndiv;
    res.iterations = 0;

    std::vector<uint8_t> active(n_cells, 1);

    // Pre-pass: drop cells with a side face whose unique bottom/top edge sets are strict subsets of each other.
    for (size_t ci = 0; ci < n_cells; ++ci) {
        std::vector<int> bad_sides;
        for (const auto &sd : cell_sides[ci]) {
            const int fid = std::get<0>(sd);
            std::vector<int> sb = std::get<1>(sd);
            std::vector<int> st = std::get<2>(sd);
            std::sort(sb.begin(), sb.end());
            sb.erase(std::unique(sb.begin(), sb.end()), sb.end());
            std::sort(st.begin(), st.end());
            st.erase(std::unique(st.begin(), st.end()), st.end());
            if (!sb.empty() && !st.empty() && (detail::is_strict_subset(sb, st) || detail::is_strict_subset(st, sb))) {
                bad_sides.push_back(fid);
            }
        }
        if (!bad_sides.empty()) {
            std::sort(bad_sides.begin(), bad_sides.end());
            bad_sides.erase(std::unique(bad_sides.begin(), bad_sides.end()), bad_sides.end());
            active[ci] = 0;
            res.dropped_cells.push_back(cell_ids[ci]);
            res.dropped_sides.push_back(std::move(bad_sides));
            res.dropped_rails.emplace_back();
        }
    }

    std::vector<int> ndiv;
    auto total = [&](const std::vector<int> &ch) -> int64_t {
        int64_t s = 0;
        for (int e : ch)
            s += ndiv[static_cast<size_t>(e)];
        return s;
    };

    auto lift = [&](const std::vector<int> &ch, int64_t target) {
        if (ch.empty())
            return;
        const int64_t rem = target - total(ch);
        if (rem <= 0)
            return;
        if (ch.size() == 1) {
            ndiv[static_cast<size_t>(ch[0])] += static_cast<int>(step == 2 ? (rem + (rem % 2)) : rem);
            return;
        }
        if (rem > static_cast<int64_t>(4 * ch.size())) {
            double ltot = 0.0;
            for (int e : ch)
                ltot += std::max(edge_len[static_cast<size_t>(e)], 1e-12);
            for (int e : ch) {
                const double le = std::max(edge_len[static_cast<size_t>(e)], 1e-12);
                const int64_t add = static_cast<int64_t>(static_cast<double>(target) * le / ltot) -
                                    static_cast<int64_t>(ndiv[static_cast<size_t>(e)]);
                if (add >= step)
                    ndiv[static_cast<size_t>(e)] += static_cast<int>(step == 2 ? (add - (add % 2)) : add);
            }
        }
        while (total(ch) < target) {
            int best_e = ch[0];
            double best_ratio =
                edge_len[static_cast<size_t>(best_e)] / static_cast<double>(ndiv[static_cast<size_t>(best_e)]);
            for (size_t k = 1; k < ch.size(); ++k) {
                const int e = ch[k];
                const double r = edge_len[static_cast<size_t>(e)] / static_cast<double>(ndiv[static_cast<size_t>(e)]);
                if (r > best_ratio) {
                    best_ratio = r;
                    best_e = e;
                }
            }
            ndiv[static_cast<size_t>(best_e)] += step;
        }
    };

    for (;;) {
        ndiv = base_ndiv;
        std::vector<std::vector<int>> hist_ndiv;
        std::vector<std::vector<detail::Link>> hist_links;
        if (max_rounds > 0) {
            hist_ndiv.reserve(static_cast<size_t>(max_rounds));
            hist_links.reserve(static_cast<size_t>(max_rounds));
        }

        std::vector<uint8_t> is_lifting(n_cells, 0);
        std::vector<uint8_t> is_amp(n_cells, 0);
        std::vector<std::set<int>> lift_sides(n_cells);
        std::vector<std::set<std::vector<int>>> lift_rails(n_cells);
        std::vector<std::vector<int>> lifted_edges(n_cells);
        std::vector<std::vector<int>> amp_edges(n_cells);
        bool any_lifting = false;

        for (int it = 0; it < max_rounds; ++it) {
            hist_ndiv.push_back(ndiv);
            std::fill(is_lifting.begin(), is_lifting.end(), 0);
            std::fill(is_amp.begin(), is_amp.end(), 0);
            for (size_t ci = 0; ci < n_cells; ++ci) {
                lift_sides[ci].clear();
                lift_rails[ci].clear();
                lifted_edges[ci].clear();
                amp_edges[ci].clear();
            }
            any_lifting = false;
            std::vector<detail::Link> it_links;

            for (size_t ci = 0; ci < n_cells; ++ci) {
                if (!active[ci])
                    continue;

                // Rails of the cell.
                const auto &rails = cell_rails[ci];
                if (!rails.empty()) {
                    size_t best_idx = 0;
                    int64_t best_t = total(rails[0]);
                    for (size_t ri = 1; ri < rails.size(); ++ri) {
                        const int64_t rt = total(rails[ri]);
                        if (rt > best_t) {
                            best_t = rt;
                            best_idx = ri;
                        }
                    }
                    const auto &best_r = rails[best_idx];
                    const int64_t tr = std::max<int64_t>(best_t, cell_nlmin[ci]);
                    for (const auto &r : rails) {
                        if (total(r) < tr) {
                            lift(r, tr);
                            is_lifting[ci] = 1;
                            any_lifting = true;
                            lift_rails[ci].insert(r);
                            lifted_edges[ci].insert(lifted_edges[ci].end(), r.begin(), r.end());
                            if (total(best_r) == tr) {
                                const int al = (best_r.size() > r.size()) ? 2 : (best_r.size() >= 2 ? 1 : 0);
                                for (int es : best_r) {
                                    for (int ed : r)
                                        it_links.push_back({es, ed, static_cast<int>(ci), al});
                                }
                                if (al == 2) {
                                    is_amp[ci] = 1;
                                    amp_edges[ci].insert(amp_edges[ci].end(), r.begin(), r.end());
                                }
                            }
                        }
                    }
                }

                // Stacked-side rail pairs.
                for (const auto &rp : cell_rail_pairs[ci]) {
                    const auto &r1 = rp.first;
                    const auto &r2 = rp.second;
                    const int64_t t1 = total(r1);
                    const int64_t t2 = total(r2);
                    if (t1 != t2) {
                        const auto &src = (t1 > t2) ? r1 : r2;
                        const auto &dst = (t1 > t2) ? r2 : r1;
                        lift(dst, std::max(t1, t2));
                        is_lifting[ci] = 1;
                        any_lifting = true;
                        lifted_edges[ci].insert(lifted_edges[ci].end(), dst.begin(), dst.end());
                        const int al = (src.size() > dst.size()) ? 2 : (src.size() >= 2 ? 1 : 0);
                        for (int es : src) {
                            for (int ed : dst)
                                it_links.push_back({es, ed, static_cast<int>(ci), al});
                        }
                        if (al == 2) {
                            is_amp[ci] = 1;
                            amp_edges[ci].insert(amp_edges[ci].end(), dst.begin(), dst.end());
                        }
                    }
                }

                // Side faces (bottom vs top edge chains).
                for (const auto &sd : cell_sides[ci]) {
                    const int fid = std::get<0>(sd);
                    const auto &b = std::get<1>(sd);
                    const auto &t = std::get<2>(sd);
                    const int64_t tb = total(b);
                    const int64_t tt = total(t);
                    if (tb != tt) {
                        const auto &src = (tb > tt) ? b : t;
                        const auto &dst = (tb > tt) ? t : b;
                        lift(dst, std::max(tb, tt));
                        is_lifting[ci] = 1;
                        any_lifting = true;
                        lift_sides[ci].insert(fid);
                        lifted_edges[ci].insert(lifted_edges[ci].end(), dst.begin(), dst.end());
                        const int al = (src.size() > dst.size()) ? 2 : (src.size() >= 2 ? 1 : 0);
                        for (int es : src) {
                            for (int ed : dst)
                                it_links.push_back({es, ed, static_cast<int>(ci), al});
                        }
                        if (al == 2) {
                            is_amp[ci] = 1;
                            amp_edges[ci].insert(amp_edges[ci].end(), dst.begin(), dst.end());
                        }
                    }
                }
            }

            hist_links.push_back(std::move(it_links));
            ++res.iterations;
            if (!any_lifting)
                break;
            int cur_max = 0;
            for (int v : ndiv)
                cur_max = std::max(cur_max, v);
            if (cur_max > max_cap)
                break;
        }

        if (!any_lifting)
            break;

        const size_t mid_idx = hist_ndiv.size() / 2;
        const std::vector<int> &ref_ndiv = hist_ndiv.empty() ? base_ndiv : hist_ndiv[mid_idx];
        std::vector<int> growth(static_cast<size_t>(n_edges), 0);
        int max_g = 0;
        for (int e = 0; e < n_edges; ++e) {
            const int g = ndiv[static_cast<size_t>(e)] - ref_ndiv[static_cast<size_t>(e)];
            growth[static_cast<size_t>(e)] = g;
            if (g > max_g)
                max_g = g;
        }
        const double hot_thresh = std::max(2.0, 0.5 * static_cast<double>(max_g));
        std::vector<uint8_t> hot_edges(static_cast<size_t>(n_edges), 0);
        for (int e = 0; e < n_edges; ++e) {
            if (static_cast<double>(growth[static_cast<size_t>(e)]) >= hot_thresh)
                hot_edges[static_cast<size_t>(e)] = 1;
        }

        std::vector<detail::Link> tail_links;
        for (size_t hi = mid_idx; hi < hist_links.size(); ++hi) {
            tail_links.insert(tail_links.end(), hist_links[hi].begin(), hist_links[hi].end());
        }

        auto sort_by_cell_id = [&](std::vector<int> &vec) {
            std::sort(vec.begin(), vec.end(), [&](int a, int b) {
                return cell_ids[static_cast<size_t>(a)] < cell_ids[static_cast<size_t>(b)];
            });
        };

        std::vector<int> culprits = detail::hot_scc_culprits(n_edges, tail_links, hot_edges, cell_ids);
        if (culprits.empty()) {
            for (size_t ci = 0; ci < n_cells; ++ci) {
                if (!is_amp[ci])
                    continue;
                for (int e : amp_edges[ci]) {
                    if (hot_edges[static_cast<size_t>(e)]) {
                        culprits.push_back(static_cast<int>(ci));
                        break;
                    }
                }
            }
            sort_by_cell_id(culprits);
        }
        if (culprits.empty()) {
            for (size_t ci = 0; ci < n_cells; ++ci) {
                if (is_amp[ci])
                    culprits.push_back(static_cast<int>(ci));
            }
            sort_by_cell_id(culprits);
        }
        if (culprits.empty()) {
            for (size_t ci = 0; ci < n_cells; ++ci) {
                if (!is_lifting[ci])
                    continue;
                for (int e : lifted_edges[ci]) {
                    if (hot_edges[static_cast<size_t>(e)]) {
                        culprits.push_back(static_cast<int>(ci));
                        break;
                    }
                }
            }
            sort_by_cell_id(culprits);
        }
        if (culprits.empty()) {
            for (size_t ci = 0; ci < n_cells; ++ci) {
                if (is_lifting[ci])
                    culprits.push_back(static_cast<int>(ci));
            }
            sort_by_cell_id(culprits);
        }

        if (culprits.empty())
            break;

        int drop_ci = culprits[0];
        double min_vol = cell_vols[static_cast<size_t>(drop_ci)];
        for (size_t k = 1; k < culprits.size(); ++k) {
            const int ci = culprits[k];
            if (cell_vols[static_cast<size_t>(ci)] < min_vol) {
                min_vol = cell_vols[static_cast<size_t>(ci)];
                drop_ci = ci;
            }
        }

        active[static_cast<size_t>(drop_ci)] = 0;
        res.dropped_cells.push_back(cell_ids[static_cast<size_t>(drop_ci)]);
        res.dropped_sides.emplace_back(lift_sides[static_cast<size_t>(drop_ci)].begin(),
                                       lift_sides[static_cast<size_t>(drop_ci)].end());
        res.dropped_rails.emplace_back(lift_rails[static_cast<size_t>(drop_ci)].begin(),
                                       lift_rails[static_cast<size_t>(drop_ci)].end());
    }

    res.ndiv = std::move(ndiv);
    return res;
}

// Batched segment-vertex incidence query using a 3D uniform CSR grid with dominant-axis slab walk.
// For each segment (s, e), returns all cluster indices k (k != s, k != e) with 0 < t < L and
// perpendicular distance < tol, sorted by (t, k) ascending.
inline std::vector<std::vector<int>> vt_on_segment_batch(const double *rep_xyz, size_t n_verts, const int32_t *segs_se,
                                                         size_t n_segs, double tol) {
    std::vector<std::vector<int>> out(n_segs);
    if (n_segs == 0 || n_verts == 0 || !(tol > 0.0))
        return out;

    for (size_t ei = 0; ei < n_segs; ++ei) {
        const int32_t s = segs_se[2 * ei];
        const int32_t e = segs_se[2 * ei + 1];
        if (s < 0 || static_cast<size_t>(s) >= n_verts || e < 0 || static_cast<size_t>(e) >= n_verts)
            throw std::out_of_range("vt_on_segment_batch: segment vertex index out of range");
    }

    // Small vertex count: direct scan avoids grid setup overhead.
    if (n_verts <= 64) {
        std::vector<std::pair<double, int>> hits;
        for (size_t ei = 0; ei < n_segs; ++ei) {
            const int s = segs_se[2 * ei];
            const int e = segs_se[2 * ei + 1];
            const double psx = rep_xyz[3 * static_cast<size_t>(s)];
            const double psy = rep_xyz[3 * static_cast<size_t>(s) + 1];
            const double psz = rep_xyz[3 * static_cast<size_t>(s) + 2];
            const double dx = rep_xyz[3 * static_cast<size_t>(e)] - psx;
            const double dy = rep_xyz[3 * static_cast<size_t>(e) + 1] - psy;
            const double dz = rep_xyz[3 * static_cast<size_t>(e) + 2] - psz;
            const double L = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(L > 0.0))
                continue;
            const double ux = dx / L, uy = dy / L, uz = dz / L;
            hits.clear();
            for (size_t k = 0; k < n_verts; ++k) {
                if (static_cast<int>(k) == s || static_cast<int>(k) == e)
                    continue;
                const double wx = rep_xyz[3 * k] - psx;
                const double wy = rep_xyz[3 * k + 1] - psy;
                const double wz = rep_xyz[3 * k + 2] - psz;
                const double t = wx * ux + wy * uy + wz * uz;
                if (!(t > 0.0 && t < L))
                    continue;
                const double rx = wx - t * ux;
                const double ry = wy - t * uy;
                const double rz = wz - t * uz;
                const double dist = std::sqrt(rx * rx + ry * ry + rz * rz);
                if (dist < tol)
                    hits.emplace_back(t, static_cast<int>(k));
            }
            if (!hits.empty()) {
                std::sort(hits.begin(), hits.end());
                out[ei].reserve(hits.size());
                for (const auto &h : hits)
                    out[ei].push_back(h.second);
            }
        }
        return out;
    }

    // Build 3D uniform CSR grid over rep's bounding box (at most 32 cells per axis -> <= 32768 cells).
    double bmin[3] = {rep_xyz[0], rep_xyz[1], rep_xyz[2]};
    double bmax[3] = {rep_xyz[0], rep_xyz[1], rep_xyz[2]};
    for (size_t k = 1; k < n_verts; ++k) {
        for (int a = 0; a < 3; ++a) {
            const double v = rep_xyz[3 * k + static_cast<size_t>(a)];
            if (v < bmin[a])
                bmin[a] = v;
            if (v > bmax[a])
                bmax[a] = v;
        }
    }
    const double ext[3] = {bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]};
    const double max_ext = std::max({ext[0], ext[1], ext[2]});
    const double diag = std::sqrt(ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]);
    const double h = std::max(tol * 4.0, (max_ext * 1.0001) / 32.0);
    const double inv_h = (h > 0.0) ? (1.0 / h) : 0.0;

    int nc[3];
    for (int a = 0; a < 3; ++a) {
        const int c = (h > 0.0) ? (static_cast<int>(std::floor(ext[a] * inv_h)) + 1) : 1;
        nc[a] = std::clamp(c, 1, 32);
    }
    const size_t n_cells_grid = static_cast<size_t>(nc[0]) * static_cast<size_t>(nc[1]) * static_cast<size_t>(nc[2]);
    const size_t stride_y = static_cast<size_t>(nc[2]);
    const size_t stride_x = static_cast<size_t>(nc[1]) * stride_y;

    auto cell_coord = [&](double v, int a) -> int {
        const int idx = static_cast<int>(std::floor((v - bmin[a]) * inv_h));
        return std::clamp(idx, 0, nc[a] - 1);
    };
    auto flat_cell = [&](int ix, int iy, int iz) -> size_t {
        return static_cast<size_t>(ix) * stride_x + static_cast<size_t>(iy) * stride_y + static_cast<size_t>(iz);
    };

    std::vector<uint32_t> offsets(n_cells_grid + 1, 0);
    std::vector<size_t> pt_cell(n_verts);
    for (size_t k = 0; k < n_verts; ++k) {
        const size_t fc = flat_cell(cell_coord(rep_xyz[3 * k], 0), cell_coord(rep_xyz[3 * k + 1], 1),
                                    cell_coord(rep_xyz[3 * k + 2], 2));
        pt_cell[k] = fc;
        ++offsets[fc + 1];
    }
    for (size_t c = 0; c < n_cells_grid; ++c)
        offsets[c + 1] += offsets[c];

    std::vector<int> grid_pts(n_verts);
    std::vector<uint32_t> write_pos(offsets.begin(), offsets.begin() + static_cast<ptrdiff_t>(n_cells_grid));
    for (size_t k = 0; k < n_verts; ++k) {
        grid_pts[write_pos[pt_cell[k]]++] = static_cast<int>(k);
    }

    const double pad_base = tol + 1e-11 * std::max(1.0, diag) + 1e-12;
    std::vector<std::pair<double, int>> hits;

    for (size_t ei = 0; ei < n_segs; ++ei) {
        const int s = segs_se[2 * ei];
        const int e = segs_se[2 * ei + 1];
        const double ps[3] = {rep_xyz[3 * static_cast<size_t>(s)], rep_xyz[3 * static_cast<size_t>(s) + 1],
                              rep_xyz[3 * static_cast<size_t>(s) + 2]};
        const double pe[3] = {rep_xyz[3 * static_cast<size_t>(e)], rep_xyz[3 * static_cast<size_t>(e) + 1],
                              rep_xyz[3 * static_cast<size_t>(e) + 2]};
        const double d[3] = {pe[0] - ps[0], pe[1] - ps[1], pe[2] - ps[2]};
        const double L = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (!(L > 0.0))
            continue;
        const double u[3] = {d[0] / L, d[1] / L, d[2] / L};
        const double pad = pad_base + 1e-12 * L;

        // Walk slices along the segment's dominant axis; each slice only touches <= ~3x3 cells in the other two axes.
        int dom = 0;
        if (std::abs(d[1]) > std::abs(d[dom]))
            dom = 1;
        if (std::abs(d[2]) > std::abs(d[dom]))
            dom = 2;
        const int a1 = (dom + 1) % 3;
        const int a2 = (dom + 2) % 3;

        const double dom_lo_val = std::min(ps[dom], pe[dom]) - pad;
        const double dom_hi_val = std::max(ps[dom], pe[dom]) + pad;
        const int i_dom_lo = cell_coord(dom_lo_val, dom);
        const int i_dom_hi = cell_coord(dom_hi_val, dom);
        const double inv_ddom = 1.0 / d[dom]; // |d[dom]| >= L / sqrt(3) > 0

        hits.clear();
        int idx[3];
        for (int id = i_dom_lo; id <= i_dom_hi; ++id) {
            double slab_lo = bmin[dom] + static_cast<double>(id) * h - pad;
            double slab_hi = bmin[dom] + static_cast<double>(id + 1) * h + pad;
            if (id == 0)
                slab_lo = std::min(slab_lo, bmin[dom] - pad);
            if (id == nc[dom] - 1)
                slab_hi = std::max(slab_hi, bmax[dom] + pad);
            double s0 = (slab_lo - ps[dom]) * inv_ddom;
            double s1 = (slab_hi - ps[dom]) * inv_ddom;
            if (s0 > s1)
                std::swap(s0, s1);
            s0 = std::clamp(s0, 0.0, 1.0);
            s1 = std::clamp(s1, 0.0, 1.0);

            const double q1a = ps[a1] + s0 * d[a1];
            const double q1b = ps[a1] + s1 * d[a1];
            const int i1_lo = cell_coord(std::min(q1a, q1b) - pad, a1);
            const int i1_hi = cell_coord(std::max(q1a, q1b) + pad, a1);

            const double q2a = ps[a2] + s0 * d[a2];
            const double q2b = ps[a2] + s1 * d[a2];
            const int i2_lo = cell_coord(std::min(q2a, q2b) - pad, a2);
            const int i2_hi = cell_coord(std::max(q2a, q2b) + pad, a2);

            idx[dom] = id;
            for (int i1 = i1_lo; i1 <= i1_hi; ++i1) {
                idx[a1] = i1;
                for (int i2 = i2_lo; i2 <= i2_hi; ++i2) {
                    idx[a2] = i2;
                    const size_t fc = flat_cell(idx[0], idx[1], idx[2]);
                    const uint32_t beg = offsets[fc];
                    const uint32_t end_off = offsets[fc + 1];
                    for (uint32_t p = beg; p < end_off; ++p) {
                        const int k = grid_pts[p];
                        if (k == s || k == e)
                            continue;
                        const double wx = rep_xyz[3 * static_cast<size_t>(k)] - ps[0];
                        const double wy = rep_xyz[3 * static_cast<size_t>(k) + 1] - ps[1];
                        const double wz = rep_xyz[3 * static_cast<size_t>(k) + 2] - ps[2];
                        const double t = wx * u[0] + wy * u[1] + wz * u[2];
                        if (!(t > 0.0 && t < L))
                            continue;
                        const double rx = wx - t * u[0];
                        const double ry = wy - t * u[1];
                        const double rz = wz - t * u[2];
                        const double dist = std::sqrt(rx * rx + ry * ry + rz * rz);
                        if (dist < tol)
                            hits.emplace_back(t, k);
                    }
                }
            }
        }

        if (!hits.empty()) {
            std::sort(hits.begin(), hits.end());
            out[ei].reserve(hits.size());
            for (const auto &hv : hits)
                out[ei].push_back(hv.second);
        }
    }

    return out;
}

} // namespace adacpp::seed_balance

#endif // ADACPP_CAD_SEED_BALANCE_H
