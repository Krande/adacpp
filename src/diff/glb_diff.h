#pragma once
// Streaming-friendly GLB model diff core (OCC-free). Drop-in producer for adapy's diff @utility:
// compute a per-element summary table for two GLBs, match them, and emit (a) a colour-op list keyed
// by the GLB draw-range node_id (== frontend rangeId) and (b) the node_ids whose geometry is unique
// to the ref (for an overlay GLB). Peak memory is one model at a time (never both), and only the
// per-element SUMMARY (centroid/area/bbox), not whole geometry, is retained for matching.
//
// Portability: the GLB -> ElementSummary fold (`summarize_glb` in glb_diff_native.h) is the only
// native-specific part (tinygltf, non-wasm build); the diff logic (`diff_summaries`) here is plain
// portable C++ so the wasm target can swap in a tinygltf-free reader and feed the same summaries.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace adacpp {
namespace gdiff {

// ── per-element summary (the only thing kept for matching) ───────────────────────────────────────
struct ElementSummary {
    std::string node_id; // GLB draw-range key == frontend rangeId
    std::string name;    // id_hierarchy[node_id][0]
    std::string guid;    // ADA_EXT_data object_guids[name] (may be empty)
    std::string etype;   // object_metadata[name].type (may be empty)
    // Not finite, so at no place, for an element without any point (a draw range of less than a triangle).
    std::array<double, 3> centroid{std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(),
                                   std::numeric_limits<double>::quiet_NaN()};
    std::array<double, 3> bbox_min{0, 0, 0};
    std::array<double, 3> bbox_max{0, 0, 0};
    double area = 0.0; // summed triangle area
    uint32_t tri_count = 0;
    uint64_t meta_sig = 0; // hash of {section, material, thickness} for the MODIFIED test
};

enum class Status : uint8_t { Unchanged = 0, Added = 1, Removed = 2, Modified = 3 };
enum class Mode : uint8_t { ByName, ByGuid, ByCentroid, ByProperty, NameThenCentroid };

// Match-mode names as the Python and wasm drivers spell them. Anything else is an error: silently
// falling back to a default would hide a typo behind a plausible-looking diff.
inline Mode parse_mode(const std::string &s) {
    if (s == "byName")
        return Mode::ByName;
    if (s == "byGuid")
        return Mode::ByGuid;
    if (s == "byCentroid")
        return Mode::ByCentroid;
    if (s == "byProperty")
        return Mode::ByProperty;
    if (s == "nameThenCentroid")
        return Mode::NameThenCentroid;
    throw std::invalid_argument("unknown GLB diff mode '" + s +
                                "' (valid: byName, byGuid, byCentroid, byProperty, nameThenCentroid)");
}

struct DiffOp {
    std::string node_id; // SCENE node_id
    Status status;
};
struct DiffResult {
    std::vector<DiffOp> ops;                   // added / modified / unchanged (scene node_ids)
    std::vector<std::string> removed_node_ids; // REF-only node_ids (overlay extraction)
    std::vector<std::string> added_node_ids;   // SCENE-only node_ids (optional standalone overlay)
    uint32_t n_added = 0, n_removed = 0, n_modified = 0, n_unchanged = 0;
};

// The distance within which two centres are the same place. Zero and less stand for 1e-6. One that isn't a finite
// number is an error in every mode: compared with a distance, it would match everything or nothing.
inline double match_distance(double tol) {
    if (!std::isfinite(tol))
        throw std::invalid_argument("the GLB diff tolerance must be a finite number, not " + std::to_string(tol));
    return tol > 0 ? tol : 1e-6;
}

// ── matching by centre ───────────────────────────────────────────────────────────────────────────
using Centre = std::array<double, 3>;
constexpr size_t _none = SIZE_MAX;

inline double _distance2(const Centre &a, const Centre &b) {
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x * x + y * y + z * z;
}

// Some elements of one file, grouped by centre: a place is one centre with every element that has exactly this one.
// Places ascend by centre and the elements of a place by name, then node id, so the order in the file has no effect.
// Elements whose centre isn't finite are at no place.
struct Places {
    std::vector<Centre> centre;
    std::vector<size_t> elements;    // place p holds elements[first[p] .. last[p]): the ones not matched yet
    std::vector<size_t> first, last; // per place

    Places(const std::vector<ElementSummary> &all, const std::vector<size_t> &which) {
        std::vector<std::pair<Centre, size_t>> at;
        at.reserve(which.size());
        for (size_t i : which) {
            const Centre &c = all[i].centroid;
            if (std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]))
                at.push_back({c, i});
        }
        std::sort(at.begin(), at.end(), [&](const auto &a, const auto &b) {
            if (a.first != b.first)
                return a.first < b.first;
            const ElementSummary &x = all[a.second], &y = all[b.second];
            return std::tie(x.name, x.node_id) < std::tie(y.name, y.node_id);
        });
        elements.reserve(at.size());
        for (const auto &[c, i] : at) {
            if (centre.empty() || centre.back() != c) {
                centre.push_back(c);
                first.push_back(elements.size());
                last.push_back(elements.size());
            }
            elements.push_back(i);
            ++last.back();
        }
    }
    size_t left(size_t place) const {
        return last[place] - first[place];
    }
};

// k-d tree over the places that have elements left: the nearest one within a distance, and removal. The boxes shrink
// with every removal, so a search never walks through emptied parts.
class PlaceTree {
public:
    struct Found {
        size_t place;
        double distance2;
    };

    explicit PlaceTree(const Places &places) : slot_(places.centre.size(), _none) {
        for (size_t p = 0; p < places.centre.size(); ++p)
            if (places.left(p))
                order_.push_back(p);
        if (order_.empty())
            return;
        leaf_.resize(order_.size());
        build(places.centre, 0, order_.size(), _none);
        at_.reserve(order_.size());
        for (size_t i = 0; i < order_.size(); ++i) {
            at_.push_back(places.centre[order_[i]]);
            slot_[order_[i]] = i;
        }
        for (size_t n = nodes_.size(); n-- > 0;) // the children of a node come after it
            fit(nodes_[n]);
    }

    // The places that were in the tree at the start, neighbours close to each other.
    const std::vector<size_t> &order() const {
        return order_;
    }

    // The place nearest to ``c`` at no more than the square root of ``limit2``, or _none; the lowest of equally near
    // ones.
    Found nearest(const Centre &c, double limit2) const {
        Found best{_none, limit2};
        if (!nodes_.empty())
            search(0, c, best);
        return best;
    }

    // The same for a centre that is asked for again and again while places are removed: goes on where it stopped,
    // instead of searching around all that is gone by now. One walk is for one centre and one limit.
    class Walk {
        friend class PlaceTree;
        struct Step {
            double distance2; // of a place, or the least one within a node
            bool is_place;
            size_t index;
            // For a heap with the nearest on top. Nodes go before equally near places: they may hold a lower one.
            bool operator<(const Step &o) const {
                return std::tie(o.distance2, o.is_place, o.index) < std::tie(distance2, is_place, index);
            }
        };
        std::vector<Step> heap;
        bool started = false;
    };
    Found nearest(Walk &walk, const Centre &c, double limit2) const {
        auto push = [&](double d2, bool is_place, size_t index) {
            if (d2 <= limit2) {
                walk.heap.push_back({d2, is_place, index});
                std::push_heap(walk.heap.begin(), walk.heap.end());
            }
        };
        if (!walk.started && !nodes_.empty())
            push(0, false, 0);
        walk.started = true;
        while (!walk.heap.empty()) {
            const typename Walk::Step step = walk.heap.front();
            if (step.is_place && slot_[step.index] != _none)
                return {step.index, step.distance2};
            std::pop_heap(walk.heap.begin(), walk.heap.end());
            walk.heap.pop_back();
            if (step.is_place)
                continue;
            const Node &n = nodes_[step.index];
            if (n.left != _none) {
                push(box_distance2(nodes_[n.left], c), false, n.left);
                push(box_distance2(nodes_[n.right], c), false, n.right);
                continue;
            }
            for (size_t i = n.begin; i < n.end; ++i)
                if (leaf_[i] != _none)
                    push(_distance2(c, at_[i]), true, order_[i]);
        }
        return {_none, limit2};
    }

    void remove(size_t place) {
        const size_t i = slot_[place];
        size_t n = leaf_[i];
        slot_[place] = leaf_[i] = _none;
        for (; n != _none; n = nodes_[n].parent)
            fit(nodes_[n]);
    }

private:
    static constexpr size_t kLeaf = 16;
    struct Node {
        Centre lo, hi;      // around what is left; lo > hi when nothing is
        size_t begin, end;  // leaf: its slots
        size_t left, right; // _none in a leaf
        size_t parent;      // _none in the root
    };

    size_t build(const std::vector<Centre> &centre, size_t begin, size_t end, size_t parent) {
        const size_t n = nodes_.size();
        nodes_.push_back({{}, {}, begin, end, _none, _none, parent});
        if (end - begin <= kLeaf) {
            std::fill(leaf_.begin() + (std::ptrdiff_t) begin, leaf_.begin() + (std::ptrdiff_t) end, n);
            return n;
        }
        Centre lo = centre[order_[begin]], hi = lo;
        for (size_t i = begin; i < end; ++i)
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], centre[order_[i]][k]);
                hi[k] = std::max(hi[k], centre[order_[i]][k]);
            }
        int axis = 0;
        for (int k = 1; k < 3; ++k)
            if (hi[k] - lo[k] > hi[axis] - lo[axis])
                axis = k;
        const size_t mid = begin + (end - begin) / 2;
        std::nth_element(order_.begin() + (std::ptrdiff_t) begin, order_.begin() + (std::ptrdiff_t) mid,
                         order_.begin() + (std::ptrdiff_t) end,
                         [&](size_t a, size_t b) { return centre[a][axis] < centre[b][axis]; });
        const size_t left = build(centre, begin, mid, n), right = build(centre, mid, end, n);
        nodes_[n].left = left;
        nodes_[n].right = right;
        return n;
    }

    void fit(Node &n) const {
        constexpr double inf = std::numeric_limits<double>::infinity();
        n.lo = {inf, inf, inf};
        n.hi = {-inf, -inf, -inf};
        auto cover = [&](const Centre &lo, const Centre &hi) {
            for (int k = 0; k < 3; ++k) {
                n.lo[k] = std::min(n.lo[k], lo[k]);
                n.hi[k] = std::max(n.hi[k], hi[k]);
            }
        };
        if (n.left != _none) {
            cover(nodes_[n.left].lo, nodes_[n.left].hi);
            cover(nodes_[n.right].lo, nodes_[n.right].hi);
            return;
        }
        for (size_t i = n.begin; i < n.end; ++i)
            if (leaf_[i] != _none)
                cover(at_[i], at_[i]);
    }

    // Infinite for a node with nothing left.
    static double box_distance2(const Node &n, const Centre &c) {
        Centre on_box;
        for (int k = 0; k < 3; ++k)
            on_box[k] = c[k] < n.lo[k] ? n.lo[k] : c[k] > n.hi[k] ? n.hi[k] : c[k];
        return _distance2(c, on_box);
    }

    // As deep as the tree: log2 of the number of places.
    void search(size_t node, const Centre &c, Found &best) const {
        const Node &n = nodes_[node];
        if (n.left == _none) {
            for (size_t i = n.begin; i < n.end; ++i) {
                if (leaf_[i] == _none)
                    continue;
                const double d2 = _distance2(c, at_[i]);
                if (d2 < best.distance2 || (d2 == best.distance2 && order_[i] < best.place))
                    best = {order_[i], d2};
            }
            return;
        }
        size_t nearer = n.left, farther = n.right;
        double nearer2 = box_distance2(nodes_[nearer], c), farther2 = box_distance2(nodes_[farther], c);
        if (farther2 < nearer2) {
            std::swap(nearer, farther);
            std::swap(nearer2, farther2);
        }
        if (nearer2 <= best.distance2)
            search(nearer, c, best);
        if (farther2 <= best.distance2)
            search(farther, c, best);
    }

    std::vector<size_t> order_; // per slot its place; a leaf is some slots in a row
    std::vector<Centre> at_;    // per slot its centre
    std::vector<size_t> leaf_;  // per slot its leaf, _none when the place is removed
    std::vector<size_t> slot_;  // per place its slot, _none when it is removed or was never in the tree
    std::vector<Node> nodes_;
};

// Pair up the elements of the places with the same centre on both sides, which is most of two versions of a model:
// the same names first, then what is left in order of name and node id.
inline void _match_same_centres(const std::vector<ElementSummary> &scene, Places &s,
                                const std::vector<ElementSummary> &ref, Places &r, std::vector<size_t> &match) {
    std::vector<size_t> s_rest, r_rest;
    auto keep = [](Places &of, size_t place, const std::vector<size_t> &rest, size_t from) {
        of.first[place] = of.last[place] - (rest.size() - from);
        std::copy(rest.begin() + (std::ptrdiff_t) from, rest.end(),
                  of.elements.begin() + (std::ptrdiff_t) of.first[place]);
    };
    for (size_t sp = 0, rp = 0; sp < s.centre.size() && rp < r.centre.size();) {
        if (s.centre[sp] != r.centre[rp]) {
            ++(s.centre[sp] < r.centre[rp] ? sp : rp);
            continue;
        }
        s_rest.clear();
        r_rest.clear();
        size_t i = s.first[sp], j = r.first[rp];
        while (i < s.last[sp] && j < r.last[rp]) {
            const int order = scene[s.elements[i]].name.compare(ref[r.elements[j]].name);
            if (order == 0)
                match[s.elements[i++]] = r.elements[j++];
            else if (order < 0)
                s_rest.push_back(s.elements[i++]);
            else
                r_rest.push_back(r.elements[j++]);
        }
        while (i < s.last[sp])
            s_rest.push_back(s.elements[i++]);
        while (j < r.last[rp])
            r_rest.push_back(r.elements[j++]);
        const size_t n = std::min(s_rest.size(), r_rest.size());
        for (size_t k = 0; k < n; ++k)
            match[s_rest[k]] = r_rest[k];
        keep(s, sp++, s_rest, n);
        keep(r, rp++, r_rest, n);
    }
}

// Pair the scene and reference elements given by index whose centres are at most ``distance`` apart, into
// ``match[scene index] = reference index``. The closest pair goes first, then the closest of what is left, and so on.
// Equally close pairs go by the scene centre, then the reference centre (x, y, z, the lower first). Elements in the
// very same place pair up by name first; what is left of a place goes by name, then node id.
//
// It takes a number of searches proportional to the number of elements, however many are within the distance of each
// other: two places that are each other's nearest are a pair whatever the rest does, and going from a place to its
// nearest, from there to the nearest of that one and so on gets ever closer, so it ends at such a pair.
inline void _match_by_centre(const std::vector<ElementSummary> &scene, const std::vector<size_t> &scene_which,
                             const std::vector<ElementSummary> &ref, const std::vector<size_t> &ref_which,
                             double distance, std::vector<size_t> &match) {
    struct Side {
        Places places;
        PlaceTree tree;
        std::unordered_map<size_t, PlaceTree::Walk>
            walks; // through the other side's tree, of places with many elements
    };
    constexpr size_t kMany = 64;
    Places s_places(scene, scene_which), r_places(ref, ref_which);
    _match_same_centres(scene, s_places, ref, r_places, match);
    PlaceTree s_tree(s_places), r_tree(r_places);
    if (s_tree.order().empty() || r_tree.order().empty())
        return;
    Side s{std::move(s_places), std::move(s_tree), {}}, r{std::move(r_places), std::move(r_tree), {}};

    const double limit2 = std::min(distance * distance, std::numeric_limits<double>::max());
    auto nearest = [limit2](Side &from, size_t place, const Side &to, double within2) {
        const Centre &c = from.places.centre[place];
        auto walk = from.walks.find(place);
        if (walk == from.walks.end()) {
            if (from.places.left(place) <= kMany)
                return to.tree.nearest(c, within2);
            walk = from.walks.try_emplace(place).first;
        }
        return to.tree.nearest(walk->second, c, limit2);
    };
    auto drop_if_empty = [](Side &side, size_t place) {
        if (side.places.left(place))
            return;
        side.tree.remove(place);
        side.walks.erase(place);
    };

    // Places, in turn of the scene and of the reference, each the nearest of the one before, with how near it is.
    std::vector<PlaceTree::Found> chain;
    for (size_t start : s.tree.order()) {
        while (s.places.left(start)) {
            if (chain.empty())
                chain.push_back({start, limit2});
            const bool in_scene = chain.size() % 2 == 1;
            const PlaceTree::Found here = chain.back();
            // The one before is within here.distance2, so nothing further away can be the nearest.
            const PlaceTree::Found next =
                in_scene ? nearest(s, here.place, r, here.distance2) : nearest(r, here.place, s, here.distance2);
            if (next.place == _none) { // only the start: each of the others has the one before it
                chain.clear();
                s.walks.erase(start);
                break;
            }
            if (chain.size() < 2 || chain[chain.size() - 2].place != next.place) {
                chain.push_back(next);
                continue;
            }
            const size_t sp = in_scene ? here.place : next.place, rp = in_scene ? next.place : here.place;
            for (size_t n = std::min(s.places.left(sp), r.places.left(rp)); n > 0; --n)
                match[s.places.elements[s.places.first[sp]++]] = r.places.elements[r.places.first[rp]++];
            drop_if_empty(s, sp);
            drop_if_empty(r, rp);
            chain.resize(chain.size() - 2);
        }
    }
}

// ── matching by name or guid ─────────────────────────────────────────────────────────────────────
inline std::string _match_key(const ElementSummary &e, Mode mode) {
    if (mode == Mode::ByGuid)
        return e.guid.empty() ? ("n:" + e.name) : ("g:" + e.guid);
    return e.name;
}

// Multi-match: group ref by key, consume one ref element per matching scene element (so N instances
// of a shared product name match N ref instances). Returns a per-key bucket of unused ref indices.
struct _Buckets {
    std::unordered_map<std::string, std::vector<size_t>> by_key;
    std::unordered_map<std::string, size_t> cursor; // next unused index within a key's vector

    explicit _Buckets(const std::vector<ElementSummary> &ref, Mode mode) {
        for (size_t i = 0; i < ref.size(); ++i)
            by_key[_match_key(ref[i], mode)].push_back(i);
    }
    // pop the next unused ref index for ``key``, or _none if none left.
    size_t take(const std::string &key) {
        auto it = by_key.find(key);
        if (it == by_key.end())
            return _none;
        size_t &cur = cursor[key];
        return cur < it->second.size() ? it->second[cur++] : _none;
    }
};

// NameThenCentroid's first pass: as many pairs of a name as both files have elements of it. Where one has more, those
// within the distance go first, as by centre, and then the rest by centre, whatever the distance: which ones are left
// for the second pass doesn't depend on the order in the files.
inline void _match_by_name(const std::vector<ElementSummary> &scene, const std::vector<ElementSummary> &ref,
                           double distance, std::vector<size_t> &match) {
    struct Named {
        std::vector<size_t> scene, ref;
    };
    std::unordered_map<std::string_view, Named> names;
    names.reserve(ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
        names[ref[i].name].ref.push_back(i);
    for (size_t i = 0; i < scene.size(); ++i) {
        auto it = names.find(scene[i].name);
        if (it != names.end())
            it->second.scene.push_back(i);
    }
    std::vector<char> ref_used;
    for (auto &[name, of] : names) {
        if (of.scene.empty())
            continue;
        if (of.scene.size() != of.ref.size()) {
            _match_by_centre(scene, of.scene, ref, of.ref, distance, match);
            ref_used.resize(ref.size(), 0);
            for (size_t si : of.scene)
                if (match[si] != _none)
                    ref_used[match[si]] = 1;
            std::erase_if(of.scene, [&](size_t si) { return match[si] != _none; });
            std::erase_if(of.ref, [&](size_t ri) { return ref_used[ri] != 0; });
            auto by_centre = [](const std::vector<ElementSummary> &all) {
                return [&all](size_t a, size_t b) -> bool {
                    for (int k = 0; k < 3; ++k) {
                        const double x = all[a].centroid[k], y = all[b].centroid[k];
                        if (std::isnan(x) || std::isnan(y)) { // after every number
                            if (std::isnan(x) != std::isnan(y))
                                return std::isnan(y);
                        } else if (x != y) {
                            return x < y;
                        }
                    }
                    return all[a].node_id < all[b].node_id;
                };
            };
            std::sort(of.scene.begin(), of.scene.end(), by_centre(scene));
            std::sort(of.ref.begin(), of.ref.end(), by_centre(ref));
        }
        for (size_t k = 0; k < std::min(of.scene.size(), of.ref.size()); ++k)
            match[of.scene[k]] = of.ref[k];
    }
}

// ── the diff ─────────────────────────────────────────────────────────────────────────────────────
// Match scene vs ref into a DiffResult. NameThenCentroid: name first, then centroid for the leftovers.
// Matching by centre doesn't depend on the order of the elements; the lists of the result follow it.
inline DiffResult diff_summaries(const std::vector<ElementSummary> &scene, const std::vector<ElementSummary> &ref,
                                 Mode mode, double tol) {
    const double distance = match_distance(tol);
    DiffResult r;
    std::vector<size_t> match(scene.size(), _none); // per scene element its ref element
    std::vector<char> ref_used(ref.size(), 0);

    auto report = [&](size_t si) {
        if (match[si] == _none) {
            r.ops.push_back({scene[si].node_id, Status::Added});
            r.added_node_ids.push_back(scene[si].node_id);
            ++r.n_added;
            return;
        }
        ref_used[match[si]] = 1;
        if (mode == Mode::ByProperty && scene[si].meta_sig != ref[match[si]].meta_sig) {
            r.ops.push_back({scene[si].node_id, Status::Modified});
            ++r.n_modified;
        } else {
            r.ops.push_back({scene[si].node_id, Status::Unchanged});
            ++r.n_unchanged;
        }
    };

    std::vector<size_t> scene_left; // what is matched by centre, reported after the rest
    if (mode == Mode::ByCentroid) {
        for (size_t i = 0; i < scene.size(); ++i)
            scene_left.push_back(i);
    } else {
        if (mode == Mode::NameThenCentroid) {
            _match_by_name(scene, ref, distance, match);
        } else {
            _Buckets ref_buckets(ref, mode);
            for (size_t si = 0; si < scene.size(); ++si)
                match[si] = ref_buckets.take(_match_key(scene[si], mode));
        }
        for (size_t si = 0; si < scene.size(); ++si) {
            if (match[si] == _none && mode == Mode::NameThenCentroid)
                scene_left.push_back(si);
            else
                report(si);
        }
    }
    if (!scene_left.empty()) {
        std::vector<size_t> ref_left;
        for (size_t i = 0; i < ref.size(); ++i)
            if (!ref_used[i])
                ref_left.push_back(i);
        _match_by_centre(scene, scene_left, ref, ref_left, distance, match);
        for (size_t si : scene_left)
            report(si);
    }

    for (size_t i = 0; i < ref.size(); ++i)
        if (!ref_used[i]) {
            r.removed_node_ids.push_back(ref[i].node_id);
            ++r.n_removed;
        }
    return r;
}

} // namespace gdiff
} // namespace adacpp
