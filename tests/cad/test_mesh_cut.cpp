// When the mesh cut grows its cutter (cutter_near_host in src/geom/neutral/ngeom_boolean.cpp): the answer, and how many
// pairs of triangles are compared for it. Run by tests/cad/run.sh.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <string>

#include "../../src/geom/neutral/ngeom_boolean.h"

using namespace adacpp::ngeom;
using P = std::array<double, 3>;
using Move = std::function<P(P)>;

static int g_fail = 0;
static void check(bool ok, const std::string &what) {
    if (ok)
        return;
    std::printf("FAIL %s\n", what.c_str());
    ++g_fail;
}

static P as_is(P p) {
    return p;
}

static void add(TessMesh &m, const Move &move, P a, P b, P c) {
    for (P p : {a, b, c}) {
        m.indices.push_back((uint32_t) (m.positions.size() / 3));
        for (double x : move(p))
            m.positions.push_back((float) x);
    }
}

// The square [x, x + size]² at height z in n x n fields of two triangles, facing up or down.
static TessMesh square(int n, double x, double z, double size = 1, bool up = true, const Move &move = as_is) {
    TessMesh m;
    auto at = [&](int i, int j) { return P{x + size * i / n, x + size * j / n, z}; };
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const P a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1);
            add(m, move, a, up ? b : c, up ? c : b);
            add(m, move, a, up ? c : d, up ? d : c);
        }
    return m;
}

static void append(TessMesh &to, const TessMesh &m) {
    const auto first = (uint32_t) (to.positions.size() / 3);
    to.positions.insert(to.positions.end(), m.positions.begin(), m.positions.end());
    for (uint32_t i : m.indices)
        to.indices.push_back(first + i);
}

// Every triangle of the one with every triangle of the other: what the answer is by definition.
static bool every_pair(const TessMesh &a, const TessMesh &b, double band, double exact) {
    auto plane = [](const TessMesh &m, size_t t, P &n, P &p) {
        P q[3];
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 3; ++k)
                q[c][k] = m.positions[3 * m.indices[t + c] + k];
        const P u = {q[1][0] - q[0][0], q[1][1] - q[0][1], q[1][2] - q[0][2]};
        const P v = {q[2][0] - q[0][0], q[2][1] - q[0][1], q[2][2] - q[0][2]};
        n = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        const double ln = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (double &x : n)
            x /= ln;
        p = q[0];
        return ln > 0;
    };
    for (size_t t = 0; t + 2 < b.indices.size(); t += 3) {
        P n, p, m, unused;
        if (!plane(b, t, n, p))
            continue;
        for (size_t h = 0; h + 2 < a.indices.size(); h += 3) {
            if (!plane(a, h, m, unused) || m[0] * n[0] + m[1] * n[1] + m[2] * n[2] < 1.0 - 1e-6)
                continue;
            double dmax = 0;
            for (int c = 0; c < 3; ++c) {
                const float *q = &a.positions[3 * a.indices[h + c]];
                dmax = std::max(dmax, std::abs((q[0] - p[0]) * n[0] + (q[1] - p[1]) * n[1] + (q[2] - p[2]) * n[2]));
            }
            if (dmax <= band && dmax > exact)
                return true;
        }
    }
    return false;
}

// `b` after 128 other triangles that face the same way and lie far off. A few faces are looked at one by one, and only
// after many of them is the host put in groups: so `b` itself meets the groups.
static TessMesh after_many(const TessMesh &b, double size = 1, const Move &move = as_is) {
    TessMesh m = square(8, 0, 5 * size, size, true, move);
    append(m, b);
    return m;
}

// The limits mesh_boolean uses: 1e-5 of the host's box, and four float ulps of the largest coordinate.
struct Limits {
    double band, exact;
    Limits(const TessMesh &a, const TessMesh &b) {
        P lo = {INFINITY, INFINITY, INFINITY}, hi = {-INFINITY, -INFINITY, -INFINITY};
        for (size_t i = 0; i < a.positions.size(); ++i) {
            lo[i % 3] = std::min(lo[i % 3], (double) a.positions[i]);
            hi[i % 3] = std::max(hi[i % 3], (double) a.positions[i]);
        }
        double big = 0;
        for (const TessMesh *m : {&a, &b})
            for (float x : m->positions)
                big = std::max(big, (double) std::abs(x));
        band = 1e-5 * std::hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
        exact = 4 * big * std::ldexp(1.0, -23);
    }
};

static bool same_as_every_pair(const TessMesh &a, const TessMesh &b, const std::string &what) {
    const Limits l(a, b);
    const bool near = cutter_near_host(a, b, l.band, l.exact);
    check(near == every_pair(a, b, l.band, l.exact), what + ": not the answer of all pairs");
    return near;
}

// Neither all pairs of triangles in one plane, nor those of many planes, are compared one by one.
static void pairs_compared() {
    const Move turned = [](P p) {
        return P{(p[0] - p[2]) / 2, p[1], (p[0] + p[2]) / 2};
    }; // x - z stays exact in floats
    TessMesh steps, between;
    for (int k = 0; k < 20; ++k) {
        append(steps, square(10, 0, k / 32.0));
        append(between, square(10, 0.25, (k + 0.5) / 32.0));
    }
    struct {
        const char *name;
        TessMesh a, b;
    } cases[] = {
        {"one plane", square(50, 0, 0.5), square(50, 0.503, 0.5)},
        {"one plane, turned", square(64, 0, 0.5, 1, true, turned), square(64, 0.5, 0.5, 1, true, turned)},
        {"two planes", square(50, 0, 0.5), square(50, 0.503, 0.25)},
        {"many planes", steps, between},
        {"many planes, the same", steps, steps},
    };
    for (const auto &c : cases) {
        const Limits l(c.a, c.b);
        size_t tested = 0;
        check(!cutter_near_host(c.a, c.b, l.band, l.exact, &tested), std::string(c.name) + ": not near");
        const size_t triangles = (c.a.indices.size() + c.b.indices.size()) / 3; // 25 million pairs, or 16
        // that includes those compared one by one before there are groups: a few for each time a face's triangles are
        // halved
        check(tested <= 40 * triangles, std::string(c.name) + ": " + std::to_string(tested) + " pairs compared for " +
                                            std::to_string(triangles) + " triangles");
    }
}

// Few faces on a large host: grouping the host's triangles would take longer than to compare them all, so all are.
// In a row of cuts the host is a new one at each cut, and that time would be spent again and again.
static void few_faces() {
    for (int n : {8, 24, 64})
        for (int faces : {1, 2, 6}) {
            const TessMesh a = square(n, 0, 0);
            TessMesh b;
            for (int k = 0; k < faces; ++k) {
                append(b, square(1, 0.25, 1 + k, 0.5));
                append(b, square(1, 0.25, -1 - k, 0.5, false)); // faces the other way: compared with none
            }
            const Limits l(a, b);
            size_t tested = 0;
            check(!cutter_near_host(a, b, l.band, l.exact, &tested), "few faces: not near");
            const size_t pairs = a.indices.size() / 3 * 2 * faces;
            check(tested == pairs, std::to_string(faces) + " faces on " + std::to_string(2 * n * n) +
                                       " triangles: " + std::to_string(tested) + " pairs compared one by one, not " +
                                       std::to_string(pairs));
        }
}

// Just inside and just outside both limits, above and below, for few triangles and many, at all sizes and places.
static void limits() {
    for (int n : {1, 2, 3, 12})
        for (double size : {1e-12, 1e-3, 1.0, 1e9})
            for (double far : {0.0, 3.0}) {
                const std::string at =
                    "n " + std::to_string(n) + ", size " + std::to_string(size) + ", far " + std::to_string(far);
                const double band = size / 64, exact = size / 1024; // whole in floats, as the heights are
                const TessMesh a = square(n, far * size, 0, size);
                for (double sign : {-1.0, 1.0}) {
                    auto near = [&](double z, bool up = true) {
                        const TessMesh b = square(n, far * size, sign * z, size, up);
                        const bool found = cutter_near_host(a, b, band, exact);
                        check(cutter_near_host(a, after_many(b, size), band, exact) == found, at + ": after many");
                        return found;
                    };
                    const double in = 1 - 1e-6, out = 1 + 1e-6;
                    check(!near(0), at + ": on the face");
                    check(!near(exact * in), at + ": within exact");
                    check(near(exact * out), at + ": beyond exact");
                    check(near(band * in), at + ": within band");
                    check(!near(band * out), at + ": beyond band");
                    check(!near(band / 2, false), at + ": facing the other way");
                }
            }
}

// One triangle of the host that is near among many that aren't, wherever it lies.
static void one_among_many() {
    for (size_t t = 0; t < 2 * 12 * 12; t += 7) {
        TessMesh a = square(12, 0, 0);
        const TessMesh b = square(3, 0.1, 0);
        for (int c = 0; c < 3; ++c)
            a.positions[3 * a.indices[3 * t + c] + 2] = 5e-6f;
        check(same_as_every_pair(a, b, "one raised triangle"), "one raised triangle isn't found");
        check(same_as_every_pair(a, after_many(b), "one raised triangle, after many"), "nor after many");
    }
}

// The least slant that counts as another direction, on both sides of it.
static void slants() {
    for (double slant : {1.40e-3, 1.41e-3, 1.42e-3, 1.43e-3, 5e-3, 0.0155, 0.0157})
        for (int n : {1, 12}) {
            const Move tip = [&](P p) { return P{p[0], p[1], p[2] + slant * p[0]}; };
            const TessMesh a = square(n, 0, 0), b = square(n, 0, 0, 1, true, tip);
            const bool near = cutter_near_host(a, b, 0.1, 1e-6);
            check(near == (slant < 1.415e-3), "slant " + std::to_string(slant));
            check(near == every_pair(a, b, 0.1, 1e-6), "slant, all pairs");
            check(near == cutter_near_host(a, after_many(b, 1, tip), 0.1, 1e-6), "slant, after many");
        }
}

static void nothing_and_damaged() {
    const TessMesh none, a = square(12, 0, 0), b = square(12, 0.25, 5e-6);
    check(!cutter_near_host(none, b, 1e-5, 1e-6) && !cutter_near_host(a, none, 1e-5, 1e-6), "no triangles");
    check(!cutter_near_host(a, b, 1e-6, 1e-6) && !cutter_near_host(a, b, NAN, 1e-6), "no room between the limits");
    TessMesh flat = b;
    for (size_t i = 0; i < flat.indices.size(); i += 3)
        flat.indices[i + 1] = flat.indices[i];
    check(!same_as_every_pair(a, flat, "cutter without area") && !same_as_every_pair(flat, b, "host without area"),
          "triangles without area are near nothing");

    const float inf = std::numeric_limits<float>::infinity();
    for (float x : {(float) NAN, inf, -inf})
        for (size_t i = 0; i < 30; ++i) {
            TessMesh bad_a = a, bad_b = b, out;
            bad_a.positions[7 * i] = x;
            bad_b.positions[7 * i] = x;
            const bool host = same_as_every_pair(bad_a, b, "host with a number that isn't finite");
            const bool cutter = same_as_every_pair(a, bad_b, "cutter with a number that isn't finite");
            same_as_every_pair(bad_a, after_many(b), "host with a number that isn't finite, after many");
            check(host == std::isnan(x) && cutter == std::isnan(x), "the other triangles are still looked at");
        }
}

// Pairs by chance: turned, moved far off, small and large, their faces on, near or clear of each other, some uneven.
static void by_chance() {
    std::mt19937 gen(1); // its numbers are the same everywhere, those of the distributions aren't
    auto u = [&](double lo, double hi) { return lo + (hi - lo) * (gen() / 4294967296.0); };
    auto pick = [&](int n) { return (int) (gen() % n); };
    int near = 0;
    const int rounds = 1500;
    for (int r = 0; r < rounds; ++r) {
        const double size = std::pow(10.0, pick(3) ? u(-1, 1) : u(-10, 10)), far = pick(3) ? 0 : size * u(1, 300);
        const double a1 = pick(3) ? u(0, 6) : 0, a2 = pick(3) ? u(0, 6) : 0;
        const double slant = pick(2) ? 0 : std::pow(10.0, u(-7, -2)), uneven = pick(3) ? 0 : std::pow(10.0, u(-7, -4));
        auto move = [&](double s) -> Move {
            return [=](P p) {
                const double z = p[2] + s * p[0] + uneven * std::sin(40 * p[0] + 50 * p[1]);
                const double x = std::cos(a1) * p[0] - std::sin(a1) * z, w = std::sin(a1) * p[0] + std::cos(a1) * z;
                return P{size * (std::cos(a2) * x - std::sin(a2) * p[1]) + far,
                         size * (std::sin(a2) * x + std::cos(a2) * p[1]) - far, size * w + far / 3};
            };
        };
        const double gaps[] = {0, u(-2e-6, 2e-6), u(-3e-5, 3e-5), u(-1, 1)};
        TessMesh a = square(1 + pick(10), 0, 0, 1, true, move(0));
        append(a, square(1 + pick(4), 0, 0.25, 1, true, move(0)));
        const int fields = 1 + pick(10);
        const double x = u(-0.5, 0.5), z = gaps[pick(4)], wide = u(0.01, 2);
        const TessMesh b = square(fields, x, z, wide, true, move(slant));
        near += same_as_every_pair(a, b, "by chance, round " + std::to_string(r));
        same_as_every_pair(a, after_many(b, 1, move(slant)), "by chance, after many, round " + std::to_string(r));
    }
    check(near > rounds / 10 && near < rounds * 9 / 10, "both answers come up: " + std::to_string(near));
}

int main() {
    pairs_compared();
    few_faces();
    limits();
    one_among_many();
    slants();
    nothing_and_damaged();
    by_chance();
    if (!g_fail)
        std::printf("mesh cut: all passed\n");
    return g_fail != 0;
}
