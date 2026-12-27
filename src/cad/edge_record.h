#pragma once
// How long an edge record of each kind has to be, and the check of one before it is read. The layouts are
// documented at edge_from_record (kinds 0-5) and edge_from_pcurve (kind 6) in cad_py_wrap.cpp. No OCCT here.
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace adacpp::edge_record {

// Where a record stands in the caller's arguments: "edges[2]", "bounds[0][2]" or "generatrix".
struct At {
    const char *arg = "";
    long bound = -1;
    long index = -1;

    std::string str() const {
        std::string s = arg;
        for (const long i : {bound, index})
            if (i >= 0)
                s += "[" + std::to_string(i) + "]";
        return s;
    }
};

enum class Use { Edge, Generatrix, Pcurve };

// Whether the value survives the cast to int that reads it (false for nan and infinities).
inline bool fits_int(double v) {
    return std::abs(v) <= INT_MAX;
}

inline bool is_pcurve(const std::vector<double> &e) {
    return !e.empty() && fits_int(e[0]) && std::lround(e[0]) == 6;
}

// Reads nothing before it knows that it is there; throws std::invalid_argument.
class Checker {
public:
    Checker(const std::vector<double> &e, const At &at) : e_(e), at_(at) {
        if (e.empty())
            throw std::invalid_argument(at.str() + ": the edge record is empty, it needs a kind and its numbers");
        if (!fits_int(e[0]))
            throw std::invalid_argument(at.str() + ": " + std::to_string(e[0]) + " is no edge kind");
        kind_ = static_cast<int>(std::lround(e[0]));
    }

    int kind() const {
        return kind_;
    }

    void need(std::uint64_t n) const {
        if (e_.size() < n)
            throw std::invalid_argument(where() + " has " + std::to_string(e_.size()) + " numbers, needs at least " +
                                        std::to_string(n));
    }

    // e[from, to) is there and finite.
    void finite(std::uint64_t from, std::uint64_t to) const {
        need(to);
        for (std::uint64_t i = from; i < to; ++i)
            if (!std::isfinite(e_[i]))
                refuse(i, "is not finite");
    }

    // e[from, to) is there and holds what an int can hold.
    void integers(std::uint64_t from, std::uint64_t to) const {
        need(to);
        for (std::uint64_t i = from; i < to; ++i)
            if (!fits_int(e_[i]))
                refuse(i, "is no integer in range");
    }

    std::uint64_t count(std::uint64_t i) const {
        need(i + 1);
        if (!fits_int(e_[i]) || std::lround(e_[i]) < 0)
            refuse(i, "is no count");
        return static_cast<std::uint64_t>(std::lround(e_[i]));
    }

    // <count>, <dim * count coords>, <n_knots>, <knots>, <mults>, <count weights if rational>, from e[i].
    // Returns the index behind them. A count is at most INT_MAX, so no sum of them overflows 64 bits.
    std::uint64_t spline(std::uint64_t i, std::uint64_t dim, bool rational) const {
        const std::uint64_t poles = count(i), k = i + 1 + dim * poles;
        const std::uint64_t knots = count(k), mults = k + 1 + knots, weights = mults + knots;
        const std::uint64_t end = weights + (rational ? poles : 0);
        need(end);
        finite(i + 1, k);
        finite(k + 1, mults);
        integers(mults, weights);
        finite(weights, end);
        return end;
    }

private:
    std::string where() const {
        return at_.str() + ": the edge record of kind " + std::to_string(kind_);
    }

    [[noreturn]] void refuse(std::uint64_t i, const char *why) const {
        throw std::invalid_argument(where() + ": number " + std::to_string(i) + " (" + std::to_string(e_[i]) + ") " +
                                    why);
    }

    const std::vector<double> &e_;
    const At &at_;
    int kind_ = 0;
};

// The kind of the record, once every number that is read for `use` is known to be there and finite. More numbers
// than that are ignored. A kind that `use` doesn't take is returned as it is: the caller refuses it.
inline int check(const std::vector<double> &e, const At &at, Use use) {
    const Checker c(e, at);
    const int kind = c.kind();
    if ((kind == 6) != (use == Use::Pcurve) || (use == Use::Generatrix && kind != 0 && kind != 2 && kind != 3))
        return kind;
    switch (kind) {
    case 0:
        c.finite(1, 7);
        break;
    case 1:
        c.finite(1, 10);
        break;
    case 2: // 14: with ref_direction and start point; a generatrix is read as the short form
        c.finite(1, use == Use::Edge && e.size() >= 14 ? 14 : 8);
        break;
    case 5: // 13: with ref_direction
        c.finite(1, e.size() >= 13 ? 13 : 10);
        break;
    case 4:
        c.finite(1, 13);
        if (std::lround(e[12]) != 0) // trimmed between two points
            c.finite(13, 19);
        break;
    case 3:
        c.need(13);
        c.integers(1, 2);
        c.finite(2, 3);
        if (use == Use::Edge) { // a generatrix is never trimmed
            c.finite(3, 4);
            if (std::lround(e[3]) != 0)
                c.finite(4, 6);
            else
                c.finite(6, 12);
        }
        c.spline(12, 3, std::lround(e[2]) != 0);
        break;
    case 6: {
        c.need(5);
        c.integers(1, 2);
        c.finite(2, 4);
        const std::uint64_t tail = c.spline(4, 2, std::lround(e[2]) != 0);
        if (e.size() >= tail + 3) { // the optional trim: 1, t0, t1 | 2, t0, t1, start, end
            c.integers(tail, tail + 1);
            const long flag = std::lround(e[tail]);
            if (flag >= 1)
                c.finite(tail + 1, flag == 2 && e.size() >= tail + 9 ? tail + 9 : tail + 3);
        }
        break;
    }
    default:
        break;
    }
    return kind;
}

inline bool is_finite(double v) {
    return std::isfinite(v);
}
inline bool is_finite(const std::array<double, 3> &p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

template <class T> void check_finite(const std::string &arg, const std::vector<T> &values) {
    for (std::size_t i = 0; i < values.size(); ++i)
        if (!is_finite(values[i]))
            throw std::invalid_argument(arg + "[" + std::to_string(i) + "] is not finite");
}

// A surface's control points or weights: at least `rows` rows of at least `cols` values each. Whether they are finite
// is seen where they are copied.
template <class T>
void check_grid(const char *arg, const std::vector<std::vector<T>> &grid, std::size_t rows, std::size_t cols) {
    if (grid.size() < rows)
        throw std::invalid_argument(std::string(arg) + " has " + std::to_string(grid.size()) + " rows, needs " +
                                    std::to_string(rows));
    for (std::size_t r = 0; r < rows; ++r)
        if (grid[r].size() < cols)
            throw std::invalid_argument(std::string(arg) + "[" + std::to_string(r) + "] has " +
                                        std::to_string(grid[r].size()) + " values, needs " + std::to_string(cols));
}

} // namespace adacpp::edge_record
