#pragma once
// The edges that are drawn straight between their ends because their curve can't be read, for the STEP and the IFC
// reader. Nothing is missing there, so they are no drop reason.

#include <cstdio>
#include <map>
#include <string>
#include <string_view>
#include <unordered_set>

namespace adacpp::step {

// The type of a record as part of a reason: the file can have anything there, and a reason may end up in JSON.
inline std::string reported_type(std::string_view type) {
    std::string out(type.substr(0, 64));
    for (char &c : out)
        if (!(c >= 'A' && c <= 'Z') && !(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9') && c != '_' && c != '-')
            c = '_';
    return out;
}

class StraightEdges {
public:
    // "curve:<type>" for a type that isn't read, else this one.
    static constexpr const char *DAMAGED = "curve:damaged";

    // `edge`: the number of the record. However many faces, solids or threads meet it, it counts once.
    void add(long edge, const std::string &why) {
        edges_[why].insert(edge);
    }
    void add(const StraightEdges &o) {
        for (const auto &[why, edges] : o.edges_)
            edges_[why].insert(edges.begin(), edges.end());
    }
    bool empty() const {
        return edges_.empty();
    }
    void clear() {
        edges_.clear();
    }
    std::map<std::string, long> counts() const {
        std::map<std::string, long> out;
        for (const auto &[why, edges] : edges_)
            out[why] = static_cast<long>(edges.size());
        return out;
    }
    // For the conversions that give back a number and no reasons.
    void report() const {
        long n = 0;
        std::string kinds;
        for (const auto &[why, count] : counts()) {
            n += count;
            kinds += (kinds.empty() ? "" : ", ") + std::to_string(count) + " " + why;
        }
        if (n)
            std::fprintf(stderr, "[EDGES-STRAIGHTENED] %ld edges are straight, as their curves can't be read: %s\n", n,
                         kinds.c_str());
    }

private:
    std::map<std::string, std::unordered_set<long>> edges_;
};

} // namespace adacpp::step
