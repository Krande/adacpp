#pragma once
// How much one record of a file may ask for.
//
// A record can name another one twice, and that one the next twice: thirty records then ask for a thousand million
// pieces. What can be shared is worked out once, so that such a file costs what its records do. The limits here are for
// the rest, which has to be spelled out: the points of a path, each place of a part. They limit the amount and not the
// depth, and are far above what a model needs. A solid over one of them is left out, and named with the record.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace adacpp::limits {

// The places of one solid in an assembly of a STEP file, and of all its solids together. The largest files have some
// 100,000 placed parts of all kinds. A cube at a million places takes 6 s and 2.5 GB to convert, so more of them would
// fit into few computers.
constexpr std::size_t MAX_PLACES = 1'000'000, MAX_PLACES_OF_ALL = 10'000'000;
// How many assemblies a part is in, each in the next. What works the places out takes stack for each: this reader
// 0.6 KiB, and OCCT's 1.9 KiB, or 4.1 KiB where mapped items place the part (measured on Linux). There these count as
// two levels, so that either needs some 0.8 MiB of the smallest usual stack, which is 2 MB.
constexpr std::size_t MAX_ASSEMBLY_DEPTH = 400;
// The links that are followed for one solid where assemblies are in each other, which no count before tells.
constexpr std::size_t MAX_STEPS_BESIDE_CIRCLES = 100'000;

// The points of one path, or sides of one outline, that are there again, by a curve that is named again. Those of the
// finished one count, each once. A right one has next to none, as it would run along itself; how many different ones it
// has isn't limited. At the limit the path of a swept disk takes 6 s and 1 GB to become STEP faces, and an outline of a
// STEP file 8 s, as its sides are compared with each other.
constexpr std::size_t MAX_REPEATED_PIECES = 20'000;

// The edges and corners of one solid's faces that are there again, by a loop or a face that is named again. A face is
// there twice where a tool cuts several parts of one solid: this is a tool of 1,000 square faces in 125 of them. Nobody
// looks for them before the solid has FREE_CORNERS, so that it costs the others nothing.
constexpr std::size_t MAX_REPEATED_CORNERS = 500'000, FREE_CORNERS = 100'000;
// What tells which way a loop has to run compares each outline of a face with all others. These are the outlines that
// are there again times the points of all: at the limit that takes 0.05 s. A face over it tells nothing.
constexpr std::size_t MAX_REPEATED_COMPARISONS = 5'000'000;

// How deep curves, shells and profiles are in others of their kind. Right ones are in two or three, and each level
// takes stack.
constexpr int MAX_NESTING = 200;

// Mapped items of one product: how deep they are in each other, how many are inside others, and the faces that all of
// them place, each face once for each place: at the limit 6 s and 1.2 GB. The solids and
// surfaces that they place are limited by MAX_PLACES.
constexpr std::size_t MAX_MAPPED_DEPTH = 64, MAX_NESTED_MAPPED = 250'000, MAX_MAPPED_FACES = 20'000'000;
// The places of uncut solids in one opening, and the copies of them that all openings of a product take together: the
// time of the mesh boolean grows with the square of it.
constexpr std::size_t MAX_NESTED_CUTTERS = 20'000;
// The solids that the copies of a cut solid consist of, when an opening or its host is placed several times. Each copy
// is a solid of its own, as it is somewhere else. To write them takes 0.1 s, but to cut the mesh takes time with the
// square of a copy's solids: at the limit 10 to 30 s for 100 copies of 99 solids, and 110 s for 10 of 990, all in 160
// MB. Copies of an uncut solid count for MAX_NESTED_CUTTERS instead. The corners of both kinds, which each copy has
// anew, count for MAX_REPEATED_CORNERS.
constexpr std::size_t MAX_COPIED_SOLIDS = 10'000;

// The items that are looked at to estimate the cost of a product, which only orders the work.
constexpr std::size_t MAX_COST_ITEMS = 10'000;

// What one path or outline consists of, curve by curve. A curve that is named again counts again, with the pieces it
// came to the first time: whether it is too much is known before it is gone through a second time. And it is gone
// through twice at most, as the second time keeps it. So the work is that of the file's records and of
// MAX_REPEATED_PIECES, however often the records double it. `Part`: what the reader makes of a curve.
template <class Part> class Pieces {
public:
    // Begin the next one.
    void clear() {
        curves_.clear();
        once_ = 0;
        over_ = false;
    }
    // Whether too many pieces are there again in a curve that has `before` and then those of `next`, as far as they are
    // known. Stays true.
    bool too_many(std::size_t before, long next = 0) {
        over_ = over_ || before + pieces(next) > once_ + MAX_REPEATED_PIECES;
        return over_;
    }
    // The curve: read() makes it, and size(part) is how many pieces one has that doesn't consist of others.
    template <class Read, class Size> std::shared_ptr<const Part> part(long curve, Read read, Size size) {
        const auto [it, first] = curves_.try_emplace(curve);
        Known &known = it->second; // stays where it is while others are added
        if (known.part)
            return known.part;
        auto made = std::make_shared<const Part>(read());
        if (!first) {
            known.part = made;
        } else if (!known.of_others) {
            known.pieces = size(*made);
            once_ += known.pieces;
        }
        return made;
    }
    // `curve` consists of others that have as many pieces together.
    void consists_of(long curve, std::size_t pieces) {
        Known &known = curves_[curve];
        known.of_others = true;
        known.pieces = pieces;
    }
    std::size_t pieces(long curve) const {
        const auto it = curves_.find(curve);
        return it == curves_.end() ? 0 : it->second.pieces;
    }

private:
    struct Known {
        std::size_t pieces = 0;
        bool of_others = false;
        std::shared_ptr<const Part> part; // once it is asked for again
    };
    std::unordered_map<long, Known> curves_;
    std::size_t once_ = 0; // the pieces of those that don't consist of others, each once
    bool over_ = false;
};

// The pieces of records that are named again in one list, as the same hole of a profile. Ask before each is read.
class Again {
public:
    // Whether the record would bring too many pieces again.
    bool too_many(long record) {
        const auto known = pieces_.find(record);
        if (known != pieces_.end())
            again_ += known->second;
        return again_ > MAX_REPEATED_PIECES;
    }
    // The record has as many pieces.
    void read(long record, std::size_t pieces) {
        pieces_.try_emplace(record, std::clamp<std::size_t>(pieces, 1, MAX_REPEATED_PIECES + 1));
    }

private:
    std::unordered_map<long, std::size_t> pieces_;
    std::size_t again_ = 0;
};

// The edges and corners of one solid's faces that are there again. What is too many depends neither on the order of the
// faces nor on how they are shared out: a part of them that is read by itself keeps a log, and who joins the parts
// counts the logs one after the other.
class Corners {
public:
    // One use of a face, which the `loops` counts behind it belong to, or of another record by itself.
    struct Count {
        std::int64_t record = 0;
        std::uint32_t corners = 0;
        std::uint32_t loops = 0;
    };
    using Log = std::vector<Count>;

    static Count count(long record, std::size_t corners) {
        return {record, static_cast<std::uint32_t>(std::min<std::size_t>(corners, TOO_MANY)), 0};
    }
    // Start again, and keep a log or none.
    void clear(bool logs = false) {
        faces_.clear();
        loops_.clear();
        early_.clear();
        log_.clear();
        logs_ = logs;
        all_ = again_ = 0;
        too_much_ = 0;
    }
    bool too_many(long record, std::size_t corners) {
        const Count alone = count(record, corners);
        return too_many(&alone, 1);
    }
    // Count a record that is too many by itself.
    void over(long record) {
        too_many(record, TOO_MANY);
    }
    // Count a use of a face, and its loops if it is the first one. True if all that is counted is too many.
    bool too_many(const Count *face, std::size_t n) {
        if (too_much_)
            return true;
        if (logs_)
            append(log_, face, n);
        for (std::size_t k = 0; k < n; ++k)
            all_ = std::min<std::uint64_t>(all_ + face[k].corners, FREE_CORNERS + 1);
        if (all_ <= FREE_CORNERS) {
            append(early_, face, n);
            return false;
        }
        for (std::size_t k = 0; k < early_.size(); k += 1 + early_[k].loops)
            add(&early_[k], 1 + early_[k].loops);
        early_.clear();
        add(face, n);
        if (again_ > MAX_REPEATED_CORNERS)
            too_much_ = face->record;
        return too_much_ != 0;
    }
    // Count what another one has a log of.
    bool too_many(const Log &log) {
        for (std::size_t k = 0; k < log.size() && !too_much_; k += 1 + log[k].loops)
            too_many(&log[k], 1 + log[k].loops);
        return too_much_ != 0;
    }
    // The record that was too much; 0 if none was.
    long too_much() const {
        return too_much_;
    }
    Log take_log() {
        return std::exchange(log_, {});
    }

private:
    static constexpr std::uint32_t TOO_MANY = static_cast<std::uint32_t>(-1);

    // The records met. Files mostly number them in the order they come in, which needs no hashes.
    class Met {
    public:
        // True if it is a new one.
        bool insert(long record) {
            if (rising_.empty() || record > rising_.back()) {
                rising_.push_back(record);
                return true;
            }
            return !std::binary_search(rising_.begin(), rising_.end(), record) && rest_.insert(record).second;
        }
        void clear() {
            rising_.clear();
            if (!rest_.empty())
                rest_ = {};
        }

    private:
        std::vector<long> rising_;
        std::unordered_set<long> rest_;
    };

    static void append(Log &to, const Count *face, std::size_t n) {
        to.insert(to.end(), face, face + n);
        to[to.size() - n].loops = static_cast<std::uint32_t>(n - 1);
    }
    void add(const Count *face, std::size_t n) {
        if (face->corners == TOO_MANY)
            again(TOO_MANY);
        else if (!faces_.insert(face->record))
            again(face->corners);
        else
            for (std::size_t k = 1; k < n; ++k)
                if (face[k].corners == TOO_MANY || !loops_.insert(face[k].record))
                    again(face[k].corners);
    }
    void again(std::uint32_t corners) {
        again_ = std::min<std::uint64_t>(again_ + corners, MAX_REPEATED_CORNERS + 1);
    }

    Met faces_, loops_;
    Log early_, log_; // those of the first FREE_CORNERS, which are looked at only once there are more
    bool logs_ = false;
    std::uint64_t all_ = 0, again_ = 0; // one more than their limit at most
    long too_much_ = 0;
};

} // namespace adacpp::limits
