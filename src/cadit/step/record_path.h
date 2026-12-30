#pragma once
// Notices that a record of a STEP or IFC file leads back to itself, which no file may have and a damaged one can.

#include <algorithm>
#include <set>
#include <vector>

namespace adacpp::step {

// The records that are being worked out, each asked for by the one before it. One that is asked for again is a circle.
// One that was finished may be asked for again: the same solid can stand in several places.
class RecordPath {
public:
    // Puts a record on the path for as long as this lives. False if following it would never end.
    class Step {
    public:
        Step(RecordPath &path, long id) : path_(path), on_(path.enter(id)) {}
        ~Step() {
            if (on_)
                path_.ids_.pop_back();
        }
        Step(const Step &) = delete;
        Step &operator=(const Step &) = delete;
        explicit operator bool() const {
            return on_;
        }

    private:
        RecordPath &path_;
        bool on_;
    };

    // Whether the record was found to lead to a circle.
    bool circular(long id) const {
        return !circular_.empty() && circular_.count(id) > 0;
    }

private:
    std::vector<long> ids_;
    // The records of each circle and those above it. They aren't followed again: where each asks for two others, that
    // would take twice the time for each one on the way.
    std::set<long> circular_;

    bool enter(long id) {
        if (circular(id))
            return false;
        if (std::find(ids_.begin(), ids_.end(), id) != ids_.end()) {
            circular_.insert(ids_.begin(), ids_.end());
            return false;
        }
        ids_.push_back(id);
        return true;
    }
};

} // namespace adacpp::step
