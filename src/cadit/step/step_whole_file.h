// Whether a STEP file is whole: the reader of this directory takes what it finds of one that was cut off, or that isn't
// a STEP file at all, where OCCT's reader raises an error. Dep-free (stdlib only).
#pragma once

#include <array>
#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>

namespace adacpp::step {

// Goes once through all statements, from the first line of the file to its last, without making anything of them.
class WholeFile {
public:
    explicit WholeFile(std::string_view file) : p_(file.data()), end_(p_ + file.size()) {}

    // Why the file isn't whole, or is more than one header and one section of records; empty if it is.
    std::string why_not() {
        if (!word("ISO-10303-21"))
            return "a file that doesn't start as a STEP file";
        if (!word("HEADER"))
            return "a file without a header";
        while (!word("ENDSEC"))
            if (!record(false))
                return "a file whose header is cut off, or holds something else";
        if (!word("DATA"))
            return "a file without plain records after its header";
        while (!word("ENDSEC"))
            if (!record(true))
                return "a file whose records are cut off, or something else among them, after " +
                       std::to_string(records_) + " of them";
        if (!word("END-ISO-10303-21"))
            return "a file with several sections of records, or without its last line";
        return between() && p_ == end_ ? "" : "a file that goes on after its last line";
    }

private:
    const char *p_, *end_;
    size_t records_ = 0;

    enum Kind : unsigned char { Other, Plain, Space, Quote, Slash, Open, Close, End };
    static const std::array<unsigned char, 256> &kinds() {
        static const std::array<unsigned char, 256> KINDS = [] {
            std::array<unsigned char, 256> k{};
            for (const char c : std::string_view("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
                                                 "_.+-,#$*=!\""))
                k[static_cast<unsigned char>(c)] = Plain;
            for (const char c : std::string_view(" \t\r\n\f\v"))
                k[static_cast<unsigned char>(c)] = Space;
            k['\''] = Quote;
            k['/'] = Slash;
            k['('] = Open;
            k[')'] = Close;
            k[';'] = End;
            return k;
        }();
        return KINDS;
    }
    Kind kind() const {
        return static_cast<Kind>(kinds()[static_cast<unsigned char>(*p_)]);
    }

    // Over a comment; false if it has no end or is none.
    bool comment() {
        if (end_ - p_ < 4 || p_[1] != '*')
            return false;
        const size_t end = std::string_view(p_, end_ - p_).find("*/", 2);
        if (end == std::string_view::npos)
            return false;
        p_ += end + 2;
        return true;
    }
    // Over spaces and comments.
    bool between() {
        for (; p_ < end_; ++p_) {
            while (p_ < end_ && *p_ == '/')
                if (!comment())
                    return false;
            if (p_ == end_ || kind() != Space)
                break;
        }
        return true;
    }
    // Over the statement if it is this word alone; else it stays where it is, before the statement.
    bool word(std::string_view w) {
        if (!between() || !std::string_view(p_, end_ - p_).starts_with(w))
            return false;
        const char *start = p_;
        p_ += w.size();
        if (between() && p_ < end_ && *p_ == ';') {
            ++p_;
            return true;
        }
        p_ = start;
        return false;
    }

    bool digits() {
        const char *start = p_;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9')
            ++p_;
        return p_ > start;
    }
    // Over #1=NAME(...); or #1=(NAME(...)NAME(...)); or, without a number, NAME(...);
    bool record(bool numbered) {
        if (numbered) {
            if (p_ == end_ || *p_ != '#')
                return false;
            ++p_;
            if (!digits() || !between() || p_ == end_ || *p_ != '=')
                return false;
            ++p_;
            if (!between())
                return false;
        } else if (p_ < end_ && *p_ == '#') {
            return false;
        }
        while (p_ < end_ && kind() == Plain)
            ++p_;
        if (!between() || p_ == end_ || *p_ != '(')
            return false;
        const std::array<unsigned char, 256> &k = kinds();
        int depth = 0;
        do {
            while (p_ < end_ && k[static_cast<unsigned char>(*p_)] <= Space && k[static_cast<unsigned char>(*p_)])
                ++p_;
            if (p_ == end_)
                return false;
            switch (kind()) {
            case Open:
                ++depth;
                break;
            case Close:
                --depth;
                break;
            case Quote: // two of them within a string are two strings here, which is as well
                p_ = static_cast<const char *>(std::memchr(p_ + 1, '\'', end_ - p_ - 1));
                if (!p_) {
                    p_ = end_;
                    return false;
                }
                break;
            case Slash:
                if (!comment())
                    return false;
                continue;
            default:
                return false;
            }
            ++p_;
        } while (depth);
        if (!between() || p_ == end_ || *p_ != ';')
            return false;
        ++p_;
        records_ += numbered;
        return true;
    }
};

} // namespace adacpp::step
