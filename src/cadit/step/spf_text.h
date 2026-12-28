// The text of a string in a STEP or IFC file (ISO 10303-21): the one pair of functions every reader
// and writer uses. Such a string holds printable ASCII only. An apostrophe and a backslash are doubled,
// and any other character is stated by a control directive.
//
// In memory a text is UTF-8, in the file it is what stands between the quotes:
//   text(utf8)      -> what to write between the quotes
//   read_text(raw)  -> UTF-8, from what the tokenizer (step_part21.h) found between them
//
// Dep-free (stdlib only).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace adacpp::spf {

namespace detail {

// The code point at s[i], and its length in bytes. A byte that is not part of valid UTF-8 (overlong
// forms, surrogates and values past U+10FFFF included) is taken as one ISO 8859-1 character.
inline uint32_t utf8_at(std::string_view s, size_t i, size_t &len) {
    const unsigned char c = (unsigned char) s[i];
    len = 1;
    const size_t n = c < 0xC2 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : c < 0xF5 ? 4 : 1;
    if (n == 1 || s.size() - i < n)
        return c;
    uint32_t cp = c & (0x7Fu >> n);
    for (size_t k = 1; k < n; ++k) {
        const unsigned char b = (unsigned char) s[i + k];
        if ((b & 0xC0) != 0x80)
            return c;
        cp = (cp << 6) | (b & 0x3Fu);
    }
    if ((n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000) || (cp >= 0xD800 && cp < 0xE000) || cp > 0x10FFFF)
        return c;
    len = n;
    return cp;
}

inline void put_utf8(std::string &o, uint32_t cp) {
    if (cp < 0x80) {
        o += (char) cp;
        return;
    }
    if (cp < 0x800) {
        o += (char) (0xC0 | (cp >> 6));
    } else {
        if (cp < 0x10000) {
            o += (char) (0xE0 | (cp >> 12));
        } else {
            o += (char) (0xF0 | (cp >> 18));
            o += (char) (0x80 | ((cp >> 12) & 0x3F));
        }
        o += (char) (0x80 | ((cp >> 6) & 0x3F));
    }
    o += (char) (0x80 | (cp & 0x3F));
}

inline int hex_digit(char c) {
    return c >= '0' && c <= '9'   ? c - '0'
           : c >= 'A' && c <= 'F' ? c - 'A' + 10
           : c >= 'a' && c <= 'f' ? c - 'a' + 10
                                  : -1;
}

// The digits of a \X2\ (width 4, UTF-16) or \X4\ (width 8) run as UTF-8. False when they state no text:
// digits missing, half a surrogate pair, a value past U+10FFFF.
inline bool put_hex_run(std::string &o, std::string_view digits, size_t width) {
    if (digits.size() % width)
        return false;
    uint32_t high = 0; // the first half of a surrogate pair
    for (size_t i = 0; i < digits.size(); i += width) {
        uint32_t cp = 0;
        for (size_t k = 0; k < width; ++k)
            cp = (cp << 4) | (uint32_t) hex_digit(digits[i + k]);
        const bool low = cp >= 0xDC00 && cp < 0xE000;
        if (low != (high != 0) || cp > 0x10FFFF)
            return false;
        if (cp >= 0xD800 && cp < 0xDC00) {
            if (width != 4)
                return false;
            high = cp;
            continue;
        }
        put_utf8(o, low ? 0x10000 + ((high - 0xD800) << 10) + (cp - 0xDC00) : cp);
        high = 0;
    }
    return high == 0;
}

} // namespace detail

// UTF-8 -> the content of a string literal, always valid whatever the bytes are. Characters outside
// printable ASCII are written as \X2\hhhh\X0\, those past U+FFFF as \X4\hhhhhhhh\X0\: \X2\ states
// characters of the basic plane, and readers drop a surrogate pair in it.
inline std::string text(std::string_view s) {
    auto plain = [](char c) { return c >= 0x20 && c < 0x7F && c != '\'' && c != '\\'; };
    size_t i = 0;
    while (i < s.size() && plain(s[i]))
        ++i;
    std::string o;
    if (i == s.size()) {
        o.assign(s);
        return o;
    }
    o.reserve(s.size() + 16);
    o.assign(s.substr(0, i));
    while (i < s.size()) {
        const char c = s[i];
        if (plain(c)) {
            o += c;
            ++i;
        } else if (c == '\'' || c == '\\') {
            o.append(2, c);
            ++i;
        } else {
            size_t len;
            const uint32_t cp = detail::utf8_at(s, i, len);
            i += len;
            o += cp > 0xFFFF ? "\\X4\\" : "\\X2\\";
            for (int shift = cp > 0xFFFF ? 28 : 12; shift >= 0; shift -= 4)
                o += "0123456789ABCDEF"[(cp >> shift) & 15];
            o += "\\X0\\";
        }
    }
    return o;
}

// The content of a string literal -> valid UTF-8. Undoes '' and \\ and reads
//   \X2\hhhh...\X0\      UTF-16, surrogate pairs too
//   \X4\hhhhhhhh...\X0\  UTF-32
//   \X\hh                one ISO 8859-1 character
//   \S\c                 the character 128 above c in the current page
//   \PA\                 sets that page to ISO 8859-1, which it also is at the start of each string
// A directive that can't be read stays as it is written: a malformed or cut one, and with page B to I
// (ISO 8859-2 to 9, whose tables are not here) the page directive and each \S\c up to the next \PA\.
//
// Files not written to the format (our own up to 0.62 among them) hold raw UTF-8 and single backslashes.
// Both are kept: a backslash that starts no directive is a backslash. A raw name that happens to hold
// `\\` or a whole directive can't be told from an encoded one, and is read as encoded.
inline std::string read_text(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && s[i] != '\'' && s[i] != '\\' && (unsigned char) s[i] < 0x80)
        ++i;
    std::string o;
    if (i == s.size()) {
        o.assign(s);
        return o;
    }
    o.reserve(s.size());
    o.assign(s.substr(0, i));
    bool page_a = true;
    auto at = [&](size_t k) { return k < s.size() ? s[k] : '\0'; };
    auto keep = [&](size_t n) { // the next n characters as they are
        o += s.substr(i, n);
        i += n;
    };
    while (i < s.size()) {
        const char c = s[i], directive = c == '\\' ? at(i + 1) : '\0';
        if ((unsigned char) c >= 0x80) {
            size_t len;
            detail::put_utf8(o, detail::utf8_at(s, i, len));
            i += len;
        } else if ((c == '\'' || c == '\\') && at(i + 1) == c) {
            o += c;
            i += 2;
        } else if (directive == 'X' && at(i + 2) == '\\') {
            const int hi = detail::hex_digit(at(i + 3)), lo = detail::hex_digit(at(i + 4));
            if (hi < 0 || lo < 0) {
                keep(3);
            } else {
                detail::put_utf8(o, (uint32_t) (hi * 16 + lo));
                i += 5;
            }
        } else if (directive == 'X' && (at(i + 2) == '2' || at(i + 2) == '4') && at(i + 3) == '\\') {
            size_t end = i + 4;
            while (detail::hex_digit(at(end)) >= 0)
                ++end;
            const size_t before = o.size();
            if (s.substr(end, 4) != "\\X0\\") {
                keep(4);
            } else if (detail::put_hex_run(o, s.substr(i + 4, end - i - 4), at(i + 2) == '2' ? 4 : 8)) {
                i = end + 4;
            } else {
                o.resize(before);
                keep(end + 4 - i);
            }
        } else if (directive == 'X' && at(i + 2) == '0' && at(i + 3) == '\\') {
            keep(4); // the end of a run that has no start
        } else if (directive == 'S' && at(i + 2) == '\\') {
            const char base = at(i + 3);
            const size_t n = base == '\'' ? 5 : 4; // the tokenizer leaves an apostrophe doubled
            if (base < 0x20 || base > 0x7E) {
                keep(3);
            } else if (page_a) {
                detail::put_utf8(o, (uint32_t) base + 0x80);
                i += n;
            } else {
                keep(3);
                o += base;
                i += n - 3;
            }
        } else if (directive == 'P' && at(i + 2) >= 'A' && at(i + 2) <= 'I' && at(i + 3) == '\\') {
            page_a = at(i + 2) == 'A';
            if (page_a)
                i += 4;
            else
                keep(4);
        } else {
            keep(1);
        }
    }
    return o;
}

} // namespace adacpp::spf
