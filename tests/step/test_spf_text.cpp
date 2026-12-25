// Unit tests for the strings of STEP and IFC files (src/cadit/step/spf_text.h).
// Build: g++ -std=c++20 -O2 -I src/cadit/step tests/step/test_spf_text.cpp -o spf_text && ./spf_text
#include <cstdio>
#include <string>
#include <string_view>

#include "spf_text.h"

using adacpp::spf::read_text;
using adacpp::spf::text;

static int g_fail = 0;
static void check(const std::string &got, const std::string &want, int line) {
    if (got == want)
        return;
    std::printf("FAIL line %d: got [%s], want [%s]\n", line, got.c_str(), want.c_str());
    ++g_fail;
}
#define WRITES(utf8, raw)                                                                                              \
    do {                                                                                                               \
        check(text(utf8), raw, __LINE__);                                                                              \
        check(read_text(raw), utf8, __LINE__);                                                                         \
    } while (0)
#define READS(raw, utf8) check(read_text(raw), utf8, __LINE__)
#define STAYS(raw) READS(raw, raw)

static void test_both_ways() {
    WRITES("", "");
    WRITES("plain name #1 (x); ~", "plain name #1 (x); ~");
    WRITES("it's", "it''s");
    WRITES("a\\b", "a\\\\b");
    WRITES("\\", "\\\\");
    WRITES("\\X2\\0041\\X0\\", "\\\\X2\\\\0041\\\\X0\\\\"); // a directive as text
    WRITES("\\S\\d", "\\\\S\\\\d");
    WRITES("\u00d8y", "\\X2\\00D8\\X0\\y");
    WRITES("\uffff", "\\X2\\FFFF\\X0\\");
    WRITES("\U0001F600", "\\X4\\0001F600\\X0\\");
    WRITES("a\nb\x01\x7f", "a\\X2\\000A\\X0\\b\\X2\\0001\\X0\\\\X2\\007F\\X0\\");
    WRITES(std::string(1, '\0'), "\\X2\\0000\\X0\\");
}

static void test_invalid_utf8() {
    // each byte that is not part of a valid character is one ISO 8859-1 character, and takes nothing with it
    check(text("\xD8'"), "\\X2\\00D8\\X0\\''", __LINE__);
    check(text("\xE2\x82"), "\\X2\\00E2\\X0\\\\X2\\0082\\X0\\", __LINE__);       // cut
    check(text("\xC0\xAF"), "\\X2\\00C0\\X0\\\\X2\\00AF\\X0\\", __LINE__);       // overlong
    check(text("\xED\xA0\x80").substr(0, 12), "\\X2\\00ED\\X0\\", __LINE__);     // a surrogate
    check(text("\xF4\x90\x80\x80").substr(0, 12), "\\X2\\00F4\\X0\\", __LINE__); // past U+10FFFF
    check(text("\xFF"), "\\X2\\00FF\\X0\\", __LINE__);
    READS("p\xD8", "p\u00d8");
    STAYS("\u00d8 \u65e5 \U0001F600"); // raw, but valid
}

static void test_directives() {
    READS("\\X2\\00D800e5\\X0\\", "\u00d8\u00e5");
    READS("\\X2\\D83DDE00\\X0\\", "\U0001F600");
    READS("\\X4\\0001F600000000D8\\X0\\", "\U0001F600\u00d8");
    READS("\\X\\D8\\X\\27", "\u00d8'");
    READS("\\S\\X", "\u00d8");
    READS("\\S\\''z", "\u00a7z"); // an apostrophe is doubled here too
    READS("\\S\\\\", "\u00dc");
    READS("\\PA\\\\S\\X", "\u00d8");
    READS("\\PB\\\\S\\X\\PA\\\\S\\X", "\\PB\\\\S\\X\u00d8"); // another page: stays, until page A is set
    READS("\\PE\\\\S\\''\\X\\D8", "\\PE\\\\S\\'\u00d8");
}

static void test_unreadable_stays() {
    STAYS("a\\b");
    STAYS("a\\");
    STAYS("\\X");
    STAYS("\\X\\");
    STAYS("\\X\\D");
    STAYS("\\X\\G0");
    STAYS("\\X2\\");
    STAYS("\\X2\\00D8");
    STAYS("\\X2\\00D\\X0\\");
    STAYS("\\X2\\00G8\\X0\\");
    STAYS("\\X2\\D83D\\X0\\");     // half a pair
    STAYS("\\X2\\DE00D83D\\X0\\"); // the wrong way round
    STAYS("\\X2\\D83D0041\\X0\\");
    STAYS("\\X4\\0001F60\\X0\\");
    STAYS("\\X4\\00110000\\X0\\");
    STAYS("\\X4\\0000D83D\\X0\\");
    STAYS("\\X4\\FFFFFFFF\\X0\\");
    STAYS("\\X0\\");
    STAYS("\\S\\");
    STAYS("\\S");
    STAYS("\\P");
    STAYS("\\PA");
    STAYS("\\PZ\\");
    READS("\\X2\\D83D\\X0\\\\X\\D8", "\\X2\\D83D\\X0\\\u00d8"); // the next directive is still one
}

// Every string of up to 6 of the characters that matter: what is read can be written and read again.
static void test_all_short_strings() {
    const std::string_view alphabet = "\\X2S'0\xC3";
    for (size_t n = 1; n <= 6; ++n) {
        std::string raw(n, alphabet[0]);
        for (size_t count = 1, k = 0; k < n; ++k)
            if ((count *= alphabet.size()), k + 1 == n)
                for (size_t c = 0; c < count; ++c) {
                    for (size_t j = 0, v = c; j < n; ++j, v /= alphabet.size())
                        raw[j] = alphabet[v % alphabet.size()];
                    const std::string utf8 = read_text(raw);
                    check(read_text(text(utf8)), utf8, __LINE__);
                    for (char w : text(raw))
                        if (w < 0x20 || w > 0x7E)
                            check(raw, "printable ASCII", __LINE__);
                }
    }
}

int main() {
    test_both_ways();
    test_invalid_utf8();
    test_directives();
    test_unreadable_stays();
    test_all_short_strings();
    std::printf(g_fail ? "spf_text: %d failures\n" : "spf_text: all passed\n", g_fail);
    return g_fail != 0;
}
