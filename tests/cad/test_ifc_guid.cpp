// The numbers IFC GlobalIds are made from (guid_number in src/cad/ifc_emit.h): each solid's first 1000 stay
// where they are, and no two ids share a number, at the ends of the ranges too. No OCCT; whole files are
// checked in tests/py/test_ifc_global_ids.py.
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>

#include "ifc_emit.h"

using namespace adacpp::ifc_emit;

static int g_fail = 0;
static void check(bool ok, const char *what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

static uint64_t rel_number(uint64_t solid, uint64_t k) {
    return guid_number(solid, k, GUID_OPENING_RELS, GUID_MEMBER_RELS);
}

int main() {
    const uint64_t FAR = 1ull << 63;
    check(guid_number(0, 0) == 0 && guid_number(7, 0) == 7000 && guid_number(7, 999) == 7999, "a solid's own range");
    check(guid_number(7, 1000) == (FAR | (7ull << 32) | 1000), "the first number after it");
    check(rel_number(7, 999) == 0xC0000000ull + 7999 && rel_number(7, 1000) >= FAR, "an opening's relationship");

    // The last solids below the end of a range, and the first past it.
    check(guid_number(3221225, 471) == 0xBFFFFFFFull && guid_number(3221225, 472) >= FAR, "end of the solids");
    check(rel_number(268435, 455) == 0xCFFFFFFFull && rel_number(268435, 456) >= FAR, "end of the relationships");

    std::set<uint64_t> numbers;
    std::set<std::string> guids;
    size_t made = 0;
    bool outside = true; // of the ranges other ids have: 0xD0000000 up to the header's 0xF0000005
    for (uint64_t solid :
         {0ull, 1ull, 2ull, 268435ull, 268436ull, 3221225ull, 3221226ull, 4026531ull, (1ull << 30) - 1})
        for (uint64_t k : {0ull, 1ull, 455ull, 456ull, 471ull, 472ull, 998ull, 999ull, 1000ull, 1001ull, 2000ull,
                           2500ull, (1ull << 32) - 1})
            for (uint64_t n : {guid_number(solid, k), rel_number(solid, k)}) {
                ++made;
                numbers.insert(n);
                guids.insert(ifc_guid(n));
                outside = outside && (n < GUID_MEMBER_RELS || n >= FAR);
            }
    check(numbers.size() == made && guids.size() == made, "every number and its text once");
    check(outside, "no number in another id's range");
    std::printf(g_fail ? "ifc_guid: %d failures\n" : "ifc_guid: all passed\n", g_fail);
    return g_fail != 0;
}
