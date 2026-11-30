// sin_index.h: adapy's SinFile open over a range source (sin_reader.py) and sin_index.build_index.
//
// Every rule below is the Python reader's, kept where it decides what lands in the index; the Python
// names are given so each can be checked against its original. What the open computes that the index
// never holds (the prefetched case's records, page releases) is left out. The pointer tables are walked
// as _read_pointer_tables walks them -- every monotone run of every table together, the run whose next
// records lie earliest in the file first -- so a paged reader visits the record pages once, in file order.
// What is kept per slot does not depend on that order.
#include "sin_index.h"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <list>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "sin_reader.h" // np_int64

namespace adacpp::fea::sin {

void BufferReader::read(uint64_t offset, std::size_t length, uint8_t *out) {
    if (offset > size_ || length > size_ - offset)
        throw std::out_of_range("BufferReader: read past the end");
    std::memcpy(out, data_ + offset, length);
}

namespace {

constexpr uint32_t PREAMBLE = 0x803;
constexpr int64_t NAME_LEN = 8;
constexpr int64_t SLOT = 8;                           // SLOT_STRIDE
constexpr int64_t MAX_RECORDS_PER_BLOCK = 50'000'000; // _MAX_RECORDS_PER_BLOCK
constexpr int64_t PTR_READ_SLOTS = int64_t{1} << 16;  // _PTR_READ_SLOTS
constexpr std::size_t PTR_FINE_SLOTS = 256;           // _PTR_FINE_SLOTS
constexpr int64_t IDENTITY_SPAN = int64_t{64} << 10;  // sin_index._IDENTITY_SPAN
constexpr int64_t MAX_HEADER = int64_t{1024} * 1024;  // _walk_header_area's prefix
constexpr int64_t HEADER_SEARCH = 4096;
constexpr unsigned PAGE_BITS = 20; // PagedByteSource's default page

const float NaN = std::numeric_limits<float>::quiet_NaN();

// ---- byte access (PagedByteSource's surface) ---------------------------------------------------------

class Source {
public:
    Source(PageReader &r, std::size_t cache_bytes)
        : r_(r), size_(static_cast<int64_t>(r.size())), whole_(r.data()),
          max_pages_(std::max<std::size_t>(1, cache_bytes >> PAGE_BITS)) {}

    int64_t size() const {
        return size_;
    }

    // read(): out of bounds raises, as PagedByteSource.read does.
    void read(int64_t off, int64_t len, uint8_t *out) {
        if (len <= 0)
            return;
        if (off < 0 || off + len > size_)
            throw std::out_of_range("SIN read [" + std::to_string(off) + ", " + std::to_string(off + len) +
                                    ") out of bounds (size " + std::to_string(size_) + ")");
        if (whole_) {
            std::memcpy(out, whole_ + off, static_cast<std::size_t>(len));
            return;
        }
        while (len > 0) {
            const int64_t pg = off >> PAGE_BITS;
            const std::vector<uint8_t> &p = page(pg);
            const int64_t lo = off - (pg << PAGE_BITS);
            const int64_t n = std::min<int64_t>(len, static_cast<int64_t>(p.size()) - lo);
            std::memcpy(out, p.data() + lo, static_cast<std::size_t>(n));
            out += n;
            off += n;
            len -= n;
        }
    }
    std::string read_str(int64_t off, int64_t len) {
        std::string s(static_cast<std::size_t>(std::max<int64_t>(len, 0)), '\0');
        read(off, len, reinterpret_cast<uint8_t *>(s.data()));
        return s;
    }
    // u32(): 0 past the end.
    uint32_t u32(int64_t off) {
        if (off < 0 || off + 4 > size_)
            return 0;
        uint32_t v;
        read(off, 4, reinterpret_cast<uint8_t *>(&v));
        return v;
    }
    // The float32 word at word index `w` (gather_f32; always called inside the file).
    float f32(int64_t w) {
        float v;
        const int64_t off = w * 4;
        if (whole_) {
            std::memcpy(&v, whole_ + off, 4);
            return v;
        }
        const int64_t pg = off >> PAGE_BITS;
        const std::vector<uint8_t> &p = page(pg);
        std::memcpy(&v, p.data() + (off - (pg << PAGE_BITS)), 4);
        return v;
    }
    // find(): [start, min(stop, size)).
    int64_t find_preamble(int64_t start, int64_t stop) {
        stop = std::min(stop, size_);
        if (start >= stop)
            return -1;
        std::vector<uint8_t> buf(static_cast<std::size_t>(stop - start));
        read(start, stop - start, buf.data());
        const uint8_t needle[4] = {0x03, 0x08, 0x00, 0x00};
        auto it = std::search(buf.begin(), buf.end(), needle, needle + 4);
        return it == buf.end() ? -1 : start + (it - buf.begin());
    }

private:
    const std::vector<uint8_t> &page(int64_t pg) {
        if (pg == last_pg_)
            return *last_;
        auto hit = pages_.find(pg);
        if (hit != pages_.end()) {
            lru_.splice(lru_.begin(), lru_, hit->second);
        } else {
            const int64_t start = pg << PAGE_BITS;
            const int64_t len = std::min<int64_t>(int64_t{1} << PAGE_BITS, size_ - start);
            lru_.emplace_front(pg, std::vector<uint8_t>(static_cast<std::size_t>(len)));
            r_.read(static_cast<uint64_t>(start), static_cast<std::size_t>(len), lru_.front().second.data());
            pages_[pg] = lru_.begin();
            while (lru_.size() > max_pages_) {
                pages_.erase(lru_.back().first);
                lru_.pop_back();
            }
        }
        last_pg_ = pg;
        last_ = &lru_.front().second;
        return *last_;
    }

    PageReader &r_;
    int64_t size_;
    const uint8_t *whole_;
    std::size_t max_pages_;
    std::list<std::pair<int64_t, std::vector<uint8_t>>> lru_;
    std::unordered_map<int64_t, decltype(lru_)::iterator> pages_;
    int64_t last_pg_ = -1;
    const std::vector<uint8_t> *last_ = nullptr;
};

// ---- names -------------------------------------------------------------------------------------------

// _is_block_name: an uppercase letter, then uppercase letters / digits, then only trailing spaces.
bool is_block_name(const std::string &raw) {
    if (raw.empty() || !(raw[0] >= 'A' && raw[0] <= 'Z'))
        return false;
    bool saw_space = false;
    for (char c : raw) {
        if (c == ' ') {
            saw_space = true;
            continue;
        }
        if (saw_space)
            return false;
        if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')))
            return false;
    }
    return true;
}

// str.rstrip() of ASCII-decoded bytes: Python's whitespace among the code points < 128.
std::string py_rstrip(std::string s) {
    auto ws = [](unsigned char c) { return c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f); };
    while (!s.empty() && ws(static_cast<unsigned char>(s.back())))
        s.pop_back();
    return s;
}

bool starts_with(const std::string &s, const char *prefix) {
    return s.rfind(prefix, 0) == 0;
}

const char *const PREFETCH_TABLES[] = {"RDPOINTS", "RDRESREF", "RDSTRESS", "RDIELCOR", "RDFORCES", "RDNODREA"};

bool is_prefetch_table(const std::string &name) {
    for (const char *t : PREFETCH_TABLES)
        if (name == t)
            return true;
    return false;
}

// An integral float in [1, 1024] (the NFIELD test of _first_invalid / _read_pointer_tables).
bool nfield_like(float v) {
    return v >= 1.0f && v <= 1024.0f && v == std::trunc(v);
}

// Insertion-ordered {name: value}, a later duplicate replacing the value in place (a Python dict).
template <class V> struct OrderedMap {
    std::vector<std::pair<std::string, V>> items;
    void set(const std::string &k, V v) {
        for (auto &kv : items)
            if (kv.first == k) {
                kv.second = std::move(v);
                return;
            }
        items.emplace_back(k, std::move(v));
    }
    const V *get(const std::string &k) const {
        for (const auto &kv : items)
            if (kv.first == k)
                return &kv.second;
        return nullptr;
    }
};

// ---- block headers ------------------------------------------------------------------------------------

struct BlockHeader { // _BlockHeader
    int64_t preamble_offset = 0;
    std::string name;
    int64_t nfield = 0, type_flag = 0, ptr_table_word = 0, ndim = 0;
    std::vector<int64_t> dims, capacity;
    int64_t pointer_table_offset = 0;
    int64_t read_cap = 0;
};

// _read_u32_slot
uint32_t read_u32_slot(Source &s, int64_t off) {
    if (off + SLOT > s.size())
        return 0;
    return s.u32(off + 4);
}

// _anchored_grown_ndim
int64_t anchored_grown_ndim(Source &s, int64_t payload, int64_t dim_bytes) {
    if (dim_bytes <= 0 || dim_bytes % (2 * SLOT) != SLOT)
        return 0;
    const int64_t k = dim_bytes / (2 * SLOT);
    if (!(1 <= k && k <= 4))
        return 0;
    for (int64_t d = 0; d < k; ++d) {
        const uint32_t used = read_u32_slot(s, payload + (4 + 2 * d) * SLOT);
        const uint32_t allocated = read_u32_slot(s, payload + (4 + 2 * d + 1) * SLOT);
        if (!(0 < used && used <= allocated))
            return 0;
    }
    return k;
}

// _decode_type_block(..., _header_only=True)
BlockHeader decode_header(Source &s, int64_t preamble_off) {
    BlockHeader h;
    h.preamble_offset = preamble_off;
    h.name = py_rstrip(s.read_str(preamble_off + 4, NAME_LEN));
    const int64_t payload = preamble_off + 4 + NAME_LEN;
    h.nfield = read_u32_slot(s, payload + 1 * SLOT);
    h.type_flag = read_u32_slot(s, payload + 2 * SLOT);
    h.ptr_table_word = read_u32_slot(s, payload + 3 * SLOT);

    int64_t pointer_table_offset = h.ptr_table_word * SLOT - 4;
    const int64_t dim_bytes = pointer_table_offset - payload - 4 * SLOT;
    const bool anchored = h.ptr_table_word > 0 && dim_bytes >= 0;
    int64_t ndim = 0;
    if (anchored && dim_bytes % (2 * SLOT) == 0) {
        ndim = dim_bytes / (2 * SLOT);
        if (ndim > 4)
            ndim = 0;
    }
    if (ndim == 0) {
        int64_t dim_slot = 4;
        while (true) {
            const uint32_t cap = read_u32_slot(s, payload + dim_slot * SLOT);
            const uint32_t pop = read_u32_slot(s, payload + (dim_slot + 1) * SLOT);
            if (cap == 0 || cap != pop)
                break;
            dim_slot += 2;
            if ((dim_slot - 4) / 2 >= 4)
                break;
        }
        ndim = (dim_slot - 4) / 2;
        if (anchored)
            ndim = std::max(ndim, anchored_grown_ndim(s, payload, dim_bytes));
        if (!anchored)
            pointer_table_offset = payload + dim_slot * SLOT;
    }
    h.ndim = ndim;
    for (int64_t d = 0; d < ndim; ++d) {
        h.capacity.push_back(read_u32_slot(s, payload + (4 + 2 * d) * SLOT));
        h.dims.push_back(read_u32_slot(s, payload + (4 + 2 * d + 1) * SLOT));
    }
    // read_cap = prod(dims) + 1, capped (Python's product is unbounded: saturate past the cap).
    bool zero = false;
    for (int64_t d : h.dims)
        zero |= d == 0;
    int64_t read_cap = 1;
    if (!zero) {
        int64_t total = 1;
        bool over = false;
        for (int64_t d : h.dims) {
            if (total > (MAX_RECORDS_PER_BLOCK + 1) / d) {
                over = true;
                break;
            }
            total *= d;
        }
        read_cap = over ? MAX_RECORDS_PER_BLOCK + 1 : total + 1;
    }
    if (read_cap <= 0 || read_cap > MAX_RECORDS_PER_BLOCK)
        read_cap = MAX_RECORDS_PER_BLOCK;
    h.read_cap = read_cap;
    h.pointer_table_offset = pointer_table_offset;
    return h;
}

// _read_candidate_slots: the slot values up to and including the first non-zero one outside the file.
std::vector<int64_t> read_candidate_slots(Source &s, int64_t offset, int64_t max_slots) {
    const int64_t file_end = s.size();
    const int64_t fe4 = file_end / 4;
    const int64_t avail = file_end > offset ? (file_end - offset) / SLOT : 0;
    max_slots = std::min(max_slots, avail);
    std::vector<int64_t> out;
    std::vector<uint32_t> u32;
    int64_t pos = 0;
    while (pos < max_slots) {
        const int64_t n = std::min(PTR_READ_SLOTS, max_slots - pos);
        u32.resize(static_cast<std::size_t>(n * 2));
        s.read(offset + pos * SLOT, n * SLOT, reinterpret_cast<uint8_t *>(u32.data()));
        for (int64_t i = 0; i < n; ++i) {
            const int64_t p = u32[static_cast<std::size_t>(2 * i + 1)];
            out.push_back(p);
            if (p != 0 && (p < 1 || p > fe4))
                return out;
        }
        pos += n;
    }
    return out;
}

// _trim_stale_packed_tail: the length the table keeps.
std::size_t trimmed_size(const std::vector<int64_t> &t, std::size_t cut, int64_t type_flag,
                         const std::vector<int64_t> &dims) {
    if (type_flag != 2 || dims.size() != 1 || dims[0] < 100'000)
        return cut;
    const int64_t extent = (dims[0] / 100'000) * (dims[0] % 100'000);
    const auto n = static_cast<int64_t>(cut);
    if (extent <= 0 || n <= extent + 1)
        return cut;
    if (t[static_cast<std::size_t>(extent)] != 0)
        return cut;
    if (n - (extent + 1) >= extent)
        return cut;
    return static_cast<std::size_t>(extent + 1);
}

// ---- pointer tables, walked together (_read_pointer_tables) ------------------------------------------

struct RecordHit {
    int64_t slot;
    uint32_t n_data;
    std::size_t word_at;
};

struct Table {
    std::vector<int64_t> t; // candidate slot values
    std::vector<float> nf;  // NFIELD word per slot (NaN where not read)
    std::vector<float> fw;  // first data word per slot (NaN where not read / not in the file)
    bool prefetch = false;
    std::vector<RecordHit> hits;
    std::vector<float> words;
};

struct Block { // TypeBlock, with what the range open keeps on it
    BlockHeader h;
    std::vector<int64_t> pointer_table;
    int64_t records_start = 0;
    std::vector<float> nfields; // _nfields / the case index's words: per kept slot
    std::vector<float> firsts;
    // _record_cache, for the static result tables
    std::vector<int64_t> rec_slots;
    std::vector<uint16_t> rec_n_data;
    std::vector<float> rec_words;
};

void walk_tables(Source &s, std::vector<Table> &tables) {
    const int64_t file_end = s.size();
    const int64_t fe4 = file_end / 4;
    struct Run {
        std::size_t ti;
        std::vector<int64_t> pos;
    };
    std::vector<Run> runs;
    using Key = std::tuple<int64_t, std::size_t, std::size_t>; // (pointer, run, k): heapq's tuple order
    std::priority_queue<Key, std::vector<Key>, std::greater<Key>> heap;
    for (std::size_t ti = 0; ti < tables.size(); ++ti) {
        const auto &t = tables[ti].t;
        Run run{ti, {}};
        int64_t prev = -1;
        for (std::size_t i = 0; i < t.size(); ++i) {
            const int64_t p = t[i];
            if (p < 1 || p > fe4)
                continue;
            if (!run.pos.empty() && p < prev) {
                runs.push_back(std::move(run));
                run = Run{ti, {}};
            }
            run.pos.push_back(static_cast<int64_t>(i));
            prev = p;
        }
        if (!run.pos.empty())
            runs.push_back(std::move(run));
    }
    for (std::size_t ri = 0; ri < runs.size(); ++ri)
        heap.emplace(tables[runs[ri].ti].t[static_cast<std::size_t>(runs[ri].pos[0])], ri, 0);

    while (!heap.empty()) {
        auto [key, ri, k] = heap.top();
        heap.pop();
        (void) key;
        const Run &run = runs[ri];
        Table &tb = tables[run.ti];
        const std::size_t end = std::min(run.pos.size(), k + PTR_FINE_SLOTS);
        for (std::size_t j = k; j < end; ++j) {
            const auto slot = static_cast<std::size_t>(run.pos[j]);
            const int64_t p = tb.t[slot];
            const float nf = s.f32(p - 1);
            tb.nf[slot] = nf;
            tb.fw[slot] = p * 4 + 4 <= file_end ? s.f32(p) : NaN;
            if (tb.prefetch && nfield_like(nf)) { // gather_records_of
                const int64_t n_data = static_cast<int64_t>(nf) - 1;
                if (n_data > 0 && p * 4 + n_data * 4 <= file_end) {
                    tb.hits.push_back({static_cast<int64_t>(slot), static_cast<uint32_t>(n_data), tb.words.size()});
                    for (int64_t w = 0; w < n_data; ++w)
                        tb.words.push_back(s.f32(p + w));
                }
            }
        }
        if (end < run.pos.size())
            heap.emplace(tb.t[static_cast<std::size_t>(run.pos[end])], ri, end);
    }
}

// The cut of a table whose slots are read: the first non-zero slot outside the file or whose NFIELD word is
// not one.
std::size_t table_cut(const std::vector<int64_t> &t, const std::vector<float> &nf, int64_t fe4) {
    for (std::size_t i = 0; i < t.size(); ++i) {
        const int64_t p = t[i];
        if (p != 0 && !(p >= 1 && p <= fe4 && nfield_like(nf[i])))
            return i;
    }
    return t.size();
}

std::vector<Block> read_pointer_tables(Source &s, const std::vector<BlockHeader> &headers) {
    const int64_t fe4 = s.size() / 4;
    std::vector<Table> tables(headers.size());
    for (std::size_t i = 0; i < headers.size(); ++i) {
        Table &tb = tables[i];
        tb.t = read_candidate_slots(s, headers[i].pointer_table_offset, headers[i].read_cap);
        tb.nf.assign(tb.t.size(), NaN);
        tb.fw.assign(tb.t.size(), NaN);
        tb.prefetch = is_prefetch_table(headers[i].name);
    }
    walk_tables(s, tables);

    std::vector<Block> blocks(headers.size());
    for (std::size_t i = 0; i < headers.size(); ++i) {
        Table &tb = tables[i];
        Block &b = blocks[i];
        b.h = headers[i];
        const std::size_t cut = table_cut(tb.t, tb.nf, fe4);
        const std::size_t n = trimmed_size(tb.t, cut, b.h.type_flag, b.h.dims); // _finish_type_block
        b.pointer_table.assign(tb.t.begin(), tb.t.begin() + static_cast<std::ptrdiff_t>(n));
        b.records_start = b.h.pointer_table_offset + static_cast<int64_t>(n) * SLOT;
        b.nfields.resize(n);
        b.firsts.assign(tb.fw.begin(), tb.fw.begin() + static_cast<std::ptrdiff_t>(n));
        for (std::size_t j = 0; j < n; ++j) {
            const int64_t p = tb.t[j];
            b.nfields[j] = (p >= 1 && p <= fe4) ? tb.nf[j] : NaN;
        }
        // _record_cache(recs, cut): the cut BEFORE the stale tail is trimmed, as the Python keeps it.
        std::sort(tb.hits.begin(), tb.hits.end(),
                  [](const RecordHit &a, const RecordHit &c) { return a.slot < c.slot; });
        for (const RecordHit &hit : tb.hits) {
            if (hit.slot >= static_cast<int64_t>(cut))
                break;
            b.rec_slots.push_back(hit.slot);
            b.rec_n_data.push_back(static_cast<uint16_t>(hit.n_data));
            b.rec_words.insert(b.rec_words.end(), tb.words.begin() + static_cast<std::ptrdiff_t>(hit.word_at),
                               tb.words.begin() + static_cast<std::ptrdiff_t>(hit.word_at + hit.n_data));
        }
        tb = Table{};
    }
    return blocks;
}

// _read_pointer_table + _finish_type_block for one block, as far as its populated count goes.
int64_t populated_count(Source &s, const BlockHeader &h) {
    const int64_t fe4 = s.size() / 4;
    std::vector<int64_t> t = read_candidate_slots(s, h.pointer_table_offset, h.read_cap);
    std::size_t cut = t.size();
    for (std::size_t i = 0; i < t.size(); ++i) {
        const int64_t p = t[i];
        if (p == 0)
            continue;
        if (!(p >= 1 && p <= fe4 && nfield_like(s.f32(p - 1)))) {
            cut = i;
            break;
        }
    }
    const std::size_t n = trimmed_size(t, cut, h.type_flag, h.dims);
    int64_t count = 0;
    for (std::size_t i = 0; i < n; ++i)
        count += t[i] != 0;
    return count;
}

// ---- the open (SinFile over a range source) -----------------------------------------------------------

struct SinOpen {
    std::vector<std::pair<int64_t, std::string>> header_blocks;
    std::vector<std::pair<int64_t, int64_t>> refs; // (IREF, PTAB byte offset)
    std::optional<int64_t> active_iref;
    std::vector<std::pair<int64_t, OrderedMap<Block>>> decoded; // super_elements, insertion order
    const OrderedMap<Block> *super_element(int64_t iref) const {
        for (const auto &kv : decoded)
            if (kv.first == iref)
                return &kv.second;
        return nullptr;
    }
};

class Opener {
public:
    explicit Opener(Source &s) : s_(s) {}

    SinOpen open() {
        SinOpen o;
        walk_header_area(o);
        if (o.refs.empty())
            return o;
        const std::optional<int64_t> default_iref = pick_default(o);
        if (!default_iref)
            return o;
        // Range source: every PTAB entry when there is more than one RESULTS record (decode_super_elements),
        // else the default one alone (use_super_element). Either way one merged walk.
        std::vector<int64_t> todo;
        if (o.refs.size() > 1) {
            for (const auto &[ir, b] : o.refs)
                if (is_ptab(b) && std::find(todo.begin(), todo.end(), ir) == todo.end())
                    todo.push_back(ir);
        } else {
            todo.push_back(*default_iref);
        }
        decode(o, todo);
        o.active_iref = default_iref;
        return o;
    }

    // decode_super_elements for those not decoded yet.
    void decode(SinOpen &o, const std::vector<int64_t> &irefs) {
        std::vector<std::pair<int64_t, std::size_t>> groups;
        std::vector<BlockHeader> flat;
        for (int64_t ir : irefs) {
            if (o.super_element(ir))
                continue;
            bool dup = false;
            for (const auto &g : groups)
                dup |= g.first == ir;
            if (dup)
                continue;
            std::vector<BlockHeader> hs = super_element_headers(o, ir);
            groups.emplace_back(ir, hs.size());
            for (auto &h : hs)
                flat.push_back(std::move(h));
        }
        if (groups.empty())
            return;
        std::vector<Block> blocks = read_pointer_tables(s_, flat);
        std::size_t k = 0;
        for (const auto &[ir, n] : groups) {
            OrderedMap<Block> out;
            for (std::size_t j = 0; j < n; ++j, ++k) {
                const std::string name = blocks[k].h.name;
                out.set(name, std::move(blocks[k]));
            }
            o.decoded.emplace_back(ir, std::move(out));
        }
    }

    bool is_ptab(int64_t ptab_byte) {
        if (ptab_byte + 12 + 5 * SLOT + 4 > s_.size())
            return false;
        if (s_.u32(ptab_byte) != PREAMBLE)
            return false;
        return py_rstrip(s_.read_str(ptab_byte + 4, NAME_LEN)) == "PTAB";
    }

private:
    // _walk_header_area
    void walk_header_area(SinOpen &o) {
        const int64_t file_end = s_.size();
        const int64_t max_header = std::min(file_end, MAX_HEADER);
        int64_t i = 0;
        while (i < max_header) {
            if (s_.u32(i) != PREAMBLE)
                break;
            const std::string raw = s_.read_str(i + 4, NAME_LEN);
            if (!is_block_name(raw))
                break;
            const std::string name = py_rstrip(raw);
            o.header_blocks.emplace_back(i, name);
            if (name == "RESULTS") {
                const int64_t iref = s_.u32(i + 16);
                const uint64_t ipfile = uint64_t{s_.u32(i + 20)} | (uint64_t{s_.u32(i + 24)} << 32);
                // (ipfile - 1) * 8 + 12 < file_end, without overflowing 64 bits.
                if (ipfile > 0 && ipfile - 1 < static_cast<uint64_t>(file_end) / 8 + 1) {
                    const int64_t ptab_byte = static_cast<int64_t>(ipfile - 1) * 8;
                    if (ptab_byte + 12 < file_end)
                        o.refs.emplace_back(iref, ptab_byte);
                }
            }
            if (name == "IEND")
                break;
            const int64_t next_i = s_.find_preamble(i + 4, std::min(i + HEADER_SEARCH, max_header));
            if (next_i < 0)
                break;
            i = next_i;
        }
    }

    // _walk_ptab
    std::vector<int64_t> walk_ptab(int64_t ptab_byte) {
        const int64_t file_end = s_.size();
        std::vector<int64_t> offsets;
        if (ptab_byte + 12 > file_end || s_.u32(ptab_byte) != PREAMBLE)
            return offsets;
        if (py_rstrip(s_.read_str(ptab_byte + 4, NAME_LEN)) != "PTAB")
            return offsets;
        const int64_t payload = ptab_byte + 4 + NAME_LEN;
        const int64_t count = int64_t{read_u32_slot(s_, payload + 4 * SLOT)} + 1;
        if (!(1 < count && count <= 1024))
            return offsets;
        for (int64_t idx = 0; idx < count; ++idx) {
            const int64_t slot = payload + (6 + idx) * SLOT;
            if (slot + SLOT > file_end)
                break;
            const uint32_t lo = s_.u32(slot), hi = s_.u32(slot + 4);
            const int64_t ptr = lo == 0 ? hi : lo;
            if (ptr <= 0)
                continue;
            offsets.push_back((ptr - 1) * 8);
        }
        return offsets;
    }

    int64_t ptab_of(const SinOpen &o, int64_t iref) {
        for (const auto &[ir, b] : o.refs)
            if (ir == iref)
                return b;
        throw std::out_of_range("super-element IREF=" + std::to_string(iref) + " not in this SIN");
    }

    // _super_element_headers
    std::vector<BlockHeader> super_element_headers(const SinOpen &o, int64_t iref) {
        const int64_t file_end = s_.size();
        std::vector<BlockHeader> headers;
        for (int64_t off : walk_ptab(ptab_of(o, iref))) {
            if (off <= 0 || off + 12 > file_end)
                continue;
            if (s_.u32(off) != PREAMBLE)
                continue;
            if (!is_block_name(s_.read_str(off + 4, NAME_LEN)))
                continue;
            headers.push_back(decode_header(s_, off));
        }
        return headers;
    }

    // _block_directory (cached)
    const OrderedMap<int64_t> &block_directory(const SinOpen &o, int64_t iref) {
        for (const auto &d : directories_)
            if (d.first == iref)
                return d.second;
        OrderedMap<int64_t> out;
        int64_t ptab_byte = -1;
        for (const auto &[ir, b] : o.refs)
            if (ir == iref) {
                ptab_byte = b;
                break;
            }
        if (ptab_byte >= 0) {
            const int64_t file_end = s_.size();
            for (int64_t off : walk_ptab(ptab_byte)) {
                if (off <= 0 || off + 12 > file_end || s_.u32(off) != PREAMBLE)
                    continue;
                const std::string raw = s_.read_str(off + 4, NAME_LEN);
                if (is_block_name(raw))
                    out.set(py_rstrip(raw), off);
            }
        }
        directories_.emplace_back(iref, std::move(out));
        return directories_.back().second;
    }

    // _entry_count(iref, "GELMNT1") before anything is decoded (cached per iref).
    int64_t gelmnt1_count(const SinOpen &o, int64_t iref) {
        for (const auto &c : counts_)
            if (c.first == iref)
                return c.second;
        int64_t n = 0;
        if (const int64_t *off = block_directory(o, iref).get("GELMNT1"))
            n = populated_count(s_, decode_header(s_, *off));
        counts_.emplace_back(iref, n);
        return n;
    }

    // _pick_default_super_element
    std::optional<int64_t> pick_default(const SinOpen &o) {
        std::optional<int64_t> best;
        std::tuple<bool, bool, std::size_t> best_score{};
        for (const auto &[iref, ptab_byte] : o.refs) {
            if (!is_ptab(ptab_byte))
                continue;
            const OrderedMap<int64_t> &names = block_directory(o, iref);
            bool rv = false;
            for (const auto &kv : names.items)
                rv |= starts_with(kv.first, "RV");
            const std::tuple<bool, bool, std::size_t> score{gelmnt1_count(o, iref) > 0, rv, names.items.size()};
            if (!best || score > best_score) {
                best_score = score;
                best = iref;
            }
        }
        return best;
    }

    Source &s_;
    std::vector<std::pair<int64_t, OrderedMap<int64_t>>> directories_;
    std::vector<std::pair<int64_t, int64_t>> counts_;
};

// ---- the index writer (sin_index._Writer, build_index) ------------------------------------------------

class Json {
public:
    std::string out;
    void raw(const char *s) {
        out += s;
    }
    void raw(const std::string &s) {
        out += s;
    }
    void num(int64_t v) {
        out += std::to_string(v);
    }
    // repr(float) for the values an index holds (integral NFIELDs).
    void flt(double v) {
        char buf[64];
        if (std::isfinite(v) && v == std::floor(v) && std::fabs(v) < 1e16)
            std::snprintf(buf, sizeof buf, "%.1f", v);
        else
            std::snprintf(buf, sizeof buf, "%.17g", v);
        out += buf;
    }
    // json.dumps of a str (ensure_ascii).
    void str(const std::string &s) {
        out += '"';
        for (unsigned char c : s) {
            switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            default:
                if (c < 0x20 || c >= 0x7f) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
            }
        }
        out += '"';
    }
    void key(const char *k) {
        str(k);
        out += ':';
    }
    void ints(const std::vector<int64_t> &v) {
        out += '[';
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i)
                out += ',';
            num(v[i]);
        }
        out += ']';
    }
};

class Writer {
public:
    std::vector<uint8_t> chunks;

    // put(): `shape` is the array's shape; returns its JSON entry.
    std::string put(const char *dtype, const std::vector<int64_t> &shape, const void *data, std::size_t nbytes) {
        uLongf bound = compressBound(static_cast<uLong>(nbytes));
        std::vector<uint8_t> raw(bound);
        static const uint8_t empty = 0;
        const int rc = compress2(raw.data(), &bound, nbytes ? static_cast<const Bytef *>(data) : &empty,
                                 static_cast<uLong>(nbytes), 1);
        if (rc != Z_OK)
            throw std::runtime_error("SIN index: zlib compress failed");
        Json j;
        j.raw("{");
        j.key("dtype");
        j.str(dtype);
        j.raw(",");
        j.key("shape");
        j.ints(shape);
        j.raw(",");
        j.key("offset");
        j.num(static_cast<int64_t>(chunks.size()));
        j.raw(",");
        j.key("nbytes");
        j.num(static_cast<int64_t>(bound));
        j.raw("}");
        chunks.insert(chunks.end(), raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(bound));
        return j.out;
    }
    template <class T> std::string put(const char *dtype, const std::vector<T> &v) {
        return put(dtype, {static_cast<int64_t>(v.size())}, v.data(), v.size() * sizeof(T));
    }
    // _narrow: int32 when every value fits, else int64.
    std::string put_narrow(const std::vector<int64_t> &v) {
        bool fits = true;
        for (int64_t x : v)
            if (x < 0 || x > std::numeric_limits<int32_t>::max()) {
                fits = false;
                break;
            }
        if (!fits)
            return put("<i8", v);
        std::vector<int32_t> n(v.size());
        for (std::size_t i = 0; i < v.size(); ++i)
            n[i] = static_cast<int32_t>(v[i]);
        return put("<i4", n);
    }
};

// _CaseIndex.from_words over a decoded RV* block, written as build_index writes it.
void put_case_index(Json &j, Writer &w, const Block &b, int64_t file_end) {
    const int64_t fe4 = file_end / 4;
    const auto &ptrs = b.pointer_table;
    std::vector<int64_t> testable, first;
    std::vector<uint16_t> widths;
    std::optional<double> nfield;
    std::optional<int64_t> min_pointer;
    bool any = false, same = true;
    float nf0 = 0;
    for (std::size_t i = 0; i < ptrs.size(); ++i) {
        const int64_t p = ptrs[i];
        if (!(p >= 1 && p <= fe4))
            continue;
        const float nf = b.nfields[i];
        if (!any) {
            nf0 = nf;
            min_pointer = p;
        } else {
            same &= nf == nf0;
            min_pointer = std::min(*min_pointer, p);
        }
        any = true;
        if (p * 4 + 4 <= file_end) {
            testable.push_back(p);
            first.push_back(np_int64(b.firsts[i]));
            widths.push_back(static_cast<uint16_t>(static_cast<int32_t>(nf)));
        }
    }
    std::vector<int64_t> pointers, keys, spans;
    std::vector<uint16_t> nfields;
    if (any) {
        same &= nf0 == nf0; // NaN: np.all(nf == nf[0]) is False
        if (same)
            nfield = static_cast<double>(nf0);
        std::vector<std::size_t> order(testable.size());
        for (std::size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t c) { return first[a] < first[c]; });
        pointers.reserve(order.size());
        nfields.reserve(order.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            pointers.push_back(testable[order[i]]);
            nfields.push_back(widths[order[i]]);
            const int64_t k = first[order[i]];
            if (keys.empty() || keys.back() != k) {
                keys.push_back(k);
                spans.push_back(static_cast<int64_t>(i));
                spans.push_back(static_cast<int64_t>(i) + 1);
            } else {
                spans.back() = static_cast<int64_t>(i) + 1;
            }
        }
    }
    j.raw(",");
    j.key("case_index");
    j.raw("{");
    j.key("pointers");
    j.raw(w.put_narrow(pointers));
    j.raw(",");
    j.key("keys");
    j.raw(w.put("<i8", keys));
    j.raw(",");
    j.key("spans");
    j.raw(w.put("<i8", {static_cast<int64_t>(keys.size()), 2}, spans.data(), spans.size() * sizeof(int64_t)));
    j.raw(",");
    j.key("nfield");
    if (nfield)
        j.flt(*nfield);
    else
        j.raw("null");
    j.raw(",");
    j.key("min_pointer");
    if (min_pointer)
        j.num(*min_pointer);
    else
        j.raw("null");
    if (any) { // from_words leaves nfields None when no pointer is in the file
        j.raw(",");
        j.key("nfields");
        j.raw(w.put("<u2", nfields));
    }
    j.raw("}");
}

std::string identity_json(Source &s) {
    const int64_t size = s.size();
    const int64_t head_n = std::min(IDENTITY_SPAN, size);
    const int64_t tail_start = std::max<int64_t>(0, size - IDENTITY_SPAN);
    std::vector<uint8_t> head(static_cast<std::size_t>(head_n)), tail(static_cast<std::size_t>(size - tail_start));
    s.read(0, head_n, head.data());
    s.read(tail_start, size - tail_start, tail.data());
    Json j;
    j.raw("{");
    j.key("size");
    j.num(size);
    j.raw(",");
    j.key("head_sha256");
    j.str(sha256_hex(head.data(), head.size()));
    j.raw(",");
    j.key("tail_sha256");
    j.str(sha256_hex(tail.data(), tail.size()));
    j.raw("}");
    return j.out;
}

// ---- SHA-256 ------------------------------------------------------------------------------------------

constexpr std::array<uint32_t, 64> K256 = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline uint32_t rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

void sha256_block(std::array<uint32_t, 8> &h, const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = (uint32_t{p[4 * i]} << 24) | (uint32_t{p[4 * i + 1]} << 16) | (uint32_t{p[4 * i + 2]} << 8) |
               uint32_t{p[4 * i + 3]};
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
        const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

} // namespace

std::string sha256_hex(const uint8_t *data, std::size_t n) {
    std::array<uint32_t, 8> h = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::size_t i = 0;
    for (; i + 64 <= n; i += 64)
        sha256_block(h, data + i);
    uint8_t tail[128] = {};
    const std::size_t rest = n - i;
    if (rest)
        std::memcpy(tail, data + i, rest);
    tail[rest] = 0x80;
    const std::size_t blocks = rest + 9 <= 64 ? 1 : 2;
    const uint64_t bits = static_cast<uint64_t>(n) * 8;
    for (int b = 0; b < 8; ++b)
        tail[blocks * 64 - 1 - b] = static_cast<uint8_t>(bits >> (8 * b));
    for (std::size_t b = 0; b < blocks; ++b)
        sha256_block(h, tail + 64 * b);
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint32_t v : h)
        for (int s = 28; s >= 0; s -= 4)
            out += hex[(v >> s) & 0xf];
    return out;
}

std::vector<uint8_t> build_index(PageReader &reader, const IndexOptions &options) {
    Source s(reader, options.page_cache_bytes);
    Opener opener(s);
    SinOpen o = opener.open();

    std::vector<int64_t> irefs;
    for (const auto &[ir, b] : o.refs)
        if (opener.is_ptab(b))
            irefs.push_back(ir);
    opener.decode(o, irefs);

    const int64_t file_end = s.size();
    const int64_t fe4 = file_end / 4;
    Writer w;
    Json blocks;
    blocks.raw("[");
    bool first_block = true;
    for (int64_t iref : irefs) {
        const OrderedMap<Block> *se = o.super_element(iref);
        if (!se)
            continue;
        for (const auto &[name, b] : se->items) {
            Json j;
            j.raw(first_block ? "{" : ",{");
            first_block = false;
            j.key("iref");
            j.num(iref);
            j.raw(",");
            j.key("preamble_offset");
            j.num(b.h.preamble_offset);
            j.raw(",");
            j.key("name");
            j.str(b.h.name);
            j.raw(",");
            j.key("nfield");
            j.num(b.h.nfield);
            j.raw(",");
            j.key("type_flag");
            j.num(b.h.type_flag);
            j.raw(",");
            j.key("ptr_table_word");
            j.num(b.h.ptr_table_word);
            j.raw(",");
            j.key("ndim");
            j.num(b.h.ndim);
            j.raw(",");
            j.key("dims");
            j.ints(b.h.dims);
            j.raw(",");
            j.key("capacity");
            j.ints(b.h.capacity);
            j.raw(",");
            j.key("pointer_table_offset");
            j.num(b.h.pointer_table_offset);
            j.raw(",");
            j.key("records_start");
            j.num(b.records_start);
            j.raw(",");
            j.key("pointer_table");
            j.raw(w.put_narrow(b.pointer_table));
            if (starts_with(name, "RV") && !b.pointer_table.empty()) {
                put_case_index(j, w, b, file_end);
            } else if (is_prefetch_table(name) && !b.pointer_table.empty()) {
                // The kept NFIELD words: NaN where a slot has no record word in the file.
                std::vector<float> nfields(b.pointer_table.size(), NaN);
                for (std::size_t i = 0; i < nfields.size(); ++i) {
                    const int64_t p = b.pointer_table[i];
                    if (p > 0 && p <= fe4)
                        nfields[i] = b.nfields[i];
                }
                j.raw(",");
                j.key("records");
                j.raw("{");
                j.key("slots");
                j.raw(w.put_narrow(b.rec_slots));
                j.raw(",");
                j.key("n_data");
                j.raw(w.put("<u2", b.rec_n_data));
                j.raw(",");
                j.key("words");
                j.raw(w.put("<f4", b.rec_words));
                j.raw(",");
                j.key("nfields");
                j.raw(w.put("<f4", nfields));
                j.raw("}");
            }
            j.raw("}");
            blocks.raw(j.out);
        }
    }
    blocks.raw("]");

    Json meta;
    meta.raw("{");
    meta.key("format");
    meta.str("adapy-sin-index");
    meta.raw(",");
    meta.key("version");
    meta.num(1);
    meta.raw(",");
    meta.key("identity");
    meta.raw(identity_json(s));
    meta.raw(",");
    meta.key("header_blocks");
    meta.raw("[");
    for (std::size_t i = 0; i < o.header_blocks.size(); ++i) {
        meta.raw(i ? ",[" : "[");
        meta.num(o.header_blocks[i].first);
        meta.raw(",");
        meta.str(o.header_blocks[i].second);
        meta.raw("]");
    }
    meta.raw("],");
    meta.key("super_element_refs");
    meta.raw("[");
    for (std::size_t i = 0; i < o.refs.size(); ++i) {
        meta.raw(i ? ",[" : "[");
        meta.num(o.refs[i].first);
        meta.raw(",");
        meta.num(o.refs[i].second);
        meta.raw("]");
    }
    meta.raw("],");
    meta.key("directories");
    meta.raw("{");
    std::vector<int64_t> seen;
    for (int64_t iref : irefs) {
        if (std::find(seen.begin(), seen.end(), iref) != seen.end())
            continue;
        meta.raw(seen.empty() ? "" : ",");
        seen.push_back(iref);
        meta.str(std::to_string(iref));
        meta.raw(":{");
        if (const OrderedMap<Block> *se = o.super_element(iref)) {
            for (std::size_t i = 0; i < se->items.size(); ++i) {
                meta.raw(i ? "," : "");
                meta.str(se->items[i].first);
                meta.raw(":");
                meta.num(se->items[i].second.h.preamble_offset);
            }
        }
        meta.raw("}");
    }
    meta.raw("},");
    meta.key("default_iref");
    const std::optional<int64_t> active = options.default_iref ? *options.default_iref : o.active_iref;
    if (active)
        meta.num(*active);
    else
        meta.raw("null");
    meta.raw(",");
    meta.key("blocks");
    meta.raw(blocks.out);
    meta.raw("}");

    std::vector<uint8_t> out;
    out.reserve(12 + meta.out.size() + w.chunks.size());
    out.insert(out.end(), {'A', 'S', 'I', 'X'});
    auto u32le = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b)
            out.push_back(static_cast<uint8_t>(v >> (8 * b)));
    };
    u32le(1);
    u32le(static_cast<uint32_t>(meta.out.size()));
    out.insert(out.end(), meta.out.begin(), meta.out.end());
    out.insert(out.end(), w.chunks.begin(), w.chunks.end());
    return out;
}

} // namespace adacpp::fea::sin
