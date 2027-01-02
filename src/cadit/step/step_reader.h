// STEP (Part-21) -> NGEOM neutral records resolver. First slice: planar B-rep.
//
// Consumes a parsed entity map (id -> Instance, from step_part21.h) and builds an
// adacpp::ngeom::NgeomDoc. Neutral records are populated to match ngeom_decode.h field-for-field,
// so a natively-read solid tessellates identically to the same solid round-tripped through the
// adapy Python serializer + the NGEOM decoder (the parity oracle).
//
// Supported now: MANIFOLD_SOLID_BREP / CLOSED_SHELL / OPEN_SHELL / ADVANCED_FACE / FACE_SURFACE /
// FACE_OUTER_BOUND / FACE_BOUND / EDGE_LOOP / POLY_LOOP / ORIENTED_EDGE / EDGE_CURVE /
// VERTEX_POINT / AXIS2_PLACEMENT_3D / CARTESIAN_POINT / DIRECTION; surfaces PLANE /
// CYLINDRICAL_SURFACE / CONICAL_SURFACE / SPHERICAL_SURFACE / TOROIDAL_SURFACE /
// B_SPLINE_SURFACE_WITH_KNOTS (+ rational complex records); edge curves CIRCLE / ELLIPSE /
// B_SPLINE_CURVE_WITH_KNOTS (+ rational) (LINE -> null, straight through endpoints, matching the
// Python serializer's geom=-1 for Line). Metadata: per-solid colour (STYLED_ITEM -> COLOUR_RGB,
// BFS style tree) + per-instance world placement matrices (CDSR/SRR/ITEM_DEFINED_TRANSFORMATION/
// CARTESIAN_TRANSFORMATION_OPERATOR_3D assembly graph and MAPPED_ITEMs) on NgeomRoot, and the file length-unit scale
// (LENGTH_UNIT/SI_UNIT) on NgeomDoc. Mixed-unit files (mm/cm/metre contexts in one file) are handled via
// per-representation rep_factor (rep_scale/global_scale), baked into placement translations + each solid's rotation
// block — so a metre-context part in an mm file is sized correctly instead of collapsing 1000x. A B-spline may leave
// its knots to its type (UNIFORM_, QUASI_UNIFORM_, BEZIER_ .._CURVE and .._SURFACE): they are worked out
// (ngeom_bspline.h implied_knots), and one that has none is refused like any damaged B-spline.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <deque>
#include <forward_list>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../cad/posix_compat.h"

#ifdef ADACPP_HAVE_ZLIB
#include <zlib.h>
#endif

#include "ngeom_bspline.h"     // BSplineCurve / BSplineSurface / expand_knots
#include "ngeom_shell_sense.h" // turn_loops_by_neighbours
#include "ngeom_sweep.h"       // make_swept_disk (shared with the IFC reader)
#include "ngeom_topology.h"    // pulls ngeom_curves.h / ngeom_surfaces.h / ngeom_math.h
#include "record_path.h"
#include "step_binio.h"
#include "operator_axes.h"
#include "spf_text.h"
#include "step_part21.h"
#include "straight_edges.h"

namespace adacpp::step {

namespace ng = adacpp::ngeom;

// 4x4 homogeneous matrix, column-major (glTF order): index = col*4 + row; columns 0..2 are the x/
// y/z basis vectors, column 3 is the translation.
using Mat4 = std::array<double, 16>;
namespace mat4 {
inline Mat4 ident() {
    Mat4 m{};
    m[0] = m[5] = m[10] = m[15] = 1.0;
    return m;
}
inline Mat4 from_frame(const ng::Frame &f) {
    Mat4 m{};
    m[0] = f.x.x;
    m[1] = f.x.y;
    m[2] = f.x.z;
    m[4] = f.y.x;
    m[5] = f.y.y;
    m[6] = f.y.z;
    m[8] = f.z.x;
    m[9] = f.z.y;
    m[10] = f.z.z;
    m[12] = f.o.x;
    m[13] = f.o.y;
    m[14] = f.o.z;
    m[15] = 1.0;
    return m;
}
inline Mat4 mul(const Mat4 &A, const Mat4 &B) { // A*B (math), column-major
    Mat4 C{};
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) {
            double s = 0;
            for (int k = 0; k < 4; ++k)
                s += A[k * 4 + i] * B[j * 4 + k];
            C[j * 4 + i] = s;
        }
    return C;
}
// Inverse of a rigid transform [R|t] with orthonormal R (axis2 placements): [R^T | -R^T t].
inline Mat4 rigid_inverse(const Mat4 &M) {
    Mat4 r{};
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            r[a * 4 + b] = M[b * 4 + a]; // transpose the 3x3
    double t[3] = {M[12], M[13], M[14]};
    for (int i = 0; i < 3; ++i) {
        double s = 0;
        for (int j = 0; j < 3; ++j)
            s += M[i * 4 + j] * t[j];
        r[12 + i] = -s;
    }
    r[15] = 1.0;
    return r;
}
// Inverse of axes of one length, square to each other, and a move.
inline Mat4 similar_inverse(const Mat4 &M) {
    const double k = M[0] * M[0] + M[1] * M[1] + M[2] * M[2];
    Mat4 r = rigid_inverse(M);
    for (int c = 0; c < 4; ++c)
        for (int i = 0; i < 3; ++i)
            r[c * 4 + i] /= k;
    return r;
}
inline bool is_identity(const Mat4 &m, double tol = 1e-12) {
    Mat4 I = ident();
    for (int k = 0; k < 16; ++k)
        if (std::abs(m[k] - I[k]) > tol)
            return false;
    return true;
}
} // namespace mat4

// Empty a map that is filled and emptied again for every solid. clear() costs the number of buckets and keeps
// them, so a map that once held a whole model's metadata, or one very large solid, would make every later solid
// pay for that. Here a table much larger than what it held is given back: what this costs follows from the
// solid just read alone. Like clear(), it invalidates every pointer into the map.
template <class Map> void clear_working_map(Map &m) {
    constexpr size_t KEEP = 1024; // buckets that are cheap to clear and save small solids the growing
    // 8 isn't critical: only well above the 1 to 3 buckets an entry that growing leaves, so a table in use stays
    if (m.bucket_count() > KEEP && m.bucket_count() / 8 > m.size())
        Map().swap(m);
    else
        m.clear();
}

// Entity ids grouped by the types the resolver scans wholesale (roots + the metadata entities).
struct TypeLists {
    std::vector<long> roots;  // MANIFOLD_SOLID_BREP / SHELL_BASED_SURFACE_MODEL
    std::vector<long> styled; // STYLED_ITEM
    std::vector<long> absr;   // ADVANCED_BREP_SHAPE_REPRESENTATION
    std::vector<long> srr;    // SHAPE_REPRESENTATION_RELATIONSHIP
    std::vector<long> cdsr;   // CONTEXT_DEPENDENT_SHAPE_REPRESENTATION
    std::vector<long> sdr;    // SHAPE_DEFINITION_REPRESENTATION
    std::vector<long> nauo;   // NEXT_ASSEMBLY_USAGE_OCCURRENCE (product-tree assembly)
    std::vector<long> units;  // unit complex records / SI_UNIT / CONVERSION_BASED_UNIT
    std::vector<long> mapped; // MAPPED_ITEM
    // Complex records of no kind that a file has many of (see is_common_complex_name). Only the scan fills this.
    std::vector<long> complexes;
};

// How a link puts a part into an assembly: a placement in each of the two that are to meet, or an operator that takes
// the coordinates of one to those of the other. None of these: both have the same coordinates.
struct LinkPlacement {
    long in_part = 0, in_assembly = 0; // AXIS2_PLACEMENT_3D; the second may be an operator
    long part = 0, assembly = 0;       // the representations whose units they are in
    bool backwards = false;            // the operator takes the assembly's coordinates to the part's
    bool mapped = false;               // of a MAPPED_ITEM: the origin of its map, and its target
};

// The products of a file as it links them, and where each solid belongs. A product that is used several times is
// here once, with a link for each use: the paths of NgeomRoot::instance_paths are the ways through these links.
struct ProductStructure {
    struct Node {
        long rep = 0; // its SHAPE_REPRESENTATION; 0: known by its PRODUCT_DEFINITION only
        long pd = 0;  // PRODUCT_DEFINITION; 0: none
    };
    struct Link {
        int parent = 0, child = 0; // in nodes
        LinkPlacement at;
        long nauo = 0;      // NEXT_ASSEMBLY_USAGE_OCCURRENCE; 0: none
        int matrix = -1;    // in matrices, instead of `at`
        bool again = false; // of an occurrence that another link stands for too
    };
    struct Body {
        int node = -1;      // in nodes; -1: in no product
        double scale = 1.0; // from its length unit to the file's
    };
    std::vector<Node> nodes;
    std::vector<Link> links;               // without cycles
    std::unordered_map<long, Body> bodies; // by the solid's id
    // A placement of STEP is a rotation and a move. What an operator scales or mirrors is a product of its own with
    // the geometry that size: for each node that is needed in more than its own size, all it is needed in.
    struct Sized {
        int node;
        double scale;
        bool mirrored; // in z
    };
    std::unordered_map<int, std::vector<Sized>> sizes;
    std::vector<std::array<double, 16>> matrices; // of the links between them
};

// True for a sub-record name of a unit complex entity: every sub of one is a *_UNIT type
// (NAMED_UNIT, SI_UNIT, LENGTH_UNIT, CONVERSION_BASED_UNIT, PLANE_ANGLE_UNIT...) and their order is
// free, so the first sub-record's name is enough to classify the whole record as a unit.
inline bool is_unit_subtype_name(std::string_view n) {
    return n.size() > 5 && n.substr(n.size() - 5) == "_UNIT";
}

// True for the first sub-record name of a complex record that is a context, a relation, or a rational B-spline: what
// a file may have by the thousand.
inline bool is_common_complex_name(std::string_view n) {
    constexpr std::string_view CONTEXT = "REPRESENTATION_CONTEXT";
    return n == "BOUNDED_CURVE" || n == "BOUNDED_SURFACE" || n.substr(0, 9) == "B_SPLINE_" ||
           n.substr(0, 18) == "RATIONAL_B_SPLINE_" || n.substr(0, 27) == "REPRESENTATION_RELATIONSHIP" ||
           (n.size() >= CONTEXT.size() && n.substr(n.size() - CONTEXT.size()) == CONTEXT);
}

// Position of the terminating unquoted ';' within `s` (string/comment aware), or s.size() if none
// is contained yet (set `found` accordingly — the file path grows the read and retries).
inline size_t stmt_end_in(std::string_view s, bool &found) {
    const char *p = s.data(), *end = p + s.size(), *s0 = p;
    bool in_str = false;
    while (p < end) {
        char c = *p;
        if (in_str) {
            if (c == '\'') {
                if (p + 1 < end && p[1] == '\'') {
                    p += 2;
                    continue;
                }
                in_str = false;
            }
            ++p;
            continue;
        }
        if (c == '\'') {
            in_str = true;
            ++p;
            continue;
        }
        if (c == '/' && p + 1 < end && p[1] == '*') {
            p += 2;
            while (p + 1 < end && !(p[0] == '*' && p[1] == '/'))
                ++p;
            p = (p + 1 < end) ? p + 2 : end;
            continue;
        }
        if (c == ';') {
            found = true;
            return (size_t) (p - s0);
        }
        ++p;
    }
    found = false;
    return s.size();
}

// Single-pass offset index for streaming: id -> byte offset of its `#id=...;` statement, plus the
// type-classified id lists. Builds NO value trees — instances are parsed lazily on demand. The
// native peer of the Python reader's prepare_stream_index. Two modes: in-memory (scan + serve a
// caller-owned buffer) and file-backed (mmap to scan with free-behind, then keep the fd so each
// statement is pread on demand — the file lives in the OS page cache, NOT process RSS).
class StreamIndex {
public:
    std::vector<long> ids;    // sorted
    std::vector<size_t> offs; // statement-start offset, parallel to ids
    TypeLists lists;
    // The entity type of every statement, recorded by the scan (which reads the type token anyway):
    // types[i] indexes type_names, parallel to ids; 0 = "" (a complex instance, or no type). Lets a
    // reader that walks statements by type (the IFC metadata / product / unit scans) answer from
    // memory instead of reading every statement back. Empty when a file has more than 65535 distinct
    // types: callers then read the statement.
    std::vector<uint16_t> types;
    std::vector<std::string> type_names;

    // The type keyword of statement `id` from the scan's table; {} for a complex instance, an unknown
    // id, or when the table is absent (has_types()).
    bool has_types() const {
        return !types.empty();
    }
    // How many statements there are of each type.
    std::map<std::string, long> type_counts() const {
        std::vector<long> n(type_names.size(), 0);
        for (const uint16_t t : types)
            ++n[t];
        std::map<std::string, long> out;
        for (size_t t = 0; t < n.size(); ++t)
            if (n[t] && !type_names[t].empty())
                out[type_names[t]] = n[t];
        return out;
    }
    // Where in the file the record is; past every other if it isn't there.
    size_t offset_of(long id) const {
        const auto lo = std::lower_bound(ids.begin(), ids.end(), id);
        return lo == ids.end() || *lo != id ? static_cast<size_t>(-1) : offs[(size_t) (lo - ids.begin())];
    }
    std::string_view type_name(long id) const {
        auto lo = std::lower_bound(ids.begin(), ids.end(), id);
        if (lo == ids.end() || *lo != id || types.empty())
            return {};
        return type_names[types[(size_t) (lo - ids.begin())]];
    }

    // In-memory: the caller keeps `b` alive; statement_bytes returns views into it. gzip bytes are
    // inflated into owned_ first (buf_ then views the inflated text).
    explicit StreamIndex(std::string_view b) {
        if (is_gzip(b.data(), b.size())) {
            owned_ = gunzip(b.data(), b.size());
            buf_ = owned_;
        } else {
            buf_ = b;
        }
        scan(buf_, nullptr);
    }

    // File-backed, pread-only (NO mmap): for environments where mmap can't lazily page a large file
    // (wasm/OPFS — mmap would force the whole file into the heap). Scans the offset index by preading
    // chunks into a sliding buffer; the fd is kept for the same per-statement pread used by from_file.
    static StreamIndex from_file_pread(const std::string &path) {
        StreamIndex si;
        si.fd_ = ::open(path.c_str(), O_RDONLY);
        if (si.fd_ < 0)
            return si;
        struct stat st;
        if (::fstat(si.fd_, &st) != 0 || st.st_size == 0) {
            ::close(si.fd_);
            si.fd_ = -1;
            return si;
        }
        si.fsize_ = (size_t) st.st_size;
        char magic[2] = {0, 0};
        if (::pread(si.fd_, magic, 2, 0) == 2 && is_gzip(magic, 2)) {
            // gzip: read the whole compressed file, inflate, index in memory (no seekable fast path).
            std::string comp;
            comp.resize(si.fsize_);
            ssize_t r = ::pread(si.fd_, comp.data(), si.fsize_, 0);
            ::close(si.fd_);
            si.fd_ = -1;
            if (r == (ssize_t) si.fsize_) {
                si.owned_ = gunzip(comp.data(), comp.size());
                si.buf_ = si.owned_;
                si.scan(si.buf_, nullptr);
            }
            return si;
        }
        si.scan_pread();
        return si;
    }

    // File-backed: mmap to scan (free-behind), munmap, keep the fd for per-statement pread.
    static StreamIndex from_file(const std::string &path) {
        StreamIndex si;
        si.fd_ = ::open(path.c_str(), O_RDONLY);
        if (si.fd_ < 0)
            return si;
        struct stat st;
        if (::fstat(si.fd_, &st) != 0 || st.st_size == 0) {
            ::close(si.fd_);
            si.fd_ = -1;
            return si;
        }
        si.fsize_ = (size_t) st.st_size;
        void *m = ::mmap(nullptr, si.fsize_, PROT_READ, MAP_PRIVATE, si.fd_, 0);
        if (m == MAP_FAILED) {
            ::close(si.fd_);
            si.fd_ = -1;
            return si;
        }
        if (is_gzip((const char *) m, si.fsize_)) {
            // gzip isn't seekable -> inflate fully, drop the fd/mmap, index the inflated text in memory.
            si.owned_ = gunzip((const char *) m, si.fsize_);
            ::munmap(m, si.fsize_);
            ::close(si.fd_);
            si.fd_ = -1;
            si.buf_ = si.owned_;
            si.scan(si.buf_, nullptr);
            return si;
        }
        ::madvise(m, si.fsize_, MADV_SEQUENTIAL);
        try {
            si.scan(std::string_view((const char *) m, si.fsize_), m); // free-behind during the scan
        } catch (...) {
            ::munmap(m, si.fsize_);
            throw;
        }
        ::munmap(m, si.fsize_);
        return si;
    }

    ~StreamIndex() {
        if (fd_ >= 0)
            ::close(fd_);
    }
    StreamIndex(StreamIndex &&o) noexcept {
        *this = std::move(o);
    }
    StreamIndex &operator=(StreamIndex &&o) noexcept {
        if (this != &o) {
            if (fd_ >= 0)
                ::close(fd_);
            ids = std::move(o.ids);
            offs = std::move(o.offs);
            lists = std::move(o.lists);
            types = std::move(o.types);
            type_names = std::move(o.type_names);
            owned_ = std::move(o.owned_);
            // If the source owned its bytes (inflated gzip), buf_ must view OUR moved buffer, not the
            // source's now-empty one; otherwise carry the external view across verbatim.
            buf_ = owned_.empty() ? o.buf_ : std::string_view(owned_);
            fd_ = o.fd_;
            fsize_ = o.fsize_;
            o.fd_ = -1;
        }
        return *this;
    }
    StreamIndex(const StreamIndex &) = delete;
    StreamIndex &operator=(const StreamIndex &) = delete;

    bool ok() const {
        return fd_ >= 0 || !buf_.empty();
    }

    // The statement text for `id` (no trailing ';'). In-memory mode returns a view into the source
    // buffer (scratch unused); file mode preads into `scratch` and returns a view into it (the
    // caller keeps scratch alive while it uses the parsed Instance). Empty if absent.
    std::string_view statement_bytes(long id, std::string &scratch) const {
        auto lo = std::lower_bound(ids.begin(), ids.end(), id);
        if (lo == ids.end() || *lo != id)
            return {};
        size_t off = offs[lo - ids.begin()];
        if (fd_ < 0) {
            bool found = false;
            return buf_.substr(off, stmt_end_in(buf_.substr(off), found));
        }
        return pread_statement(off, scratch);
    }

    // The first bytes of the statement for `id` -- at least `n` when the statement is that long, and
    // possibly the whole statement or a little past its end (callers parse only the head, e.g. the
    // entity type). In file mode this is ONE small pread: a type scan over every statement of a big
    // file must not read a full statement (let alone a fixed read window) per id.
    std::string_view statement_prefix(long id, size_t n, std::string &scratch) const {
        auto lo = std::lower_bound(ids.begin(), ids.end(), id);
        if (lo == ids.end() || *lo != id)
            return {};
        size_t off = offs[lo - ids.begin()];
        if (fd_ < 0)
            return buf_.substr(off, std::min(n, buf_.size() - off));
        scratch.resize(std::min(n, fsize_ - off));
        ssize_t r = ::pread(fd_, scratch.data(), scratch.size(), (off_t) off);
        scratch.resize(r > 0 ? (size_t) r : 0);
        return scratch;
    }

    // Persist the offset index + type lists (file-backed mode only) so another process or wasm
    // instance can open the same source with from_saved() instead of scanning it again: N browser
    // workers then pay ONE scan, not N. Returns false for an in-memory index or a write error.
    // A change of what is written here needs a new kMagic in both step_glb_shard.h and ifc_glb_shard.h.
    bool save(binio::Out &o) const {
        if (fd_ < 0)
            return false;
        o.u64(fsize_);
        o.vec(ids);
        o.vec(offs);
        for (const std::vector<long> *v : {&lists.roots, &lists.styled, &lists.absr, &lists.srr, &lists.cdsr,
                                           &lists.sdr, &lists.nauo, &lists.units, &lists.mapped, &lists.complexes})
            o.vec(*v);
        o.vec(types);
        o.vec(type_names);
        return (bool) o;
    }
    // Open `path` for per-statement pread with the index save() wrote, not a scan. Not ok() when the
    // file is missing or no longer the size the index was built for.
    static StreamIndex from_saved(const std::string &path, binio::In &in) {
        StreamIndex si;
        const size_t fsize = (size_t) in.u64();
        in.vec(si.ids);
        in.vec(si.offs);
        for (std::vector<long> *v :
             {&si.lists.roots, &si.lists.styled, &si.lists.absr, &si.lists.srr, &si.lists.cdsr, &si.lists.sdr,
              &si.lists.nauo, &si.lists.units, &si.lists.mapped, &si.lists.complexes})
            in.vec(*v);
        in.vec(si.types);
        in.vec(si.type_names);
        if (!in || si.offs.size() != si.ids.size() || (!si.types.empty() && si.types.size() != si.ids.size()))
            return StreamIndex();
        si.fd_ = ::open(path.c_str(), O_RDONLY);
        struct stat st;
        if (si.fd_ >= 0 && (::fstat(si.fd_, &st) != 0 || (size_t) st.st_size != fsize)) {
            ::close(si.fd_);
            si.fd_ = -1;
        }
        si.fsize_ = fsize;
        return si;
    }

private:
    StreamIndex() = default;

    // pread the statement at `off` into `scratch`, growing the read until the terminating ';' is
    // contained (so the string/comment scan runs over one contiguous buffer — no cross-read state).
    std::string_view pread_statement(size_t off, std::string &scratch) const {
        // Start small and double: almost every statement is under 512 bytes, and a fixed 64 KiB first
        // read made each statement cost a 64 KiB copy -- per statement, so a walk over a big file read
        // its size times ~600 (2.4 MB IFC: 15.7 GB logical). On wasm every byte of that is a memcpy out
        // of the file system.
        size_t chunk = 512;
        while (true) {
            size_t want = std::min(chunk, fsize_ - off);
            scratch.resize(want);
            ssize_t r = ::pread(fd_, scratch.data(), want, (off_t) off);
            if (r <= 0) {
                scratch.clear();
                return {};
            }
            scratch.resize((size_t) r);
            bool found = false;
            size_t len = stmt_end_in(scratch, found);
            if (found) {
                scratch.resize(len);
                return scratch;
            }
            if ((size_t) r >= fsize_ - off) // read to EOF without a ';' (last/malformed statement)
                return scratch;
            chunk = chunk < (1u << 24) ? chunk * 2 : chunk + (1u << 24);
        }
    }

    void scan(std::string_view src, const void *mmap_base) {
        std::vector<Rec> index;
        const char *base = src.data(), *p = base, *end = base + src.size();
        size_t freed = 0;
        while (p < end) {
            p21_detail::skip_ws(p, end);
            if (p >= end)
                break;
            size_t off = (size_t) (p - base);
            bool in_str = false; // advance to ';'
            while (p < end) {
                char c = *p;
                if (in_str) {
                    if (c == '\'') {
                        if (p + 1 < end && p[1] == '\'') {
                            p += 2;
                            continue;
                        }
                        in_str = false;
                    }
                    ++p;
                    continue;
                }
                if (c == '\'') {
                    in_str = true;
                    ++p;
                    continue;
                }
                if (c == '/' && p + 1 < end && p[1] == '*') {
                    p += 2;
                    while (p + 1 < end && !(p[0] == '*' && p[1] == '/'))
                        ++p;
                    p = (p + 1 < end) ? p + 2 : end;
                    continue;
                }
                if (c == ';')
                    break;
                ++p;
            }
            classify(src, off, off, index);
            if (p < end)
                ++p; // consume ';'
            // Free-behind (file mode): drop scanned mmap pages so the scan doesn't fault in the
            // whole file. Forward-only scan, so dropped pages are never re-touched.
            if (mmap_base) {
                size_t cur = (size_t) (p - base);
                if (cur > freed + (32u << 20)) {
                    size_t up_to = (cur - (1u << 20)) & ~(size_t) 4095; // page-aligned, 1MB margin
                    if (up_to > freed) {
                        ::madvise((char *) const_cast<void *>(mmap_base) + freed, up_to - freed, MADV_DONTNEED);
                        freed = up_to;
                    }
                }
            }
        }
        finish_index(index);
    }

    struct Rec {
        long id;
        size_t off;
        uint16_t type;
        bool operator<(const Rec &o) const {
            return id < o.id || (id == o.id && off < o.off);
        }
    };
    // Sort the scanned records into ids/offs/types and finish the type lists (both scan paths).
    void finish_index(std::vector<Rec> &index) {
        std::sort(index.begin(), index.end());
        ids.reserve(index.size());
        offs.reserve(index.size());
        if (type_overflow_)
            type_names.clear();
        else
            types.reserve(index.size());
        if (type_names.empty() && !type_overflow_) // complex records only: they have code 0 too
            type_names.emplace_back();
        for (const Rec &r : index) {
            ids.push_back(r.id);
            offs.push_back(r.off);
            if (!type_overflow_)
                types.push_back(r.type);
        }
        type_codes_.clear();
        list_of_code_.assign(1, nullptr);
        std::sort(lists.roots.begin(), lists.roots.end()); // deterministic output order
        prune_boolean_operands();
    }
    // Intern a type keyword for the scan's table (code 0 is "").
    uint16_t type_code(std::string_view t) {
        if (type_names.empty())
            type_names.emplace_back();
        if (t.empty() || type_overflow_)
            return 0;
        auto it = type_codes_.find(t);
        if (it != type_codes_.end())
            return it->second;
        if (type_names.size() > 0xFFFF) {
            type_overflow_ = true;
            return 0;
        }
        type_names.emplace_back(t);
        const uint16_t c = (uint16_t) (type_names.size() - 1);
        type_codes_.emplace(std::string(t), c);
        return c;
    }
    struct SvHash {
        using is_transparent = void;
        size_t operator()(std::string_view v) const {
            return std::hash<std::string_view>{}(v);
        }
    };
    // scan-time only (owned keys: type_names reallocates); transparent so a lookup doesn't allocate
    std::unordered_map<std::string, uint16_t, SvHash, std::equal_to<>> type_codes_;
    std::vector<std::vector<long> *> list_of_code_{nullptr}; // scan-time only, see classify
    bool type_overflow_ = false;

    // The operands of a BOOLEAN_RESULT and the tree of a CSG_SOLID are themselves solid entities (extrusion/revolve/
    // sphere/nested boolean) and were classified as roots — drop them so only the top-level CSG tree is a root (else
    // the operands tessellate standalone alongside the boolean). A file without either pays nothing.
    void prune_boolean_operands() {
        const auto has_operands = [](std::string_view type) { return type == "BOOLEAN_RESULT" || type == "CSG_SOLID"; };
        if (!type_overflow_ && std::none_of(type_names.begin(), type_names.end(), has_operands))
            return;
        std::unordered_set<long> operands;
        std::vector<std::pair<long, std::array<long, 2>>> trees; // a record and its operands
        std::string sc;
        for (long id : lists.roots) {
            if (has_types() && !has_operands(type_name(id)))
                continue;
            const std::string bytes(statement_bytes(id, sc));
            Instance ins;
            if (!parse_statement(bytes, ins) || !has_operands(ins.type))
                continue;
            if (ins.type == "CSG_SOLID") {
                if (ins.args.size() > 1 && ins.args[1].is_ref()) {
                    operands.insert(ins.args[1].i);
                    trees.push_back({id, {ins.args[1].i, 0}});
                }
                continue;
            }
            std::array<long, 2> of{};
            for (size_t k = 0; k < 2; ++k) // ('',op,first,second)
                if (ins.args.size() > 2 + k && ins.args[2 + k].is_ref())
                    operands.insert(of[k] = ins.args[2 + k].i);
            trees.push_back({id, of});
        }
        keep_circles(trees, operands);
        if (!operands.empty())
            lists.roots.erase(
                std::remove_if(lists.roots.begin(), lists.roots.end(), [&](long id) { return operands.count(id) > 0; }),
                lists.roots.end());
    }

    // Trees that no root leads to go round in a circle, and each of their records is an operand. One of each stays a
    // root, so that it is counted. `trees` is in the order of the ids.
    static void keep_circles(const std::vector<std::pair<long, std::array<long, 2>>> &trees,
                             std::unordered_set<long> &operands) {
        std::vector<char> reached(trees.size(), 0);
        std::vector<size_t> open;
        const auto reach = [&](long id) {
            const auto at = std::lower_bound(trees.begin(), trees.end(), id,
                                             [](const auto &tree, long wanted) { return tree.first < wanted; });
            const size_t i = static_cast<size_t>(at - trees.begin());
            if (at != trees.end() && at->first == id && !reached[i]) {
                reached[i] = 1;
                open.push_back(i);
            }
        };
        const auto follow = [&](long root) {
            for (reach(root); !open.empty();) {
                const std::array<long, 2> of = trees[open.back()].second;
                open.pop_back();
                reach(of[0]);
                reach(of[1]);
            }
        };
        for (const auto &tree : trees)
            if (!operands.count(tree.first))
                follow(tree.first);
        for (size_t i = 0; i < trees.size(); ++i)
            if (!reached[i]) {
                operands.erase(trees[i].first);
                follow(trees[i].first);
            }
    }

    // pread-based variant of scan() (NO mmap): reads the file in chunks into a sliding window and
    // classifies each statement from its start, so the offset index is built with bounded memory and
    // no address-space mapping (wasm/OPFS-safe — mmap there would force the whole file into the heap).
    // String/comment state is carried across chunk boundaries; produces the same ids/offs/lists as scan().
    void scan_pread() {
        std::vector<Rec> index;
        const size_t CHUNK = 4u << 20;
        std::string buf; // sliding window: buf[i] is file offset (base + i)
        size_t base = 0, pos = 0;
        bool eof = false;
        auto refill = [&]() -> bool { // append one chunk; false at EOF
            if (eof)
                return false;
            size_t old = buf.size();
            buf.resize(old + CHUNK);
            ssize_t r = ::pread(fd_, buf.data() + old, CHUNK, (off_t) (base + old));
            if (r <= 0) {
                buf.resize(old);
                eof = true;
                return false;
            }
            buf.resize(old + (size_t) r);
            if ((size_t) r < CHUNK)
                eof = true;
            return true;
        };
        refill();
        while (true) {
            // Amortized compaction: drop the fully-scanned prefix only once it exceeds a chunk, so the
            // erase is O(file/CHUNK) total — NOT per statement (that erase-from-front is O(N^2)).
            if (pos > CHUNK) {
                buf.erase(0, pos);
                base += pos;
                pos = 0;
            }
            { // advance to the next statement start
                const char *b = buf.data(), *p = b + pos, *e = b + buf.size();
                p21_detail::skip_ws(p, e);
                pos = (size_t) (p - b);
            }
            if (pos >= buf.size()) {
                if (!refill())
                    break;
                continue;
            }
            // scan to the terminating ';' (string/comment aware) with `pos` as the single advancing
            // cursor; refill across chunk boundaries, carrying in_str/in_comment + never splitting a
            // 2-char token ('' escape, /* */).
            const size_t stmt_start = pos;
            bool in_str = false, in_comment = false, found = false;
            while (!found) {
                const char *b = buf.data();
                bool need_more = false;
                while (pos < buf.size()) {
                    char c = b[pos];
                    if (in_comment) {
                        if (c == '*') {
                            if (pos + 1 >= buf.size() && !eof) {
                                need_more = true;
                                break;
                            }
                            if (pos + 1 < buf.size() && b[pos + 1] == '/') {
                                in_comment = false;
                                pos += 2;
                                continue;
                            }
                        }
                        ++pos;
                        continue;
                    }
                    if (in_str) {
                        if (c == '\'') {
                            if (pos + 1 >= buf.size() && !eof) {
                                need_more = true;
                                break;
                            }
                            if (pos + 1 < buf.size() && b[pos + 1] == '\'') {
                                pos += 2;
                                continue;
                            }
                            in_str = false;
                        }
                        ++pos;
                        continue;
                    }
                    if (c == '\'') {
                        in_str = true;
                        ++pos;
                        continue;
                    }
                    if (c == '/') {
                        if (pos + 1 >= buf.size() && !eof) {
                            need_more = true;
                            break;
                        }
                        if (pos + 1 < buf.size() && b[pos + 1] == '*') {
                            in_comment = true;
                            pos += 2;
                            continue;
                        }
                        ++pos;
                        continue;
                    }
                    if (c == ';') {
                        found = true;
                        break;
                    }
                    ++pos;
                }
                if (found)
                    break;
                if (need_more || !eof) {
                    if (!refill() && pos >= buf.size())
                        break; // EOF without ';' (last/malformed statement)
                    continue;
                }
                break; // eof, no ';'
            }
            classify(std::string_view(buf.data(), buf.size()), stmt_start, base + stmt_start, index);
            if (pos < buf.size())
                ++pos; // consume ';'
        }
        finish_index(index);
    }

    // Light classify: extract id + type keyword (no arg parse) from the statement at `off` in `src`.
    // `rec_off` is the FILE offset recorded in the index — equal to `off` for the whole-file mmap scan,
    // but base+off for the sliding-window pread scan (where `off` is window-relative).
    void classify(std::string_view src, size_t off, size_t rec_off, std::vector<Rec> &index) {
        const char *base = src.data(), *p = base + off, *end = base + src.size();
        if (*p != '#')
            return;
        ++p;
        long id = 0;
        bool any = false;
        while (p < end && *p >= '0' && *p <= '9') {
            id = id * 10 + (*p++ - '0');
            any = true;
        }
        if (!any)
            return;
        index.push_back({id, rec_off, 0});
        p21_detail::skip_ws(p, end);
        if (p >= end || *p != '=')
            return;
        ++p;
        p21_detail::skip_ws(p, end);
        if (p >= end)
            return;
        if (*p == '(') { // complex: peek the first sub-record name
            ++p;
            p21_detail::skip_ws(p, end);
            const char *n0 = p;
            while (p < end && (std::isalnum((unsigned char) *p) || *p == '_'))
                ++p;
            std::string_view sub0(n0, p - n0);
            // LENGTH_UNIT complex records feed detect_unit_scale; CONVERSION_BASED_UNIT records (e.g. a
            // 'DEGREE' plane-angle unit) feed detect_angle_scale so a degree-declared cone semi-angle is
            // converted to radians instead of read as radians (which drops the face).
            // Sub-record order is free (`( NAMED_UNIT(#d) LENGTH_UNIT() SI_UNIT(...) )` is common), so
            // collect every unit complex: all of its sub-records are *_UNIT types.
            if (is_unit_subtype_name(sub0))
                lists.units.push_back(id);
            else if (!is_common_complex_name(sub0))
                lists.complexes.push_back(id);
            return;
        }
        const char *t0 = p;
        while (p < end && (std::isalnum((unsigned char) *p) || *p == '_'))
            ++p;
        std::string_view t(t0, p - t0);
        const uint16_t code = type_code(t);
        index.back().type = code;
        // The answer is kept for each type: nearly all records are of the types that belong to no list.
        if (code >= list_of_code_.size())
            list_of_code_.push_back(list_for(t));
        if (std::vector<long> *list = code ? list_of_code_[code] : list_for(t))
            list->push_back(id);
    }
    // The list that the records of a type go to; null for most.
    std::vector<long> *list_for(std::string_view t) {
        if (t == "MANIFOLD_SOLID_BREP" || t == "SHELL_BASED_SURFACE_MODEL" || t == "BREP_WITH_VOIDS" ||
            t == "EXTRUDED_AREA_SOLID" || t == "REVOLVED_AREA_SOLID" || t == "SWEPT_DISK_SOLID" ||
            t == "BOOLEAN_RESULT" || t == "EXTRUDED_FACE_SOLID" || t == "REVOLVED_FACE_SOLID" || t == "SPHERE" ||
            t == "CSG_SOLID")
            return &lists.roots;
        if (t == "STYLED_ITEM" || t == "OVER_RIDING_STYLED_ITEM")
            // OVER_RIDING_STYLED_ITEM is a STYLED_ITEM subtype (extra 4th over-ridden-style arg,
            // harmlessly ignored by build_colour_map). AP214 per-face styling emits it in bulk
            // (this robot file: 33 STYLED_ITEM + 3748 OVER_RIDING_STYLED_ITEM), so dropping it here
            // discarded 99% of the presentation colours.
            return &lists.styled;
        if (t == "ADVANCED_BREP_SHAPE_REPRESENTATION" || t == "SHAPE_REPRESENTATION" ||
            t == "MANIFOLD_SURFACE_SHAPE_REPRESENTATION" || t == "FACETED_BREP_SHAPE_REPRESENTATION" ||
            t == "GEOMETRICALLY_BOUNDED_SURFACE_SHAPE_REPRESENTATION")
            // Every rep type that can carry geometry roots — OCC writes shell models under a
            // plain SHAPE_REPRESENTATION. build_transform_map classifies geometry reps vs
            // placement reps by whether the items actually contain roots.
            return &lists.absr;
        if (t == "SHAPE_REPRESENTATION_RELATIONSHIP")
            return &lists.srr;
        if (t == "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION")
            return &lists.cdsr;
        if (t == "SHAPE_DEFINITION_REPRESENTATION")
            return &lists.sdr;
        if (t == "NEXT_ASSEMBLY_USAGE_OCCURRENCE")
            return &lists.nauo;
        if (t == "MAPPED_ITEM")
            return &lists.mapped;
        if (t == "SI_UNIT" || t == "CONVERSION_BASED_UNIT")
            return &lists.units;
        return nullptr;
    }

    std::string_view buf_; // in-memory mode (view; may point into owned_ for inflated gzip input)
    std::string owned_;    // owns inflated bytes when the input was gzip (buf_ then views this)
    int fd_ = -1;          // file mode (>=0)
    size_t fsize_ = 0;

    // gzip magic (RFC 1952): 0x1f 0x8b. A .ifc/.stp may be gzip-compressed on disk.
    static bool is_gzip(const char *d, size_t n) {
        return n >= 2 && (unsigned char) d[0] == 0x1f && (unsigned char) d[1] == 0x8b;
    }
    // Inflate a whole gzip buffer to text. Empty on failure or when zlib isn't linked (the caller then
    // sees 0 statements -> products_skipped, never a crash). gzip is not seekable, so it must be fully
    // inflated up front and indexed in-memory (no mmap/pread fast path).
    static std::string gunzip(const char *data, size_t n) {
#ifdef ADACPP_HAVE_ZLIB
        z_stream zs{};
        if (inflateInit2(&zs, 15 + 16) != Z_OK) // 15 window bits + 16 => gzip header
            return {};
        zs.next_in = (Bytef *) data;
        zs.avail_in = (uInt) n;
        std::string out;
        char tmp[1u << 16];
        int ret;
        do {
            zs.next_out = (Bytef *) tmp;
            zs.avail_out = sizeof(tmp);
            ret = inflate(&zs, Z_NO_FLUSH);
            if (ret != Z_OK && ret != Z_STREAM_END) {
                inflateEnd(&zs);
                return {};
            }
            out.append(tmp, sizeof(tmp) - zs.avail_out);
        } while (ret != Z_STREAM_END);
        inflateEnd(&zs);
        return out;
#else
        (void) data;
        (void) n;
        return {};
#endif
    }
};

class Resolver {
    friend class ShapeLister;  // step_shape_list.h
    friend class SolidRecords; // step_shape_solids.h

public:
    // Full-parse mode (tests / small files): the caller pre-parsed every instance into `by_id`.
    explicit Resolver(const std::unordered_map<long, const Instance *> &by_id) : m_(&by_id) {}
    // Streaming mode (large files): instances are parsed lazily on demand via the offset index.
    explicit Resolver(const StreamIndex &idx) : idx_(&idx) {}

    // Resolve every root into one in-memory document. (Bounds parse memory via the offset index in
    // streaming mode, but still holds all roots' geometry — for fully bounded use, stream_step().)
    ng::NgeomDoc build() {
        TypeLists tl = idx_ ? idx_->lists : collect_type_lists();
        build_metadata(tl);
        ng::NgeomDoc doc;
        doc.unit_scale = unit_scale_;
        doc.roots.reserve(tl.roots.size());
        for (long sid : tl.roots) {
            ng::NgeomRoot root = resolve_root(sid);
            if (!root.id.empty())
                doc.roots.push_back(std::move(root));
        }
        return doc;
    }

    // Build the colour / product-name / transform / unit maps from the type-classified id lists,
    // then free the entities they parsed (the maps hold the results). Call once before resolving.
    // Opt into bounding parse_cache_ during giant-shell resolves — single-threaded callers only
    // (StepNgeomStream). See bound_parse_cache_.
    void enable_parse_cache_bounding() {
        bound_parse_cache_ = true;
    }

    // Call before build_metadata if product_structure() is wanted after it.
    void keep_structure() {
        keep_structure_ = true;
    }

    void build_metadata(const TypeLists &tl) {
        build_colour_map(tl.styled);
        build_product_name_map(tl.sdr);
        unit_scale_ = detect_unit_scale(tl.units, tl.absr); // BEFORE build_transform_map — its rep_factor needs it
        angle_scale_ = detect_angle_scale(tl.units);        // radians per file plane-angle unit (DEGREE etc.)
        build_transform_map(tl);
        report_lost_places();
        clear_geom_cache();
    }

    // The products above the solids of `root_ids`, from the same links as the solids' transforms and paths.
    ProductStructure product_structure(const std::vector<long> &root_ids) {
        ProductStructure s;
        std::unordered_map<long, int> node_of_rep, node_of_pd;
        auto node = [&](long rep, long pd) {
            const auto [it, fresh] = node_of_rep.try_emplace(rep, static_cast<int>(s.nodes.size()));
            if (fresh)
                s.nodes.push_back({rep, pd ? pd : definition_of(rep)});
            if (const long known = s.nodes[it->second].pd)
                node_of_pd.try_emplace(known, it->second);
            return it->second;
        };
        std::vector<long> above;      // representations whose links are still to follow
        std::vector<long> by_product; // solids whose place in the tree only the product links tell
        std::vector<int> tops;        // products that only mapped items put anything in, and nothing places
        std::unordered_set<int> mapped_into;
        for (const long sid : root_ids) {
            const auto reps = reps_of_solid_.find(sid);
            if (reps == reps_of_solid_.end())
                continue;
            const auto [geom_rep, place_rep] = reps->second;
            ProductStructure::Body body{-1, rep_factor(geom_rep)};
            const bool placed = edges_.count(place_rep) > 0;
            long pd = definition_of(place_rep);
            if (!pd)
                pd = definition_of(geom_rep);
            const auto paths = path_map_.find(sid);
            const bool linked = !placed && paths != path_map_.end() && paths->second.front().size() > 1;
            if (placed || linked || pd) {
                const size_t known = s.nodes.size();
                body.node = node(place_rep, pd);
                if (placed && s.nodes.size() > known)
                    above.push_back(place_rep);
                if (linked)
                    by_product.push_back(sid);
            }
            s.bodies.emplace(sid, body);
        }
        for (size_t i = 0; i < above.size(); ++i) {
            const long rep = above[i];
            const int child = node_of_rep.at(rep);
            for (const Edge &e : edges_.at(rep)) {
                if (e.state == Edge::Lost)
                    continue;
                const size_t known = s.nodes.size();
                const int parent = node(e.rep_2, 0);
                if (s.nodes.size() > known && edges_.count(e.rep_2))
                    above.push_back(e.rep_2);
                if (e.at.mapped && !edges_.count(e.rep_2) && mapped_into.insert(parent).second)
                    tops.push_back(parent);
                if (const Instance *in = inst(e.nauo);
                    in && in->args.size() >= 5) { // products without a shape of their own
                    if (!s.nodes[parent].pd && in->args[3].is_ref())
                        s.nodes[parent].pd = in->args[3].i;
                    if (!s.nodes[child].pd && in->args[4].is_ref())
                        s.nodes[child].pd = in->args[4].i;
                }
                s.links.push_back({parent, child, e.at, e.nauo});
            }
        }
        std::unordered_set<int> linked; // children whose one link by the products is there
        for (int child : tops)          // the products above one that nothing but its mapped items places anything in
            while (linked.insert(child).second) {
                const auto nauo = nauo_of_child_.find(s.nodes[child].pd);
                const Instance *in = nauo == nauo_of_child_.end() ? nullptr : inst(nauo->second);
                if (!in || in->args.size() < 5 || !in->args[3].is_ref())
                    break;
                const auto [it, fresh] = node_of_pd.try_emplace(in->args[3].i, static_cast<int>(s.nodes.size()));
                if (fresh)
                    s.nodes.push_back({0, in->args[3].i});
                s.links.push_back({it->second, child, {}, nauo->second});
                child = it->second;
            }
        for (const long sid : by_product) {
            int child = s.bodies.at(sid).node;
            const Path &path = path_map_.at(sid).front(); // PRODUCT_DEFINITIONs, then the solid's own representation
            for (size_t d = path.size() - 1; d-- > 0;) {
                if (!linked.insert(child).second)
                    break;
                const long pd = path[d].first;
                const auto [it, fresh] = node_of_pd.try_emplace(pd, static_cast<int>(s.nodes.size()));
                if (fresh)
                    s.nodes.push_back({0, pd});
                const auto nauo = nauo_of_child_.find(s.nodes[child].pd);
                s.links.push_back({it->second, child, {}, nauo == nauo_of_child_.end() ? 0 : nauo->second});
                child = it->second;
            }
        }
        if (!lost_of_.empty())
            keep_reached(s);
        break_cycles(s);
        if (has_operator_)
            split_sizes(s);
        clear_geom_cache();
        return s;
    }

    // The texts of a record's leading string arguments, "" for one that is no string.
    template <size_t N> std::array<std::string, N> leading_texts(long id) {
        std::array<std::string, N> out;
        if (const Instance *in = inst(id); in && !in->complex)
            for (size_t k = 0; k < N && k < in->args.size(); ++k)
                if (in->args[k].kind == Kind::Str)
                    out[k] = spf::read_text(in->args[k].s);
        return out;
    }
    // The PRODUCT of a PRODUCT_DEFINITION, 0 if there is none.
    long product_of(long pd) {
        for (int up = 0; up < 2; ++up) { // PRODUCT_DEFINITION, PRODUCT_DEFINITION_FORMATION
            const Instance *in = inst(pd);
            if (!in || in->args.size() < 3 || !in->args[2].is_ref())
                return 0;
            pd = in->args[2].i;
        }
        return pd;
    }
    // The reference designator of a NEXT_ASSEMBLY_USAGE_OCCURRENCE.
    std::string designator_of(long nauo) {
        const Instance *in = inst(nauo);
        return in && in->args.size() > 5 && in->args[5].kind == Kind::Str ? spf::read_text(in->args[5].s) : "";
    }
    // From the child's coordinates to the parent's, both in the file's unit.
    Mat4 link_placement(const ProductStructure &s, const ProductStructure::Link &l) {
        return l.matrix >= 0 ? s.matrices[static_cast<size_t>(l.matrix)] : link_matrix(l.at).value_or(mat4::ident());
    }

    // What places solids in a file and can't be followed. An occurrence of a solid that has no place for it is left
    // out, and has a reason here: "not-placed:<type of the record that can't be read>", "circular-reference:<type>" for
    // one whose place leads back to itself, "not-placed:too-many-places" and "not-placed:nested-too-deep". A solid
    // without any place comes without geometry, with the first reason in NgeomRoot::unread; that one isn't here.
    std::map<std::string, long> lost_places(long sid) const {
        std::map<std::string, long> out;
        if (const auto it = lost_of_.find(sid); it != lost_of_.end())
            out = it->second;
        if (const auto it = unplaced_.find(sid); it != unplaced_.end())
            if (--out[it->second] <= 0)
                out.erase(it->second);
        return out;
    }
    // How many solids one is by the mapped items that place it, however often its product is used.
    long uses_of(long sid) const {
        const auto it = uses_.find(sid);
        return it == uses_.end() ? 1 : it->second;
    }
    // The MAPPED_ITEMs that place a solid, or that lost_places() counts.
    const std::unordered_set<long> &mapped_items() const {
        return placing_;
    }
    // Those whose colour a solid without its own has, and these solids.
    const std::unordered_set<long> &painting() const {
        return painting_;
    }
    const std::unordered_set<long> &painted() const {
        return painted_;
    }

    // Copy the already-built, read-only metadata maps from a master resolver so worker threads can
    // resolve+tessellate in parallel without each rebuilding (and re-reading) the metadata. Each
    // worker keeps its OWN per-solid caches; only these resolve-time maps are shared (by copy).
    void copy_metadata_from(const Resolver &src) {
        colour_map_ = src.colour_map_;
        xform_map_ = src.xform_map_;
        path_map_ = src.path_map_;
        name_of_rep_ = src.name_of_rep_;
        unplaced_ = src.unplaced_;
        unit_scale_ = src.unit_scale_;
        angle_scale_ = src.angle_scale_;
    }
    // The same maps through a file, for a worker that shares no memory with the master (a browser
    // Web Worker): save_metadata on the master, load_metadata instead of build_metadata.
    void save_metadata(binio::Out &o) const {
        o.map(colour_map_);
        o.map(xform_map_);
        o.map(path_map_);
        o.map(name_of_rep_);
        o.map(unplaced_);
        o.pod(unit_scale_);
        o.pod(angle_scale_);
    }
    bool load_metadata(binio::In &in) {
        in.map(colour_map_);
        in.map(xform_map_);
        in.map(path_map_);
        in.map(name_of_rep_);
        in.map(unplaced_);
        in.pod(unit_scale_);
        in.pod(angle_scale_);
        return (bool) in;
    }

    // Build only faces [lo, hi) of the next resolve_root's B-rep (counted across all its shells, in
    // file order). The sharded browser path splits ONE huge solid across workers this way: each worker
    // resolves and tessellates its own face slice and never parses the rest. resolve_root resets the
    // count; root_faces_seen() then reports the root's total face count -- so a window of [0, 0)
    // costs only the shell statements and returns the root's colour/transforms/paths, no faces.
    void set_face_window(size_t lo, size_t hi) {
        face_lo_ = lo;
        face_hi_ = hi;
    }
    // Of the faces in the window only those whose records are in `records`, until clear_face_window().
    void set_face_window(size_t lo, size_t hi, const std::unordered_set<int64_t> &records) {
        set_face_window(lo, hi);
        face_records_ = &records;
    }
    void clear_face_window() {
        face_lo_ = 0;
        face_hi_ = (size_t) -1;
        face_records_ = nullptr;
    }
    size_t root_faces_seen() const {
        return face_seen_;
    }

    // Resolve one root solid -> NgeomRoot (geometry + colour + per-instance transforms + paths).
    ng::NgeomRoot resolve_root(long sid) {
        ng::NgeomRoot root;
        face_seen_ = 0;
        loops_ = {};
        window_records_.clear();
        const Instance *in = inst(sid);
        if (!in || in->args.size() < 2)
            return root;
        root.id = solid_name(in, sid);
        unread_.clear();
        path_ = {};
        circle_ = 0;
        circular_solid_.clear();
        // Collect the shell ids FIRST, then build — `shell_into` may clear parse_cache_ (the
        // bounded giant-shell path), which frees `in` itself. Iterating `in->args` *while* calling
        // shell_into would dereference a freed `in` on the 2nd+ shell (BREP_WITH_VOIDS voids /
        // SHELL_BASED_SURFACE_MODEL shell lists) — the crane's multi-shell solids segfaulted here,
        // while a single-shell MANIFOLD_SOLID_BREP (469826) happened to survive. Do not touch `in`
        // after this block.
        if (in->type == "EXTRUDED_AREA_SOLID") {
            // EXTRUDED_AREA_SOLID('', #profile, #position, #dir, depth) -> ng::ExtrusionN. Profile is
            // 2D-local; position places it; dir is local to position. Mirrors emit_extrusion / the
            // ng:: extrusion tessellation. (no shells)
            root.extrusion = build_extrusion(in);
            in = nullptr;
        } else if (in->type == "REVOLVED_AREA_SOLID") {
            root.revolve = build_revolve(in); // ('', #profile, #position, #axis1, angle)
            in = nullptr;
        } else if (in->type == "EXTRUDED_FACE_SOLID" || in->type == "REVOLVED_FACE_SOLID" || in->type == "SPHERE" ||
                   in->type == "CSG_SOLID") {
            ng::SolidItemN it = build_solid_item(sid);
            in = nullptr;
            root.extrusion = std::move(it.extrusion);
            root.revolve = std::move(it.revolve);
            root.sweep = std::move(it.sweep);
            root.boolean = std::move(it.boolean);
            root.sphere = std::move(it.sphere);
            root.faces = std::move(it.faces);
        } else if (in->type == "SWEPT_DISK_SOLID") {
            root.sweep = build_swept_disk(in); // ('', #directrix, radius, inner, start, end)
            in = nullptr;
        } else if (in->type == "BOOLEAN_RESULT") {
            in = nullptr;
            root.boolean = build_solid_item(sid).boolean;
        } else {
            std::vector<long> shell_ids;
            const bool solid = in->type == "MANIFOLD_SOLID_BREP" || in->type == "BREP_WITH_VOIDS";
            if (in->type == "MANIFOLD_SOLID_BREP") {
                if (in->args[1].is_ref())
                    shell_ids.push_back(in->args[1].i); // arg1 = the CLOSED_SHELL
            } else if (in->type == "BREP_WITH_VOIDS") {
                if (in->args[1].is_ref())
                    shell_ids.push_back(in->args[1].i); // arg1 = outer CLOSED_SHELL
                if (in->args.size() > 2 && in->args[2].kind == Kind::List)
                    for (const Value &v : in->args[2].items) // arg2 = void (ORIENTED_CLOSED_)SHELLs
                        if (v.is_ref())
                            shell_ids.push_back(v.i);
            } else if (in->args[1].kind == Kind::List) {
                for (const Value &sh : in->args[1].items) // arg1 = list of shells
                    if (sh.is_ref())
                        shell_ids.push_back(sh.i);
            }
            const bool may_be_open = in->type == "SHELL_BASED_SURFACE_MODEL";
            in = nullptr; // shell_into below may clear parse_cache_ and invalidate `in`
            root.shells.reserve(shell_ids.size());
            for (long shid : shell_ids) {
                using Kind = ng::ShellN::Kind;
                const Kind kind = !solid ? Kind::Sheet : root.shells.empty() ? Kind::Outer : Kind::Cavity;
                const Instance *sh = may_be_open ? inst(shid) : nullptr;
                const bool open = sh && (sh->type == "OPEN_SHELL" || sh->type == "ORIENTED_OPEN_SHELL");
                const size_t first = root.faces.size();
                shell_into(shid, root.faces);
                if (!open && !face_windowed()) // a part of a shell doesn't tell: see SlicedLoops
                    loops_.add(ng::turn_loops_by_neighbours(root.faces, first, kind));
                using Called = ng::ShellN::Called;
                root.shells.push_back({kind, first, root.faces.size() - first, open ? Called::Open : Called::Closed,
                                       (unsigned) root.shells.size(), std::move(window_records_)});
                window_records_.clear();
            }
        } // end B-rep branch
        root.loops = loops_;
        if (circle_)
            drop_circular(root, sid);
        root.unread = std::move(unread_);
        unread_.clear();
        if (const auto it = unplaced_.find(sid); it != unplaced_.end()) {
            root.unread = it->second;
            root.extrusion = nullptr;
            root.revolve = nullptr;
            root.sweep = nullptr;
            root.sphere = nullptr;
            root.boolean = nullptr;
            root.faces.clear();
            root.shells.clear();
        }
        auto cit = colour_map_.find(sid); // STYLED_ITEM colour usually targets the solid root
        if (cit != colour_map_.end()) {
            root.has_color = true;
            root.cr = cit->second.r;
            root.cg = cit->second.g;
            root.cb = cit->second.b;
            root.ca = cit->second.a;
        }
        auto xit = xform_map_.find(sid); // empty => single identity instance
        if (xit != xform_map_.end()) {
            root.transforms.reserve(xit->second.size());
            for (const Mat4 &m : xit->second) {
                std::array<float, 16> f;
                for (int k = 0; k < 16; ++k)
                    f[k] = (float) m[k];
                root.transforms.push_back(f);
            }
        }
        auto pit = path_map_.find(sid); // root-first (rep_id, product_name) levels
        if (pit != path_map_.end()) {
            root.instance_paths.reserve(pit->second.size());
            for (const Path &path : pit->second) {
                std::vector<std::pair<int, std::string>> levels;
                levels.reserve(path.size());
                for (const auto &[rid, nm] : path)
                    levels.emplace_back((int) rid, nm);
                root.instance_paths.push_back(std::move(levels));
            }
        }
        return root;
    }

    // The solid that the last resolve_root left out as a record of it leads back to itself, by number, type and name,
    // with that record; else empty. In a face window: as far as its faces tell.
    const std::string &circular_solid() const {
        return circular_solid_;
    }

    // Cheap per-solid cost proxy for LPT scheduling: count the faces in the solid's shell(s) WITHOUT
    // building geometry. Weak (Spearman ~0.47 vs tessellation time — the real cost is B-spline
    // boundary uv()-inversion, not face count) but ~free; kept as defensive ordering for the case
    // where the heaviest solid would otherwise be dispatched last. The engine-block tail is lever 2
    // (faster B-spline eval), not scheduling. Call clear_geom_cache() after the batch.
    size_t solid_face_count(long sid) {
        const Instance *in = inst(sid);
        if (!in || in->args.size() < 2)
            return 0;
        size_t n = 0;
        RecordPath path;
        std::function<void(long)> count_shell = [&](long shell_id) {
            const Instance *sh = inst(shell_id);
            if (!sh)
                return;
            if (is_oriented_shell(sh->type)) {
                const RecordPath::Step on(path, shell_id);
                if (on && sh->args.size() > 2 && sh->args[2].is_ref())
                    count_shell(sh->args[2].i);
            } else if (sh->args.size() > 1 && sh->args[1].kind == Kind::List) {
                n += sh->args[1].items.size();
            }
        };
        if (in->type == "MANIFOLD_SOLID_BREP") {
            if (in->args[1].is_ref())
                count_shell(in->args[1].i);
        } else if (in->type == "BREP_WITH_VOIDS") {
            if (in->args[1].is_ref())
                count_shell(in->args[1].i);
            if (in->args.size() > 2 && in->args[2].kind == Kind::List)
                for (const Value &v : in->args[2].items)
                    if (v.is_ref())
                        count_shell(v.i);
        } else if (in->args[1].kind == Kind::List) {
            for (const Value &sh : in->args[1].items)
                if (sh.is_ref())
                    count_shell(sh.i);
        }
        return n;
    }

    // Complexity weight of one surface for the LPT cost proxy. A B-spline surface costs ~ its
    // control-point grid (nu*nv): that (not face count) is what drives tessellation time — uv-inversion
    // + grid evaluation scale with the control net. Analytic surfaces (plane/cyl/cone/sphere/torus) are
    // cheap -> weight 1. One index deref, no geometry built.
    size_t surface_cost(long surf_id) {
        const Instance *s = inst(surf_id);
        if (!s)
            return 1;
        const Value *grid = nullptr; // the control_points_list (nested u-rows), when this is a B-spline
        if (s->complex) {
            if (const std::vector<Value> *bs = sub(s, "B_SPLINE_SURFACE"))
                if (bs->size() > 2 && (*bs)[2].kind == Kind::List)
                    grid = &(*bs)[2];
        } else if ((s->type == "B_SPLINE_SURFACE_WITH_KNOTS" || implied_surface_knots(s->type)) && s->args.size() > 3 &&
                   s->args[3].kind == Kind::List) {
            grid = &s->args[3];
        }
        if (!grid || grid->items.empty())
            return 1; // analytic surface
        size_t nu = grid->items.size();
        size_t nv = grid->items[0].kind == Kind::List ? grid->items[0].items.size() : 1;
        size_t cp = nu * nv;
        return cp < 1 ? 1 : cp;
    }

    // Surface-aware LPT cost proxy: face count weighted by per-face surface complexity. Face count
    // alone predicts tessellation time only weakly (Spearman ~0.49) because the real cost is B-spline
    // uv-inversion, so a small-face solid whose faces are dense B-splines (few faces, very slow) gets
    // dispatched late and pins a worker at the tail. Sample up to kSample faces' surfaces, average
    // their weight, and scale by the full face count. Still ~free: a handful of derefs per solid, no
    // geometry built. Call clear_geom_cache() after the batch.
    size_t solid_cost_estimate(long sid) {
        size_t faces = solid_face_count(sid);
        if (faces == 0)
            return 0;
        constexpr size_t kSample = 8;
        size_t sampled = 0, weight = 0;
        RecordPath path;
        std::function<void(long)> sample_shell = [&](long shell_id) {
            if (sampled >= kSample)
                return;
            const Instance *sh = inst(shell_id);
            if (!sh)
                return;
            if (is_oriented_shell(sh->type)) {
                const RecordPath::Step on(path, shell_id);
                if (on && sh->args.size() > 2 && sh->args[2].is_ref())
                    sample_shell(sh->args[2].i);
                return;
            }
            if (sh->args.size() > 1 && sh->args[1].kind == Kind::List) {
                for (const Value &f : sh->args[1].items) {
                    if (sampled >= kSample)
                        break;
                    ++sampled;
                    const Instance *face = f.is_ref() ? inst(f.i) : nullptr;
                    if (face && (face->type == "ADVANCED_FACE" || face->type == "FACE_SURFACE") &&
                        face->args.size() > 2 && face->args[2].is_ref())
                        weight += surface_cost(face->args[2].i);
                    else
                        weight += 1;
                }
            }
        };
        const Instance *in = inst(sid);
        if (!in || in->args.size() < 2)
            return faces;
        if (in->type == "MANIFOLD_SOLID_BREP" || in->type == "BREP_WITH_VOIDS") {
            if (in->args[1].is_ref())
                sample_shell(in->args[1].i);
        } else if (in->args[1].kind == Kind::List) {
            for (const Value &sh : in->args[1].items) {
                if (sampled >= kSample)
                    break;
                if (sh.is_ref())
                    sample_shell(sh.i);
            }
        }
        if (sampled == 0)
            return faces;
        return faces * weight / sampled; // extrapolate the sampled average weight to all faces
    }

    // Where a root is placed, as the file's numbers give it: what NgeomRoot::transforms holds rounded to 32 bits, for
    // those that need its axes at right angles to more than 7 digits. Empty: once, where it is. Valid until the
    // metadata is built again.
    const std::vector<Mat4> &placements_of(long sid) const {
        static const std::vector<Mat4> none;
        const auto it = xform_map_.find(sid);
        return it == xform_map_.end() ? none : it->second;
    }

    // Whether it is a CARTESIAN_POINT or DIRECTION, as `kind` says, with its three coordinates: this reader takes 0 for
    // one that is missing.
    bool in_space(const Value &ref, std::string_view kind) {
        const Instance *in = ref.is_ref() ? inst(ref.i) : nullptr;
        return in && in->type == kind && in->args.size() == 2 && in->args[1].items.size() == 3 &&
               std::all_of(in->args[1].items.begin(), in->args[1].items.end(),
                           [](const Value &v) { return v.kind == Kind::Real || v.kind == Kind::Int; }) &&
               (in->type != "DIRECTION" || vec3_of(in->args[1]).norm() > 0);
    }
    // The same for an AXIS2_PLACEMENT_3D. With one of its two directions alone readers choose the other as they like.
    bool placed_in_space(const Value &ref) {
        const Instance *in = ref.is_ref() ? inst(ref.i) : nullptr;
        if (!in || in->type != "AXIS2_PLACEMENT_3D" || in->args.size() != 4)
            return false;
        const std::vector<Value> args = in->args; // the record may leave the cache
        return in_space(args[1], "CARTESIAN_POINT") &&
               ((args[2].kind == Kind::Null && args[3].kind == Kind::Null) ||
                (in_space(args[2], "DIRECTION") && in_space(args[3], "DIRECTION")));
    }

    // The kind of the surface that the file gives a face; empty for a complex record or none.
    std::string_view surface_type_of_face(long face) {
        const Instance *in = inst(face);
        in = in && in->args.size() > 2 && in->args[2].is_ref() ? inst(in->args[2].i) : nullptr;
        return in && !in->complex ? in->type : std::string_view(); // valid until clear_geom_cache
    }
    bool surface_is_placed(long face) {
        const Instance *in = inst(face);
        in = in && in->args.size() > 2 && in->args[2].is_ref() ? inst(in->args[2].i) : nullptr;
        if (!in || in->args.size() < 2)
            return false;
        const Value at = in->args[1]; // the record may leave the cache
        return placed_in_space(at);
    }

    // Whether an EDGE_CURVE runs between two points of the file, on a line or a conic with a whole placement.
    bool has_its_points(long edge) {
        for (const size_t end : {1, 2}) {
            const Instance *in = inst(edge);
            if (!in || in->type != "EDGE_CURVE" || in->args.size() < 5 || !in->args[end].is_ref())
                return false;
            in = inst(in->args[end].i);
            if (!in || in->type != "VERTEX_POINT" || in->args.size() != 2 || !in->args[1].is_ref())
                return false;
            if (!in_space(Value(in->args[1]), "CARTESIAN_POINT"))
                return false;
        }
        const Instance *in = inst(edge);
        in = in && in->args[3].is_ref() ? curve_in_space(in->args[3].i) : nullptr;
        if (!in || in->complex || in->args.size() < 2)
            return false;
        const bool line = in->type == "LINE";
        const Value at = in->args[1];
        return line ? in_space(at, "CARTESIAN_POINT") : placed_in_space(at);
    }

    // The line under an EDGE_CURVE, which its edge in memory has no curve for; null if it is on another curve, among
    // them those that this reader knows nothing of and leaves out as well.
    std::shared_ptr<const ng::LineCurve> line_of_edge(long edge) {
        const Instance *in = inst(edge);
        if (!in || in->type != "EDGE_CURVE" || in->args.size() < 4 || !in->args[3].is_ref())
            return nullptr;
        in = curve_in_space(in->args[3].i);
        if (!in || in->complex || in->type != "LINE" || in->args.size() < 3 || !in->args[1].is_ref() ||
            !in->args[2].is_ref())
            return nullptr;
        const long at = in->args[1].i, vector = in->args[2].i;
        const ng::Vec3 from = point(at);
        in = inst(vector);
        if (!in || in->type != "VECTOR" || in->args.size() < 2 || !in_space(Value(in->args[1]), "DIRECTION"))
            return nullptr;
        in = inst(vector);
        return std::make_shared<ng::LineCurve>(from, point(in->args[1].i));
    }

    double unit_scale() const {
        return unit_scale_;
    }
    // Note which of these records are read from now on: the ones that the solids consist of. `ids` must outlive this.
    void watch(const std::unordered_set<long> &ids) {
        watched_ = ids.empty() ? nullptr : &ids;
    }
    const std::unordered_set<long> &met() const {
        return met_;
    }
    // Free the per-solid working set (parsed instances + geometry caches). Maps are retained.
    void clear_geom_cache() {
        clear_working_map(parse_cache_);
        clear_working_map(surf_cache_);
        clear_working_map(unusable_);
        unread_surfaces_.clear();
        unread_curves_.clear();
        turned_surfaces_.clear();
        clear_working_map(curve_cache_);
        clear_working_map(face_cache_);
    }
    // The edges of all faces read so far that are straight because their curves can't be read.
    const StraightEdges &straight_edges() const {
        return straight_edges_;
    }
    void forget_straight_edges() {
        straight_edges_.clear();
    }
    // The buckets of the per-solid working set: what the next clear_geom_cache() has to visit at most.
    size_t geom_cache_buckets() const {
        return parse_cache_.bucket_count() + surf_cache_.bucket_count() + unusable_.bucket_count() +
               curve_cache_.bucket_count() + face_cache_.bucket_count();
    }

private:
    // Classify every instance by type (full-map mode only; streaming uses the StreamIndex lists).
    TypeLists collect_type_lists() {
        TypeLists tl;
        for (const auto &[id, in] : *m_) {
            if (in->complex) {
                if (!in->subs.empty() && is_unit_subtype_name(in->subs.front().first))
                    tl.units.push_back(id);
                continue;
            }
            std::string_view t = in->type;
            if (t == "MANIFOLD_SOLID_BREP" || t == "SHELL_BASED_SURFACE_MODEL" || t == "EXTRUDED_AREA_SOLID" ||
                t == "REVOLVED_AREA_SOLID" || t == "SWEPT_DISK_SOLID" || t == "EXTRUDED_FACE_SOLID" ||
                t == "REVOLVED_FACE_SOLID" || t == "SPHERE")
                tl.roots.push_back(id);
            else if (t == "STYLED_ITEM" || t == "OVER_RIDING_STYLED_ITEM")
                // See the streaming classifier: OVER_RIDING_STYLED_ITEM is the per-face styling subtype.
                tl.styled.push_back(id);
            else if (t == "ADVANCED_BREP_SHAPE_REPRESENTATION" || t == "SHAPE_REPRESENTATION" ||
                     t == "MANIFOLD_SURFACE_SHAPE_REPRESENTATION" || t == "FACETED_BREP_SHAPE_REPRESENTATION" ||
                     t == "GEOMETRICALLY_BOUNDED_SURFACE_SHAPE_REPRESENTATION")
                tl.absr.push_back(id);
            else if (t == "SHAPE_REPRESENTATION_RELATIONSHIP")
                tl.srr.push_back(id);
            else if (t == "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION")
                tl.cdsr.push_back(id);
            else if (t == "SHAPE_DEFINITION_REPRESENTATION")
                tl.sdr.push_back(id);
            else if (t == "NEXT_ASSEMBLY_USAGE_OCCURRENCE")
                tl.nauo.push_back(id);
            else if (t == "MAPPED_ITEM")
                tl.mapped.push_back(id);
            else if (t == "SI_UNIT" || t == "CONVERSION_BASED_UNIT")
                tl.units.push_back(id);
        }
        std::sort(tl.roots.begin(), tl.roots.end());
        std::sort(tl.mapped.begin(), tl.mapped.end());
        return tl;
    }

    const std::unordered_map<long, const Instance *> *m_ = nullptr; // full-map mode
    const StreamIndex *idx_ = nullptr;                              // streaming mode
    // Lazily parsed instances (streaming). Each owns the statement bytes its Instance's string_views
    // point into (needed in file/pread mode where the source isn't a stable mmap). unordered_map
    // node stability keeps both alive at a fixed address until cleared.
    struct Parsed {
        std::string bytes;
        Instance inst;
    };
    std::unordered_map<long, Parsed> parse_cache_;
    // When set, shell_into() periodically drops parse_cache_ during a huge shell to bound memory
    // (the parsed STEP statements pile up; the built ng:: geometry is retained separately). ONLY safe
    // on the single-threaded StepNgeomStream path: the multi-threaded mesh/glb/ifc path (stream_step /
    // the parallel IFC writer) would force extra concurrent re-parsing through the shared StreamIndex,
    // which is not thread-safe under that load. Default off — multi-threaded callers leave the original
    // (no-clear) behaviour and bound memory per-worker via clear_geom_cache() per solid instead.
    //
    // NOTE (do NOT delete): this is now a SAFE, load-bearing bound — the two earlier use-after-frees
    // were fixed (mid-shell clear gated single-threaded + resolve_root copies shell ids before any
    // clear). It is still REQUIRED by the single-threaded consumers: STEP->STEP (stream_step_to_step),
    // from_step Assembly hydrate (native_stream_read_step), the Python IFC fallback, and the serial
    // native IFC writer. Removing it re-OOMs 469826 (the 67 MB giant solid: 2035 -> 432 MB here). The
    // native PARALLEL IFC writer obviated it for the DEFAULT ifc path only; full removal awaits native
    // parallel writers for those other paths too.
    bool bound_parse_cache_ = false;
    size_t face_lo_ = 0, face_hi_ = (size_t) -1, face_seen_ = 0; // set_face_window
    const std::unordered_set<int64_t> *face_records_ = nullptr;
    std::vector<int64_t> window_records_; // ShellN::records of the shell being read
    ng::TurnedLoops loops_;               // of the root being read
    bool face_windowed() const {
        return face_lo_ != 0 || face_hi_ != (size_t) -1;
    }
    double unit_scale_ = 1.0;
    double angle_scale_ = 1.0; // radians per the file's plane-angle unit (1.0 = radians; ~0.01745 = degrees)
    std::unordered_map<long, std::shared_ptr<ng::Surface>> surf_cache_;
    // Surfaces that are given but can't be used: a B-spline whose numbers don't fit together, a surface swept
    // along no readable direction or from such a B-spline. And those B-spline curves.
    std::unordered_set<long> unusable_;
    // Why the others that are null in the caches couldn't be read, a line excepted. Empty for nearly every file.
    std::map<long, std::string> unread_surfaces_, unread_curves_;
    std::set<long> turned_surfaces_; // trimmed ones whose normal is the other way than that of the surface read
    std::vector<std::pair<long, std::string>> straight_now_; // the edges of the face being read that stay straight
    StraightEdges straight_edges_;                           // of all faces read so far
    static constexpr int MAX_ORIENTED_FACES = 8;             // one in another
    std::unordered_map<long, std::shared_ptr<ng::Curve>> curve_cache_;
    std::unordered_map<long, std::shared_ptr<ng::FaceSurfaceN>> face_cache_;

public:
    // Zero-area faces with a `$` surface skipped at read time (see face()).
    long degenerate_faces_skipped_ = 0;

private:
    struct RGBA {
        float r, g, b, a;
    };
    std::unordered_map<long, RGBA> colour_map_; // STYLED_ITEM geometric-item id -> colour

    struct Edge {
        enum State : char { Unknown, Good, Lost };
        long rep_2;       // the assembly
        LinkPlacement at; // the part in it
        long from;        // the record that says so: a CONTEXT_DEPENDENT_SHAPE_REPRESENTATION or a MAPPED_ITEM
        long nauo = 0;    // its NEXT_ASSEMBLY_USAGE_OCCURRENCE
        long wrong = 0;   // the record that can't be read, if `state` is Lost
        State state = Unknown;
        bool used = false; // on the way up from a solid
    };
    using Path = std::vector<std::pair<long, std::string>>; // root-first (rep_id, product_name) levels
    std::unordered_map<long, std::vector<Edge>> edges_;     // rep_1 -> placement edges
    std::unordered_map<long, std::vector<Mat4>> xform_map_; // solid id -> world matrices (>1 placed)
    std::unordered_map<long, std::vector<Path>> path_map_;  // solid id -> per-instance assembly paths
    std::unordered_map<long, std::string> name_of_rep_;     // rep id -> product name
    std::unordered_map<long, std::string> unplaced_;        // solid id -> why it has no place at all, see lost_places()
    std::unordered_map<long, std::map<std::string, long>> lost_of_; // solid id -> reason -> occurrences left out
    std::unordered_map<long, long> uses_;                           // see uses_of(), where it isn't 1
    std::unordered_set<long> placing_, painting_, painted_;         // see mapped_items(), painting(), painted()
    bool has_operator_ = false;                                     // in a link
    // for product_structure(), empty without keep_structure()
    bool keep_structure_ = false;
    std::unordered_map<long, std::pair<long, long>> reps_of_solid_; // solid id -> (geometry rep, placement rep)
    std::unordered_map<long, long> definition_of_rep_;              // rep id -> PRODUCT_DEFINITION
    std::unordered_map<long, long> nauo_of_child_;                  // PRODUCT_DEFINITION -> its last use

    // Resolve an entity. Full-map mode: a direct lookup. Streaming mode: parse on demand from the
    // offset index, caching the parsed Instance (kept alive until clear_geom_cache()).
    const Instance *inst(long id) {
        if (idx_) {
            auto it = parse_cache_.find(id);
            if (it != parse_cache_.end())
                return &it->second.inst;
            // pread (file mode) into ONE reusable buffer, then store a right-sized copy per entity —
            // otherwise each cached entity would retain the (large) initial pread capacity.
            std::string_view stmt = idx_->statement_bytes(id, pread_scratch_);
            if (stmt.empty())
                return nullptr;
            if (watched_ && watched_->count(id))
                met_.insert(id);
            Parsed &slot = parse_cache_[id]; // stable node: bytes + inst stay put
            slot.bytes.assign(stmt.data(), stmt.size());
            try {
                if (parse_statement(slot.bytes, slot.inst))
                    return &slot.inst; // inst's string_views point into the owned slot.bytes
            } catch (...) {            // the next lookup must fail too, not find half a record
                parse_cache_.erase(id);
                throw;
            }
            parse_cache_.erase(id);
            return nullptr;
        }
        auto it = m_->find(id);
        return it == m_->end() ? nullptr : it->second;
    }
    const std::unordered_set<long> *watched_ = nullptr; // see watch()
    std::unordered_set<long> met_;
    std::string unread_; // why resolve_root made nothing of the record, see unread()
    RecordPath path_;    // of the solid being resolved: the records that can lead to one of their own kind
    long circle_ = 0;    // the first record of it that was found to lead back to itself
    std::string circular_solid_;
    std::string pread_scratch_; // reusable per-statement pread buffer (file mode)

    // A Part-21 boolean enum is .T. / .F.; anything but explicit F is true (matches the readers).
    static bool enum_true(const Value &v) {
        return !(v.kind == Kind::Enum && v.s == "F");
    }
    // Closed/periodic flag: true ONLY when the enum is explicitly .T. (.F./.U./missing -> not closed).
    // Conservative on purpose — a spurious "closed" would send an open patch down the periodic seam path.
    static bool enum_flag_true(const Value &v) {
        return v.kind == Kind::Enum && v.s == "T";
    }

    static ng::Vec3 vec3_of(const Value &list) {
        ng::Vec3 r{0, 0, 0};
        if (list.kind == Kind::List) {
            if (list.items.size() > 0)
                r.x = list.items[0].as_double();
            if (list.items.size() > 1)
                r.y = list.items[1].as_double();
            if (list.items.size() > 2)
                r.z = list.items[2].as_double();
        }
        return r;
    }

    long definition_of(long rep) const {
        const auto it = definition_of_rep_.find(rep);
        return it == definition_of_rep_.end() ? 0 : it->second;
    }
    // Leave out the links into products that nothing places, which their solids are left out of, and those that lead
    // back to a product above.
    void keep_reached(ProductStructure &s) const {
        std::vector<std::vector<size_t>> below(s.nodes.size());
        std::vector<char> top(s.nodes.size(), 1);
        for (size_t l = 0; l < s.links.size(); ++l) {
            below[s.links[l].parent].push_back(l);
            top[s.links[l].child] = 0;
        }
        enum : char { New, Open, Done };
        std::vector<char> state(s.nodes.size(), New), keep(s.links.size(), 0);
        std::vector<std::pair<int, size_t>> stack; // node, its next link
        for (int first = 0; first < static_cast<int>(s.nodes.size()); ++first) {
            if (!top[first] || edges_.count(s.nodes[first].rep))
                continue;
            state[first] = Open;
            stack.push_back({first, 0});
            while (!stack.empty()) {
                const auto [n, k] = stack.back();
                if (k == below[n].size()) {
                    state[n] = Done;
                    stack.pop_back();
                    continue;
                }
                ++stack.back().second;
                const int child = s.links[below[n][k]].child;
                keep[below[n][k]] = state[child] != Open;
                if (state[child] == New) {
                    state[child] = Open;
                    stack.push_back({child, 0});
                }
            }
        }
        size_t kept = 0;
        for (size_t l = 0; l < s.links.size(); ++l)
            if (keep[l])
                s.links[kept++] = s.links[l];
        s.links.resize(kept);
    }

    // Make every link a rotation and a move: see ProductStructure::sizes.
    void split_sizes(ProductStructure &s) {
        const auto same_size = [](double k) { return std::abs(k - 1.0) <= 1e-9; };
        const auto length = [](const Mat4 &m) { return std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]); };
        const size_t nodes = s.nodes.size();
        std::vector<std::vector<size_t>> below(nodes);
        std::vector<char> top(nodes, 1);
        std::vector<Mat4> placed;
        bool all_rigid = true;
        for (size_t l = 0; l < s.links.size(); ++l) {
            below[s.links[l].parent].push_back(l);
            top[s.links[l].child] = 0;
            placed.push_back(link_placement(s, s.links[l]));
            all_rigid = all_rigid && same_size(length(placed[l])) && !ng::mirrors(placed[l].data());
        }
        if (all_rigid)
            return;
        using Sized = ProductStructure::Sized;
        std::vector<ProductStructure::Link> links;
        std::vector<char> own(nodes, 0), seen(s.links.size(), 0);
        std::map<std::tuple<int, long long, bool>, int> known; // node, size, hand -> node of that size
        std::vector<std::pair<int, Sized>> next;               // a node, and what stands for it in a size
        const auto sized = [&](int node, double scale, bool mirrored) {
            if (same_size(scale) && !mirrored) {
                if (!own[node]) {
                    own[node] = 1;
                    next.push_back({node, {node, 1.0, false}});
                }
                return node;
            }
            const auto key = std::make_tuple(node, std::llround(std::log(scale) * 1e8), mirrored);
            const auto [it, fresh] = known.try_emplace(key, static_cast<int>(s.nodes.size()));
            if (fresh) {
                s.nodes.push_back(s.nodes[node]);
                s.sizes[node].push_back({it->second, scale, mirrored});
                next.push_back({node, {it->second, scale, mirrored}});
            }
            return it->second;
        };
        for (int n = 0; n < static_cast<int>(nodes); ++n)
            if (top[n])
                sized(n, 1.0, false);
        while (!next.empty()) {
            const auto [node, size] = next.back();
            next.pop_back();
            for (const size_t l : below[node]) {
                ProductStructure::Link link = s.links[l];
                Mat4 size_of = mat4::ident();
                size_of[0] = size_of[5] = size.scale;
                size_of[10] = size.mirrored ? -size.scale : size.scale;
                Mat4 m = size.node == node ? placed[l] : mat4::mul(size_of, placed[l]);
                const double scale = length(m);
                const bool mirrored = ng::mirrors(m.data());
                link.parent = size.node;
                link.child = sized(link.child, scale, mirrored);
                if (size.node != node || link.child != s.links[l].child) {
                    for (int k = 0; k < 12; ++k)
                        m[k] /= k >= 8 && mirrored ? -scale : scale;
                    link.matrix = static_cast<int>(s.matrices.size());
                    s.matrices.push_back(m);
                }
                link.again = seen[l] != 0;
                seen[l] = 1;
                links.push_back(link);
            }
        }
        for (auto &[node, sizes] : s.sizes)
            if (own[node])
                sizes.push_back({node, 1.0, false});
        s.links = std::move(links);
    }

    // Leave out the links that lead back to a product below: no file may have them, and no reader could follow them.
    static void break_cycles(ProductStructure &s) {
        std::vector<std::vector<size_t>> up(s.nodes.size());
        for (size_t l = 0; l < s.links.size(); ++l)
            up[s.links[l].child].push_back(l);
        enum : char { New, Open, Done };
        std::vector<char> state(s.nodes.size(), New), keep(s.links.size(), 1);
        std::vector<std::pair<int, size_t>> stack; // node, its next link
        for (int first = 0; first < static_cast<int>(s.nodes.size()); ++first) {
            if (state[first] != New)
                continue;
            state[first] = Open;
            stack.push_back({first, 0});
            while (!stack.empty()) {
                const auto [n, k] = stack.back();
                if (k == up[n].size()) {
                    state[n] = Done;
                    stack.pop_back();
                    continue;
                }
                ++stack.back().second;
                const int parent = s.links[up[n][k]].parent;
                if (state[parent] == Open)
                    keep[up[n][k]] = 0;
                else if (state[parent] == New) {
                    state[parent] = Open;
                    stack.push_back({parent, 0});
                }
            }
        }
        size_t kept = 0;
        for (size_t l = 0; l < s.links.size(); ++l)
            if (keep[l])
                s.links[kept++] = s.links[l];
        s.links.resize(kept);
    }

    std::string solid_name(const Instance *in, long id) const {
        if (!in->args.empty() && in->args[0].kind == Kind::Str && !in->args[0].s.empty())
            return spf::read_text(in->args[0].s);
        return "#" + std::to_string(id);
    }

    // CARTESIAN_POINT / DIRECTION (coord list at arg 1) or VERTEX_POINT (ref at arg 1).
    ng::Vec3 point(long id) {
        const Instance *in = inst(id);
        if (!in || in->args.size() < 2)
            return {};
        if (in->type == "VERTEX_POINT" && in->args[1].is_ref()) {
            // One step only: a damaged file can have a vertex that names itself.
            in = inst(in->args[1].i);
            if (!in || in->args.size() < 2)
                return {};
        }
        return vec3_of(in->args[1]);
    }

    // AXIS2_PLACEMENT_3D('',#loc,#axis?,#ref?) -> Frame. axis/ref may be $ (defaults +Z / +X).
    ng::Frame placement(long id) {
        const Instance *in = inst(id);
        if (!in || in->args.size() < 2)
            return {};
        ng::Vec3 loc = in->args[1].is_ref() ? point(in->args[1].i) : ng::Vec3{0, 0, 0};
        ng::Vec3 axis{0, 0, 1};
        if (in->args.size() > 2 && in->args[2].is_ref())
            axis = point(in->args[2].i);
        ng::Vec3 ref{1, 0, 0};
        if (in->args.size() > 3 && in->args[3].is_ref())
            ref = point(in->args[3].i);
        return ng::Frame::from_axis_ref(loc, axis, ref);
    }

    // A closed POLYLINE as a loop in the profile's plane (z=0); null for any other curve.
    std::shared_ptr<ng::LoopN> profile_loop(long cid) {
        const Instance *cv = inst(cid);
        if (!cv || cv->type != "POLYLINE" || cv->args.size() < 2 || cv->args[1].kind != Kind::List)
            return nullptr;
        std::vector<ng::Vec3> poly;
        for (const Value &pr : cv->args[1].items)
            if (pr.is_ref()) {
                ng::Vec3 p = point(pr.i);
                poly.push_back({p.x, p.y, 0});
            }
        if (poly.size() > 1 && (poly.front() - poly.back()).norm() < 1e-9)
            poly.pop_back();
        if (poly.size() < 3)
            return nullptr;
        auto lp = std::make_shared<ng::LoopN>();
        lp->is_poly = true;
        lp->polygon = std::move(poly);
        return lp;
    }

    // ARBITRARY_CLOSED_PROFILE_DEF(.AREA.,'',#outer), or ARBITRARY_PROFILE_DEF_WITH_VOIDS(.AREA.,'',#outer,
    // (#inner,...)) -> planar profile FaceSurfaceN, the outer loop first. First cut: polygonal (POLYLINE)
    // curves; any other curve, a void's too, yields null (-> not extrudable) rather than a solid without it.
    // The format leaves a void's sense open, and the consumers want it opposite to the outer loop's.
    std::shared_ptr<ng::FaceSurfaceN> profile_from_step(long pid) {
        const Instance *in = inst(pid);
        const bool hollow = in && in->type == "ARBITRARY_PROFILE_DEF_WITH_VOIDS";
        if (!in || (!hollow && in->type != "ARBITRARY_CLOSED_PROFILE_DEF") || in->args.size() < (hollow ? 4u : 3u) ||
            !in->args[2].is_ref() || (hollow && in->args[3].kind != Kind::List))
            return nullptr;
        std::vector<long> curves{in->args[2].i};
        if (hollow)
            for (const Value &v : in->args[3].items)
                curves.push_back(v.is_ref() ? v.i : 0);
        auto area2 = [](const std::vector<ng::Vec3> &p) { // twice the signed area
            double a = 0;
            for (size_t i = 0; i < p.size(); ++i)
                a += (p[i] - p[0]).cross(p[(i + 1) % p.size()] - p[0]).z;
            return a;
        };
        auto prof = std::make_shared<ng::FaceSurfaceN>();
        prof->surface = std::make_shared<ng::PlaneSurface>(ng::Frame{});
        prof->same_sense = true;
        for (long cid : curves) {
            ng::FaceBoundN fb;
            const auto lp = profile_loop(cid);
            if (!lp)
                return nullptr;
            if (!prof->bounds.empty() && (area2(lp->polygon) > 0) == (area2(prof->bounds[0].loop->polygon) > 0))
                std::reverse(lp->polygon.begin(), lp->polygon.end());
            fb.loop = lp;
            fb.orientation = true;
            prof->bounds.push_back(fb);
        }
        return prof;
    }

    // -- the area that a solid of the schema sweeps: a face or a bounded surface in a plane, placed anywhere --

    // Note why a solid isn't read; the first reason counts, as what follows is often its consequence.
    std::nullptr_t unread(std::string why) {
        if (unread_.empty())
            unread_ = std::move(why);
        return nullptr;
    }

    // Note that the record leads back to itself: the solid is left out, whatever else is read of it.
    void circular(long id) {
        circle_ = circle_ ? circle_ : id;
    }
    void drop_circular(ng::NgeomRoot &root, long sid) {
        const auto type_of = [&](long id) {
            const Instance *in = inst(id);
            return !in || in->complex ? std::string("COMPLEX_RECORD") : std::string(in->type);
        };
        unread_ = "circular-reference:" + type_of(circle_);
        circular_solid_ = "#" + std::to_string(sid) + " " + type_of(sid) + " '" + root.id + "' (" + unread_ + " (#" +
                          std::to_string(circle_) + "))";
        root.extrusion = nullptr;
        root.revolve = nullptr;
        root.sweep = nullptr;
        root.sphere = nullptr;
        root.boolean = nullptr;
        root.faces.clear();
        root.shells.clear();
        // The next solid that has a part of the circle must meet it too.
        surf_cache_.clear();
        curve_cache_.clear();
        face_cache_.clear();
    }

    struct Area {
        ng::Frame frame;                               // of its plane
        std::vector<std::shared_ptr<ng::LoopN>> loops; // in the coordinates of the representation
    };

    static void turn_round(std::vector<ng::OrientedEdgeN> &edges) {
        std::reverse(edges.begin(), edges.end());
        for (ng::OrientedEdgeN &e : edges) {
            e.orientation = !e.orientation;
            std::swap(e.start, e.end);
        }
    }
    static ng::OrientedEdgeN edge_between(const ng::Vec3 &a, const ng::Vec3 &b, std::shared_ptr<ng::Curve> curve = {},
                                          bool same_sense = true) {
        ng::OrientedEdgeN e;
        e.start = e.e_start = a;
        e.end = e.e_end = b;
        e.geometry = std::move(curve);
        e.same_sense = same_sense;
        e.orientation = true;
        return e;
    }

    // The 3D curve under the records that say on which surface it lies.
    const Instance *curve_in_space(long id) {
        const Instance *in = inst(id);
        for (int k = 0; k < 8 && in && !in->complex; ++k) {
            if ((in->type != "SURFACE_CURVE" && in->type != "SEAM_CURVE" && in->type != "INTERSECTION_CURVE") ||
                in->args.size() < 2 || !in->args[1].is_ref())
                return in;
            in = inst(in->args[1].i);
        }
        return in;
    }

    // One end of a TRIMMED_CURVE: ( #point and/or PARAMETER_VALUE(t) ), the parameter in the file's angle unit.
    bool trim_end(const Value &trim, const Instance *basis, const ng::Curve *curve, bool by_parameter, ng::Vec3 &out) {
        if (trim.kind != Kind::List)
            return false;
        const Value *at = nullptr;
        std::optional<double> t;
        for (size_t i = 0; i < trim.items.size(); ++i) {
            const Value &v = trim.items[i];
            if (v.is_ref())
                at = &v;
            else if (v.kind == Kind::Keyword && i + 1 < trim.items.size() && trim.items[i + 1].kind == Kind::List &&
                     trim.items[i + 1].items.size() == 1)
                t = trim.items[i + 1].items[0].as_double();
        }
        if (at && !(by_parameter && t)) {
            out = point(at->i);
            return true;
        }
        if (!t)
            return false;
        if (curve) {
            const bool angle = basis->type == "CIRCLE" || basis->type == "ELLIPSE";
            out = curve->point(angle ? *t * angle_scale_ : *t);
            return true;
        }
        const Instance *along = basis->args.size() > 2 && basis->args[2].is_ref() ? inst(basis->args[2].i) : nullptr;
        if (!along || along->args.size() < 3 || !along->args[1].is_ref() || !basis->args[1].is_ref())
            return false;
        out = point(basis->args[1].i) + point(along->args[1].i).normalized() * (along->args[2].as_double() * *t);
        return true;
    }

    // Whether profile_of() takes the curve, and trim_end() its parameter as the file has it.
    static bool has_outline_parameter(const ng::Curve &c) {
        return dynamic_cast<const ng::CircleCurve *>(&c) || dynamic_cast<const ng::EllipseCurve *>(&c) ||
               dynamic_cast<const ng::BSplineCurve *>(&c);
    }

    // Append the edges of a curve with two ends, or of a closed one, in its own direction. False for another curve.
    bool edges_of_curve(long id, std::vector<ng::OrientedEdgeN> &out, int depth = 0) {
        const Instance *in = curve_in_space(id);
        if (!in || depth > 8)
            return false;
        const std::vector<Value> *segments = in->complex ? sub(in, "COMPOSITE_CURVE") : nullptr;
        size_t at = 0;
        if (!in->complex && (in->type == "COMPOSITE_CURVE" || in->type == "COMPOSITE_CURVE_ON_SURFACE" ||
                             in->type == "BOUNDARY_CURVE" || in->type == "OUTER_BOUNDARY_CURVE")) {
            segments = &in->args;
            at = 1; // after the name
        }
        if (segments) {
            if (segments->size() <= at || (*segments)[at].kind != Kind::List)
                return false;
            const RecordPath::Step on(path_, in->id);
            if (!on) {
                circular(in->id);
                return false;
            }
            for (const Value &v : (*segments)[at].items) {
                const Instance *s = v.is_ref() ? inst(v.i) : nullptr; // (transition, same_sense, #curve)
                const std::vector<Value> *args = !s           ? nullptr
                                                 : s->complex ? sub(s, "COMPOSITE_CURVE_SEGMENT")
                                                              : &s->args;
                std::vector<ng::OrientedEdgeN> part;
                if (!args || args->size() < 3 || !(*args)[2].is_ref() || !edges_of_curve((*args)[2].i, part, depth + 1))
                    return false;
                if (!enum_true((*args)[1]))
                    turn_round(part);
                out.insert(out.end(), part.begin(), part.end());
            }
            return true;
        }
        if (!in->complex && in->type == "POLYLINE") {
            if (in->args.size() < 2 || in->args[1].kind != Kind::List)
                return false;
            const std::vector<ng::Vec3> points = polyline_points(*in);
            for (size_t i = 0; i + 1 < points.size(); ++i)
                out.push_back(edge_between(points[i], points[i + 1]));
            return points.size() > 1;
        }
        if (!in->complex && in->type == "TRIMMED_CURVE") { // (name, #basis, (end), (end), sense, master)
            const std::vector<Value> &a = in->args;
            const Instance *basis = a.size() > 4 && a[1].is_ref() ? curve_in_space(a[1].i) : nullptr;
            const std::shared_ptr<ng::Curve> g = basis ? curve(basis->id) : nullptr;
            if (!basis || basis->type == "TRIMMED_CURVE" ||
                (g ? !has_outline_parameter(*g) : basis->complex || basis->type != "LINE"))
                return false;
            const bool by_parameter = a.size() > 5 && a[5].kind == Kind::Enum && a[5].s == "PARAMETER";
            ng::Vec3 from, to;
            if (!trim_end(a[2], basis, g.get(), by_parameter, from) ||
                !trim_end(a[3], basis, g.get(), by_parameter, to))
                return false;
            out.push_back(edge_between(from, to, g, enum_true(a[4])));
            return true;
        }
        const std::shared_ptr<ng::Curve> g = curve(in->id);
        if (!g || !has_outline_parameter(*g))
            return false;
        double lo = 0, hi = 0, period = 0;
        bool periodic = false;
        g->range(lo, hi, periodic, period);
        const ng::Vec3 from = g->point(lo);
        out.push_back(edge_between(from, dynamic_cast<const ng::BSplineCurve *>(g.get()) ? g->point(hi) : from, g));
        return true;
    }

    // CURVE_BOUNDED_SURFACE('',#plane,(#boundary,...),implicit_outer), or FACE_SURFACE('',(#bound,...),#plane,sense).
    std::optional<Area> area_of(long id, const std::string &solid) {
        const auto no = [&](const char *why) {
            unread(solid + why);
            return std::nullopt;
        };
        const Instance *in = inst(id);
        const bool bounded = in && in->type == "CURVE_BOUNDED_SURFACE";
        if (!bounded && !(in && (in->type == "FACE_SURFACE" || in->type == "ADVANCED_FACE")))
            return no(":area-of-another-kind");
        if (in->args.size() < 4 || !in->args[bounded ? 1 : 2].is_ref() || in->args[bounded ? 2 : 1].kind != Kind::List)
            return no(":area-incomplete");
        const Instance *plane = inst(in->args[bounded ? 1 : 2].i);
        if (!plane || plane->type != "PLANE" || plane->args.size() < 2 || !plane->args[1].is_ref())
            return no(":area-not-flat");
        Area area;
        area.frame = placement(plane->args[1].i);
        if (bounded && enum_flag_true(in->args[3])) // the plane's own edge, which it hasn't got
            return no(":area-without-outline");
        for (const Value &v : in->args[bounded ? 2 : 1].items) {
            auto lp = std::make_shared<ng::LoopN>();
            if (bounded) {
                if (!v.is_ref() || !edges_of_curve(v.i, lp->edges))
                    return no(":outline-of-another-curve");
            } else {
                const Instance *bound = v.is_ref() ? inst(v.i) : nullptr;
                if (!bound || bound->args.size() < 2 || !bound->args[1].is_ref())
                    return no(":area-incomplete");
                lp = loop(bound->args[1].i);
                straight_now_.clear(); // such an outline is refused
                const Instance *own = inst(bound->args[1].i);
                for (size_t k = 0; k < lp->edges.size(); ++k)
                    if (!lp->edges[k].geometry && !is_straight(own->args[1].items[k].i))
                        return no(":outline-of-another-curve");
            }
            area.loops.push_back(std::move(lp));
        }
        if (area.loops.empty())
            return no(":area-without-outline");
        return area;
    }
    // Whether an ORIENTED_EDGE that has no curve in memory is a straight line in the file.
    bool is_straight(long oriented) {
        const Instance *in = inst(oriented);
        in = in && in->args.size() > 3 && in->args[3].is_ref() ? inst(in->args[3].i) : nullptr;
        in = in && in->type == "EDGE_CURVE" && in->args.size() > 3 && in->args[3].is_ref()
                 ? curve_in_space(in->args[3].i)
                 : nullptr;
        return in && !in->complex && in->type == "LINE";
    }

    // The area as a profile in its frame's x and y: its outline first and counter-clockwise, the holes clockwise.
    std::shared_ptr<ng::FaceSurfaceN> profile_of(const Area &area, const std::string &solid) {
        const ng::Frame &f = area.frame;
        const auto turn = [&](const ng::Vec3 &d) { return ng::Vec3{d.dot(f.x), d.dot(f.y), d.dot(f.z)}; };
        double off = 0, size = 0; // the furthest point from the plane, and from the first point
        std::optional<ng::Vec3> first;
        const auto flat = [&](const ng::Vec3 &p) {
            const ng::Vec3 q = f.to_local(p);
            first = first ? first : q;
            off = std::max(off, std::abs(q.z));
            size = std::max(size, (q - *first).norm());
            return ng::Vec3{q.x, q.y, 0};
        };
        const auto conic = [&](const ng::Frame &c) {
            ng::Frame r;
            r.o = f.to_local(c.o);
            off = std::max(off, std::abs(r.o.z));
            r.o.z = 0;
            r.x = turn(c.x);
            r.y = turn(c.y);
            r.z = turn(c.z);
            return r;
        };
        struct Loop {
            std::shared_ptr<ng::LoopN> loop;
            double area;
        };
        std::vector<Loop> loops;
        for (const std::shared_ptr<ng::LoopN> &source : area.loops) {
            auto lp = std::make_shared<ng::LoopN>(*source);
            bool straight = true;
            for (ng::Vec3 &p : lp->polygon)
                p = flat(p);
            for (ng::OrientedEdgeN &e : lp->edges) {
                e.edge_id = -1;
                for (ng::Vec3 *p : {&e.start, &e.end, &e.e_start, &e.e_end})
                    *p = flat(*p);
                if (!e.geometry)
                    continue;
                straight = false;
                const ng::Frame *plane = nullptr;
                if (const auto *c = dynamic_cast<const ng::CircleCurve *>(e.geometry.get())) {
                    plane = &c->f;
                    e.geometry = std::make_shared<ng::CircleCurve>(conic(c->f), c->r);
                } else if (const auto *el = dynamic_cast<const ng::EllipseCurve *>(e.geometry.get())) {
                    plane = &el->f;
                    e.geometry = std::make_shared<ng::EllipseCurve>(conic(el->f), el->a1, el->a2);
                } else if (const auto *b = dynamic_cast<const ng::BSplineCurve *>(e.geometry.get())) {
                    auto moved = std::make_shared<ng::BSplineCurve>(*b);
                    for (ng::Vec3 &p : moved->ctrl)
                        p = flat(p);
                    e.geometry = std::move(moved);
                } else {
                    return unread(solid + ":outline-of-another-curve");
                }
                if (plane && std::abs(plane->z.dot(f.z)) < 1 - 1e-9)
                    return unread(solid + ":outline-off-its-plane");
            }
            for (size_t k = 0; k < lp->edges.size(); ++k) {
                const double gap = (lp->edges[k].end - lp->edges[(k + 1) % lp->edges.size()].start).norm();
                if (gap > 1e-4 * size)
                    return unread(solid + ":outline-open");
            }
            std::vector<ng::Vec3> corners = lp->discretize(0.0, ng::PI / 32);
            if (corners.size() > 1 && (corners.front() - corners.back()).norm() < 1e-9)
                corners.pop_back();
            for (const ng::Vec3 &p : corners)
                size = std::max(size, (p - corners.front()).norm());
            double twice = 0;
            for (size_t i = 1; i + 1 < corners.size(); ++i)
                twice += (corners[i] - corners[0]).cross(corners[i + 1] - corners[0]).z;
            if (std::abs(twice) <= 1e-12 * size * size)
                return unread(solid + ":outline-without-area");
            if (straight) {
                lp->is_poly = true;
                lp->edges.clear();
                lp->polygon = std::move(corners);
            }
            loops.push_back({std::move(lp), twice});
        }
        if (off > 1e-5 * size)
            return unread(solid + ":outline-off-its-plane");
        const auto outline = std::max_element(loops.begin(), loops.end(), [](const Loop &a, const Loop &b) {
            return std::abs(a.area) < std::abs(b.area);
        });
        std::rotate(loops.begin(), outline, outline + 1);
        auto profile = std::make_shared<ng::FaceSurfaceN>();
        profile->surface = std::make_shared<ng::PlaneSurface>(ng::Frame{});
        profile->same_sense = true;
        for (size_t i = 0; i < loops.size(); ++i) {
            if ((loops[i].area > 0) != (i == 0)) {
                std::reverse(loops[i].loop->polygon.begin(), loops[i].loop->polygon.end());
                turn_round(loops[i].loop->edges);
            }
            ng::FaceBoundN bound;
            bound.loop = std::move(loops[i].loop);
            bound.orientation = true;
            profile->bounds.push_back(std::move(bound));
        }
        return profile;
    }

    // EXTRUDED_AREA_SOLID and EXTRUDED_FACE_SOLID as the schema has them: ('', #area, #direction, depth), all of it in
    // the coordinates of the representation.
    std::shared_ptr<ng::ExtrusionN> extrusion_of_area(const Instance *in) {
        if (in->args.size() != 4 || !in->args[1].is_ref() || !in->args[2].is_ref())
            return unread("extrusion:attributes");
        const std::vector<Value> &a = in->args;
        std::optional<Area> area = area_of(a[1].i, "extrusion");
        if (!area)
            return nullptr;
        auto ex = std::make_shared<ng::ExtrusionN>();
        const ng::Vec3 along = ng::pointing_along(point(a[2].i));
        ex->depth = a[3].as_double();
        ng::Frame &f = area->frame;
        if (!(ex->depth > 0) || std::abs(along.dot(f.z)) < 1e-9)
            return unread("extrusion:no-height");
        if (along.dot(f.z) < 0) { // up the plane's z, as extrusions are stated
            f.z = f.z * -1.0;
            f.y = f.y * -1.0;
        }
        ex->profile = profile_of(*area, "extrusion");
        if (!ex->profile)
            return nullptr;
        ex->frame = f;
        ex->direction = {along.dot(f.x), along.dot(f.y), along.dot(f.z)};
        return ex;
    }
    // REVOLVED_AREA_SOLID and REVOLVED_FACE_SOLID as the schema has them: ('', #area, #axis1, angle).
    std::shared_ptr<ng::RevolveN> revolve_of_area(const Instance *in) {
        if (in->args.size() != 4 || !in->args[1].is_ref() || !in->args[2].is_ref())
            return unread("revolve:attributes");
        const std::vector<Value> &a = in->args;
        const std::optional<Area> area = area_of(a[1].i, "revolve");
        if (!area)
            return nullptr;
        auto rv = std::make_shared<ng::RevolveN>();
        rv->profile = profile_of(*area, "revolve");
        if (!rv->profile)
            return nullptr;
        const ng::Frame &f = area->frame;
        rv->frame = f;
        rv->angle = a[3].as_double() * angle_scale_;
        if (!(rv->angle > 1e-9))
            return unread("revolve:no-angle");
        if (!read_axis(a[2].i, *rv))
            return unread("revolve:no-axis");
        rv->axis_origin = f.to_local(rv->axis_origin);
        const ng::Vec3 d = rv->axis_dir.normalized();
        rv->axis_dir = {d.dot(f.x), d.dot(f.y), d.dot(f.z)};
        // the axis lies in the plane of the area, and the area on one side of it
        double left = 0, right = 0;
        const ng::Vec3 across{0.0 - rv->axis_dir.y, rv->axis_dir.x, 0};
        for (const ng::Vec3 &p : rv->profile->bounds[0].loop->discretize(0.0, ng::PI / 32)) {
            left = std::max(left, (p - rv->axis_origin).dot(across));
            right = std::max(right, (rv->axis_origin - p).dot(across));
        }
        const double size = std::max(left, right);
        if (std::abs(rv->axis_dir.z) > 1e-6 || std::abs(rv->axis_origin.z) > 1e-5 * size)
            return unread("revolve:axis-off-its-plane");
        if (std::min(left, right) > 1e-5 * size)
            return unread("revolve:area-across-its-axis");
        return rv;
    }
    // AXIS1_PLACEMENT('',#origin,#direction)
    bool read_axis(long id, ng::RevolveN &rv) {
        const Instance *ax = inst(id);
        if (!ax || ax->args.size() < 2 || !ax->args[1].is_ref())
            return false;
        rv.axis_origin = point(ax->args[1].i);
        rv.axis_dir = ax->args.size() > 2 && ax->args[2].is_ref() ? point(ax->args[2].i) : ng::Vec3{0, 0, 1};
        return rv.axis_dir.norm() > 0;
    }

    // Files have two forms of EXTRUDED_AREA_SOLID and REVOLVED_AREA_SOLID, whatever schema their header names: the
    // schema's own, of four attributes over a bounded surface, and one like that of IFC, of five over a profile
    // definition, with a position that the profile and the direction or the axis are local to.
    static bool has_position(const Instance *in) {
        return in->args.size() >= 5;
    }

    // EXTRUDED_AREA_SOLID('', #profile, #position, #dir, depth) -> ng::ExtrusionN (null if no profile).
    std::shared_ptr<ng::ExtrusionN> build_extrusion(const Instance *in) {
        if (!in)
            return nullptr;
        if (!has_position(in))
            return extrusion_of_area(in);
        auto prof = profile_from_step(in->args[1].is_ref() ? in->args[1].i : 0);
        if (!prof)
            return unread("extrusion:profile-of-another-kind");
        auto ex = std::make_shared<ng::ExtrusionN>();
        ex->profile = prof;
        ex->frame = in->args[2].is_ref() ? placement(in->args[2].i) : ng::Frame{};
        if (in->args[3].is_ref())
            ex->direction = ng::pointing_along(point(in->args[3].i)); // DIRECTION via point()
        ex->depth = in->args[4].as_double();
        return ex;
    }

    // SWEPT_DISK_SOLID('', #directrix, radius, inner_radius, start, end) -> ng::SweepN. Directrix is a
    // POLYLINE of 3D points; radius/inner give the disk/annulus. The inverse of emit_swept_disk;
    // make_swept_disk notes the radii, so STEP->IFC keeps the swept disk.
    std::shared_ptr<ng::SweepN> build_swept_disk(const Instance *in) {
        if (!in || in->args.size() < 3 || !in->args[1].is_ref())
            return nullptr;
        const Instance *dc = inst(in->args[1].i);
        if (!dc || dc->type != "POLYLINE" || dc->args.size() < 2 || dc->args[1].kind != Kind::List)
            return nullptr;
        std::vector<ng::Vec3> pts;
        for (const Value &pr : dc->args[1].items)
            if (pr.is_ref())
                pts.push_back(point(pr.i)); // 3D directrix point
        double radius = in->args[2].as_double();
        double inner = in->args.size() > 3 ? in->args[3].as_double() : 0.0; // $ => as_double() 0
        return ng::make_swept_disk(pts, radius, inner);
    }

    // REVOLVED_AREA_SOLID('', #profile, #position, #axis1, angle) -> ng::RevolveN (null if no profile).
    std::shared_ptr<ng::RevolveN> build_revolve(const Instance *in) {
        if (!in)
            return nullptr;
        if (!has_position(in))
            return revolve_of_area(in);
        auto prof = profile_from_step(in->args[1].is_ref() ? in->args[1].i : 0);
        if (!prof)
            return unread("revolve:profile-of-another-kind");
        auto rv = std::make_shared<ng::RevolveN>();
        rv->profile = prof;
        rv->frame = in->args[2].is_ref() ? placement(in->args[2].i) : ng::Frame{};
        const Instance *ax = inst(in->args[3].is_ref() ? in->args[3].i : 0); // AXIS1_PLACEMENT('',#loc,#dir)
        rv->axis_origin =
            (ax && ax->args.size() > 1 && ax->args[1].is_ref()) ? point(ax->args[1].i) : ng::Vec3{0, 0, 0};
        rv->axis_dir = (ax && ax->args.size() > 2 && ax->args[2].is_ref()) ? point(ax->args[2].i) : ng::Vec3{0, 0, 1};
        rv->angle = in->args[4].as_double() * angle_scale_;
        return rv;
    }

    // SPHERE('', radius, #centre)
    std::shared_ptr<ng::SphereN> build_sphere(const Instance *in) {
        if (in->args.size() < 3 || !(in->args[1].as_double() > 0) || !in->args[2].is_ref())
            return unread("sphere:attributes");
        auto sp = std::make_shared<ng::SphereN>();
        sp->radius = in->args[1].as_double();
        sp->frame.o = point(in->args[2].i);
        return sp;
    }

    static bool is_solid(const ng::SolidItemN &it) {
        return it.extrusion || it.revolve || it.sweep || it.sphere || it.boolean || !it.faces.empty();
    }
    // A BOOLEAN_RESULT, a CSG_SOLID or an operand (#id) -> ng::SolidItemN (extrusion / revolve / sphere / nested
    // boolean / brep). Empty if an operand is.
    // A chain of cuts is read with a list of what is open instead of a call for each: a plate with a thousand openings
    // is a thousand levels deep, which is more than the stack of some threads holds.
    ng::SolidItemN build_solid_item(long id) {
        struct Open {
            Open(RecordPath &path, long id) : on(path, id) {}
            RecordPath::Step on;
            std::shared_ptr<ng::BooleanN> boolean; // null for a CSG_SOLID, which is what it names
            long second = 0;
            bool has_first = false;
        };
        std::forward_list<Open> open;
        for (;;) {
            ng::SolidItemN item;
            const Instance *in = inst(id);
            if (!in) {
                unread("solid:operand-missing");
            } else {
                open.emplace_front(path_, id);
                Open &now = open.front();
                if (!now.on) {
                    circular(id);
                } else if (in->type == "CSG_SOLID") { // ('', #tree)
                    id = in->args.size() > 1 && in->args[1].is_ref() ? in->args[1].i : 0;
                    continue;
                } else if (in->type == "BOOLEAN_RESULT") { // ('', operator, #first, #second)
                    if (in->args.size() >= 4) {
                        const std::string_view op =
                            (in->args[1].kind == Kind::Enum) ? in->args[1].s : std::string_view("DIFFERENCE");
                        now.boolean = std::make_shared<ng::BooleanN>();
                        now.boolean->op = (op == "UNION") ? 1 : (op == "INTERSECTION") ? 2 : 0;
                        now.second = in->args[3].is_ref() ? in->args[3].i : 0;
                        id = in->args[2].is_ref() ? in->args[2].i : 0;
                        continue;
                    }
                } else {
                    item = solid_item_of(in);
                }
                open.pop_front();
            }
            // `item` is what the last of the open ones asked for
            bool next = false;
            while (!open.empty() && !next) {
                Open &now = open.front();
                if (now.boolean && !now.has_first) {
                    now.boolean->a = std::exchange(item, {});
                    now.has_first = true;
                    id = now.second;
                    next = true;
                    continue;
                }
                if (now.boolean) {
                    now.boolean->b = std::exchange(item, {});
                    if (is_solid(now.boolean->a) && is_solid(now.boolean->b))
                        item.boolean = std::move(now.boolean);
                }
                open.pop_front();
            }
            if (!next)
                return item;
        }
    }
    // One that is no boolean and no CSG_SOLID.
    ng::SolidItemN solid_item_of(const Instance *in) {
        ng::SolidItemN it;
        if (in->type == "EXTRUDED_AREA_SOLID")
            it.extrusion = build_extrusion(in);
        else if (in->type == "EXTRUDED_FACE_SOLID")
            it.extrusion = extrusion_of_area(in);
        else if (in->type == "REVOLVED_FACE_SOLID")
            it.revolve = revolve_of_area(in);
        else if (in->type == "SPHERE")
            it.sphere = build_sphere(in);
        else if (in->type == "REVOLVED_AREA_SOLID")
            it.revolve = build_revolve(in);
        else if (in->type == "SWEPT_DISK_SOLID")
            it.sweep = build_swept_disk(in);
        else if (in->type == "MANIFOLD_SOLID_BREP" || in->type == "BREP_WITH_VOIDS") {
            std::vector<long> shells; // first, as shell_into may free `in`
            if (in->args.size() > 1 && in->args[1].is_ref())
                shells.push_back(in->args[1].i);
            if (in->type == "BREP_WITH_VOIDS" && in->args.size() > 2 && in->args[2].kind == Kind::List)
                for (const Value &v : in->args[2].items)
                    if (v.is_ref())
                        shells.push_back(v.i);
            // shell_into ignores the flag of a void, so one given as .F. would add its volume: the operand is left out
            for (const long shell : shells)
                if (const Instance *sh = inst(shell); sh && sh->type == "ORIENTED_CLOSED_SHELL" &&
                                                      sh->args.size() > 3 && sh->args[3].kind == Kind::Enum &&
                                                      sh->args[3].s == "F")
                    return it;
            for (const long shell : shells) {
                const size_t first = it.faces.size();
                shell_into(shell, it.faces);
                if (!face_windowed())
                    loops_.add(ng::turn_loops_by_neighbours(
                        it.faces, first, shell == shells[0] ? ng::ShellN::Kind::Outer : ng::ShellN::Kind::Cavity));
            }
        } else {
            unread("not-read:" + (in->complex ? "COMPLEX_RECORD" : std::string(in->type)));
        }
        return it;
    }
    // --- B-spline helpers ----------------------------------------------------------------
    static std::vector<double> reals(const Value &v) {
        std::vector<double> r;
        if (v.kind == Kind::List) {
            r.reserve(v.items.size());
            for (const Value &x : v.items)
                r.push_back(x.as_double());
        }
        return r;
    }
    static std::vector<long> ints(const Value &v) {
        std::vector<long> r;
        if (v.kind == Kind::List) {
            r.reserve(v.items.size());
            for (const Value &x : v.items)
                r.push_back(x.i);
        }
        return r;
    }
    // The control points of a list; none when an entry isn't a reference, as the others would move up.
    std::vector<ng::Vec3> control_points(const Value &v) {
        std::vector<ng::Vec3> r;
        if (v.kind == Kind::List) {
            r.reserve(v.items.size());
            for (const Value &x : v.items) {
                if (!x.is_ref())
                    return {};
                r.push_back(point(x.i));
            }
        }
        return r;
    }
    // Find a named sub-record of a complex instance (e.g. "RATIONAL_B_SPLINE_SURFACE").
    static const std::vector<Value> *sub(const Instance *in, std::string_view name) {
        for (const auto &[n, a] : in->subs)
            if (n == name)
                return &a;
        return nullptr;
    }

    // The types whose name says what their knots are; none for any other name.
    static std::optional<ng::ImpliedKnots> implied_curve_knots(std::string_view type) {
        if (type == "QUASI_UNIFORM_CURVE")
            return ng::ImpliedKnots::QuasiUniform;
        if (type == "UNIFORM_CURVE")
            return ng::ImpliedKnots::Uniform;
        if (type == "BEZIER_CURVE")
            return ng::ImpliedKnots::Bezier;
        return std::nullopt;
    }
    static std::optional<ng::ImpliedKnots> implied_surface_knots(std::string_view type) {
        if (type == "QUASI_UNIFORM_SURFACE")
            return ng::ImpliedKnots::QuasiUniform;
        if (type == "UNIFORM_SURFACE")
            return ng::ImpliedKnots::Uniform;
        if (type == "BEZIER_SURFACE")
            return ng::ImpliedKnots::Bezier;
        return std::nullopt;
    }
    // The one such type among the sub-records of a complex instance; none when there are two, which contradict
    // each other.
    template <class ByName>
    static std::optional<ng::ImpliedKnots> implied_knots_of(const Instance *in, ByName by_name) {
        std::optional<ng::ImpliedKnots> found;
        for (const auto &[n, a] : in->subs)
            if (const std::optional<ng::ImpliedKnots> kind = by_name(n)) {
                if (found && *found != *kind)
                    return std::nullopt;
                found = kind;
            }
        return found;
    }
    // Simple records of a B-spline with neither knots nor a type that implies them. The schemas forbid the first
    // two (WR1 of b_spline_curve and b_spline_surface) and don't have the third, a name from drafts of the format.
    static bool knotless_curve(std::string_view type) {
        return type == "B_SPLINE_CURVE" || type == "RATIONAL_B_SPLINE_CURVE" || type == "PIECEWISE_BEZIER_CURVE";
    }
    static bool knotless_surface(std::string_view type) {
        return type == "B_SPLINE_SURFACE" || type == "RATIONAL_B_SPLINE_SURFACE" || type == "PIECEWISE_BEZIER_SURFACE";
    }

    // Build a BSplineCurve from raw Part-21 args; null, and in unusable_, when it is refused (see
    // make_bspline_curve). `knots_of` gives the knots for the number of control points. closed is forced false to
    // match ngeom_decode.h (the decoder reads B_SPLINE_CURVE.closed_curve but ignores it for evaluation).
    template <class KnotsOf>
    std::shared_ptr<ng::Curve> build_bspline_curve(long id, long deg, const Value &cp, KnotsOf knots_of,
                                                   const Value *weights) {
        std::vector<double> w;
        if (weights)
            w = reals(*weights);
        std::vector<ng::Vec3> ctrl = control_points(cp);
        const ng::KnotList k = knots_of(ctrl.size());
        auto c = ng::make_bspline_curve(deg, std::move(ctrl), k.knots, k.mults, weights ? &w : nullptr, false);
        if (!c)
            unusable_.insert(id);
        return c;
    }

    // Build a BSplineSurface from raw Part-21 args, or null, and in unusable_, when it is refused (grid = list of
    // u-rows of control-point refs; optional weights = same-shaped grid of reals; the knots as for a curve, u and
    // v). u_closed/v_closed (the B_SPLINE_SURFACE Part-21 enum flags) MUST be honoured: a closed/periodic surface
    // (e.g. a hose, whose u knot vector is non-clamped with end multiplicity < degree+1) covers a full u/v period,
    // so the tessellator has to unwrap the seam. Dropping them routes the face through the generic (non-periodic)
    // path, which tears the tube at the u=umin/umax seam. See ngeom_bspline.h BSplineSurface::point (period wrap).
    template <class UKnotsOf, class VKnotsOf>
    std::shared_ptr<ng::Surface> build_bspline_surface(long id, long u_deg, long v_deg, const Value &grid,
                                                       UKnotsOf u_knots_of, VKnotsOf v_knots_of, const Value *weights,
                                                       bool u_closed, bool v_closed) {
        std::vector<std::vector<ng::Vec3>> ctrl;
        if (grid.kind == Kind::List) {
            ctrl.reserve(grid.items.size());
            for (const Value &row : grid.items)
                ctrl.push_back(control_points(row));
        }
        std::vector<std::vector<double>> w;
        if (weights && weights->kind == Kind::List) {
            // By row and column: weights beyond the control points belong to none and are left out.
            for (size_t iu = 0; iu < ctrl.size() && iu < weights->items.size(); ++iu) {
                w.push_back(reals(weights->items[iu]));
                if (w[iu].size() > ctrl[iu].size())
                    w[iu].resize(ctrl[iu].size());
            }
        }
        const ng::KnotList u = u_knots_of(ctrl.size()), v = v_knots_of(ctrl.empty() ? 0 : ctrl[0].size());
        auto s = ng::make_bspline_surface(u_deg, v_deg, ctrl, u.knots, u.mults, v.knots, v.mults,
                                          weights ? &w : nullptr, u_closed, v_closed);
        if (!s)
            unusable_.insert(id);
        return s;
    }
    // The two kinds of `knots_of`: the knots a record writes, and those its type implies.
    static auto written(const Value &mults, const Value &knots) {
        return [&mults, &knots](size_t) { return ng::KnotList{reals(knots), ints(mults)}; };
    }
    static auto implied(ng::ImpliedKnots kind, long degree) {
        return [kind, degree](size_t n) { return ng::implied_knots(kind, degree, n); };
    }

    // The weights of a rational B-spline's sub-record `rat`; null only for a B-spline that has no such record. One
    // without arguments gives a value that is no list: no weights at all, which is refused like one too few.
    static const Value *weights_of(const std::vector<Value> *rat) {
        static const Value none;
        return !rat ? nullptr : rat->empty() ? &none : &(*rat)[0];
    }

    // A rational B-spline is a complex record splitting data across sub-types, in any order: B_SPLINE_SURFACE
    // (degrees, grid, flags), B_SPLINE_SURFACE_WITH_KNOTS (mults, knots) or a type that implies the knots and
    // has no arguments, RATIONAL_B_SPLINE_SURFACE (weights). Sub args have NO leading name string. Same shape
    // for curves. A B-spline whose knots are neither written nor implied is refused.
    std::shared_ptr<ng::Surface> bspline_surface_complex(const Instance *in) {
        const auto *bs = sub(in, "B_SPLINE_SURFACE");
        const auto *bk = sub(in, "B_SPLINE_SURFACE_WITH_KNOTS");
        const auto *rat = sub(in, "RATIONAL_B_SPLINE_SURFACE");
        if (!bs)
            return nullptr;
        // Written knots count, whatever a type beside them would imply: they are the file's own numbers.
        const auto kind = bk ? std::nullopt : implied_knots_of(in, implied_surface_knots);
        if (bs->size() < 3 || (bk ? bk->size() < 4 : !kind)) {
            unusable_.insert(in->id);
            return nullptr;
        }
        // B_SPLINE_SURFACE sub-args (no leading name): 0=u_deg,1=v_deg,2=grid,3=surface_form,
        // 4=u_closed,5=v_closed,6=self_intersect.
        const long id = in->id, u_deg = (*bs)[0].i, v_deg = (*bs)[1].i;
        const Value &grid = (*bs)[2], *weights = weights_of(rat);
        bool u_closed = bs->size() > 4 && enum_flag_true((*bs)[4]);
        bool v_closed = bs->size() > 5 && enum_flag_true((*bs)[5]);
        if (kind)
            return build_bspline_surface(id, u_deg, v_deg, grid, implied(*kind, u_deg), implied(*kind, v_deg), weights,
                                         u_closed, v_closed);
        return build_bspline_surface(id, u_deg, v_deg, grid, written((*bk)[0], (*bk)[2]), written((*bk)[1], (*bk)[3]),
                                     weights, u_closed, v_closed);
    }
    std::shared_ptr<ng::Curve> bspline_curve_complex(const Instance *in) {
        const auto *bc = sub(in, "B_SPLINE_CURVE");
        const auto *bk = sub(in, "B_SPLINE_CURVE_WITH_KNOTS");
        const auto *rat = sub(in, "RATIONAL_B_SPLINE_CURVE");
        if (!bc)
            return nullptr;
        // Written knots count, whatever a type beside them would imply: they are the file's own numbers.
        const auto kind = bk ? std::nullopt : implied_knots_of(in, implied_curve_knots);
        if (bc->size() < 2 || (bk ? bk->size() < 2 : !kind)) {
            unusable_.insert(in->id);
            return nullptr;
        }
        const long id = in->id, deg = (*bc)[0].i;
        const Value *weights = weights_of(rat);
        if (kind)
            return build_bspline_curve(id, deg, (*bc)[1], implied(*kind, deg), weights);
        return build_bspline_curve(id, deg, (*bc)[1], written((*bk)[0], (*bk)[1]), weights);
    }

    // Analytic + B-spline surfaces. Analytic entities are `(name, #position, <params...>)` with
    // A swept surface's generatrix profile. Unlike edge geometry, a swept profile that is a
    // LINE must materialise as a real LineCurve (curve() returns null for LINE — that's only safe
    // for edges, which discretize straight through their endpoints). Circles/ellipses/B-splines
    // reuse curve().
    std::shared_ptr<ng::Curve> swept_profile(long id) {
        const Instance *in = inst(id);
        bool against = false; // the line under records around it
        for (int k = 0; k < 8 && in && is_curve_around(*in) && in->args.size() >= 2 && in->args[1].is_ref(); ++k) {
            against = against != (in->type == "TRIMMED_CURVE" && in->args.size() > 4 && !enum_true(in->args[4]));
            in = inst(in->args[1].i);
        }
        if (in && in->type == "LINE" && in->args.size() >= 3 && in->args[1].is_ref() && in->args[2].is_ref()) {
            ng::Vec3 pnt = point(in->args[1].i);
            const Instance *vec = inst(in->args[2].i); // VECTOR('',#dir,mag)
            ng::Vec3 dir{0, 0, 1};
            if (vec && vec->args.size() >= 2 && vec->args[1].is_ref())
                dir = point(vec->args[1].i);
            return std::make_shared<ng::LineCurve>(pnt, against ? dir * -1.0 : dir);
        }
        std::shared_ptr<ng::Curve> c = curve(id);
        // These two go on without an end, and nothing here says how far the surface is needed.
        if (dynamic_cast<const ng::HyperbolaCurve *>(c.get()) || dynamic_cast<const ng::ParabolaCurve *>(c.get()))
            return nullptr;
        return c;
    }

    // #position an AXIS2_PLACEMENT_3D; B_SPLINE_SURFACE_WITH_KNOTS, the types with implied knots and
    // rational complex records carry their own data. Swept surfaces (SURFACE_OF_LINEAR_EXTRUSION /
    // SURFACE_OF_REVOLUTION) carry a profile curve + a sweep vector/axis instead of a placement.
    std::shared_ptr<ng::Surface> surface(long id) {
        auto c = surf_cache_.find(id);
        if (c != surf_cache_.end())
            return c->second;
        std::shared_ptr<ng::Surface> s;
        const Instance *in = inst(id);
        if (in && in->complex) {
            s = bspline_surface_complex(in);
        } else if (in) {
            std::string_view t = in->type;
            if (t == "B_SPLINE_SURFACE_WITH_KNOTS" && in->args.size() >= 12)
                // args: 0=name,1=u_deg,2=v_deg,3=grid,4=form,5=u_closed,6=v_closed,7=self_int,
                // 8=u_mults,9=v_mults,10=u_knots,11=v_knots.
                s = build_bspline_surface(id, in->args[1].i, in->args[2].i, in->args[3],
                                          written(in->args[8], in->args[10]), written(in->args[9], in->args[11]),
                                          nullptr, enum_flag_true(in->args[5]), enum_flag_true(in->args[6]));
            else if (const auto kind = implied_surface_knots(t); kind && in->args.size() >= 7)
                // the same without args 8 to 11
                s = build_bspline_surface(id, in->args[1].i, in->args[2].i, in->args[3], implied(*kind, in->args[1].i),
                                          implied(*kind, in->args[2].i), nullptr, enum_flag_true(in->args[5]),
                                          enum_flag_true(in->args[6]));
            else if (kind || t == "B_SPLINE_SURFACE_WITH_KNOTS" || knotless_surface(t))
                unusable_.insert(id); // cut short, or without knots
            else if (t == "SURFACE_OF_LINEAR_EXTRUSION" && in->args.size() >= 3 && in->args[1].is_ref() &&
                     in->args[2].is_ref()) {
                // SURFACE_OF_LINEAR_EXTRUSION('',#swept_curve,#VECTOR('',#dir,depth))
                // or, as files written without the VECTOR have it, ('',#swept_curve,#DIRECTION).
                auto prof = swept_profile(in->args[1].i);
                const Instance *vec = inst(in->args[2].i);
                ng::Vec3 dir{0, 0, 0};
                double depth = 1.0;
                if (vec && vec->args.size() >= 3 && vec->args[1].is_ref()) {
                    dir = point(vec->args[1].i);
                    depth = vec->args[2].as_double();
                } else if (vec && vec->type == "DIRECTION") {
                    dir = point(in->args[2].i);
                }
                const bool directed = dir.norm() > 0.0;
                if (directed && prof)
                    s = std::make_shared<ng::LinearExtrusionSurface>(prof, dir, depth);
                else if (!directed || unusable_.count(in->args[1].i))
                    unusable_.insert(id); // no surface, and no guess at one (see face())
                else
                    unread_surfaces_[id] = swept_reason(*in);
            } else if (t == "SURFACE_OF_REVOLUTION" && in->args.size() >= 3 && in->args[1].is_ref() &&
                       in->args[2].is_ref()) {
                // SURFACE_OF_REVOLUTION('',#swept_curve,#AXIS1_PLACEMENT('',#loc,#axis))
                auto prof = swept_profile(in->args[1].i);
                const Instance *ax = inst(in->args[2].i);
                ng::Vec3 loc{0, 0, 0}, adir{0, 0, 1};
                if (ax && ax->args.size() >= 2 && ax->args[1].is_ref())
                    loc = point(ax->args[1].i);
                if (ax && ax->args.size() >= 3 && ax->args[2].is_ref())
                    adir = point(ax->args[2].i);
                if (prof)
                    s = std::make_shared<ng::RevolutionSurface>(prof, loc, adir);
                else if (unusable_.count(in->args[1].i))
                    unusable_.insert(id);
                else
                    unread_surfaces_[id] = swept_reason(*in);
            } else if (const bool trimmed = t == "RECTANGULAR_TRIMMED_SURFACE" && in->args.size() >= 8;
                       (trimmed || (t == "CURVE_BOUNDED_SURFACE" && in->args.size() >= 2)) && in->args[1].is_ref()) {
                // ('',#basis,u1,u2,v1,v2,usense,vsense) and ('',#basis,(#curve,...),implicit): the face's own bounds
                // are on the edge of it or within. With one of its two directions against the basis its normal is, too.
                const long basis = in->args[1].i;
                const RecordPath::Step on(path_, id);
                if (on)
                    s = surface(basis);
                else
                    circular(id);
                if (!s)
                    if (const auto why = unread_surfaces_.find(basis); why != unread_surfaces_.end())
                        unread_surfaces_[id] = std::string(why->second);
                if (unusable_.count(basis))
                    unusable_.insert(id);
                if ((turned_surfaces_.count(basis) > 0) !=
                    (trimmed && enum_true(in->args[6]) != enum_true(in->args[7])))
                    turned_surfaces_.insert(id);
            } else if (t == "OFFSET_SURFACE" && in->args.size() >= 3 && in->args[1].is_ref()) {
                s = offset_surface(id, *in);
            } else if (in->args.size() >= 2 && in->args[1].is_ref()) {
                ng::Frame fr = placement(in->args[1].i);
                if (t == "PLANE")
                    s = std::make_shared<ng::PlaneSurface>(fr);
                else if (t == "CYLINDRICAL_SURFACE" && in->args.size() >= 3)
                    s = std::make_shared<ng::CylinderSurface>(fr, in->args[2].as_double());
                else if (t == "CONICAL_SURFACE" && in->args.size() >= 4)
                    // semi-angle is a plane-angle -> convert the file's unit (often DEGREE) to radians.
                    s = std::make_shared<ng::ConeSurface>(fr, in->args[2].as_double(),
                                                          in->args[3].as_double() * angle_scale_);
                else if (t == "SPHERICAL_SURFACE" && in->args.size() >= 3)
                    s = std::make_shared<ng::SphereSurface>(fr, in->args[2].as_double());
                else if (t == "TOROIDAL_SURFACE" && in->args.size() >= 4)
                    s = std::make_shared<ng::TorusSurface>(fr, in->args[2].as_double(), in->args[3].as_double());
            }
        }
        if (!s && !unusable_.count(id) && !unread_surfaces_.count(id))
            unread_surfaces_[id] = !in           ? std::string("surface:missing-record")
                                   : in->complex ? "surface:" + type_of_complex(*in)
                                                 : "surface:" + reported_type(in->type);
        surf_cache_[id] = s;
        return s;
    }
    // OFFSET_SURFACE('',#basis,distance,self_intersect): one of the five simple kinds moved along its normal is one of
    // the same kind. Any other, and one that is moved to nothing, is left out.
    std::shared_ptr<ng::Surface> offset_surface(long id, const Instance &in) {
        const long basis = in.args[1].i;
        const RecordPath::Step on(path_, id);
        std::shared_ptr<ng::Surface> of;
        if (on)
            of = surface(basis);
        else
            circular(id);
        if (!of) {
            if (const auto why = unread_surfaces_.find(basis); why != unread_surfaces_.end())
                unread_surfaces_[id] = std::string(why->second);
            if (unusable_.count(basis))
                unusable_.insert(id);
            return nullptr;
        }
        const bool turned = turned_surfaces_.count(basis) > 0; // its normal is the other way than that of `of`
        if (turned)
            turned_surfaces_.insert(id);
        const double d = in.args[2].as_double() * (turned ? -1.0 : 1.0);
        const auto moved = [](ng::Frame f, double by) {
            f.o = f.o + f.z * by;
            return f;
        };
        if (const auto *p = dynamic_cast<const ng::PlaneSurface *>(of.get()); p && std::isfinite(d))
            return std::make_shared<ng::PlaneSurface>(moved(p->f, d));
        if (const auto *c = dynamic_cast<const ng::CylinderSurface *>(of.get()); c && c->r + d > 0)
            return std::make_shared<ng::CylinderSurface>(c->f, c->r + d);
        if (const auto *c = dynamic_cast<const ng::SphereSurface *>(of.get()); c && c->r + d > 0)
            return std::make_shared<ng::SphereSurface>(c->f, c->r + d);
        if (const auto *c = dynamic_cast<const ng::TorusSurface *>(of.get()); c && c->r + d > 0)
            return std::make_shared<ng::TorusSurface>(c->f, c->R, c->r + d);
        if (const auto *c = dynamic_cast<const ng::ConeSurface *>(of.get()); c && std::isfinite(d)) {
            const double r = c->r0 + d / std::cos(c->semi_angle), slope = std::tan(c->semi_angle);
            if (r >= 0)
                return std::make_shared<ng::ConeSurface>(c->f, r, c->semi_angle);
            if (slope != 0) // its tip has passed the placement, and a radius is never negative
                return std::make_shared<ng::ConeSurface>(moved(c->f, (c->r0 - r) / slope), c->r0, c->semi_angle);
        }
        if (!dynamic_cast<const ng::BSplineSurface *>(of.get()) &&
            !dynamic_cast<const ng::LinearExtrusionSurface *>(of.get()) &&
            !dynamic_cast<const ng::RevolutionSurface *>(of.get())) {
            unread_surfaces_[id] = "surface:OFFSET_SURFACE-without-a-radius";
            return nullptr;
        }
        const Instance *b = inst(basis);
        for (int k = 0; k < 8 && !b->complex && b->args.size() > 1 && b->args[1].is_ref() &&
                        (b->type == "RECTANGULAR_TRIMMED_SURFACE" || b->type == "CURVE_BOUNDED_SURFACE");
             ++k)
            b = inst(b->args[1].i);
        unread_surfaces_[id] =
            "surface:OFFSET_SURFACE-of-" + (b->complex ? type_of_complex(*b) : reported_type(b->type));
        return nullptr;
    }
    // What to call a swept surface whose profile gave no surface: by the type of the profile, if that is why.
    std::string swept_reason(const Instance &in) {
        const std::string why = "surface:" + reported_type(in.type);
        const Instance *c = inst(in.args[1].i);
        for (int k = 0; k < 8 && c && is_curve_around(*c) && c->args.size() >= 2 && c->args[1].is_ref(); ++k)
            c = inst(c->args[1].i);
        return !c ? why + "-over-missing-record"
                  : why + "-over-" + (c->complex ? type_of_complex(*c) : reported_type(c->type));
    }

    // Edge geometry. CIRCLE, ELLIPSE, HYPERBOLA and PARABOLA -> conic curves; B_SPLINE_CURVE_WITH_KNOTS, the types with
    // implied knots and rational complex records -> B-spline curves; LINE (and anything unsupported, which is then in
    // unread_curves_) -> null, so the edge discretizes straight through its endpoints (matches the Python serializer's
    // geom=-1 for Line).
    std::shared_ptr<ng::Curve> curve(long id) {
        auto c = curve_cache_.find(id);
        if (c != curve_cache_.end())
            return c->second;
        std::shared_ptr<ng::Curve> cv;
        const Instance *in = inst(id);
        if (in && in->complex) {
            cv = bspline_curve_complex(in);
        } else if (in) {
            std::string_view t = in->type;
            if (t == "B_SPLINE_CURVE_WITH_KNOTS" && in->args.size() >= 8)
                cv = build_bspline_curve(id, in->args[1].i, in->args[2], written(in->args[6], in->args[7]), nullptr);
            else if (const auto kind = implied_curve_knots(t); kind && in->args.size() >= 3)
                cv = build_bspline_curve(id, in->args[1].i, in->args[2], implied(*kind, in->args[1].i), nullptr);
            else if (kind || t == "B_SPLINE_CURVE_WITH_KNOTS" || knotless_curve(t))
                unusable_.insert(id); // cut short, or without knots
            else if (t == "POLYLINE") {
                if (std::vector<ng::Vec3> points = polyline_points(*in); points.size() > 1)
                    cv = std::make_shared<ng::PolylineCurve>(std::move(points));
            } else if (is_curve_around(*in) && in->args.size() >= 2 && in->args[1].is_ref()) {
                // Curve-on-surface wrapper: ('',#curve_3d,(#pcurve,...),master). Unwrap to the 3D
                // curve (arg1). Exporters like OCC wrap CIRCLE/LINE in these; without unwrapping the
                // edge geometry is null and a closed (full-circle) edge collapses to a point.
                // TRIMMED_CURVE('',#basis,(end),(end),sense,master) the same: its ends are the edge's.
                const RecordPath::Step on(path_, id);
                if (on)
                    cv = curve(in->args[1].i);
                else
                    circular(id);
                if (unusable_.count(in->args[1].i))
                    unusable_.insert(id);
                if (cv && t == "TRIMMED_CURVE" && in->args.size() > 4 && !enum_true(in->args[4]))
                    cv = against(*cv);
            } else if (in->args.size() >= 2 && in->args[1].is_ref()) {
                ng::Frame fr = placement(in->args[1].i);
                if (t == "CIRCLE" && in->args.size() >= 3)
                    cv = std::make_shared<ng::CircleCurve>(fr, in->args[2].as_double());
                else if (t == "ELLIPSE" && in->args.size() >= 4)
                    cv = std::make_shared<ng::EllipseCurve>(fr, in->args[2].as_double(), in->args[3].as_double());
                else if (t == "HYPERBOLA" && in->args.size() >= 4 && in->args[2].as_double() > 0 &&
                         in->args[3].as_double() > 0)
                    cv = std::make_shared<ng::HyperbolaCurve>(fr, in->args[2].as_double(), in->args[3].as_double());
                else if (t == "PARABOLA" && in->args.size() >= 3 && in->args[2].as_double() > 0)
                    cv = std::make_shared<ng::ParabolaCurve>(fr, in->args[2].as_double());
            }
        }
        if (!cv)
            note_unread_curve(id, in);
        curve_cache_[id] = cv;
        return cv;
    }
    // Why curve() gave none, unless it is a line.
    void note_unread_curve(long id, const Instance *in) {
        if (!in) {
            unread_curves_[id] = "curve:missing-record";
            return;
        }
        if (!in->complex && in->type == "LINE")
            return;
        if (is_curve_around(*in) && in->args.size() >= 2 && in->args[1].is_ref()) { // what it is around says it
            if (const auto under = unread_curves_.find(in->args[1].i); under != unread_curves_.end())
                unread_curves_[id] = std::string(under->second);
            return;
        }
        static constexpr std::string_view READ[] = {"CIRCLE", "ELLIPSE", "HYPERBOLA", "PARABOLA", "POLYLINE"};
        const bool damaged = unusable_.count(id) || is_curve_around(*in) ||
                             std::find(std::begin(READ), std::end(READ), in->type) != std::end(READ);
        unread_curves_[id] = damaged       ? std::string(StraightEdges::DAMAGED)
                             : in->complex ? "curve:" + type_of_complex(*in)
                                           : "curve:" + reported_type(in->type);
    }
    // A record whose curve is that of its second argument: the three that say on which surface it lies, and the
    // stretch of a curve, which an edge bounds by its own ends.
    static bool is_curve_around(const Instance &in) {
        return !in.complex && (in.type == "SURFACE_CURVE" || in.type == "SEAM_CURVE" ||
                               in.type == "INTERSECTION_CURVE" || in.type == "TRIMMED_CURVE");
    }
    // The last type of a complex record that says more than those which many kinds have.
    static std::string type_of_complex(const Instance &in) {
        static const std::unordered_set<std::string_view> COMMON = {
            "BOUNDED_CURVE",      "BOUNDED_SURFACE", "CURVE", "SURFACE", "GEOMETRIC_REPRESENTATION_ITEM",
            "REPRESENTATION_ITEM"};
        std::string_view type = "COMPLEX_RECORD";
        for (const auto &[name, args] : in.subs)
            if (!COMMON.count(name))
                type = name;
        return reported_type(type);
    }
    std::vector<ng::Vec3> polyline_points(const Instance &in) { // POLYLINE('',(#point,...))
        std::vector<ng::Vec3> out;
        if (in.args.size() > 1 && in.args[1].kind == Kind::List)
            for (const Value &p : in.args[1].items)
                if (p.is_ref())
                    out.push_back(point(p.i));
        return out;
    }
    // The same points the other way round.
    static std::shared_ptr<ng::Curve> against(const ng::Curve &c) {
        const auto turned = [](ng::Frame f) { // about its x axis
            f.y = f.y * -1.0;
            f.z = f.z * -1.0;
            return f;
        };
        if (const auto *k = dynamic_cast<const ng::CircleCurve *>(&c))
            return std::make_shared<ng::CircleCurve>(turned(k->f), k->r);
        if (const auto *e = dynamic_cast<const ng::EllipseCurve *>(&c))
            return std::make_shared<ng::EllipseCurve>(turned(e->f), e->a1, e->a2);
        if (const auto *h = dynamic_cast<const ng::HyperbolaCurve *>(&c))
            return std::make_shared<ng::HyperbolaCurve>(turned(h->f), h->sa, h->si);
        if (const auto *p = dynamic_cast<const ng::ParabolaCurve *>(&c))
            return std::make_shared<ng::ParabolaCurve>(turned(p->f), p->fd);
        if (const auto *p = dynamic_cast<const ng::PolylineCurve *>(&c))
            return std::make_shared<ng::PolylineCurve>(std::vector<ng::Vec3>(p->pts.rbegin(), p->pts.rend()));
        if (const auto *b = dynamic_cast<const ng::BSplineCurve *>(&c)) {
            auto out = std::make_shared<ng::BSplineCurve>(*b);
            std::reverse(out->ctrl.begin(), out->ctrl.end());
            std::reverse(out->weights.begin(), out->weights.end());
            std::reverse(out->U.begin(), out->U.end());
            for (double &u : out->U)
                u = (b->U.front() + b->U.back()) - u;
            return out;
        }
        return nullptr;
    }

    // ORIENTED_EDGE('',*,*,#edge,orient) wrapping EDGE_CURVE('',#v1,#v2,#geom,sense).
    // Field population mirrors ngeom_decode.h's ORIENTED_EDGE case exactly.
    ng::OrientedEdgeN oriented_edge(long id) {
        ng::OrientedEdgeN oe;
        const Instance *in = inst(id);
        if (!in || in->args.size() < 5)
            return oe;
        bool orientation = enum_true(in->args[4]);
        const Instance *ec = in->args[3].is_ref() ? inst(in->args[3].i) : nullptr;
        // The EDGE_CURVE #id is the shared-edge identity: both faces of a manifold edge reference
        // this same instance, with opposite ORIENTED_EDGE.orientation.
        if (in->args[3].is_ref())
            oe.edge_id = (int) in->args[3].i;
        if (ec && ec->type == "EDGE_CURVE" && ec->args.size() >= 5) {
            if (ec->args[1].is_ref())
                oe.e_start = point(ec->args[1].i);
            if (ec->args[2].is_ref())
                oe.e_end = point(ec->args[2].i);
            if (ec->args[3].is_ref()) {
                oe.geometry = curve(ec->args[3].i);
                if (!oe.geometry && !unread_curves_.empty())
                    if (const auto why = unread_curves_.find(ec->args[3].i); why != unread_curves_.end())
                        straight_now_.emplace_back(in->args[3].i, why->second);
            }
            oe.same_sense = enum_true(ec->args[4]);
        }
        oe.orientation = orientation;
        oe.has_params = false;
        if (orientation) {
            oe.start = oe.e_start;
            oe.end = oe.e_end;
        } else {
            oe.start = oe.e_end;
            oe.end = oe.e_start;
        }
        return oe;
    }

    // EDGE_LOOP('',(#oe,...)) or POLY_LOOP('',(#pt,...)).
    std::shared_ptr<ng::LoopN> loop(long id) {
        auto lp = std::make_shared<ng::LoopN>();
        const Instance *in = inst(id);
        if (in && in->type == "POLY_LOOP" && in->args.size() > 1 && in->args[1].kind == Kind::List) {
            lp->is_poly = true;
            for (const Value &p : in->args[1].items)
                if (p.is_ref())
                    lp->polygon.push_back(point(p.i));
            return lp;
        }
        lp->is_poly = false;
        if (in && in->type == "EDGE_LOOP" && in->args.size() > 1 && in->args[1].kind == Kind::List)
            for (const Value &e : in->args[1].items)
                if (e.is_ref())
                    lp->edges.push_back(oriented_edge(e.i));
        return lp;
    }

    // FACE_OUTER_BOUND / FACE_BOUND('',#loop,orient).
    ng::FaceBoundN face_bound(long id) {
        ng::FaceBoundN b;
        const Instance *in = inst(id);
        if (!in || in->args.size() < 3)
            return b;
        if (in->args[1].is_ref())
            b.loop = loop(in->args[1].i);
        b.orientation = enum_true(in->args[2]);
        return b;
    }

    // Best-effort plane through a loop's sampled points (Newell). Null when the
    // loop is zero-area — e.g. two collinear LINE edges between the same two
    // vertices, a sliver face some exporters emit with a `$` surface.
    std::shared_ptr<ng::Surface> plane_from_loop(const ng::LoopN &lp) {
        std::vector<ng::Vec3> pts = lp.discretize(1e-2, 0.5);
        if (pts.size() >= 2 && (pts.front() - pts.back()).norm() < 1e-9)
            pts.pop_back();
        if (pts.size() < 3)
            return nullptr;
        ng::Vec3 c{0, 0, 0};
        for (const ng::Vec3 &p : pts)
            c = c + p;
        c = c * (1.0 / double(pts.size()));
        ng::Vec3 n{0, 0, 0};
        double perimeter = 0;
        for (size_t i = 0; i < pts.size(); ++i) {
            ng::Vec3 a = pts[i] - c, b = pts[(i + 1) % pts.size()] - c;
            n = n + a.cross(b);
            perimeter += (b - a).norm();
        }
        // |n| = 2*area; degenerate when the loop's area vanishes vs its extent.
        if (perimeter <= 0 || n.norm() <= 1e-9 * perimeter * perimeter)
            return nullptr;
        return std::make_shared<ng::PlaneSurface>(ng::Frame::from_axis_ref(c, n, ng::Vec3{0, 0, 0}));
    }

    // ADVANCED_FACE / FACE_SURFACE('',(#bound,...),#surface,same_sense), or an ORIENTED_FACE of one.
    // A face whose surface is `$` (unset) gets a plane fitted through its outer
    // loop when the loop has area; a zero-area loop means the face carries no
    // geometry at all -> returns null and the shell skips it (what OCC's
    // ShapeFix does on import), instead of an ERR-ing surface:null drop later.
    std::shared_ptr<ng::FaceSurfaceN> face(long id) {
        auto c = face_cache_.find(id);
        if (c != face_cache_.end())
            return c->second;
        auto f = std::make_shared<ng::FaceSurfaceN>();
        f->src_id = id; // STEP ADVANCED_FACE / FACE_SURFACE entity id -> per-face clickable region label
        // Per-face colour: AP214 OVER_RIDING_STYLED_ITEM styles target the ADVANCED_FACE #id (this face),
        // so build_colour_map keys colour_map_ by face id for those. Stamp it here; the per-solid lookup
        // in resolve_root (colour_map_[solid id]) remains the base/fallback for un-styled faces.
        if (auto cit = colour_map_.find(id); cit != colour_map_.end()) {
            f->has_color = true;
            f->cr = cit->second.r;
            f->cg = cit->second.g;
            f->cb = cit->second.b;
            f->ca = cit->second.a;
        }
        const Instance *in = inst(id);
        if (in && (in->type == "ADVANCED_FACE" || in->type == "FACE_SURFACE") && in->args.size() >= 4) {
            if (in->args[1].kind == Kind::List)
                for (const Value &b : in->args[1].items)
                    if (b.is_ref())
                        f->bounds.push_back(face_bound(b.i));
            f->same_sense = enum_true(in->args[3]);
            const bool stated = in->args[2].is_ref();
            if (stated) {
                const long on = in->args[2].i;
                f->surface = surface(on);
                if (!turned_surfaces_.empty() && turned_surfaces_.count(on))
                    f->same_sense = !f->same_sense;
                // A surface that can't be read or used stays null, which the consumers count as a dropped face:
                // neither +Z for a direction nor the plane through its outline, flat or not, is that surface.
                if (!f->surface)
                    if (const auto why = unread_surfaces_.find(on); why != unread_surfaces_.end())
                        f->left_out = ng::LeftOutReasons::of(why->second);
            }
            if (!stated && !f->bounds.empty() && f->bounds[0].loop) {
                f->surface = plane_from_loop(*f->bounds[0].loop);
                if (!f->surface) {
                    ++degenerate_faces_skipped_;
                    straight_now_.clear();
                    face_cache_[id] = nullptr;
                    return nullptr;
                }
            }
            if (f->surface)
                for (const auto &[edge, why] : straight_now_)
                    straight_edges_.add(edge, why);
            straight_now_.clear();
        } else if (in && in->type == "ORIENTED_FACE") {
            f = oriented_face(id);
        }
        face_cache_[id] = f;
        return f;
    }

    // ORIENTED_FACE('',*,#face,orientation): that face with its number, looking the other way if .F. Its own colour, if
    // it has one, is the face's here. The schema has none within another, a few are followed all the same.
    std::shared_ptr<ng::FaceSurfaceN> oriented_face(long id) {
        const auto left_out = [&](const char *why) {
            auto f = std::make_shared<ng::FaceSurfaceN>();
            f->src_id = id;
            f->left_out = ng::LeftOutReasons::of(why);
            return f;
        };
        bool turned = false;
        const RGBA *colour = nullptr;
        for (int level = 0; level < MAX_ORIENTED_FACES; ++level) {
            const Instance *in = inst(id);
            if (!in || in->type != "ORIENTED_FACE") {
                std::shared_ptr<ng::FaceSurfaceN> of = in ? face(id) : left_out("face:missing-record");
                if (!of || (!turned && !colour))
                    return of;
                auto f = turned ? turned_face(*of) : std::make_shared<ng::FaceSurfaceN>(*of);
                if (colour) {
                    f->has_color = true;
                    f->cr = colour->r;
                    f->cg = colour->g;
                    f->cb = colour->b;
                    f->ca = colour->a;
                }
                return f;
            }
            if (in->args.size() < 4 || !in->args[2].is_ref())
                return left_out("face:ORIENTED_FACE-incomplete");
            if (const auto c = colour_map_.find(id); c != colour_map_.end() && !colour)
                colour = &c->second;
            turned = turned != !enum_true(in->args[3]);
            id = in->args[2].i;
        }
        return left_out("face:ORIENTED_FACE-in-too-many-others");
    }
    // It is a copy: face_cache_ and other uses of the shell share the face itself.
    static std::shared_ptr<ng::FaceSurfaceN> turned_face(const ng::FaceSurfaceN &of) {
        auto f = std::make_shared<ng::FaceSurfaceN>(of);
        f->same_sense = !f->same_sense;
        for (ng::FaceBoundN &b : f->bounds)
            b.orientation = !b.orientation;
        return f;
    }

    // Append face `id`, looking the other way if `turned`. A loop runs counter-clockwise about the normal of
    // its FACE (the surface's, flipped by same_sense), so a turned face has its sense and every bound the other
    // way.
    void face_into(long id, bool turned, std::vector<std::shared_ptr<ng::FaceSurfaceN>> &out) {
        std::shared_ptr<ng::FaceSurfaceN> f = face(id);
        if (!f)
            return;
        if (turned)
            f = turned_face(*f);
        loops_.turned += ng::turn_seam_bounds(f);
        out.push_back(std::move(f));
    }

    static bool is_oriented_shell(std::string_view type) {
        return type == "ORIENTED_CLOSED_SHELL" || type == "ORIENTED_OPEN_SHELL";
    }
    // CLOSED_SHELL / OPEN_SHELL('',(#face,...)) -> append its faces, turned if `turned`.
    // ORIENTED_CLOSED_SHELL('',*,#base_shell,orient) (BREP_WITH_VOIDS void shells) -> its base shell, whose
    // faces .F. turns: a cavity's shell may look out of the cavity by itself, into the material.
    // ORIENTED_OPEN_SHELL is the same of an open one.
    void shell_into(long id, std::vector<std::shared_ptr<ng::FaceSurfaceN>> &out, bool turned = false) {
        const Instance *in = inst(id);
        if (!in)
            return;
        if (is_oriented_shell(in->type)) {
            const RecordPath::Step on(path_, id);
            if (!on)
                circular(id);
            else if (in->args.size() > 2 && in->args[2].is_ref())
                shell_into(in->args[2].i, out, turned != (in->args.size() > 3 && !enum_true(in->args[3])));
            return;
        }
        if (in->type != "CLOSED_SHELL" && in->type != "OPEN_SHELL") {
            met_.erase(id); // nothing of it is read
            return;
        }
        if (in->args.size() > 1 && in->args[1].kind == Kind::List) {
            if (face_windowed()) {
                // Face window (set_face_window): build only the faces whose running index falls in it.
                std::vector<long> face_ids;
                for (const Value &fr : in->args[1].items)
                    if (fr.is_ref())
                        face_ids.push_back(fr.i);
                for (long fid : face_ids) {
                    const size_t k = face_seen_++, before = out.size();
                    if (k < face_lo_ || k >= face_hi_ || (face_records_ && !face_records_->count(fid)))
                        continue;
                    face_into(fid, turned, out);
                    if (out.size() > before) // not one that can't be read
                        window_records_.push_back(fid);
                }
                return;
            }
            face_seen_ += in->args[1].items.size();
            if (!bound_parse_cache_) {
                // Default (incl. the multi-threaded mesh/glb path): unchanged.
                for (const Value &fr : in->args[1].items)
                    if (fr.is_ref())
                        face_into(fr.i, turned, out);
                return;
            }
            // Single-threaded bounded path (StepNgeomStream): copy the face refs out first (clearing
            // frees `in`), then drop parse_cache_ every 1024 faces so a giant shell's parsed STEP
            // statements don't pile up. Built ng:: geometry + surf/curve/face dedup caches persist.
            std::vector<long> face_ids;
            face_ids.reserve(in->args[1].items.size());
            for (const Value &fr : in->args[1].items)
                if (fr.is_ref())
                    face_ids.push_back(fr.i);
            for (size_t i = 0; i < face_ids.size(); ++i) {
                face_into(face_ids[i], turned, out);
                if ((i & 1023u) == 1023u)
                    parse_cache_.clear();
            }
        }
    }

    // --- presentation colours (STYLED_ITEM -> COLOUR_RGB) ---------------------------------
    static void collect_refs(const std::vector<Value> &args, std::vector<long> &out) {
        for (const Value &v : args) {
            if (v.is_ref())
                out.push_back(v.i);
            else if (v.kind == Kind::List)
                collect_refs(v.items, out);
        }
    }
    static RGBA predefined_colour(std::string_view name, bool &found) {
        std::string n;
        n.reserve(name.size());
        for (char c : name)
            n.push_back((char) std::tolower((unsigned char) c));
        found = true;
        if (n == "red")
            return {1, 0, 0, 1};
        if (n == "green")
            return {0, 1, 0, 1};
        if (n == "blue")
            return {0, 0, 1, 1};
        if (n == "yellow")
            return {1, 1, 0, 1};
        if (n == "magenta")
            return {1, 0, 1, 1};
        if (n == "cyan")
            return {0, 1, 1, 1};
        if (n == "black")
            return {0, 0, 0, 1};
        if (n == "white")
            return {1, 1, 1, 1};
        found = false;
        return {0.5f, 0.5f, 0.5f, 1};
    }

    // BFS an entity's style reference tree for the first COLOUR_RGB / pre-defined colour and the
    // first SURFACE_STYLE_TRANSPARENT (alpha = 1 - transparency). `lines`: also in the styles of curves and points,
    // whose colours are those of edges and are nearer to the top than a surface's.
    bool find_colour(long ref_id, bool lines, RGBA &out) {
        std::deque<std::pair<long, int>> q;
        q.push_back({ref_id, 0});
        std::unordered_set<long> seen;
        bool have_rgb = false, have_t = false;
        float r = 0, g = 0, b = 0, transp = 0;
        while (!q.empty()) {
            auto [rid, d] = q.front();
            q.pop_front();
            if (d > 12 || seen.count(rid))
                continue;
            seen.insert(rid);
            const Instance *rec = inst(rid);
            if (!rec || rec->complex)
                continue;
            std::string_view t = rec->type;
            if (!lines && (t == "CURVE_STYLE" || t == "POINT_STYLE"))
                continue;
            if (t == "COLOUR_RGB" && !have_rgb && rec->args.size() >= 4) {
                r = (float) rec->args[1].as_double();
                g = (float) rec->args[2].as_double();
                b = (float) rec->args[3].as_double();
                have_rgb = true;
            } else if ((t == "DRAUGHTING_PRE_DEFINED_COLOUR" || t == "PRE_DEFINED_COLOUR") && !have_rgb) {
                if (!rec->args.empty() && rec->args[0].kind == Kind::Str) {
                    bool ok = false;
                    RGBA c = predefined_colour(rec->args[0].s, ok);
                    if (ok) {
                        r = c.r;
                        g = c.g;
                        b = c.b;
                        have_rgb = true;
                    }
                }
            } else if (t == "SURFACE_STYLE_TRANSPARENT" && !have_t) {
                for (const Value &v : rec->args)
                    if (v.kind == Kind::Real || v.kind == Kind::Int) {
                        transp = (float) v.as_double();
                        have_t = true;
                        break;
                    }
            } else {
                std::vector<long> refs;
                collect_refs(rec->args, refs);
                for (long c : refs)
                    q.push_back({c, d + 1});
            }
            if (have_rgb && have_t)
                break;
        }
        if (!have_rgb)
            return false;
        out = {r, g, b, have_t ? std::clamp(1.0f - transp, 0.0f, 1.0f) : 1.0f};
        return true;
    }

    // STYLED_ITEM('',(styles),#item) -> colour_map_[item id]. Search only the style refs.
    void build_colour_map(const std::vector<long> &styled) {
        for (long id : styled) {
            const Instance *in = inst(id);
            if (!in || in->complex || in->args.size() < 3)
                continue;
            const Value &item = in->args[2];
            if (!item.is_ref() || colour_map_.count(item.i))
                continue;
            std::vector<long> style_refs;
            if (in->args[1].kind == Kind::List)
                collect_refs(in->args[1].items, style_refs);
            else if (in->args[1].is_ref())
                style_refs.push_back(in->args[1].i);
            RGBA c{};
            auto among = [&](bool lines) {
                return std::any_of(style_refs.begin(), style_refs.end(),
                                   [&](long rid) { return find_colour(rid, lines, c); });
            };
            if (among(false) || among(true))
                colour_map_[item.i] = c;
        }
    }

    // --- length unit -> metres (LENGTH_UNIT / SI_UNIT) ------------------------------------
    // Only the prefixes real CAD length units use (micro..kilo), matching the Python stream reader's
    // _SI_PREFIX_SCALE. The large SI prefixes (MEGA..EXA) are never a genuine CAD base unit — some
    // exporters emit a bogus one (e.g. Storage_Tanks_01.stp declares SI_UNIT(.EXA.,.METRE.), which
    // would blow ~258 m coordinates up to 2.5e20 m -> off-screen "empty scene"), so an unrecognized
    // prefix falls through to 1.0 (treat as metres) exactly like the Python reader does.
    static double si_prefix_factor(std::string_view p) {
        if (p == "KILO")
            return 1e3;
        if (p == "DECI")
            return 1e-1;
        if (p == "CENTI")
            return 1e-2;
        if (p == "MILLI")
            return 1e-3;
        if (p == "MICRO")
            return 1e-6;
        if (p == "NANO")
            return 1e-9;
        return 1.0; // unprefixed / uncommon-or-bogus prefix -> metres (matches the Python reader)
    }
    // SI_UNIT args: (prefix?, .METRE.). Returns the scale to metres, or <0 if not a length unit.
    // A `$` prefix (Kind::Null) is the unprefixed metre.
    static double si_length_scale(const std::vector<Value> &a) {
        std::string_view prefix, unit;
        if (a.size() >= 2 && a[1].kind == Kind::Enum) {
            prefix = a[0].kind == Kind::Enum ? a[0].s : std::string_view{};
            unit = a[1].s;
        } else if (a.size() == 1 && a[0].kind == Kind::Enum) {
            unit = a[0].s;
        }
        if (unit != "METRE" && unit != "METER")
            return -1.0;
        return si_prefix_factor(prefix);
    }

    // (value, unit ref) of a [LENGTH_|PLANE_ANGLE_]MEASURE_WITH_UNIT. The typed value
    // LENGTH_MEASURE(v) parses as a Keyword arg + a List[v] arg (or a bare number), so take the
    // first numeric (or single-element numeric list) arg as the value and the last ref as the unit.
    static bool measure_with_unit(const Instance *mwu, double &value, long &unit_id) {
        if (!mwu)
            return false;
        const std::vector<Value> *args = &mwu->args;
        if (mwu->complex) { // ( LENGTH_MEASURE_WITH_UNIT() MEASURE_WITH_UNIT(v, unit) ) form
            args = sub(mwu, "MEASURE_WITH_UNIT");
            if (!args)
                return false;
        }
        bool have_v = false;
        unit_id = -1;
        for (const Value &x : *args) {
            if (!have_v && (x.kind == Kind::Real || x.kind == Kind::Int)) {
                value = x.as_double();
                have_v = true;
            } else if (!have_v && x.kind == Kind::List && !x.items.empty() &&
                       (x.items[0].kind == Kind::Real || x.items[0].kind == Kind::Int)) {
                value = x.items[0].as_double();
                have_v = true;
            } else if (x.is_ref()) {
                unit_id = x.i;
            }
        }
        return have_v;
    }
    static bool is_length_measure(const Instance *mwu) {
        if (!mwu)
            return false;
        if (mwu->complex)
            return sub(mwu, "LENGTH_MEASURE_WITH_UNIT") != nullptr;
        return mwu->type == "LENGTH_MEASURE_WITH_UNIT" || mwu->type == "MEASURE_WITH_UNIT";
    }

    // Metres per one of the named conversion-based length units — only a fallback for when the
    // unit's LENGTH_MEASURE_WITH_UNIT can't be resolved (the measure is authoritative).
    static double named_length_unit_scale(std::string_view name) {
        std::string n;
        for (char c : name)
            n.push_back((char) std::toupper((unsigned char) c));
        if (n == "MILLIMETRE" || n == "MILLIMETER" || n == "MM")
            return 1e-3;
        if (n == "CENTIMETRE" || n == "CENTIMETER" || n == "CM")
            return 1e-2;
        if (n == "METRE" || n == "METER" || n == "M")
            return 1.0;
        if (n == "INCH" || n == "INCHES" || n == "IN")
            return 0.0254;
        if (n == "FOOT" || n == "FEET" || n == "FT")
            return 0.3048;
        if (n == "YARD")
            return 0.9144;
        if (n == "MILE")
            return 1609.344;
        return -1.0;
    }

    // THE single length-unit resolver: metres per one unit of entity `unit_id`, or <0 if it is not
    // a length unit. Handles
    //   - SI_UNIT(prefix|$, .METRE.)                     (simple, name arg dropped)
    //   - ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(...) )   (complex, any sub-record order)
    //   - ( CONVERSION_BASED_UNIT('INCH', #m) LENGTH_UNIT() NAMED_UNIT(#d) ) (any order):
    //     #m = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(v), #base) -> v * scale(#base), recursively
    //     (the base may itself be SI or conversion-based). Falls back to the unit's name when the
    //     measure can't be resolved.
    // Every place that needs a file/representation length scale routes through here.
    double length_unit_scale(long unit_id, int depth = 0) {
        if (depth > 8) // guard against a malformed self-referencing unit chain
            return -1.0;
        const Instance *in = inst(unit_id);
        if (!in)
            return -1.0;
        if (!in->complex) {
            if (in->type == "SI_UNIT" && !in->args.empty()) {
                std::vector<Value> a(in->args.begin() + 1, in->args.end()); // drop the name
                return si_length_scale(a);
            }
            if (in->type == "CONVERSION_BASED_UNIT")
                return conversion_based_length_scale(in->args, depth);
            return -1.0;
        }
        if (const auto *si = sub(in, "SI_UNIT")) {
            double s = si_length_scale(*si);
            if (s > 0)
                return s;
        }
        if (const auto *cbu = sub(in, "CONVERSION_BASED_UNIT"))
            if (sub(in, "LENGTH_UNIT"))
                return conversion_based_length_scale(*cbu, depth);
        return -1.0;
    }
    // CONVERSION_BASED_UNIT(name, conversion_factor) args -> metres per unit, or <0.
    double conversion_based_length_scale(const std::vector<Value> &cbu, int depth) {
        std::string_view name;
        for (const Value &a : cbu) {
            if (a.kind == Kind::Str && name.empty())
                name = a.s;
            if (!a.is_ref())
                continue;
            const Instance *mwu = inst(a.i);
            double v = 0.0;
            long base = -1;
            if (!is_length_measure(mwu) || !measure_with_unit(mwu, v, base) || !(v > 0))
                continue;
            double bs = base >= 0 ? length_unit_scale(base, depth + 1) : -1.0;
            if (bs > 0)
                return v * bs;
        }
        return named_length_unit_scale(name);
    }

    // The file's global length unit -> metres (default 1.0). Preferred source: the
    // GLOBAL_UNIT_ASSIGNED_CONTEXT of the shape representations (lowest rep id that declares a
    // length unit) — i.e. the unit the geometry is actually expressed in, not merely some unit
    // record (an inch file also carries the SI millimetre its conversion factor is based on, and
    // files may carry several contexts). Mixed-unit files are then corrected per representation by
    // rep_factor. Falls back to the lowest-id length unit that is not just the base of a
    // conversion-based unit, then to any length unit.
    double detect_unit_scale(const std::vector<long> &units, const std::vector<long> &reps) {
        std::vector<long> sorted_reps(reps);
        std::sort(sorted_reps.begin(), sorted_reps.end());
        for (long rid : sorted_reps) {
            double s = representation_length_scale(rid);
            if (s > 0)
                return s;
        }
        // No representation context resolved: pick among the unit records. Exclude units that are
        // only the base of a conversion-based unit's measure (the inch file's SI millimetre).
        std::unordered_set<long> bases;
        for (long id : units) {
            const Instance *in = inst(id);
            const std::vector<Value> *cbu =
                !in ? nullptr
                    : (in->complex ? sub(in, "CONVERSION_BASED_UNIT")
                                   : (in->type == "CONVERSION_BASED_UNIT" ? &in->args : nullptr));
            if (!cbu)
                continue;
            for (const Value &a : *cbu) {
                double v = 0.0;
                long base = -1;
                if (a.is_ref() && measure_with_unit(inst(a.i), v, base) && base >= 0)
                    bases.insert(base);
            }
        }
        long best_id = 0, base_best_id = 0;
        double best = -1.0, base_best = -1.0;
        for (long id : units) {
            double s = length_unit_scale(id);
            if (s <= 0)
                continue;
            if (bases.count(id)) {
                if (base_best < 0 || id < base_best_id) {
                    base_best_id = id;
                    base_best = s;
                }
            } else if (best < 0 || id < best_id) {
                best_id = id;
                best = s;
            }
        }
        if (best > 0)
            return best;
        return base_best > 0 ? base_best : 1.0;
    }

    // Radians per the model's plane-angle unit. Default 1.0 (SI RADIAN — the common case). A
    // CONVERSION_BASED_UNIT for PLANE_ANGLE (e.g. 'DEGREE') returns its conversion factor to radians
    // (~0.01745). Without this, an angle value read from the file (a cone's semi-angle) is treated as
    // radians: a 45-degree cone becomes a 45-radian cone (nonsense), its faces tessellate to zero
    // triangles and are silently dropped.
    double detect_angle_scale(const std::vector<long> &units) {
        for (long id : units) {
            const Instance *in = inst(id);
            if (!in || !in->complex)
                continue;
            const auto *cbu = sub(in, "CONVERSION_BASED_UNIT");
            if (!cbu || !sub(in, "PLANE_ANGLE_UNIT"))
                continue;
            // CONVERSION_BASED_UNIT(name, factor_ref); factor_ref ->
            // PLANE_ANGLE_MEASURE_WITH_UNIT(PLANE_ANGLE_MEASURE(v), base) — v is radians per this unit.
            for (const Value &a : *cbu) {
                if (!a.is_ref())
                    continue;
                const Instance *mwu = inst(a.i);
                if (!mwu || mwu->complex || mwu->type != "PLANE_ANGLE_MEASURE_WITH_UNIT")
                    continue;
                double v = 0.0;
                long base = -1;
                if (measure_with_unit(mwu, v, base) && v > 1e-12)
                    return v;
            }
        }
        return 1.0;
    }

    // Length-unit scale (to metres) of a representation's OWN context (its
    // GLOBAL_UNIT_ASSIGNED_CONTEXT unit list), or -1 if it declares no length unit. Mixed
    // mm/cm/metre files assign units per representation — mirrors the Python
    // _representation_length_scale.
    double representation_length_scale(long rep_id) {
        const Instance *rep = inst(rep_id);
        if (!rep || rep->complex || rep->args.empty())
            return -1.0;
        long ctx_id = -1; // the context is the last ref arg (after the items list)
        for (auto it = rep->args.rbegin(); it != rep->args.rend(); ++it)
            if (it->is_ref()) {
                ctx_id = it->i;
                break;
            }
        if (ctx_id < 0)
            return -1.0;
        const Instance *ctx = inst(ctx_id);
        if (!ctx)
            return -1.0;
        const std::vector<Value> *gua = ctx->complex
                                            ? sub(ctx, "GLOBAL_UNIT_ASSIGNED_CONTEXT")
                                            : (ctx->type == "GLOBAL_UNIT_ASSIGNED_CONTEXT" ? &ctx->args : nullptr);
        if (!gua || gua->empty() || (*gua)[0].kind != Kind::List)
            return -1.0;
        for (const Value &u : (*gua)[0].items) {
            if (!u.is_ref())
                continue;
            double s = length_unit_scale(u.i);
            if (s > 0)
                return s;
        }
        return -1.0;
    }

    // rep_id -> its length unit relative to the global unit (rep_scale / global_scale). 1.0 when the
    // rep is in the global unit (the common case). A metre-context fastener in an mm file gives 1000.
    std::unordered_map<long, double> rep_factor_cache_;
    double rep_factor(long rep_id) {
        if (rep_id < 0)
            return 1.0;
        auto it = rep_factor_cache_.find(rep_id);
        if (it != rep_factor_cache_.end())
            return it->second;
        double s = representation_length_scale(rep_id);
        double f = (s > 0 && std::abs(unit_scale_) > 1e-300) ? (s / unit_scale_) : 1.0;
        rep_factor_cache_[rep_id] = f;
        return f;
    }

    // --- assembly transforms (CDSR / SRR / MAPPED_ITEM placement graph) -------------------
    Mat4 placement_mat4(long id) {
        return mat4::from_frame(placement(id));
    }

    std::pair<long, std::string> path_level(long rep_id) {
        auto it = name_of_rep_.find(rep_id);
        return {rep_id, it != name_of_rep_.end() ? it->second : ("asm_" + std::to_string(rep_id))};
    }

    // rep id -> product name, via SHAPE_DEFINITION_REPRESENTATION -> PRODUCT_DEFINITION_SHAPE ->
    // PRODUCT_DEFINITION -> ..._FORMATION -> PRODUCT. Mirrors the Python _build_product_name_map.
    void build_product_name_map(const std::vector<long> &sdr) {
        for (long id : sdr) {
            const Instance *in = inst(id);
            if (!in || in->complex || in->args.size() < 2)
                continue;
            if (!in->args[0].is_ref() || !in->args[1].is_ref() || name_of_rep_.count(in->args[1].i))
                continue;
            const long rep = in->args[1].i;
            const Instance *pds = inst(in->args[0].i); // PRODUCT_DEFINITION_SHAPE(name, desc, #pd)
            if (keep_structure_ && pds && pds->args.size() > 2 && pds->args[2].is_ref())
                definition_of_rep_.emplace(rep, pds->args[2].i);
            const Instance *pd =
                (pds && pds->args.size() > 2 && pds->args[2].is_ref()) ? inst(pds->args[2].i) : nullptr;
            const Instance *pdf = (pd && pd->args.size() > 2 && pd->args[2].is_ref()) ? inst(pd->args[2].i) : nullptr;
            const Instance *prod =
                (pdf && pdf->args.size() > 2 && pdf->args[2].is_ref()) ? inst(pdf->args[2].i) : nullptr;
            if (prod && prod->args.size() >= 2)
                for (int k : {1, 0}) // PRODUCT(id, name, ...): prefer name, fall back to id
                    if (prod->args[k].kind == Kind::Str) {
                        std::string nm = spf::read_text(prod->args[k].s);
                        // Match the Python path's cand.strip(): trim surrounding whitespace and skip
                        // whitespace-only candidates, so product names compare 1:1 (e.g. "M10 x 20").
                        const char *ws = " \t\n\r\f\v";
                        size_t a = nm.find_first_not_of(ws), b = nm.find_last_not_of(ws);
                        if (a == std::string::npos)
                            continue;
                        name_of_rep_[rep] = nm.substr(a, b - a + 1);
                        break;
                    }
        }
    }

    // The type of a record, as a reason names it.
    std::string kind_of(long id) {
        const Instance *in = inst(id);
        if (!in)
            return "missing-record";
        if (!in->complex)
            return in->type.empty() ? "unknown-record" : std::string(in->type);
        for (const auto &[name, args] : in->subs) // what names it best, else its first part
            if (name.substr(0, 14) == "CARTESIAN_TRAN" || name == "REPRESENTATION_RELATIONSHIP")
                return std::string(name);
        return in->subs.empty() ? "unknown-record" : std::string(in->subs.front().first);
    }

    // An AXIS2_PLACEMENT_3D in the file's unit; none for any other record, or one without a location.
    std::optional<Mat4> axes_matrix(long id, long rep) {
        const Instance *in = inst(id);
        if (!in || in->complex || in->type != "AXIS2_PLACEMENT_3D" || in->args.size() < 2 || !in->args[1].is_ref())
            return std::nullopt;
        const Instance *at = inst(in->args[1].i);
        if (!at || at->args.size() < 2 || at->args[1].kind != Kind::List || at->args[1].items.empty())
            return std::nullopt;
        // Placement translations are authored in their own rep's unit; bring each into the global
        // unit frame before composing so a mixed-unit child/parent pair maps consistently (R is
        // orthonormal, so rigid_inverse stays valid after only the translation is scaled).
        Mat4 m = placement_mat4(id);
        const double f = rep_factor(rep);
        m[12] *= f;
        m[13] *= f;
        m[14] *= f;
        return m;
    }

    static bool is_operator(const Instance *in) {
        return in && (in->complex ? sub(in, "CARTESIAN_TRANSFORMATION_OPERATOR_3D") != nullptr
                                  : in->type == "CARTESIAN_TRANSFORMATION_OPERATOR_3D");
    }
    // CARTESIAN_TRANSFORMATION_OPERATOR_3D(names, axis1, axis2, origin, scale, axis3), the names being one or three
    // texts, or a complex record of the same; its origin in the unit of `rep`. None for one that flattens or lacks
    // something. One with a scale for each axis is another type, which isn't read.
    std::optional<Mat4> operator_matrix(long id, long rep) {
        const Instance *in = inst(id);
        if (!is_operator(in))
            return std::nullopt;
        std::array<const Value *, 5> arg{}; // axis1, axis2, origin, scale, axis3
        if (in->complex) {
            const auto *base = sub(in, "CARTESIAN_TRANSFORMATION_OPERATOR");
            const auto *own = sub(in, "CARTESIAN_TRANSFORMATION_OPERATOR_3D");
            const bool other = std::any_of(in->subs.begin(), in->subs.end(), [](const auto &s) {
                return s.first.size() > 36 && s.first.substr(0, 36) == "CARTESIAN_TRANSFORMATION_OPERATOR_3D";
            });
            if (!base || base->size() != 4 || own->size() != 1 || other)
                return std::nullopt;
            arg = {&(*base)[0], &(*base)[1], &(*base)[2], &(*base)[3], &(*own)[0]};
        } else {
            if (in->args.size() < 6 || in->args.size() > 8)
                return std::nullopt;
            for (size_t k = 0; k < 5; ++k)
                arg[k] = &in->args[in->args.size() - 5 + k];
        }
        const auto numbers = [&](const Value &v, std::string_view type) {
            const Instance *at = v.is_ref() ? inst(v.i) : nullptr;
            return at && at->type == type && at->args.size() > 1 && at->args[1].kind == Kind::List &&
                   !at->args[1].items.empty();
        };
        std::array<ng::Vec3, 3> given;
        std::array<const ng::Vec3 *, 3> axis{};
        for (size_t k = 0; k < 3; ++k) {
            const Value &v = *arg[k == 2 ? 4 : k];
            if (v.kind == Kind::Null || v.kind == Kind::Star)
                continue;
            if (!numbers(v, "DIRECTION"))
                return std::nullopt;
            given[k] = point(v.i);
            axis[k] = &given[k];
        }
        const Value &s = *arg[3];
        const bool stated = s.kind == Kind::Real || s.kind == Kind::Int;
        const double scale = stated ? s.as_double() : 1.0;
        if (!numbers(*arg[2], "CARTESIAN_POINT") || !(scale > 0) || !std::isfinite(scale) ||
            !(stated || s.kind == Kind::Null || s.kind == Kind::Star))
            return std::nullopt;
        const auto whole = [](const std::array<ng::Vec3, 3> &a) {
            return a[0].norm() > 0.5 && a[1].norm() > 0.5 && a[2].norm() > 0.5;
        };
        std::array<ng::Vec3, 3> axes = operator_axes(axis[0], axis[1], axis[2], false);
        if (!whole(axes) && axis[0] && axis[1] && !axis[2]) {
            // the default third axis lies in the plane of the two that are given, so that isn't what is meant
            given[2] = given[0].cross(given[1]);
            axes = operator_axes(axis[0], axis[1], &given[2], false);
        }
        if (!whole(axes))
            return std::nullopt;
        const ng::Vec3 o = point(arg[2]->i) * rep_factor(rep);
        Mat4 m = mat4::ident();
        for (size_t k = 0; k < 3; ++k) {
            m[k * 4] = axes[k].x * scale;
            m[k * 4 + 1] = axes[k].y * scale;
            m[k * 4 + 2] = axes[k].z * scale;
        }
        m[12] = o.x;
        m[13] = o.y;
        m[14] = o.z;
        return m;
    }

    // From the part's coordinates to the assembly's, both in the file's unit; none, with the record that can't be read
    // in `wrong`.
    std::optional<Mat4> link_matrix(const LinkPlacement &l, long *wrong = nullptr) {
        const auto fail = [&](long id) {
            if (wrong)
                *wrong = id;
            return std::optional<Mat4>();
        };
        if (!l.in_assembly && !l.in_part)
            return mat4::ident();
        const std::optional<Mat4> part = l.in_part ? axes_matrix(l.in_part, l.part) : mat4::ident();
        if (!part)
            return fail(l.in_part);
        const bool by_operator = (l.mapped || !l.in_part) && is_operator(inst(l.in_assembly));
        const std::optional<Mat4> to =
            by_operator ? operator_matrix(l.in_assembly, l.assembly) : axes_matrix(l.in_assembly, l.assembly);
        if (!to)
            return fail(l.in_assembly);
        if (l.mapped) // the origin of the map comes to lie on the target
            return mat4::mul(*to, mat4::rigid_inverse(*part));
        if (by_operator)
            return l.backwards ? mat4::similar_inverse(*to) : *to;
        return mat4::mul(mat4::rigid_inverse(*part), *to); // T = inv(M(part's)) * M(assembly's)
    }

    // More places of one solid than this aren't followed, nor parts that are deeper in others: a few parts that each
    // have the next one twice make billions of them. places_of() calls itself for each level, which takes 0.6 KiB of
    // stack, or 0.8 without optimisation: DEEPEST has to fit into the 512 KiB that a thread may have.
    static constexpr size_t MOST_PLACES = 1'000'000, MOST_PLACES_OF_ALL = 10'000'000, DEEPEST = 400;
    static constexpr size_t MOST_BESIDE_CIRCLES = 100'000;

    struct Place {
        Mat4 matrix;
        Path path;       // root-first; this rep's level comes after the parent's
        bool counts;     // see uses_of(): not for one more place of the product that the solid is mapped into
        long colour = 0; // the innermost MAPPED_ITEM with one, 0 if there is none
    };
    struct Walk {
        std::unordered_set<long> on_path;
        std::map<std::string, long> lost; // by reason
        size_t steps = 0;
        bool mapped = false;
        int maps_above = 0;
        std::string stopped; // why nothing of it counts
    };
    // For stderr: some of the records that stand in the way, by reason.
    std::map<std::string, std::vector<long>> lost_records_;
    void lose(Walk &w, const std::string &reason, long record) {
        ++w.lost[reason];
        name_lost(reason, record);
    }
    void name_lost(const std::string &reason, long record) {
        std::vector<long> &named = lost_records_[reason];
        if (named.size() < 6 && std::find(named.begin(), named.end(), record) == named.end())
            named.push_back(record);
    }

    std::optional<Mat4> edge_matrix(Edge &e) {
        std::optional<Mat4> m;
        if (e.state != Edge::Lost)
            m = link_matrix(e.at, &e.wrong);
        e.state = m ? Edge::Good : Edge::Lost;
        return m;
    }

    std::vector<Place> at_root(long rep_id) {
        std::vector<Place> out;
        out.push_back({mat4::ident(), Path{path_level(rep_id)}, true});
        return out;
    }
    std::set<long> closing_; // the records by which products are in each other

    // All places reaching `rep_id` (which is the part of edges): each edge maps this rep's coords to its parent;
    // recurse to a root rep (no out-edges).
    std::vector<Place> places_of(long rep_id, Walk &w) {
        auto it = edges_.find(rep_id);
        if (it == edges_.end() || it->second.empty())
            return at_root(rep_id);
        std::vector<Place> out;
        if (w.on_path.size() >= DEEPEST)
            w.stopped = "not-placed:nested-too-deep";
        w.on_path.insert(rep_id);
        bool counted = false;
        for (Edge &e : it->second) {
            if (!w.stopped.empty())
                break;
            if (circles_ && ++w.steps > MOST_BESIDE_CIRCLES) { // most_places() doesn't tell then
                w.stopped = "not-placed:too-many-places";
                break;
            }
            e.used = true;
            w.mapped = w.mapped || e.at.mapped;
            const std::optional<Mat4> t_edge = edge_matrix(e);
            if (!t_edge) {
                lose(w, "not-placed:" + kind_of(e.wrong), e.wrong);
                continue;
            }
            const bool closes = w.on_path.count(e.rep_2) > 0;
            if (closes && (e.at.mapped || w.maps_above)) {
                lose(w, "circular-reference:" + kind_of(e.from), e.from);
                continue;
            }
            if (closes) // products in each other: the solid stays, and stands in the outermost one
                closing_.insert(e.from);
            const bool level = !e.at.mapped || name_of_rep_.count(rep_id); // of a map: only if it is a product
            const long colour = e.at.mapped && colour_map_.count(e.from) ? e.from : 0;
            w.maps_above += e.at.mapped;
            std::vector<Place> above = closes ? at_root(e.rep_2) : places_of(e.rep_2, w);
            w.maps_above -= e.at.mapped;
            for (Place &p : above) {
                if (level)
                    p.path.push_back(path_level(rep_id));
                p.matrix = mat4::mul(p.matrix, *t_edge);
                p.colour = colour ? colour : p.colour;
                if (!e.at.mapped) {
                    p.counts = !counted;
                    counted = true;
                }
                out.push_back(std::move(p));
            }
        }
        w.on_path.erase(rep_id);
        return out;
    }

    // How many places a rep has at most, before any memory is taken for them; without an answer where one is in itself.
    // It keeps to a list instead of calling itself, as nobody knows yet how deep they are.
    std::unordered_map<long, size_t> most_places_;
    bool circles_ = false;
    size_t most_places(long rep_id) {
        if (const auto it = edges_.find(rep_id); it == edges_.end() || it->second.empty())
            return 1;
        constexpr size_t OPEN = static_cast<size_t>(-1);
        std::vector<std::pair<long, size_t>> stack; // rep, its next edge
        const auto known = [&](long rep) {
            if (const auto it = edges_.find(rep); it == edges_.end() || it->second.empty())
                return true;
            const auto [it, fresh] = most_places_.try_emplace(rep, OPEN);
            if (fresh)
                stack.push_back({rep, 0});
            else if (it->second == OPEN)
                circles_ = true;
            return !fresh;
        };
        known(rep_id);
        while (!stack.empty()) {
            const auto [rep, k] = stack.back();
            const std::vector<Edge> &edges = edges_.at(rep);
            if (k < edges.size()) {
                ++stack.back().second;
                known(edges[k].rep_2);
                continue;
            }
            size_t n = 0;
            for (const Edge &e : edges) {
                const auto it = most_places_.find(e.rep_2);
                n += it == most_places_.end() ? 1 : it->second == OPEN ? 0 : it->second;
                n = std::min(n, MOST_PLACES + 1);
            }
            most_places_[rep] = n;
            stack.pop_back();
        }
        return most_places_.at(rep_id);
    }

    // The edges above a rep whose places aren't worked out: their solids are counted, so they aren't once more.
    void use_all_above(long rep_id) {
        std::vector<long> open{rep_id};
        while (!open.empty()) {
            const long rep = open.back();
            open.pop_back();
            const auto it = edges_.find(rep);
            if (!used_above_.insert(rep).second || it == edges_.end())
                continue;
            for (Edge &e : it->second) {
                e.used = true;
                open.push_back(e.rep_2);
            }
        }
    }
    std::unordered_set<long> used_above_;

    // What a CONTEXT_DEPENDENT_SHAPE_REPRESENTATION, or a MAPPED_ITEM, needs to know of the representations.
    struct RepFacts {
        std::vector<std::pair<long, long>> shape_of;              // rep, PRODUCT_DEFINITION; sorted
        std::unordered_map<long, long> place_of;                  // geometry rep -> the rep of its product
        std::unordered_map<long, std::unordered_set<long>> items; // of those with a long list
        std::vector<long> read_once;                              // the records of an occurrence, to forget after it
    };
    bool is_shape_of(const RepFacts &f, long rep, long pd) const {
        const auto has = [&](long r) {
            return std::binary_search(f.shape_of.begin(), f.shape_of.end(), std::make_pair(r, pd));
        };
        const auto beside = f.place_of.find(rep);
        return pd && (has(rep) || (beside != f.place_of.end() && has(beside->second)));
    }
    bool lists_item(RepFacts &f, long rep, long item) {
        const Instance *in = inst(rep);
        const std::vector<Value> *args = !in ? nullptr : in->complex ? sub(in, "REPRESENTATION") : &in->args;
        if (!args || args->size() < 2)
            return false;
        const std::vector<Value> &items = (*args)[1].items;
        if (items.size() <= 32)
            return std::any_of(items.begin(), items.end(), [&](const Value &v) { return v.is_ref() && v.i == item; });
        const auto [it, fresh] = f.items.try_emplace(rep);
        if (fresh)
            for (const Value &v : items)
                if (v.is_ref())
                    it->second.insert(v.i);
        return it->second.count(item) > 0;
    }

    // CDSR(#relation, #pds): puts rep_1 of the relation into rep_2, or the other way round if the two are the shapes of
    // the products of its occurrence that way. `same_place`: those by a plain relation, without a transformation.
    void read_occurrence(long id, RepFacts &f, std::vector<std::pair<long, Edge>> &same_place) {
        const Instance *in = inst(id);
        if (!in || in->complex || in->args.empty())
            return;
        long nauo = 0, assembly_pd = 0, part_pd = 0;
        // PRODUCT_DEFINITION_SHAPE(name, desc, #nauo) -> NAUO(id, name, desc, #relating_pd, #related_pd, ref)
        const Instance *of = in->args.size() > 1 && in->args[1].is_ref() ? inst(in->args[1].i) : nullptr;
        if (of && !of->complex && of->args.size() > 2 && of->args[2].is_ref())
            if (const Instance *use = inst(of->args[2].i); use && !use->complex && use->args.size() > 4) {
                nauo = use->type == "NEXT_ASSEMBLY_USAGE_OCCURRENCE" ? of->args[2].i : 0;
                assembly_pd = use->args[3].is_ref() ? use->args[3].i : 0;
                part_pd = use->args[4].is_ref() ? use->args[4].i : 0;
            }
        const long relation = in->args[0].is_ref() ? in->args[0].i : 0;
        f.read_once = {id, of ? in->args[1].i : 0, relation};
        const Instance *rr = relation ? inst(relation) : nullptr;
        const std::vector<Value> *rel = !rr                  ? nullptr
                                        : rr->complex        ? sub(rr, "REPRESENTATION_RELATIONSHIP")
                                        : relates_shapes(rr) ? &rr->args
                                                             : nullptr;
        std::vector<long> refs; // rep_1, rep_2 = first two refs of REPRESENTATION_RELATIONSHIP
        for (size_t k = 0; rel && k < rel->size(); ++k)
            if ((*rel)[k].is_ref())
                refs.push_back((*rel)[k].i);
        if (!rr || refs.size() < 2) { // the part is known by its product alone
            const auto shape = std::find_if(f.shape_of.begin(), f.shape_of.end(),
                                            [&](const auto &s) { return part_pd && s.second == part_pd; });
            Edge e{0, {}, id, nauo, relation ? relation : id, Edge::Lost};
            if (shape != f.shape_of.end())
                edges_[shape->first].push_back(e);
            else
                name_lost("not-placed:" + kind_of(e.wrong), e.wrong);
            return;
        }
        long part = refs[0], assembly = refs[1];
        const bool turned = (is_shape_of(f, assembly, part_pd) || is_shape_of(f, part, assembly_pd)) &&
                            !is_shape_of(f, part, part_pd) && !is_shape_of(f, assembly, assembly_pd);
        if (turned)
            std::swap(part, assembly);
        Edge e{assembly, {0, 0, part, assembly}, id, nauo};
        const std::vector<Value> *rrt =
            rr->complex ? sub(rr, "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION") : nullptr;
        if (!rrt) {
            if (rr->complex)
                edges_[part].push_back(e);
            else
                same_place.push_back({part, e});
            return;
        }
        long by = 0;
        for (const Value &v : *rrt)
            if (v.is_ref()) {
                by = v.i;
                break;
            }
        const Instance *idt = by ? inst(by) : nullptr;
        f.read_once.push_back(by);
        if (is_operator(idt)) {
            e.at.in_assembly = by;
            e.at.backwards = turned;
            if (turned) // its origin is one of the part's coordinates
                std::swap(e.at.part, e.at.assembly);
            has_operator_ = true;
        } else if (!idt || idt->complex || idt->type != "ITEM_DEFINED_TRANSFORMATION" || idt->args.size() < 4 ||
                   !idt->args[2].is_ref() || !idt->args[3].is_ref()) {
            e.wrong = by ? by : relation;
            e.state = Edge::Lost;
        } else {
            long own = idt->args[2].i, other = idt->args[3].i; // as rep_1 and rep_2
            if (turned)
                std::swap(own, other);
            // Each belongs to the representation that lists it. Not told apart where one is in both or in none.
            if (lists_item(f, part, other) && lists_item(f, assembly, own) &&
                !(lists_item(f, part, own) && lists_item(f, assembly, other)))
                std::swap(own, other);
            e.at.in_part = own;
            e.at.in_assembly = other;
        }
        edges_[part].push_back(e);
    }
    static bool relates_shapes(const Instance *in) {
        return in->type == "SHAPE_REPRESENTATION_RELATIONSHIP" || in->type == "REPRESENTATION_RELATIONSHIP";
    }

    // Parts placed by a relation without a transformation have the coordinates of the assembly. One such relation of a
    // geometry rep is followed as if the assembly's rep were that of its product, which is the same place.
    void add_same_place(RepFacts &f, const std::vector<std::pair<long, Edge>> &same_place) {
        std::unordered_map<long, int> uses;
        for (const auto &[part, e] : same_place)
            ++uses[part];
        for (const auto &[part, e] : same_place) {
            const auto beside = f.place_of.find(part);
            const bool followed = beside != f.place_of.end() && beside->second == e.rep_2;
            if (followed && uses[part] == 1 && !edges_.count(part))
                continue;
            if (followed)
                f.place_of.erase(beside);
            if (const auto of = f.place_of.find(e.rep_2); of != f.place_of.end() && of->second == part)
                f.place_of.erase(of);
            edges_[part].push_back(e);
        }
    }

    // A product with a rep of its own and one more for the geometry can be named by either. The solids are looked up by
    // the first.
    void join_beside(const RepFacts &f) {
        for (const auto &[geometry, rep] : f.place_of) {
            const auto named = edges_.find(geometry);
            if (named == edges_.end() || geometry == rep)
                continue;
            std::vector<Edge> moved = std::move(named->second);
            edges_.erase(named);
            std::vector<Edge> &own = edges_[rep];
            std::unordered_set<long> there;
            for (const Edge &e : own)
                there.insert(e.nauo);
            for (const Edge &e : moved)
                if (!e.nauo || !there.count(e.nauo))
                    own.push_back(e);
            if (own.empty())
                edges_.erase(rep);
        }
        if (f.place_of.empty())
            return;
        for (auto &[rep, edges] : edges_)
            for (Edge &e : edges)
                if (!edges_.count(e.rep_2))
                    if (const auto it = f.place_of.find(e.rep_2);
                        it != f.place_of.end() && it->second != rep && edges_.count(it->second))
                        e.rep_2 = it->second;
    }

    // The MAPPED_ITEMs that shape representations list, with the representation.
    std::vector<std::pair<long, long>> listed_mapped_items(const TypeLists &tl) {
        const std::unordered_set<long> mapped(tl.mapped.begin(), tl.mapped.end());
        std::unordered_set<long> found;
        std::vector<std::pair<long, long>> out;
        const auto look = [&](long rep) {
            const Instance *in = inst(rep);
            const std::vector<Value> *args = !in ? nullptr : in->complex ? sub(in, "REPRESENTATION") : &in->args;
            if (args && args->size() > 1)
                for (const Value &v : (*args)[1].items)
                    if (v.is_ref() && mapped.count(v.i)) {
                        out.push_back({v.i, rep});
                        found.insert(v.i);
                    }
        };
        for (const long rep : tl.absr)
            look(rep);
        if (idx_ && idx_->has_types() && found.size() < mapped.size()) { // the less common types of them
            constexpr std::string_view SHAPE = "SHAPE_REPRESENTATION";
            std::vector<char> wanted;
            wanted.reserve(idx_->type_names.size());
            for (const std::string &t : idx_->type_names)
                wanted.push_back(t.find(SHAPE) != t.npos && t.find("RELATIONSHIP") == t.npos &&
                                 t.find("DEFINITION") == t.npos && t.substr(0, 17) != "CONTEXT_DEPENDENT");
            const std::unordered_set<long> seen(tl.absr.begin(), tl.absr.end());
            for (size_t i = 0; i < idx_->ids.size(); ++i)
                if (wanted[idx_->types[i]] && !seen.count(idx_->ids[i]))
                    look(idx_->ids[i]);
        }
        for (const long id : tl.mapped)
            if (!found.count(id))
                unlisted_mapped_.push_back(id);
        return out;
    }
    std::vector<long> unlisted_mapped_; // place nothing: those of a drawing, among others

    // MAPPED_ITEM(name, #map, #target) in a representation, REPRESENTATION_MAP(#origin, #mapped_representation): puts
    // the mapped one into the other.
    void add_mapped_items(const TypeLists &tl, const RepFacts &f) {
        const auto of_product = [&](long rep) {
            const auto it = f.place_of.find(rep);
            return it == f.place_of.end() ? rep : it->second;
        };
        std::unordered_map<long, std::vector<Edge>> added;
        std::vector<long> parts; // in the file's order
        const std::vector<std::pair<long, long>> listed = listed_mapped_items(tl);
        for (const auto &[id, rep] : listed) {
            const Instance *in = inst(id);
            const long map_id = in && in->args.size() > 2 && in->args[1].is_ref() ? in->args[1].i : 0;
            const Instance *map = map_id ? inst(map_id) : nullptr;
            if (!map || map->complex || map->args.size() < 2 || !map->args[1].is_ref()) {
                name_lost("not-placed:MAPPED_ITEM", id);
                continue;
            }
            const long mapped = map->args[1].i;
            Edge e{of_product(rep), {0, 0, mapped, rep, false, true}, id};
            if (in->args[2].is_ref() && map->args[0].is_ref()) {
                e.at.in_part = map->args[0].i;
                e.at.in_assembly = in->args[2].i;
                has_operator_ = has_operator_ || is_operator(inst(e.at.in_assembly));
            } else {
                e.wrong = in->args[2].is_ref() ? map_id : id;
                e.state = Edge::Lost;
            }
            std::vector<Edge> &of_part = added[of_product(mapped)];
            if (of_part.empty())
                parts.push_back(of_product(mapped));
            of_part.push_back(e);
        }
        for (const long part : parts) {
            std::vector<Edge> &edges = edges_[part];
            // The same occurrence in both ways counts once.
            std::map<std::pair<long, std::array<long long, 16>>, long> placed;
            const auto key = [](const Edge &e, const Mat4 &m) {
                std::array<long long, 16> k{};
                for (size_t i = 0; i < k.size(); ++i)
                    k[i] = std::llround(std::clamp(m[i], -1e12, 1e12) * 1e6);
                return std::make_pair(e.rep_2, k);
            };
            for (Edge &e : edges)
                if (const std::optional<Mat4> m = edge_matrix(e))
                    ++placed[key(e, *m)];
            for (Edge &e : added[part]) {
                if (const std::optional<Mat4> m = placed.empty() ? std::nullopt : edge_matrix(e))
                    if (const auto it = placed.find(key(e, *m)); it != placed.end() && it->second > 0) {
                        --it->second;
                        placing_.insert(e.from);
                        continue;
                    }
                edges.push_back(e);
            }
        }
    }
    // Give the mapped items that put one product into another the occurrences of these that nothing else places, in the
    // file's order.
    void name_mapped_items(const TypeLists &tl) {
        std::unordered_set<long> taken;
        for (const auto &[rep, edges] : edges_)
            for (const Edge &e : edges)
                taken.insert(e.nauo);
        std::map<std::pair<long, long>, std::deque<long>> free; // assembly, part
        for (const long id : tl.nauo) {
            const Instance *in = inst(id);
            if (in && !in->complex && in->args.size() > 4 && in->args[3].is_ref() && in->args[4].is_ref() &&
                !taken.count(id))
                free[{in->args[3].i, in->args[4].i}].push_back(id);
        }
        if (free.empty())
            return;
        for (auto &[rep, edges] : edges_)
            for (Edge &e : edges) {
                const auto it = e.at.mapped ? free.find({definition_of(e.rep_2), definition_of(rep)}) : free.end();
                if (it != free.end() && !it->second.empty()) {
                    e.nauo = it->second.front();
                    it->second.pop_front();
                }
            }
    }

    // What only mapped items tell of a solid: how many of it count, and the colour if it has none and they all agree.
    void note_mapped(long sid, const std::vector<Place> &places) {
        const long uses = std::count_if(places.begin(), places.end(), [](const Place &p) { return p.counts; });
        if (uses != 1)
            uses_.emplace(sid, uses);
        const auto first = std::find_if(places.begin(), places.end(), [](const Place &p) { return p.colour != 0; });
        if (colour_map_.count(sid) || first == places.end())
            return;
        const RGBA c = colour_map_.at(first->colour);
        const bool same = std::all_of(places.begin(), places.end(), [&](const Place &p) {
            const auto it = colour_map_.find(p.colour);
            return it != colour_map_.end() && it->second.r == c.r && it->second.g == c.g && it->second.b == c.b &&
                   it->second.a == c.a;
        });
        if (!same) {
            unkept_colours_ = true;
            return;
        }
        colour_map_.emplace(sid, c);
        painted_.insert(sid);
        for (const Place &p : places)
            painting_.insert(p.colour);
    }
    bool unkept_colours_ = false;

    // Say on stderr which solids are left out as nothing tells their place, for a caller that returns no dict.
    void report_lost_places() {
        std::map<std::string, long> lost;
        for (const auto &[sid, reasons] : lost_of_)
            for (const auto &[reason, n] : reasons)
                lost[reason] += n;
        long all = 0;
        std::string text;
        for (const auto &[reason, records] : lost_records_) {
            const auto it = lost.find(reason);
            const long n = it == lost.end() ? 0 : it->second;
            all += n;
            text += (text.empty() ? "" : ", ") + reason + " " + std::to_string(n) + " (";
            for (size_t k = 0; k < records.size(); ++k)
                text += k == 5 ? ", ..." : (k ? ", #" : "#") + std::to_string(records[k]);
            text += ')';
        }
        if (!text.empty())
            std::fprintf(stderr,
                         "[STEP-PLACES] %ld occurrences of solids are left out, as nothing tells their place: %s\n",
                         all, text.c_str());
        lost_records_.clear();
        if (!unlisted_mapped_.empty()) {
            text.clear();
            for (size_t k = 0; k < unlisted_mapped_.size() && k < 6; ++k)
                text += k == 5 ? ", ..." : (k ? ", #" : "#") + std::to_string(unlisted_mapped_[k]);
            std::fprintf(stderr,
                         "[STEP-PLACES] %zu mapped items are in no shape representation and place nothing: %s\n",
                         unlisted_mapped_.size(), text.c_str());
            unlisted_mapped_.clear();
        }
        if (!closing_.empty()) {
            text.clear();
            size_t k = 0;
            for (const long id : closing_)
                if (++k <= 6)
                    text += k == 6 ? ", ..." : (k > 1 ? ", #" : "#") + std::to_string(id);
            std::fprintf(stderr, "[STEP-PLACES] %zu links that close a circle of products are left out: %s\n",
                         closing_.size(), text.c_str());
            closing_.clear();
        }
        if (unkept_colours_)
            std::fprintf(stderr,
                         "[STEP-PLACES] a solid has one colour: those that differ between the mapped items that "
                         "place it are left out\n");
    }

    void build_transform_map(const TypeLists &tl) {
        const std::vector<long> &root_ids = tl.roots, &absr_ids = tl.absr, &nauo_ids = tl.nauo;
        std::unordered_set<long> root_set(root_ids.begin(), root_ids.end());
        // Geometry-rep items -> solid. `absr_ids` holds every rep type that can carry
        // geometry (ABSR, plain SHAPE_REPRESENTATION, ...); a rep counts as a geometry
        // rep only when its items actually contain a root — a plain SHAPE_REPRESENTATION
        // holding just axis placements is a placement rep and must stay OUT of the set,
        // or the SHAPE_REPRESENTATION_RELATIONSHIP side-picking below flips.
        // Two passes: specific rep types (ABSR & co.) claim their roots first; a plain
        // SHAPE_REPRESENTATION only maps roots nothing else claimed — an aggregating
        // root-level SR (AS1's 'design' listing every solid) must not steal a solid
        // from its own product's rep, or every solid names/paths as the assembly root.
        std::unordered_set<long> absr_set;
        std::unordered_map<long, long> geomrep_of_solid;
        for (int pass = 0; pass < 2; ++pass) {
            for (long id : absr_ids) {
                const Instance *in = inst(id);
                if (!in || in->complex)
                    continue;
                if ((in->type == "SHAPE_REPRESENTATION") != (pass == 1))
                    continue;
                if (in->args.size() < 2 || in->args[1].kind != Kind::List)
                    continue;
                bool has_root = false;
                for (const Value &it : in->args[1].items)
                    if (it.is_ref() && root_set.count(it.i)) {
                        geomrep_of_solid.emplace(it.i, id);
                        has_root = true;
                    }
                if (has_root)
                    absr_set.insert(id);
            }
        }
        RepFacts facts;
        std::vector<std::pair<long, long>> shape_of; // (rep, PRODUCT_DEFINITION), in the file's order
        for (long id : tl.sdr) {
            const Instance *in = inst(id); // SHAPE_DEFINITION_REPRESENTATION(#pds, #rep)
            if (!in || in->complex || in->args.size() < 2 || !in->args[0].is_ref() || !in->args[1].is_ref())
                continue;
            const Instance *pds = inst(in->args[0].i); // PRODUCT_DEFINITION_SHAPE(name, desc, #pd)
            if (pds && pds->args.size() > 2 && pds->args[2].is_ref())
                shape_of.push_back({in->args[1].i, pds->args[2].i});
        }
        facts.shape_of = shape_of;
        std::sort(facts.shape_of.begin(), facts.shape_of.end());
        // Standalone SHAPE_REPRESENTATION_RELATIONSHIP: the non-ABSR side is the placement rep. One that has solids by
        // mapped items alone is a geometry rep too, beside one that has neither.
        std::unordered_map<long, long> &place_rep_of_geom = facts.place_of;
        std::unordered_set<long> with_mapped;
        if (!tl.mapped.empty()) {
            const std::unordered_set<long> mapped(tl.mapped.begin(), tl.mapped.end());
            for (const long id : absr_ids)
                if (const Instance *in = inst(id); in && !in->complex && in->args.size() > 1 && !absr_set.count(id))
                    if (std::any_of(in->args[1].items.begin(), in->args[1].items.end(),
                                    [&](const Value &v) { return v.is_ref() && mapped.count(v.i); }))
                        with_mapped.insert(id);
        }
        for (long id : tl.srr) {
            const Instance *in = inst(id);
            if (!in || in->complex || in->args.size() < 4)
                continue;
            if (!in->args[2].is_ref() || !in->args[3].is_ref())
                continue;
            long ra = in->args[2].i, rb = in->args[3].i;
            const bool solids = absr_set.count(ra) || absr_set.count(rb);
            const std::unordered_set<long> &with = solids ? absr_set : with_mapped;
            if (with.count(ra) && (solids || !with.count(rb)))
                place_rep_of_geom.emplace(ra, rb);
            else if (with.count(rb) && !with.count(ra))
                place_rep_of_geom.emplace(rb, ra);
        }
        edges_.clear();
        std::vector<std::pair<long, Edge>> same_place;
        for (long id : tl.cdsr) {
            read_occurrence(id, facts, same_place);
            for (const long once : facts.read_once) // several for each part, which nothing else reads
                parse_cache_.erase(once);
            facts.read_once.clear();
        }
        add_same_place(facts, same_place);
        join_beside(facts);
        if (!tl.mapped.empty()) {
            add_mapped_items(tl, facts);
            if (keep_structure_)
                name_mapped_items(tl);
        }
        // Per solid: walk from its placement rep to the root, keep non-trivial placements.
        std::unordered_set<long> by_mapping; // solids
        size_t all_places = 0;
        for (long sid : root_ids) {
            auto git = geomrep_of_solid.find(sid);
            if (git == geomrep_of_solid.end())
                continue; // flat file -> identity (single instance)
            long geom_rep = git->second;
            auto pit = place_rep_of_geom.find(geom_rep);
            long place_rep = pit != place_rep_of_geom.end() ? pit->second : geom_rep;
            if (keep_structure_)
                reps_of_solid_.emplace(sid, std::make_pair(geom_rep, place_rep));
            Walk walk;
            const size_t most = most_places(place_rep);
            all_places += most;
            std::vector<Place> places;
            if (most > MOST_PLACES || all_places > MOST_PLACES_OF_ALL) {
                walk.stopped = "not-placed:too-many-places";
                use_all_above(place_rep);
            } else
                places = places_of(place_rep, walk);
            if (!walk.stopped.empty()) {
                places.clear();
                walk.lost.clear();
                lose(walk, walk.stopped, sid);
            }
            if (walk.mapped)
                by_mapping.insert(sid);
            if (!walk.lost.empty())
                lost_of_.emplace(sid, walk.lost);
            if (places.empty()) {
                const auto main = std::max_element(walk.lost.begin(), walk.lost.end(),
                                                   [](const auto &a, const auto &b) { return a.second < b.second; });
                unplaced_.emplace(sid, main == walk.lost.end() ? "not-placed:unknown" : main->first);
                continue;
            }
            if (walk.mapped)
                note_mapped(sid, places);
            std::vector<Mat4> mats;
            std::vector<Path> paths;
            mats.reserve(places.size());
            paths.reserve(places.size());
            for (Place &p : places) {
                mats.push_back(p.matrix);
                paths.push_back(std::move(p.path));
            }
            // Bake the solid's own length-unit factor into each instance's rotation block (uniform
            // scale commutes with rotation, so this scales the local geometry into the global unit
            // frame). A non-global-unit solid with an identity placement thus gains a pure-scale
            // transform instead of collapsing to a near-zero-area sliver (mixed mm/cm/metre files).
            const double gf = rep_factor(geom_rep);
            if (std::abs(gf - 1.0) > 1e-12)
                for (Mat4 &m : mats)
                    for (int col = 0; col < 3; ++col)
                        for (int row = 0; row < 3; ++row)
                            m[col * 4 + row] *= gf;
            path_map_[sid] = std::move(paths); // always (>=1 path: the solid's own product)
            bool nontrivial = false;
            for (const Mat4 &m : mats)
                if (!mat4::is_identity(m)) {
                    nontrivial = true;
                    break;
                }
            if (nontrivial || mats.size() > 1) // skip pure-identity single instance
                xform_map_[sid] = std::move(mats);
        }
        if (!tl.mapped.empty())
            for (const auto &[rep, edges] : edges_)
                for (const Edge &e : edges)
                    if (e.used && e.at.mapped)
                        placing_.insert(e.from);

        // NAUO product-assembly tree. A STEP file written with baked per-leaf geometry (e.g. our own
        // IFC->STEP emit) carries no CDSR placement graph, so world_matrices() gives every solid a
        // flat single-level path and the spatial hierarchy collapses on re-import. Recover it from the
        // PRODUCT-level NEXT_ASSEMBLY_USAGE_OCCURRENCE chain: rep -> leaf PD (via SDR), child PD ->
        // parent PD (via NAUO), walk to the assembly root and override the solid's path with the full
        // ancestor chain (leaf level kept as the solid's own (geom_rep, product_name) for consistency
        // with the CDSR-derived paths, so the IFC writer zones identically).
        if (!nauo_ids.empty()) {
            std::unordered_map<long, long> rep_pd; // rep -> leaf PRODUCT_DEFINITION
            for (const auto &[rep, pd] : shape_of)
                rep_pd[rep] = pd;
            std::unordered_map<long, long> nauo_parent; // child PD -> parent PD
            for (long id : nauo_ids) {
                const Instance *in = inst(id); // NAUO(id,name,desc,#relating_pd,#related_pd,ref)
                if (!in || in->complex || in->args.size() < 5 || !in->args[3].is_ref() || !in->args[4].is_ref())
                    continue;
                nauo_parent[in->args[4].i] = in->args[3].i; // related(child) -> relating(parent)
                if (keep_structure_)
                    nauo_of_child_[in->args[4].i] = id;
            }
            auto pd_name = [&](long pd_id) -> std::string {
                const Instance *pd = inst(pd_id);
                const Instance *pdf =
                    (pd && pd->args.size() > 2 && pd->args[2].is_ref()) ? inst(pd->args[2].i) : nullptr;
                const Instance *prod =
                    (pdf && pdf->args.size() > 2 && pdf->args[2].is_ref()) ? inst(pdf->args[2].i) : nullptr;
                if (prod && prod->args.size() >= 2)
                    for (int k : {1, 0}) // PRODUCT(id, name, ...): prefer name, fall back to id
                        if (prod->args[k].kind == Kind::Str) {
                            std::string nm = spf::read_text(prod->args[k].s);
                            const char *ws = " \t\n\r\f\v";
                            size_t a = nm.find_first_not_of(ws), b = nm.find_last_not_of(ws);
                            if (a != std::string::npos)
                                return nm.substr(a, b - a + 1);
                        }
                return "asm_" + std::to_string(pd_id);
            };
            // The products above `leaf`, root-first and without it.
            const auto ancestors_of = [&](long leaf) {
                std::vector<std::pair<long, std::string>> ancestors;
                std::unordered_set<long> seen;
                long cur = leaf;
                seen.insert(cur);
                int guard = 0;
                for (auto pit = nauo_parent.find(cur); pit != nauo_parent.end() && guard++ < 64;
                     pit = nauo_parent.find(cur)) {
                    cur = pit->second;
                    if (!seen.insert(cur).second)
                        break; // cycle guard
                    ancestors.push_back({cur, pd_name(cur)});
                }
                std::reverse(ancestors.begin(), ancestors.end());
                return ancestors;
            };
            std::unordered_map<long, std::vector<std::pair<long, std::string>>> above_top;
            for (long sid : root_ids) {
                auto git = geomrep_of_solid.find(sid);
                if (git == geomrep_of_solid.end() || unplaced_.count(sid))
                    continue;
                if (by_mapping.count(sid)) { // the products above the one that the outermost mapped item is in
                    for (Path &path : path_map_[sid]) {
                        const auto pd = rep_pd.find(path.front().first);
                        if (pd == rep_pd.end())
                            continue;
                        const auto [it, fresh] = above_top.try_emplace(pd->second);
                        if (fresh)
                            it->second = ancestors_of(pd->second);
                        path.insert(path.begin(), it->second.begin(), it->second.end());
                    }
                    continue;
                }
                // Only recover hierarchy from NAUO when CDSR/world_matrices left this solid with a
                // FLAT path (no assembly nesting) — the baked per-leaf case this fallback targets. A
                // file with a real CDSR placement graph (e.g. the crane: 10795 CDSR) already has
                // correct multi-level paths; overwriting them with the deep NAUO ancestor chain is
                // redundant AND, on a deep/wide assembly, explodes the GLB scene-hierarchy build
                // (build_scene_extras): ~5x slower + ~700 MB heavier on the crane STEP->GLB.
                auto exist = path_map_.find(sid);
                if (exist != path_map_.end() &&
                    std::any_of(exist->second.begin(), exist->second.end(), [](const Path &p) { return p.size() > 1; }))
                    continue; // already has a real CDSR hierarchy — keep it
                auto rit = rep_pd.find(git->second);
                if (rit == rep_pd.end())
                    continue;
                std::vector<std::pair<long, std::string>> ancestors = ancestors_of(rit->second);
                if (ancestors.empty())
                    continue; // no assembly nesting -> keep the flat path
                Path path = std::move(ancestors);
                path.push_back(path_level(git->second)); // leaf: solid's own (geom_rep, product_name)
                path_map_[sid] = {std::move(path)};
            }
        }
    }
};

// Convenience (full-parse): materialize every instance, then resolve into one document. Fine for
// small/medium files + tests; for large files use stream_step (bounded memory).
inline ng::NgeomDoc read_step_brep(std::string_view buf, std::vector<Instance> &store) {
    store.clear();
    scan_instances(buf, [&](const Instance &in) { store.push_back(in); });
    std::unordered_map<long, const Instance *> by_id;
    by_id.reserve(store.size() * 2);
    for (const Instance &in : store)
        by_id[in.id] = &in;
    Resolver r(by_id);
    return r.build();
}

// Streaming resolve (bounded memory): resolve + emit one root at a time, freeing each solid's
// working set after emit. Memory stays at the index (~12 bytes/instance) plus a single solid's
// entities — mirrors the Python prepare_stream_index / build_one_solid + the per-worker discipline.
// `emit(const NgeomRoot&, double unit_scale)`.
template <class F> inline void stream_step(const StreamIndex &idx, F &&emit) {
    Resolver r(idx);
    r.build_metadata(idx.lists);
    for (long sid : idx.lists.roots) {
        ng::NgeomRoot root = r.resolve_root(sid);
        if (!root.id.empty())
            emit(root, r.unit_scale());
        r.clear_geom_cache();
    }
}

// Convenience: stream an in-memory buffer (the caller keeps it alive).
template <class F> inline void stream_step(std::string_view buf, F &&emit) {
    StreamIndex idx(buf);
    stream_step(idx, std::forward<F>(emit));
}

} // namespace adacpp::step
