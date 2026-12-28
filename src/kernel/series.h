// Many tools cut out of one solid: exact by a CAD kernel where there is one that can, else by mesh.
#pragma once

#include "../geom/neutral/ngeom_tessellate.h"
#include "kernel.h"

namespace adacpp::kernel {

// How far an exact result is checked. A kernel can lose a part of a solid, or a whole tool, without an error and with
// a shape that it calls valid.
enum class Check {
    // Not at all, and the faces that the cuts split stay split.
    None,
    // At each cut: that every tool left its faces in the result, turned the right way, or doesn't reach into the
    // solid, going by points on its faces; that the faces are there beside each new edge; that the volume lost
    // nothing but what the tools can take; that no edge is open. Once at the end: that the whole is valid, and that
    // joining split faces changed nothing. Costs little beside the cuts and makes no mesh.
    //
    // It can't see everything:
    // - a wrong volume within those bounds, with every face in its place: part of the solid lost beside a cut, say;
    // - what is too thin for the points: they keep away from the solid's surface by 20 times the tolerance, and at
    //   least a ten thousandth of the smaller one's size, and there are nine on a face. So a tool that only grazes
    //   the solid, or meets it in a small place, can be overlooked.
    // Where that matters there is Full.
    Usual,
    // Usual, and the volume that was taken away compared with that of the meshes. Takes a mesh of the solid and of
    // each tool, finer than for the way by mesh, and cuts them too: some times as long as Usual. A difference below
    // the meshes' own error isn't seen, and SeriesOptions::mesh decides how much that is. A mesh with gaps can't
    // tell; SeriesResult::unchecked then says so.
    Full,
};

struct SeriesOptions {
    double tolerance = 0;   // as CutOptions::tolerance: 0 for a millionth of the solid's size
    ngeom::TessParams mesh; // for the way by mesh. The check Full takes a quarter of its angle.
    Check check = Check::Usual;
};

struct SeriesResult {
    enum class Way {
        Exact, // `solid` is the result
        Mesh,  // `mesh` is the result of all the cuts, none of them exact; `not_exact` says why
        None,  // there is no result: `not_exact` says why not by a kernel, `failure` why not by mesh either
    };
    Way way = Way::None;
    bool nothing_left = false; // `solid` and `mesh` are empty then. Never set with Way::None.

    Solid solid;
    ngeom::TessMesh mesh; // closed, its positions relative to `mesh_origin`
    ngeom::Vec3 mesh_origin;
    double volume = 0; // NaN where it wasn't measured: with Check::None, or when no tool reaches the solid

    // The check an exact result has passed. By mesh the volumes have to add up at every cut, whatever was asked for.
    Check checked = Check::None;
    std::string unchecked; // why it is Usual where Full was asked for: "not checked by mesh: ..."

    Error not_exact; // CheckFailed: a check refused the exact result
    Error failure;

    // Why it didn't work at the caller's tolerance, where that was larger than what 0 stands for: the series was then
    // tried once more at that one, before any mesh. `tolerance` is the one of the result.
    Error at_given_tolerance;
    double tolerance = 0;

    // What was done.
    size_t pieces = 0;       // the tools', each cut on its own
    size_t out_of_reach = 0; // those whose boxes lie beside the solid's: neither converted nor cut
    size_t operations = 0;   // of the kernel, each with all the pieces that lie apart from each other
    size_t taken_in = 0;     // conversions to the kernel: the solid and the pieces within reach
    size_t given_back = 0;   // and from it
    size_t meshes = 0;
    size_t retries = 0;      // 1 if it was tried at the smaller tolerance too; what that took is counted as well
    bool kept_split = false; // joining the split faces would have changed the solid, so they are as the cuts left them
};

// `solid` less all the tools. Their order makes no difference. When no tool reaches the solid it comes back as it was
// given, and no kernel is asked.
SeriesResult cut_all(const Solid &solid, const std::vector<Solid> &tools, const SeriesOptions &options);

// The same with a kernel of the caller's choice; null for none.
SeriesResult cut_all(const Kernel *exact, const Solid &solid, const std::vector<Solid> &tools,
                     const SeriesOptions &options);

} // namespace adacpp::kernel
