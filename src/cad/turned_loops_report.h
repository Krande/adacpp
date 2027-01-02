#pragma once
// What a conversion says of the loops on tori that run the wrong way round or contradict the faces beside them
// (ngeom_shell_sense.h): the same two names in the `shell_notes` of Python's dicts and in the line on stderr, which the
// browser and the command line show. The shapes are in the output, so they are no drop reasons: callers take any of
// those for geometry left behind.

#include <cstdio>

#include "../geom/neutral/ngeom_topology.h"

namespace adacpp {

// `note(name, n)` for each that isn't 0.
template <class Note> void note_turned_loops(const ngeom::TurnedLoops &n, Note note) {
    if (n.turned)
        note("shell:loop-turned", n.turned);
    if (n.unclear)
        note("shell:loop-unclear", n.unclear);
}

inline void report_turned_loops(const ngeom::TurnedLoops &n) {
    if (n.turned || n.unclear)
        std::fprintf(stderr,
                     "[SHELL-LOOPS] loops on tori that run the wrong way round or contradict the faces beside them: "
                     "%ld shell:loop-turned (repaired), "
                     "%ld shell:loop-unclear (left as they are)\n",
                     n.turned, n.unclear);
}

} // namespace adacpp
