"""Records every scene of adacpp_render_frame twice and checks the recordings.

    python tests/cpp/check_recordings.py <adacpp_render_frame>

The tool itself fails when the frame still makes objects, or when the last picture is not the frame that the program got.
Checked here: both recordings have the same calls and pictures, each picture shows something, a resolved picture is the
mean of the samples it came from, each scene goes the way through the renderer that it is there for, and what the culling
on the GPU wrote fits together. Ends with 77 where there is no adapter to draw with.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from tools.render_frame.make_page import facts_of
from tools.render_frame.pages import first_difference, record

# The passes of each scene, in order, and pipelines that it is there to show.
MAIN = "adacpp.main"
SCENES = {
    "small": ([MAIN], ["adacpp.tri_single", "adacpp.tri_double", "adacpp.edge", "adacpp.lines"]),
    "large": (
        ["adacpp.cull_early", "early", "adacpp.hzb_cull_late", "late"],
        ["cs_early", "hzb_init", "hzb_reduce", "cs_late", "adacpp.edge_line_culled", "adacpp.edge_far_culled"]
        + ["adacpp.edge_culled", "adacpp.wide_culled", "adacpp.lines_culled"],
    ),
    "mixed": (
        [MAIN],
        ["adacpp.cap_count", "adacpp.cap_fill", "adacpp.cap_reset", "adacpp.tri_single_front", "adacpp.tri_single_back"]
        + ["adacpp.tri_blend_inner", "adacpp.tri_blend_cull", "adacpp.lines_blend", "adacpp.wide", "adacpp.wide_blend"]
        + ["adacpp.points", "fs_additive", "fs_alpha", "adacpp.quad_tested", "adacpp.quad_front"]
        + ["adacpp.quad_untested", "adacpp.top_single", "adacpp.top_blend_inner", "adacpp.top_blend_cull"]
        + ["adacpp.top_lines", "adacpp.top_wide", "adacpp.sprite_tested", "adacpp.sprite_untested"],
    ),
    "sea": (
        ["adacpp.ocean_evolve", "adacpp.ocean_fft_rows", "adacpp.ocean_fft_cols", *["adacpp.ocean_foot"] * 2]
        + [*["adacpp.ocean_line"] * 2, *[*["adacpp.ocean_crest"] * 2, "adacpp.ocean_spray_find"] * 3]
        + ["adacpp.ocean_wet", "adacpp.ocean_spray_fly"]
        + ["adacpp.ocean_shadow", "adacpp.sky_views", "adacpp.sky", *["adacpp.shadow_cast"] * 3]
        + ["adacpp.ocean_reflection", MAIN, "adacpp.ocean"]
        + ["after_ocean"],
        ["adacpp.ocean_sky_pipeline", "adacpp.ocean_seabed", "adacpp.ocean_surface", "adacpp.ocean_volume"]
        + ["adacpp.ocean_spray"],
    ),
}
CLUSTER_VERTICES = 124 * 3  # Renderer::kClusterMaxTriangles


def culled(recording: dict) -> dict:
    """What the culling on the GPU left behind: its counters, and for each object with faces the clusters that the first
    and the second pass drew of it. The order within a list is up to the GPU, so they are sorted."""
    objects = recording["objects"]
    written = {objects[w["buffer"]]["label"]: w["words"] for w in recording["written"]}
    faces = {c["offset"] // 16 for c in recording["frame"] if c["call"] == "drawIndirect" and c["source"] == "faces"}
    out = {"counters": written["adacpp.cull_counters"]}
    for which in ("early", "late"):
        args, visible = written[f"adacpp.args_{which}"], written[f"adacpp.visible_{which}"]
        out[which] = {}
        for i in sorted(faces):
            vertices, instances, first, _ = args[i * 4 : i * 4 + 4]
            if vertices % CLUSTER_VERTICES or first % CLUSTER_VERTICES or instances != 1:
                raise ValueError(f"the {which} arguments of object {i}: {args[i * 4:i * 4 + 4]}")
            slots = range(first // CLUSTER_VERTICES, (first + vertices) // CLUSTER_VERTICES)
            pairs = sorted((visible[s * 2], visible[s * 2 + 1]) for s in slots)
            if any(o != i for o, _ in pairs) or len(set(pairs)) != len(pairs):
                raise ValueError(f"the {which} list of object {i} has other objects' clusters in it, or some twice")
            out[which][i] = [cluster for _, cluster in pairs]
    return out


def errors(scene: str, recording: dict, again: dict) -> list[str]:
    found = []
    if difference := first_difference(facts_of(recording), facts_of(again)):
        found.append(f"recorded again: {difference}")
    if recording["pictures"] != again["pictures"]:
        found.append("recorded again: other pictures")

    passes, pipelines = SCENES[scene]
    frame, objects = recording["frame"], recording["objects"]
    got = [c["label"] for c in frame if c["call"].startswith("begin")]
    if got != passes:
        found.append(f"the passes are {got}, not {passes}")
    used, pipe = set(), None
    for c in frame:
        if c["call"] == "setPipeline":
            pipe = objects[c["pipeline"]]
        elif c["call"].startswith("d"):  # draw, drawIndirect, drawIndexed, dispatch
            stage = pipe.get("fragment") or pipe.get("compute") or pipe["vertex"]
            used |= {pipe["label"], stage["entry"]}
            c["source"] = "faces" if pipe["label"].startswith("adacpp.tri_") else "other"
    found += [f"no call with the pipeline {p}" for p in pipelines if p not in used]

    of = {}
    for p in recording["pictures"]:
        name = f"{frame[p['pass']]['label']} ({p['of']}, call {p['pass']})"
        pixels = bytes.fromhex(p["hex"])
        of[p["pass"], p["of"]] = pixels
        if len(set(zip(*[iter(pixels)] * p["channels"]))) < 3:
            found.append(f"the picture of {name} is empty")
        samples = of.get((p["pass"], "color"), pixels)
        if p["of"] == "resolved" and max(abs(a - b) for a, b in zip(samples, pixels)) > 1:
            found.append(f"the picture of {name} is not the mean of its samples")

    if recording["about"]["stats"]["gpuCulled"] != (scene == "large"):
        found.append("culled on the wrong side")
    elif scene == "large":
        cull = culled(recording)
        early, _, late, _, hidden, chunks, far, _ = cull["counters"]
        for which, counted in (("early", early), ("late", late)):
            listed = sum(len(c) for c in cull[which].values())
            if listed != counted:
                found.append(f"{listed} clusters in the {which} lists, but {counted} counted")
        if twice := [i for i in cull["early"] if set(cull["early"][i]) & set(cull["late"][i])]:
            found.append(f"clusters drawn in both passes, of the objects {twice}")
        # Some of each: drawn at once, only found by the second pass, hidden; lines near and far.
        if not (early and late and hidden and 0 < far < chunks):
            found.append(f"the scene leaves a part of the culling without work: {cull['counters']}")
        if not newly_visible(recording):
            found.append(
                "no face that the second pass draws can be seen, so the scene doesn't show what the pass is for"
            )
    return found


def newly_visible(recording: dict) -> bool:
    """Whether a draw of faces in the second pass changed the picture."""
    faces, pipe = set(), None
    for i, call in enumerate(recording["frame"]):
        if call["call"] == "setPipeline":
            pipe = recording["objects"][call["pipeline"]]
        elif call["call"] == "drawIndirect" and pipe["label"] == "adacpp.tri_single":
            faces.add(i)
    late = max(s["pass"] for s in recording["steps"])
    return any(s["pass"] == late and s["draw"] in faces and s["changed"] for s in recording["steps"])


def main(tool: str) -> int:
    failed = False
    for scene in SCENES:
        found = errors(scene, record(tool, scene), record(tool, scene))
        print(f"{scene}: {'; '.join(found) or 'as it should be'}", flush=True)
        failed |= bool(found)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
