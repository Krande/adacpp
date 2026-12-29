"""The page that explains a recorded frame: one HTML file that needs nothing else.

pages.py makes the pages that are kept in the repository. The recording comes from adacpp_render_frame
(tests/cpp/render_frame.cpp). Every number, state and order on the page is taken from it, or worked out from it by the
rules here; what things are for is in explanations.toml. A call this does not know, or a label without an explanation, is
an error. The page says which version of the renderer it shows.

The page holds that and the calls as data too (see facts_of).
"""

import json
import pathlib
import re
from html import escape
from itertools import groupby

import tomllib

if __package__:
    from .pictures import PassPictures, smaller, split, whole
    from .wgsl import Shader
else:
    from pictures import PassPictures, smaller, split, whole
    from wgsl import Shader

HERE = pathlib.Path(__file__).parent

# Who does the work, in the order it goes through them. The last: the colour family on the page.
LANES = [
    ("cpu", "CPU", "host"),
    ("driver", "Driver and queue", "host"),
    ("compute", "Compute shader", "shader"),
    ("counts", "Reading the draw's counts", "fixed"),
    ("vertex", "Vertex stage", "shader"),
    ("raster", "Rasterizer", "fixed"),
    ("early", "Early depth and stencil test", "fixed"),
    ("fragment", "Fragment stage", "shader"),
    ("output", "Blending and output", "fixed"),
    ("resolve", "Multisample resolve", "fixed"),
    ("memory", "Memory copies", "memory"),
]
OFF, FREE, ON = 0, 1, 2  # FREE: the hardware or the driver may do it here or elsewhere

# What holds for the driver while a list of commands is being written. When it checks a call is its own choice.
NOTED = "The call goes into the list. It has to be checked by the time the list is closed."

# The two formats for a depth with a stencil: which one it is depends on the adapter, and changes nothing else.
DEPTH_STENCIL = ("Depth24PlusStencil8", "Depth32FloatStencil8")
# The passes whose draws keep the order that explanations.toml gives.
IN_ORDER = {"adacpp.main", "early", "late", "adacpp.ocean", "after_ocean"}
MANY = 4  # more draws than this that belong together are one step

# The renderer's helpers that say nothing about why a call is made: the function that called them is shown.
HELPERS = {"make_buffer", "upload", "grow_buffer", "make_bind", "make_texture", "end_pass", "use", "use_geom"}


def kebab(name: str) -> str:
    """An enumerator's name as WebGPU's JavaScript interface spells it."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name).lower()


def texture_format(name: str) -> str:
    if name in DEPTH_STENCIL:
        return name.lower().replace("stencil8", "-stencil8")
    return (
        name.lower().replace("stencil8", "-stencil8")
        if name.startswith("Depth")
        else re.sub("Srgb$", "-srgb", name).lower()
    )


def number(value) -> str:
    if isinstance(value, float):
        return f"{value:.3g}"
    return f"{value:,}".replace(",", "\u202f")


def count(value: int, one: str, many: str | None = None) -> str:
    return f"{number(value)} {one if value == 1 else many or one + 's'}"


def lower(title: str) -> str:
    """A title to go on with inside a sentence."""
    return title[0].lower() + title[1:]


def span(items: list[int]) -> str:
    return f"{items[0]}" if len(items) == 1 else f"{items[0]} to {items[-1]}"


def function_name(raw: str) -> str:
    """`Drawer::tri` of a demangled name with its scopes, templates, arguments and lambdas."""
    name = re.sub(r"\[clone [^]]*\]|\(anonymous namespace\)::|\{lambda\([^}]*\}", "", raw)
    while (shorter := re.sub(r"\([^()]*\)|<[^<>]*>", "", name)) != name:
        name = shorter
    name = re.sub(r"\bconst\b|::operator\b", "", name).split()[-1].strip(":")
    return re.sub(r"^(adacpp::render::)?(detail::)?(Renderer::Impl::(?!Impl$))?", "", name)


def functions(place: list) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for raw, file, _ in place:
        name = function_name(raw)
        if not out or out[-1][0] != name:
            out.append((name, file))
    while len(out) > 1 and out[0][0].split("::")[-1] in HELPERS:
        out.pop(0)
    return out


def shader_facts(shader: Shader, entry: str) -> dict:
    """What the page takes from a shader's code."""
    if entry in shader.groups:
        access = {f"{group}.{binding}": how for (group, binding), how in shader.access(entry).items()}
        return {"workgroup": shader.workgroup(entry), "access": access}
    return {
        "discards": shader.discards(entry),
        "writesDepth": shader.writes_depth(entry),
        "perSample": shader.runs_per_sample(entry),
        "verticesPerItem": shader.vertices_per_item(entry),
        "reads": [f"{group}.{binding}" for group, binding in sorted(shader.reads(entry))],
    }


def facts_of(recording: dict) -> dict:
    """What of a recording holds on every machine: not the pictures, the adapter, or the lines of the source. Shaders
    are told by what the page takes from them, so that a new comment in one changes nothing."""
    objects = []
    for o in recording["objects"]:
        o = {k: v for k, v in o.items() if k != "wgsl"} | {"source": functions(recording["places"][o["place"]])}
        del o["place"]
        for stage in ("vertex", "fragment", "compute"):
            if stage in o:
                code = Shader(recording["objects"][o[stage]["shader"]]["wgsl"], o[stage]["constants"])
                o[stage] = o[stage] | shader_facts(code, o[stage]["entry"])
        z = o.get("depthStencil")
        if (
            z and z["format"] in DEPTH_STENCIL
        ):  # the steps of the two formats differ in size, so the renderer takes more
            o["depthStencil"] = z | {"bias": (z["bias"] > 0) - (z["bias"] < 0)}
        objects.append(o)
    frame = []
    for c in recording["frame"]:
        frame.append(
            {k: v for k, v in c.items() if k != "place"} | {"source": functions(recording["places"][c["place"]])}
        )
    uploads: dict[int, list[int]] = {}
    for c in recording["before"]:
        if c["call"] in ("writeBuffer", "writeTexture"):
            uploads.setdefault(c["buffer"] if "buffer" in c else c["to"]["texture"], []).append(c["size"])
    about = {k: v for k, v in recording["about"].items() if k != "adapter"}
    facts = {
        "about": [about],
        "objects": objects,
        "uploadsBefore": [{"object": o, "sizes": sizes} for o, sizes in sorted(uploads.items())],
        "frame": frame,
    }
    text = json.dumps(facts)
    for name in DEPTH_STENCIL:
        text = text.replace(f'"{name}"', '"depth and stencil"')
    return json.loads(text)  # tuples as lists, as they are when read back


def facts_text(facts: dict) -> str:
    """The facts as JSON to stand in a script element: a line for each call or object."""
    parts = []
    for name, items in facts.items():
        lines = ",\n".join(json.dumps(i, separators=(",", ":")) for i in items)
        parts.append(f"{json.dumps(name)}:[\n{lines}\n]")
    return ("{" + ",\n".join(parts) + "}").replace("<", "\\u003c")


PLACE = re.compile(r"\{\{(\w+)\}\}")  # where page.html takes a part of the page
FACTS = re.compile(r'<script type="application/json" id="recording">(.*?)</script>', re.DOTALL)


class Explanations:
    """explanations.toml, and which of its texts were used."""

    def __init__(self, path: pathlib.Path = HERE / "explanations.toml"):
        self.all = tomllib.loads(path.read_text(encoding="utf-8"))
        self.used: set[tuple[str, str]] = set()

    def get(self, kind: str, key: str) -> dict:
        if key not in self.all.get(kind, {}):
            raise KeyError(f"explanations.toml has no text for the {kind} {key!r}")
        self.used.add((kind, key))
        return self.all[kind][key]


class Step:
    """One line of the frame's timeline."""

    def __init__(self, title: str, fact: str, text: str, place: int | None = None):
        self.title, self.fact, self.text, self.place = title, fact, text, place
        self.lanes: dict[str, tuple[int, str, str]] = {}  # state, why, what is usual but not guaranteed
        self.rows: list[tuple[str, str]] = []  # exactly: a name and HTML
        self.extra = ""  # HTML
        self.number = 0
        self.figure = ""  # HTML, under the title
        self.wide = ""  # HTML, over the whole width at the end

    def lane(self, name: str, state: int, why: str, usual: str = "") -> None:
        self.lanes[name] = (state, why, usual)


class Frame:
    """The steps of a recorded frame, and what each reads and writes."""

    def __init__(self, recording: dict, words: Explanations):
        self.r, self.words = recording, words
        self.objects = recording["objects"]
        self.steps: list[Step] = []
        self.groups: list[tuple[str, str, list[Step]]] = []
        # Per buffer or texture: (step, "read" | "write" | "both" | "bound", how).
        self.uses: dict[int, list[tuple[int, str, str]]] = {}
        self.shaders: dict[tuple, Shader] = {}
        self.cluster_vertices: dict[int, int] = {}  # by pass
        self.written = {w["buffer"]: w["words"] for w in recording["written"]}
        self.passes = {}  # the pictures of each render pass
        for begin, records in groupby(recording["steps"], key=lambda r: r["pass"]):
            self.passes[begin] = PassPictures(list(records))
        self.pictures: dict[str, dict] = {}  # for the page's script
        self._walk()

    # ---- names ---------------------------------------------------------------------------------------------------

    def link(self, number: int) -> str:
        """An object that the map of resources shows, by its label and number."""
        o = self.objects[number]
        return f'<a class="ref" href="#r{number}">{escape(o["label"])} <span class="no">{number}</span></a>'

    def texture_of(self, view: int) -> dict:
        return self.objects[self.objects[view]["texture"]]

    def functions(self, place: int) -> list[tuple[str, str]]:
        """The renderer's functions that led to a call, with their files, the innermost first."""
        return functions(self.r["places"][place])

    def entry_words(self, stage: dict) -> dict:
        """The text of an entry point; where names repeat, it stands under the shader's label too."""
        full = f"{self.objects[stage['shader']]['label']}/{stage['entry']}"
        return self.words.get("entry", full if full in self.words.all["entry"] else stage["entry"])

    def pipeline_name(self, pipe: dict) -> str:
        """Its label, or the entry point that tells pipelines without a label apart."""
        return pipe["label"] or (pipe.get("compute") or pipe["fragment"])["entry"]

    def shader(self, stage: dict) -> Shader:
        key = (stage["shader"], *sorted(stage["constants"].items()))
        if key not in self.shaders:
            self.shaders[key] = Shader(self.objects[stage["shader"]]["wgsl"], stage["constants"])
        return self.shaders[key]

    def use(self, resource: int, step: Step, access: str, how: str) -> None:
        self.uses.setdefault(resource, []).append((step.number, access, how))

    # ---- the frame, call by call ---------------------------------------------------------------------------------

    def add(self, step: Step) -> Step:
        step.number = len(self.steps) + 1
        self.steps.append(step)
        self.groups[-1][2].append(step)
        return step

    def _walk(self) -> None:
        order = self.words.get("call", "writeBuffer")["order"]
        self.groups.append(
            ("Prepare and upload", {"line": "The CPU's own work, and data for the GPU.", "text": order}, [])
        )
        self._prepare()
        self.bound: dict = {}
        self.together = self._runs()
        self._uploads()
        for index, call in enumerate(self.r["frame"]):
            if call["call"] == "writeBuffer":
                continue
            handler = getattr(self, "_" + call["call"], None)
            if handler is None:
                raise ValueError(f"the page does not know the call {call['call']!r}")
            handler(index, call)

    def _prepare(self) -> None:
        words, st = self.words.get("call", "prepare"), self.r["about"]["stats"]
        if st["gpuCulled"]:
            step = Step(words["title"], count(st["clusters"], "cluster"), words["gpu"])
            step.lane("cpu", ON, "All of it is ordinary code on the CPU.")
            step.rows = [
                ("Objects", number(st["instances"])),
                ("Clusters", f"{number(st['clusters'])}; which are drawn is worked out on the GPU"),
                ("Triangles", number(st["triangles"])),
            ]
            self.add(step)
            return
        step = Step(
            words["title"], f"{number(st['clustersDrawn'])} of {count(st['clusters'], 'cluster')} kept", words["text"]
        )
        step.lane("cpu", ON, "All of it is ordinary code on the CPU.")
        step.rows = [
            ("Objects", number(st["instances"])),
            ("Clusters", f"{number(st['clusters'])}, of which {number(st['clustersDrawn'])} are drawn"),
            ("Triangles", f"{number(st['triangles'])}, of which {number(st['trianglesDrawn'])} are drawn"),
        ]
        self.add(step)

    def _runs(self) -> dict[int, list[int]]:
        """Draws or dispatches of one pass that follow one another and belong together: the first of them, and all."""
        runs, pipe = [], None
        for index, call in enumerate(self.r["frame"]):
            if call["call"] == "setPipeline":
                pipe = self.objects[call["pipeline"]]
            elif call["call"].startswith(("draw", "dispatch")):
                name = self.pipeline_name(pipe)
                key = (call["pass"], self.words.all["pipeline"].get(name, {}).get("group", name))
                if not runs or runs[-1][0] != key:
                    runs.append((key, []))
                runs[-1][1].append(index)
        steps = [
            run if len(run) > MANY else [index] for _, run in runs for index in (run if len(run) <= MANY else run[:1])
        ]
        return {step[0]: step for step in steps}

    def _uploads(self) -> None:
        """All uploads, as they take effect: before the list of commands runs, wherever among the calls they stand."""
        writes = [(i, c) for i, c in enumerate(self.r["frame"]) if c["call"] == "writeBuffer"]
        words = self.words.get("call", "writeBuffer")
        step_of = {}
        for label, run in groupby(writes, key=lambda w: self.objects[w[1]["buffer"]]["label"]):
            calls, what = list(run), self.words.get("buffer", label)
            size = count(sum(c["size"] for _, c in calls), "byte")
            fact = size if len(calls) == 1 else f"{len(calls)} uploads, {size}"
            step = Step(f"{words['title']}: {label}", fact, f"{words['text']} {what['text']}", calls[0][1]["place"])
            step.lane("cpu", ON, f"The renderer hands over {size}. It may change its own copy at once.")
            step.lane("driver", ON, "The write joins the queue. It is done before any commands submitted after it.")
            step.lane(
                "memory",
                ON,
                f"{size} go into the buffer.",
                "The driver first copies them into memory that both the CPU and the GPU can reach, and the GPU copies them "
                "on.",
            )
            self.add(step)
            for index, call in calls:
                buffer = self.objects[call["buffer"]]
                all_of_it = ", the whole buffer" if call["size"] == buffer["size"] else ""
                step.rows += [
                    ("Into", f"{self.link(buffer['id'])}, {count(buffer['size'], 'byte')} long"),
                    ("Bytes", f"{number(call['size'])} from byte {number(call['offset'])}{all_of_it}"),
                ]
                step.rows.append(("Called", self._called(index)))
                for other, old in ((o, c) for o, c in writes if o < index and c["buffer"] == call["buffer"]):
                    first = max(old["offset"], call["offset"])
                    last = min(old["offset"] + old["size"], call["offset"] + call["size"])
                    if first >= last:
                        raise ValueError(f"{label} is uploaded in parts, which the page has no words for")
                    span_ = f"bytes {number(first)} to {number(last - 1)}"
                    step_of[other].rows.append(("Written again", f"{span_}, in step {step.number}"))
                    step.rows.append(("Written before", f"{span_}, in step {step_of[other].number}"))
                    step.text += " " + what["twice"]
                step_of[index] = step
                self.use(buffer["id"], step, "write", "upload")

    def _called(self, index: int) -> str:
        """Where among the calls an upload was made."""
        frame = self.r["frame"]
        if not any(c["call"] == "createCommandEncoder" for c in frame[:index]):
            return "before the list was started"
        ends = [c for c in frame[:index] if c["call"] == "end"]
        if not ends:
            return "after the list was started, before its first pass"
        return f"while the list was being written, after the pass {escape(frame[ends[-1]['pass']]['label'])}"

    def _createCommandEncoder(self, index: int, call: dict) -> None:
        words = self.words.get("call", "createCommandEncoder")
        step = Step(words["title"], "", words["text"], call["place"])
        step.lane("cpu", ON, "The renderer makes the list and will fill it call by call.")
        step.lane(
            "driver", FREE, "The driver has to keep the calls until the list is closed.", "It sets the list up now."
        )
        self.add(step)

    def _begin(self, kind: str, index: int, call: dict) -> None:
        label = f"{call['label']} ({kind})"
        about = self.words.get("pass", label if label in self.words.all["pass"] else call["label"])
        self.groups.append((f"{kind.capitalize()} pass {call['label']}", about, []))
        self.bound = {"pass": call, "at": index, "groups": {}, "pipeline": None, "fresh": set(), "drew": False}
        self.bound |= {"buffers": {}, "step": None}

    def _beginComputePass(self, index: int, call: dict) -> None:
        self._begin("compute", index, call)

    def _beginRenderPass(self, index: int, call: dict) -> None:
        self._begin("render", index, call)
        words = self.words.get("call", "beginRenderPass")
        z, colors = call["depthStencil"], call["colors"]
        loads = [c["load"] for c in colors] + ([z["load"]] if z and not z["readOnly"] else [])
        cleared = all(load == "Clear" for load in loads)
        fact = "everything is cleared" if cleared else "old content is loaded"
        step = Step(words["title"], fact, words["text"], call["place"])
        step.lane("cpu", ON, "The renderer writes the start of the pass into the list.")
        step.lane("driver", FREE, NOTED, "It checks now that the attachments fit together.")
        if cleared:
            step.lane(
                "output",
                FREE,
                "The attachments get their clear values.",
                "On many phone GPUs this is much cheaper than loading old content.",
            )
        else:
            step.lane(
                "memory", FREE, "Old content is loaded.", "A tile-based GPU copies it into the memory of its tiles."
            )
        for i, c in enumerate(colors):
            t = self.texture_of(c["view"])
            value = f", to ({', '.join(f'{v:.3g}' for v in c['clear'])})" if c["load"] == "Clear" else ""
            step.rows.append((f"Colour {i}", f"{self.link(t['id'])}<br>{self.describe(t)}"))
            step.rows.append(("At the start", f"{kebab(c['load'])}{value}"))
            if c["resolve"] is not None:
                target = self.texture_of(c["resolve"])
                step.rows.append(("Resolves into", f"{self.link(target['id'])}<br>{self.describe(target)}"))
        if not colors:
            step.rows.append(("Colour", "none: the pass is only there for the depth"))
        if z:
            t = self.texture_of(z["view"])
            value = f", to {z['clear']:.3g}" if z["load"] == "Clear" else ""
            step.rows.append(("Depth", f"{self.link(t['id'])}<br>{self.describe(t)}"))
            start = "read only: draws may test it, but not change it" if z["readOnly"] else f"{kebab(z['load'])}{value}"
            step.rows.append(("At the start", start))
            if z["stencilLoad"] != "Undefined":
                value = f", to {z['stencilClear']}" if z["stencilLoad"] == "Clear" else ""
                step.rows.append(("Stencil", f"in the same texture; {kebab(z['stencilLoad'])}{value}"))
        self.add(step)
        for c in colors:
            self.use(
                self.texture_of(c["view"])["id"], step, "write" if c["load"] == "Clear" else "read", kebab(c["load"])
            )
        if z and not z["readOnly"]:
            self.use(
                self.texture_of(z["view"])["id"], step, "write" if z["load"] == "Clear" else "read", kebab(z["load"])
            )

    def describe(self, texture: dict) -> str:
        w, h, layers = texture["size"]
        parts = [
            f"{number(w)} × {number(h)}" + (f" × {layers}" if layers > 1 else ""),
            texture_format(texture["format"]),
        ]
        if texture["samples"] > 1:
            parts.append(f"{texture['samples']} samples a pixel")
        if texture["mips"] > 1:
            parts.append(f"{texture['mips']} sizes")
        return ", ".join(parts)

    def _setPipeline(self, index: int, call: dict) -> None:
        self.bound["pipeline"] = call["pipeline"]
        self.bound["fresh"].add("pipeline")

    def _setBindGroup(self, index: int, call: dict) -> None:
        self.bound["groups"][call["index"]] = call
        self.bound["fresh"].add(call["index"])

    def _setVertexBuffer(self, index: int, call: dict) -> None:
        self.bound["buffers"][call["slot"]] = call

    def _setIndexBuffer(self, index: int, call: dict) -> None:
        self.bound["buffers"]["index"] = call

    # ---- a dispatch ----------------------------------------------------------------------------------------------

    def _dispatch(self, index: int, call: dict) -> None:
        pipe = self.objects[self.bound["pipeline"]]
        words, stage = self.words.get("pipeline", self.pipeline_name(pipe)), pipe["compute"]
        shader = self.shader(stage)
        x, y, z = shader.workgroup(stage["entry"])
        each = x * y * z
        groups = call["groups"][0] * call["groups"][1] * call["groups"][2]
        if index not in self.together:  # one more of a step that is there already
            step = self.bound["step"]
        else:
            many = len(self.together[index])
            fact = count(groups, "workgroup") if many == 1 else f"{many} dispatches, one after another"
            step = Step(
                f"{self.words.get('call', 'dispatch')['title']}: {lower(words['title'])}",
                fact,
                f"{self.words.get('call', 'dispatch')['text']} {words['text']}",
                call["place"],
            )
            self.bound["step"] = step
            self.add(step)
            step.lane("cpu", ON, "The call writes the work into the list. Nothing runs yet.")
            step.lane("driver", FREE, NOTED, "It checks the call against the pipeline and what is bound now.")
            runs = "" if many > 1 else f" {count(groups * each, 'time')}, in groups of {number(each)}"
            step.lane(
                "compute",
                ON,
                f"<code>{escape(stage['entry'])}</code> runs{runs}. In which order the groups run is open.",
            )
            step.rows += [
                ("Pipeline", f"{escape(self.pipeline_name(pipe))} <span class=\"no\">{pipe['id']}</span>"),
                ("Compute shader", self._entry(stage)),
                ("Workgroup", f"{x} × {y} × {z} = {count(each, 'run')}"),
            ]
            step.extra = self._bindings_html(step, self._compute_bindings(pipe, shader), lambda key: "")
        size = " × ".join(number(g) for g in call["groups"])
        step.rows.append(("Workgroups", f"{size} = {number(groups)}, so {count(groups * each, 'run')}"))
        for b in self._compute_bindings(pipe, shader):
            if b["resource"] is not None:
                self.use(b["resource"], step, b["access"] or "bound", "compute shader" if b["access"] else "not read")
        step.wide += self._counters(stage["entry"]) if stage["entry"].startswith("cs_") else ""

    def _compute_bindings(self, pipe: dict, shader: Shader) -> list[dict]:
        access, out = shader.access(pipe["compute"]["entry"]), []
        for at, call in sorted(self.bound["groups"].items()):
            group = self.objects[call["group"]]
            layout = self.objects[group["layout"]]
            if (layout.get("ofPipeline", pipe["id"]) != pipe["id"]) or call["dynamicOffsets"]:
                raise ValueError("a bind group that the page cannot follow")
            # WebGPU made a layout without entries from the shader: it allows what the shader does.
            name = layout["label"] or f"of {self.pipeline_name(pipe)}"
            rules = {e["binding"]: e for e in layout.get("entries", [])}
            for e in group["entries"]:
                how, rule = access.get((at, e["binding"])), rules.get(e["binding"], {})
                b = {
                    "group": at,
                    "binding": e["binding"],
                    "layout": name,
                    "access": how,
                    "buffer": None,
                    "read": bool(how),
                }
                b["who"] = {"read": "read by the shader", "write": "written by the shader"}.get(how, "read and written")
                b["who"] = b["who"] if how else "bound, but this shader never uses it"
                if "buffer" in e:
                    o = self.objects[e["buffer"]]
                    uniform = rule["buffer"] == "Uniform" if rule else "Storage" not in o["usage"]
                    b |= {
                        "resource": o["id"],
                        "kind": "uniform" if uniform else "storage",
                        "size": f"{number(e['size'])} bytes",
                    }
                elif "view" in e:
                    o, view = self.texture_of(e["view"]), self.objects[e["view"]]
                    size = self.describe(o) + (
                        f"; size {view['mip'] + 1} of {o['mips']}" if o["mips"] > 1 and view["mips"] == 1 else ""
                    )
                    b |= {"resource": o["id"], "kind": "texture", "size": size}
                else:
                    raise ValueError("a sampler in a compute pass of the frame")
                b["label"] = o["label"]
                out.append(b)
        return out

    def _counters(self, entry: str) -> str:
        """What a culling pass counted, read back after the frame."""
        found = [w for b, w in self.written.items() if self.objects[b]["label"] == "adacpp.cull_counters"]
        if not found:
            return ""
        c = found[0]
        rows = [("Clusters kept for the first draws", c[0]), ("Triangles in them", c[1])]
        if entry == "cs_late":
            rows = [("Clusters newly kept", c[2]), ("Triangles in them", c[3])]
            rows += [
                ("Clusters hidden behind the pyramid", c[4]),
                ("Pieces of lines kept", c[5]),
                ("Of these, far away", c[6]),
            ]
        table = "".join(f"<div><dt>{name}</dt><dd>{number(value)}</dd></div>" for name, value in rows)
        note = (
            "The clusters hidden behind the pyramid can include some that the first draws drew already, so these numbers "
            "do not add up to all clusters."
            if entry == "cs_late"
            else "A cluster has several triangles, so fewer numbers have to go through the list."
        )
        return (
            f'<h4>What it found, read back after the frame</h4><dl class="rows">{table}</dl>'
            + f'<p class="note">{note}</p>'
        )

    # ---- a draw --------------------------------------------------------------------------------------------------

    def _amount(self, call: dict) -> dict:
        """How much a draw draws. For an indirect one: the counts that the GPU found in the buffer."""
        if call["call"] == "draw":
            return call
        if call["call"] == "drawIndexed":
            return call | {"vertices": call["indices"], "firstVertex": call["firstIndex"]}
        at = call["offset"] // 4
        return dict(
            zip(
                ("vertices", "instances", "firstVertex", "firstInstance"),
                self.written[call["buffer"]][at : at + 4],
                strict=True,
            )
        )

    def _drawIndirect(self, index: int, call: dict) -> None:
        self._draw(index, call)

    def _drawIndexed(self, index: int, call: dict) -> None:
        self._draw(index, call)

    def _draw(self, index: int, call: dict) -> None:
        pipe = self.objects[self.bound["pipeline"]]
        words, z = self.words.get("pipeline", self.pipeline_name(pipe)), pipe["depthStencil"]
        vertex, fragment = pipe["vertex"], pipe.get("fragment")
        vs, fs = self.shader(vertex), self.shader(fragment) if fragment else None
        faces = pipe["topology"] == "TriangleList" and z["write"]
        text = words["text"]
        if not faces and not self.bound["drew"] and "before_faces" in words:
            text += " " + words["before_faces"]
        self.bound["drew"] |= faces

        if index in self.together:
            draws, first = self.together[index], True
            step = Step("", "", text, call["place"])
            self.bound["step"] = step
            step.draws = []
            self.add(step)
        else:
            draws, step, first = None, self.bound["step"], False
        each, item = vs.vertices_per_item(vertex["entry"]), self.entry_words(vertex).get("item")
        fact, amount, starts = self._draw_words(call, pipe, vs, each, item)
        bindings = self._bindings(pipe, vs, fs)
        step.draws.append(
            {"index": index, "call": call, "pipe": pipe, "fact": fact, "bindings": bindings, "each": each, "item": item}
        )
        self._draw_uses(step, call, pipe, bindings)
        visible = [b for b in bindings if b["label"].startswith("adacpp.visible") and b["read"]]
        if visible and each and call["call"] == "draw":
            place = each * vs.items_per_place(vertex["entry"])
            slots = list(range(call["firstVertex"] // place, (call["firstVertex"] + call["vertices"]) // place))
            starts += f"<br>so it reads place {span(slots)} of {self.link(visible[0]['buffer'])}, counting from 0"
            at = self.bound["at"]
            if item == "cluster":
                self.cluster_vertices[at] = self.cluster_vertices.get(at, 0) + call["vertices"]

        if not first:
            other = lower(words["title"])
            if other not in step.kinds:
                step.kinds.append(other)
                step.text += " " + words["text"]
                self._another_kind(step, call, pipe, vs, fs, words["title"])
            if index == step.last:
                self._close_group(step)
            self.bound["fresh"] = set()
            return
        step.last, step.kinds, step.first_title = draws[-1], [lower(words["title"])], words["title"]
        if len(draws) == 1:
            step.title, step.fact = f"Draw: {lower(words['title'])}", fact

        self._draw_lanes(step, call, pipe, vs, fs)
        fresh = self.bound["fresh"]

        def since(key) -> str:
            return "" if key in fresh or len(draws) > 1 else ' <span class="same">as in the draw before</span>'

        how = {
            "draw": "direct: the CPU gives the counts",
            "drawIndexed": "indexed: the CPU gives the counts, and an index buffer says which vertices to join",
            "drawIndirect": f"indirect: the GPU takes the counts from {self.link(call['buffer']) if 'buffer' in call else ''}",
        }[call["call"]]
        step.rows = [("Call", how)]
        if len(draws) == 1:
            step.rows += [("Amount", amount), ("Starts at", starts)]
        step.rows += [
            (
                "Pipeline",
                f"{escape(self.pipeline_name(pipe))} <span class=\"no\">{pipe['id']}</span>{since('pipeline')}",
            ),
            ("Vertex shader", self._entry(vertex)),
            ("Fragment shader", self._entry(fragment) if fragment else "none: nothing but the depth is wanted"),
            ("Vertex buffers", self._vertex_buffers(step, vertex)),
            ("Shapes", f"{kebab(pipe['topology'])}, drops: {self._dropped(pipe)}"),
            (
                "Depth test",
                f"passes {self._nearer(z['compare'])}; {'writes' if z['write'] else 'does not write'} depth"
                + self._bias(z),
            ),
            ("Stencil", self._stencil(z)),
        ]
        if fragment:
            target = fragment["targets"][0]
            step.rows += [
                ("Blending", self._blend(target["blend"])),
                (
                    "Colour target",
                    f"{texture_format(target['format'])}, writes {', '.join(target['write']).lower() or 'nothing'}",
                ),
            ]
        step.rows.append(("Samples", f"{pipe['samples']} a pixel"))
        if len(draws) == 1:
            step.extra = self._bindings_html(step, bindings, since)
            step.figure = self._draw_picture(step)
        self.bound["fresh"] = set()

    def _another_kind(self, step: Step, call: dict, pipe: dict, vs: Shader, fs: Shader | None, title: str) -> None:
        """What is different for a further kind of draw in a step that holds several."""
        other = Step("", "", "")
        other.draws = step.draws
        self._draw_lanes(other, call, pipe, vs, fs)
        for key in {**step.lanes, **other.lanes}:
            old, new = step.lanes.get(key, (OFF, "", "")), other.lanes.get(key, (OFF, "", ""))
            if old[1] == new[1]:
                continue
            before = old[1] if old[1].startswith("<em>") else f"<em>{step.first_title}:</em> {old[1] or 'idle.'}"
            text = f"{before}<br><em>{title}:</em> {new[1] or 'idle.'}"
            state = old[0] if old[0] == new[0] else FREE if key == "early" else max(old[0], new[0])
            step.lane(key, state, text, old[2] or new[2])
        step.rows += [
            (
                title,
                f"{escape(self.pipeline_name(pipe))} <span class=\"no\">{pipe['id']}</span>, {kebab(pipe['topology'])}",
            ),
            ("Vertex shader", self._entry(pipe["vertex"])),
        ]
        if fs:
            step.rows.append(("Fragment shader", self._entry(pipe["fragment"])))

    def _draw_words(
        self, call: dict, pipe: dict, vs: Shader, each: int | None, item: str | None
    ) -> tuple[str, str, str]:
        """How much a draw draws, short and in full, and where it starts."""
        vertex, kind = pipe["vertex"], call["call"]
        instance = self.entry_words(vertex).get("instance")
        a = self._amount(call)
        if each and a["vertices"] % each:
            raise ValueError(f"{a['vertices']} vertices, not a multiple of {each}")
        shapes = {"LineList": (2, "line"), "PointList": (1, "point"), "TriangleList": (3, "triangle")}[pipe["topology"]]
        size, name = (each, item) if each else shapes
        fact = count(a["vertices"] // size, name)
        if a["instances"] > 1:
            fact = f"{count(a['instances'], instance)}, {fact} each"
        elif (0, 3) in vs.reads(vertex["entry"]) and each and kind == "draw":
            place = a["firstVertex"] // (each * vs.items_per_place(vertex["entry"]))
            fact += f", place {number(place)} in the list"
        elif instance:
            fact += f" of {instance} {number(a['firstInstance'])}"
        what = ("index", "indices") if kind == "drawIndexed" else ("vertex", "vertices")
        amount = f"{count(a['vertices'], *what)}, {count(a['instances'], 'instance')}"
        amount += f"<br>{number(each)} vertices for each {item}: {count(a['vertices'] // each, item)}" if each else ""
        starts = f"{what[0]} {number(a['firstVertex'])}, instance {number(a['firstInstance'])}"
        return fact, amount, starts

    def _close_group(self, step: Step) -> None:
        """The title, table and bindings of a step that holds many draws."""
        words = self.words.get("call", "draws")
        kinds = step.kinds
        step.title = (
            f"{len(step.draws)} draws: {' and '.join([', '.join(kinds[:-1]), kinds[-1]] if len(kinds) > 1 else kinds)}"
        )
        where = self.objects[step.draws[0]["call"]["buffer"]] if "buffer" in step.draws[0]["call"] else None
        step.fact = f"counts from {escape(where['label'])}" if where else self._places(step.draws)
        rows = []
        for d in step.draws:
            geometry = next((b for b in d["bindings"] if b["label"] == "adacpp.prim"), None)
            title = self.words.get("pipeline", self.pipeline_name(d["pipe"]))["title"]
            cells = [
                number(d["index"]),
                escape(title) if len(kinds) > 1 else None,
                self.link(geometry["resource"]) if geometry else "",
                d["fact"],
            ]
            cells.append(self._visible(d["index"], d))
            cells = [c for c in cells if c is not None]
            rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        head = ["Call", *(["Kind"] if len(kinds) > 1 else []), "Geometry", "Amount", "Seen"]
        step.wide = (
            f'<details class="inner"><summary><span class="t">{words["title"]}<small>{escape(words["text"])}</small></span></summary>'
            f'<div class="scroll"><table><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr>{"".join(rows)}</table></div></details>'
        )
        varies = {
            b["group"]
            for d in step.draws
            for b, a in zip(d["bindings"], step.draws[0]["bindings"], strict=False)
            if b["resource"] != a["resource"]
        }
        groups = " and ".join(f"group {g}" for g in sorted(varies))
        note = (
            f'<p class="note">Below are the bindings of the first draw. The others change only {groups}.</p>'
            if varies
            else ""
        )
        step.extra = note + self._bindings_html(step, step.draws[0]["bindings"], lambda key: "")
        step.figure = self._draw_picture(step)

    @staticmethod
    def _places(draws: list[dict]) -> str:
        if draws[0]["item"] != "cluster":
            objects = [d["call"]["firstInstance"] for d in draws]
            return f"of objects {number(min(objects))} to {number(max(objects))}"
        first = [d["call"]["firstVertex"] // d["each"] for d in draws]
        last = [(d["call"]["firstVertex"] + d["call"]["vertices"]) // d["each"] - 1 for d in draws]
        return f"places {number(min(first))} to {number(max(last))} in the list"

    def _visible(self, index: int, draw: dict) -> str:
        """Whether one draw of a group shows anything."""
        r = self.passes[self.bound["at"]].draws[index]
        if self._amount(draw["call"])["vertices"] == 0:
            return "no vertices"
        return (
            f"{number(r['changed'])} pixels"
            if r["changed"]
            else "depth only" if r.get("depth") else "nothing" if r["passed"] else "hidden or outside"
        )

    def _draw_picture(self, step: Step) -> str:
        """The picture after a step, and what the step changed in it or why it changed nothing."""
        pictures, at = self.passes[self.bound["at"]], self.bound["at"]
        found = pictures.step(step.number, [d["index"] for d in step.draws])
        amounts = [self._amount(d["call"])["vertices"] for d in step.draws]
        fragment = step.draws[0]["pipe"].get("fragment")
        writes_colour = fragment and fragment["targets"][0]["write"]
        depth_only = not self.bound["pass"]["colors"]
        text = f"{'The depth' if depth_only else 'The picture'} after this step."
        if found["changed"]:
            w, h = found["box"][2:]
            total = pictures.width * pictures.height
            part = found["changed"] / total * 100
            percent = f"{part:.1f} %" if part >= 0.05 else "less than 0.1 %"
            text += f" It changed {count(found['changed'], 'pixel')} ({percent} of the picture), within {number(w)} × {number(h)}."
            text += " The red line marks where." if w * h < total / 2 else ""
        elif not any(amounts):
            text += " It changed nothing: the culling left no vertices to draw."
        elif not writes_colour and not depth_only:
            text += (
                f" It changed no colour, only the stencil, in {count(found['stencil'], 'pixel')}. The small picture shows the "
                "stencil: light where it is not zero."
                if found["stencil"]
                else " It changed nothing: the stencil was zero everywhere already."
            )
        elif not any(found["passed"]):
            text += " It changed nothing: no sample came through the tests. What it draws is hidden, cut away or outside the picture."
        elif found["depth"]:
            text += f" It changed no colour, only the depth, in {count(found['depth'], 'pixel')}."
        else:
            text += " It changed nothing you can see: samples came through, but the picture is the same."
        if len(step.draws) > 1:
            idle = sum(not v for v in amounts)
            hidden = sum(bool(v) and not p for v, p in zip(amounts, found["passed"], strict=True))
            if idle:
                text += f" {count(idle, 'draw')} of the {len(amounts)} had no vertices."
            if hidden:
                text += (
                    f" {count(hidden, 'draw')} of the {len(amounts)} showed nothing: hidden, or outside the picture."
                )
        stencil = ""
        if found["stencil"] and not writes_colour:
            record = pictures.draws[step.draws[-1]["index"]]
            small, width = smaller(split(bytes.fromhex(record["stencilHex"]), 1), pictures.width, 2)
            key = f"stencil{step.number}"
            self.pictures[key] = {"image": whole(small, width, 16)}
            stencil = f'<figure class="lone small" data-image="{key}"></figure>'
        extra = " Light is near." if depth_only and pictures.start[0] == b"\0\0\0" else ""
        return f'<figure class="pic" data-pass="{at}" data-step="{step.number}"><figcaption>{text}{extra}</figcaption></figure>{stencil}'

    def _vertex_buffers(self, step: Step, vertex: dict) -> str:
        if not vertex["buffers"]:
            return "none: the vertex shader " + (
                "fetches its data itself from storage buffers (vertex pulling)"
                if self.shader(vertex).reads(vertex["entry"]) and vertex["entry"] not in ("vs", "vs_reset")
                else "makes the corners from their number alone"
            )
        parts = []
        for slot, layout in enumerate(vertex["buffers"]):
            formats = ", ".join(kebab(a["format"]) for a in layout["attributes"])
            parts.append(
                f"{self.link(self.bound['buffers'][slot]['buffer'])}, {layout['stride']} bytes for each vertex: {formats}"
            )
        index = self.bound["buffers"].get("index")
        if index:
            parts.append(f"indices from {self.link(index['buffer'])}, {kebab(index['format'])}")
        return "<br>".join(parts)

    def _draw_uses(self, step: Step, call: dict, pipe: dict, bindings: list[dict]) -> None:
        """What a draw reads and writes, for the map of resources."""
        begun, z = self.bound["pass"], pipe["depthStencil"]
        for b in bindings:
            if b["resource"] is not None and not any(
                u[0] == step.number and u[1] in ("read", "both") for u in self.uses.get(b["resource"], [])
            ):
                self.use(b["resource"], step, "read" if b["read"] else "bound", b["how"])
        if call["call"] == "drawIndirect":
            self.use(call["buffer"], step, "read", "counts of the draws")
        if pipe["vertex"]["buffers"]:
            for key, bound in self.bound["buffers"].items():
                self.use(bound["buffer"], step, "read", "indices" if key == "index" else "vertices")
        if begun["depthStencil"] and not (z["compare"] == "Always" and not z["write"] and self._no_stencil(z)):
            writes = z["write"] or not self._no_stencil(z)
            self.use(
                self.texture_of(begun["depthStencil"]["view"])["id"],
                step,
                "both" if writes else "read",
                "depth test" if self._no_stencil(z) else "stencil",
            )
        for c, t in zip(begun["colors"], pipe["fragment"]["targets"] if "fragment" in pipe else [], strict=True):
            if t["write"]:
                how = "blended" if t["blend"] else "colour"
                self.use(self.texture_of(c["view"])["id"], step, "both" if t["blend"] else "write", how)

    def _entry(self, stage: dict) -> str:
        constants = "".join(f", {k} = {v:.3g}" for k, v in stage["constants"].items())
        text = self.entry_words(stage)["text"]
        return f"<code>{escape(stage['entry'])}</code>{constants}<br><span class=\"why\">{escape(text)}</span>"

    @staticmethod
    def _dropped(pipe: dict) -> str:
        if pipe["topology"] != "TriangleList" or pipe["cull"] == "None":
            return "none"
        return f"triangles that show their {pipe['cull'].lower()}"

    @staticmethod
    def _nearer(compare: str) -> str:
        """The comparison in words. In the camera's passes the depth is reversed: greater is nearer. In those that look
        from the sun or from above it is not."""
        return {
            "Greater": "if nearer (greater)",
            "GreaterEqual": "if nearer or equally near (greater-equal)",
            "LessEqual": "if nearer or equally near (less-equal: in this pass, a small number is near)",
            "Always": "in any case (always)",
        }[compare]

    @staticmethod
    def _bias(z: dict) -> str:
        if not z["bias"] and not z["biasSlope"]:
            return ""
        if z["compare"] != "GreaterEqual" or (z["bias"] > 0) != (z["biasSlope"] > 0):
            raise ValueError("a depth bias that the page has no words for")
        where = "towards the camera" if z["bias"] > 0 else "away from the camera"
        amount = f"{z['bias']} smallest steps and {z['biasSlope']:.3g} × slope"
        return f"; shifted {where} by {amount}"

    def _stencil(self, z: dict) -> str:
        """The stencil state in words, for each side a triangle can show."""
        if self._no_stencil(z):
            return "not used"
        does = {"Keep": "leaves it", "Zero": "sets it to 0", "IncrementWrap": "adds 1", "DecrementWrap": "takes 1 away"}
        when = {
            "Always": "passes in any case",
            "NotEqual": "passes where it is not 0",
            "Undefined": "passes in any case",
        }
        said = []
        for face in ("stencilFront", "stencilBack"):
            state = z[face]
            if len({state["fail"], state["depthFail"], state["pass"]}) > 1:
                raise ValueError("a stencil state that the page has no words for")
            said.append(f"{when[state['compare']]}, then {does[state['pass']]}")
        return said[0] if said[0] == said[1] else f"front: {said[0]}<br>back: {said[1]}"

    @staticmethod
    def _no_stencil(z: dict) -> bool:
        """Whether the stencil state is the one that does nothing, which is also what an undefined value stands for."""
        idle = {"compare": "Always", "fail": "Keep", "depthFail": "Keep", "pass": "Keep"}
        return all(z[face][k] in (v, "Undefined") for face in ("stencilFront", "stencilBack") for k, v in idle.items())

    @staticmethod
    def _blend(blend: dict | None) -> str:
        if not blend:
            return "none: the new colour replaces the old"
        parts = [
            f"{name}: new × {kebab(b['src'])} {'+' if b['operation'] == 'Add' else kebab(b['operation'])} old × {kebab(b['dst'])}"
            for name, b in blend.items()
        ]
        return "<br>".join(parts)

    def _bindings(self, pipe: dict, vs: Shader, fs: Shader | None) -> list[dict]:
        """Everything bound for a draw, with what its layout allows and whether the pipeline's code names it."""
        out = []
        named = {"Vertex": vs.reads(pipe["vertex"]["entry"])}
        named["Fragment"] = fs.reads(pipe["fragment"]["entry"]) if fs else set()
        for at, layout in enumerate(self.objects[pipe["layout"]]["groups"]):
            group = self.objects[self.bound["groups"][at]["group"]]
            if group["layout"] != layout or self.bound["groups"][at]["dynamicOffsets"]:
                raise ValueError("a bind group that the page cannot follow")
            entries = {e["binding"]: e for e in self.objects[layout]["entries"]}
            for e in group["entries"]:
                rule = entries[e["binding"]]
                readers = [s for s in rule["visibility"] if (at, e["binding"]) in named[s]]
                who = " and ".join(s.lower() for s in readers)
                b = {"group": at, "binding": e["binding"], "read": bool(readers), "buffer": None}
                b |= {"layout": self.objects[layout]["label"], "how": f"{who} shader" if who else "not read"}
                b["who"] = f"for the {who} shader" if who else "bound, but this pipeline's shaders never read it"
                if "buffer" in e:
                    o = self.objects[e["buffer"]]
                    if rule["buffer"] not in ("Uniform", "ReadOnlyStorage"):
                        raise ValueError("a buffer that a draw may write")
                    kind = "uniform" if rule["buffer"] == "Uniform" else "storage, read only"
                    size = number(e["size"]) + (f" from {number(e['offset'])}" if e["offset"] else "") + " bytes"
                    b |= {"buffer": o["id"], "resource": o["id"], "kind": kind, "size": size}
                elif "view" in e:
                    o = self.texture_of(e["view"])
                    b |= {"resource": o["id"], "kind": "texture", "size": self.describe(o)}
                else:
                    o = self.objects[e["sampler"]]
                    compares = "" if o["compare"] == "Undefined" else ", compares depths"
                    b |= {"resource": None, "kind": "sampler", "size": f"{kebab(o['mag'])} filter{compares}"}
                b["label"] = o["label"]
                out.append(b)
        return out

    def _bindings_html(self, step: Step, bindings: list[dict], since) -> str:
        html, seen = [], None
        for b in bindings:
            if b["group"] != seen:
                if seen is not None:
                    html.append("</ul>")
                seen = b["group"]
                name = escape(self.words.get("layout", b["layout"])["text"])
                html.append(f'<h5>Group {seen}: {name}{since(seen)}</h5><ul class="binds">')
            name = self.link(b["resource"]) if b["resource"] is not None else escape(b["label"])
            html.append(
                f'<li{"" if b["read"] else " class=idle"}><b>{b["binding"]}</b> {name}<span>{b["kind"]}, {b["size"]}; {b["who"]}</span></li>'
            )
        return "".join(html) + ("</ul>" if html else "")

    def _draw_lanes(self, step: Step, call: dict, pipe: dict, vs: Shader, fs: Shader | None) -> None:
        z, fragment, many = pipe["depthStencil"], pipe.get("fragment"), len(self.together[step.draws[0]["index"]])
        call_, draw = ("Each call", "a draw") if many > 1 else ("The call", "the draw")
        step.lane("cpu", ON, f"{call_} writes {draw} into the list. Nothing is drawn yet.")
        step.lane("driver", FREE, NOTED, "It checks the draw against the pipeline and what is bound now.")
        if call["call"] == "drawIndirect":
            step.lane(
                "counts",
                ON,
                f"The counts are taken from {self.link(call['buffer'])}, where a compute shader has put them.",
            )
        entry, runs = f"<code>{pipe['vertex']['entry']}</code>", self._amount(call)
        if many > 1:
            step.lane("vertex", ON, f"{entry} runs for the vertices of each draw.")
        elif call["call"] == "drawIndexed":
            step.lane(
                "vertex",
                ON,
                f"{entry} runs for the vertices that the {count(call['indices'], 'index', 'indices')} name.",
                "A vertex that several triangles share is worked out once and used again while it is still at hand.",
            )
        else:
            times = count(runs["vertices"] * runs["instances"], "vertex", "vertices")
            step.lane("vertex", ON, f"{entry} runs for {times}.")
        shape = {"LineList": "lines", "PointList": "points", "TriangleList": "triangles"}[pipe["topology"]]
        drops = "" if self._dropped(pipe) == "none" else f" It drops {self._dropped(pipe)}."
        points = f" It checks {pipe['samples']} sample points in each pixel." if pipe["samples"] > 1 else ""
        step.lane(
            "raster",
            ON,
            f"Finds the pixels that the {shape} cover. What covers a pixel is called a fragment there.{points}{drops}",
        )
        self._test_lane(step, z, fs, fragment)

        if not fragment:
            step.lane("output", ON, "Where the depth test passes, it writes the depth. There is no colour.")
            return
        entry, target, late = fragment["entry"], fragment["targets"][0], ""
        if fs.writes_depth(entry):
            late = " It sets the depth itself, so the depth test has to wait for it."
        per_sample = fs.runs_per_sample(entry)
        rate = "once for each sample" if per_sample else "once for each pixel a shape covers, not for each sample"
        may = "must" if per_sample else "may"
        step.lane("fragment", ON, f"<code>{entry}</code> {may} run {rate}.{late}")
        color = "mixes the new colour with the old one" if target["blend"] else "replaces the old colour by the new one"
        if not target["write"]:
            color = "writes no colour"
        depth = "and writes the depth" if z["write"] else "and leaves the depth as it is"
        tests = "Where the tests pass" if z["compare"] != "Always" or self._tests_stencil(z) else "For every fragment"
        if not self._no_stencil(z):
            depth += ". It also changes the stencil"
        elif z["compare"] != "Always":
            tests = "Where the depth test passes"
        step.lane("output", ON, f"{tests}, it {color} {depth}.")

    @staticmethod
    def _tests_stencil(z: dict) -> bool:
        return any(z[face]["compare"] not in ("Always", "Undefined") for face in ("stencilFront", "stencilBack"))

    def _test_lane(self, step: Step, z: dict, fs: Shader | None, fragment: dict | None) -> None:
        """Whether depth and stencil can be tested before the fragment shader. By the rules of WebGPU they come after
        it, but where nothing can tell the difference, the hardware may turn that round."""
        can_fail = z["compare"] != "Always" or self._tests_stencil(z)
        writes = z["write"] or not self._no_stencil(z)
        if not fragment:
            step.lane("early", ON, "There is no fragment shader, so nothing has to be waited for.")
            return
        entry = fragment["entry"]
        discards = fs.discards(entry)
        written = "depth" if self._no_stencil(z) else "stencil" if not z["write"] else "depth and its stencil"
        if fs.writes_depth(entry) or not (can_fail or writes):
            step.lane("early", OFF, "")
        elif discards and writes:
            first = (
                "A hidden fragment may be dropped before it is shaded. But"
                if can_fail
                else "No fragment can fail the test, and"
            )
            step.lane(
                "early",
                FREE,
                f"{first} <code>{entry}</code> can throw a fragment away (discard), so its {written} may only be written "
                "after shading.",
            )
        elif discards:
            step.lane(
                "early",
                FREE,
                "A hidden fragment may be dropped before it is shaded. The draw writes no depth, so nothing has to wait "
                f"for it, although <code>{entry}</code> can throw a fragment away (discard).",
            )
        else:
            step.lane("early", ON, "A hidden fragment may be dropped before it is shaded.", "The GPU does so.")

    # ---- the end -------------------------------------------------------------------------------------------------

    def _end(self, index: int, call: dict) -> None:
        begun = self.bound["pass"]
        if begun["call"] == "beginComputePass":
            return
        words, z = self.words.get("call", "end"), begun["depthStencil"]
        resolved = [c for c in begun["colors"] if c["resolve"] is not None]
        kept, lost = [], []
        for c in begun["colors"]:
            (kept if c["store"] == "Store" else lost).append(self.texture_of(c["view"])["id"])
        if z and not z["readOnly"]:
            (kept if z["store"] == "Store" else lost).append(self.texture_of(z["view"])["id"])
        fact = "resolved, the rest discarded" if resolved and not kept else "stored" if kept else "discarded"
        fact = "resolved and stored" if resolved and kept else fact
        step = Step(words["title"], fact, words["text"], call["place"])
        step.lane("cpu", ON, "The renderer writes the end of the pass into the list.")
        step.lane("driver", FREE, NOTED, "It checks the pass as a whole now.")
        for c in resolved:
            source, target = self.texture_of(c["view"]), self.texture_of(c["resolve"])
            step.lane(
                "resolve",
                ON,
                f"The {source['samples']} samples of each pixel become one, in {self.link(target['id'])}.",
            )
            step.rows.append(("Resolved", f"{self.link(source['id'])} into {self.link(target['id'])}"))
        if resolved or kept:
            step.lane(
                "memory",
                FREE,
                "What is kept has to end up in the texture's own memory.",
                "A tile-based GPU writes it there now, tile by tile. Others may have had it there all along.",
            )
        for number_ in kept:
            step.rows.append(("Stored", self.link(number_)))
        for number_ in lost:
            step.rows.append(("Discarded", self.link(number_)))
        if z and z["readOnly"]:
            step.rows.append(("Unchanged", self.link(self.texture_of(z["view"])["id"])))
        if self.bound["fresh"]:
            groups = [f"bind group {g}" for g in sorted(g for g in self.bound["fresh"] if g != "pipeline")]
            step.rows.append(
                ("Set, not used", f"{', '.join(groups)} is set once more after the last draw; no draw uses it")
            )
        self.add(step)
        for c in resolved:
            self.use(self.texture_of(c["view"])["id"], step, "read", "resolve")
            self.use(self.texture_of(c["resolve"])["id"], step, "write", "resolve")
        step.extra = self._pictures(call["pass"], lost)

    def _pictures(self, begin: int, lost: list[int]) -> str:
        html = []
        for p in self.r["pictures"]:
            if p["pass"] != begin:
                continue
            what = {
                "resolved": "The picture after the resolve",
                "color": "The colour as stored",
                "depth": "The depth as stored",
            }[p["of"]]
            name = f"{what}, in {self.link(p['texture'])}"
            if p["of"] == "depth":
                # The number the depth was cleared to stands for nothing there: it is the farthest.
                lo, hi = p["depth"]
                near, far = (hi, lo) if self.bound["pass"]["depthStencil"]["clear"] == 0 else (lo, hi)
                name += f". Grey from the farthest ({far:.3g}) to the nearest ({near:.3g}); where nothing was drawn it is black"
            key = f"{begin}{p['of']}"
            if p["of"] == self.r_of(begin):
                figure = (
                    f'<figure class="pic" data-pass="{begin}" data-step="end"><figcaption>{name}.</figcaption></figure>'
                )
            elif p["of"] == "color":
                continue  # the same picture as the resolved one, but for the samples
            else:
                self.pictures[key] = {"image": whole(split(bytes.fromhex(p["hex"]), p["channels"]), p["width"], 32)}
                figure = f'<figure class="lone" data-image="{key}"><figcaption>{name}.</figcaption></figure>'
            html.append(figure)
        if lost:
            names = " and ".join(self.link(n) for n in lost)
            html.append(
                f'<p class="note">There is no picture of {names}: the pass discards {"them" if len(lost) > 1 else "it"}, so nothing is left to look at.</p>'
            )
        return "".join(html)

    def r_of(self, begin: int) -> str:
        """What the pictures of a pass show: the resolved picture, a colour that is not resolved, or the depth."""
        return next(r["of"] for r in self.r["steps"] if r["pass"] == begin)

    @property
    def scene(self) -> dict:
        return self.words.get("scene", self.r["about"]["scene"])

    def _finish(self, index: int, call: dict) -> None:
        self.groups.append(("Hand over", {"line": "The list is closed and goes to the GPU."}, []))
        words = self.words.get("call", "finish")
        step = Step(words["title"], "", words["text"], call["place"])
        step.lane("cpu", ON, "The renderer closes the list.")
        step.lane(
            "driver",
            ON,
            "A mistake in any of the calls comes out here at the latest: the list then becomes an unusable one.",
            "It checks the calls one by one before this. It turns them into the GPU's own commands here, or did so call by "
            "call.",
        )
        self.add(step)

    def _submit(self, index: int, call: dict) -> None:
        words = self.words.get("call", "submit")
        step = Step(words["title"], count(len(call["commandBuffers"]), "command buffer"), words["text"], call["place"])
        step.lane("cpu", ON, "The renderer hands the command buffer over and goes on.")
        uploads = [s.number for s in self.steps if s.title.startswith(self.words.get("call", "writeBuffer")["title"])]
        after = f" It runs after the uploads (steps {span(uploads)})." if uploads else ""
        step.lane("driver", ON, f"The command buffer joins the queue.{after}")
        inside = [s.number for name, _, steps in self.groups if " pass " in name for s in steps]
        step.rows = [("Starts the GPU's part of", f"steps {span(inside)}")]
        self.add(step)


def page_file(scene: str) -> str:
    return f"render-frame-{scene}.html"


class Page:
    def __init__(self, recording: dict, words: Explanations, version: dict):
        self.r, self.words, self.version = recording, words, version
        self.frame = Frame(recording, words)

    def html(self) -> str:
        template = (HERE / "page.html").read_text(encoding="utf-8")
        parts = {
            "TITLE": escape(self.frame.scene["title"]),
            "SCENE": escape(self.frame.scene["text"]),
            "PICTURE": self.picture(),
            "FACTS": self.facts(),
            "TRACES": self.traces(),
            "STEPS": self.steps(),
            "RESOURCES": self.resources(),
            "BEFORE": self.before(),
            "ABOUT": self.about(),
            "RECORDING": facts_text({"version": [self.version]} | facts_of(self.r)),
            "VERSION": self.shows(),
            "OTHERS": self.others(),
            "STORY": self.story(),
            "PICTURES": self.pictures(),
        }
        if missing := parts.keys() - set(PLACE.findall(template)):
            raise ValueError(f"page.html has no place for {', '.join(sorted(missing))}")
        return PLACE.sub(lambda m: parts[m[1]], template)

    def picture(self) -> str:
        last = [p for p in self.r["pictures"] if p["of"] != "depth"][-1]
        image = whole(split(bytes.fromhex(last["hex"]), last["channels"]), last["width"], 256)
        alt = f"The finished picture. {escape(self.frame.scene['text'])}"
        return f'<img src="{image}" width="{last["width"]}" height="{last["height"]}" alt="{alt}">'

    def others(self) -> str:
        """Links to the pages of the other scenes, which are files beside this one."""
        links = []
        for scene, words in self.words.all["scene"].items():
            here = scene == self.r["about"]["scene"]
            name = escape(words["title"])
            file = page_file(scene)
            links.append(
                f"<li><b>{name}</b><small>this page</small></li>"
                if here
                else f'<li><a href="{file}">{name}<small>{file}</small></a></li>'
            )
        return "".join(links)

    def pictures(self) -> str:
        """The pictures of the steps as data: the page's script draws those of a step when it is opened."""
        out, before = dict(self.frame.pictures), None
        for begin, pictures in self.frame.passes.items():
            same = str(before) if before and pictures.follows(self.frame.passes[before]) else None
            out[str(begin)] = pictures.data(same)
            before = begin
        return json.dumps(out, separators=(",", ":"))

    def story(self) -> str:
        """How the data goes from pass to pass, for a scene that has words for it."""
        scene = self.r["about"]["scene"]
        if scene not in self.words.all["story"]:
            return ""
        words, items = self.words.get("story", scene), []
        for part in words["parts"]:
            number_, uses = next(
                (n, u) for n, u in self.frame.uses.items() if self.frame.objects[n]["label"] == part["of"]
            )
            dl = "".join(
                f'<div><dt>{title}</dt><dd class="jumps">{self.jumps(steps)}</dd></div>'
                for title, wanted in (("Written in", ("write", "both")), ("Read in", ("read", "both")))
                if (steps := [s for s, access, _ in uses if access in wanted])
            )
            items.append(
                f'<li><h3>{self.frame.link(number_)}</h3><p>{escape(part["text"])}</p><dl class="rows">{dl}</dl></li>'
            )
        return (
            f'<section><h2>{escape(words["title"])}</h2><p>{escape(words["intro"])}</p>'
            f'<ol class="story">{"".join(items)}</ol><p>{escape(words["outro"])}</p></section>'
        )

    def facts(self) -> str:
        frame = self.r["frame"]
        calls = [c["call"] for c in frame]
        renders, computes = calls.count("beginRenderPass"), calls.count("beginComputePass")
        facts = [
            (number(len(calls)), "calls to the GPU's interface"),
            (number(renders), "render pass" if renders == 1 else "render passes"),
            (number(sum(c.startswith("draw") for c in calls)), "draws"),
            (number(sum(c["size"] for c in frame if c["call"] == "writeBuffer")), "bytes uploaded"),
        ]
        if computes:
            facts.insert(1, (number(computes), "compute pass" if computes == 1 else "compute passes"))
        cells = "".join(f"<div><dt>{what}</dt><dd>{value}</dd></div>" for value, what in facts)
        return f'<dl class="facts">{cells}</dl><p>{self.amounts()}</p>'

    def amounts(self) -> str:
        """How the number of vertices goes with the triangles, for the passes that draw the model."""
        st, frame = self.r["about"]["stats"], self.frame
        if st["gpuCulled"]:
            return (
                "The CPU does not know how much this frame draws: the GPU works it out. "
                + "These numbers were read back afterwards. "
                + " ".join(map(self.asked, frame.passes))
                + " Every cluster takes the same number of vertices, and the spare ones collapse to nothing."
            )
        main = [at for at in frame.passes if self.r["frame"][at]["label"] == "adacpp.main"]
        asked = frame.cluster_vertices[main[0]]
        each = asked // st["clustersDrawn"]
        text = (
            f"The faces of this frame are {count(st['trianglesDrawn'], 'triangle')}, but the vertex stage is asked for "
            f"{count(asked // 3, 'triangle')}"
        )
        vs = {d["each"] for s in frame.steps for d in getattr(s, "draws", []) if d["item"] == "cluster"}
        if vs == {each}:
            text += f": {number(st['clustersDrawn'])} × {number(each)} = {number(asked)} vertices."
        else:
            (each,) = vs
            text += (
                f": {number(asked)} vertices, for {count(asked // each, 'cluster')} of {number(each)}. Only "
                f"{number(st['clustersDrawn'])} clusters are different ones: some are drawn more than once."
            )
        return text + " Every cluster takes the same number of vertices, and the spare ones collapse to nothing."

    def asked(self, begin: int) -> str:
        """How the vertices that a pass was asked for are made up of clusters and lines."""
        draws = [d for s in self.frame.steps for d in getattr(s, "draws", []) if d["call"]["pass"] == begin]
        every = sum(self.frame._amount(d["call"])["vertices"] for d in draws)
        faces = [d for d in draws if d["item"] == "cluster"]
        others = {self.frame.pipeline_name(d["pipe"]) for d in draws if d["item"] != "cluster"}
        if strange := sorted(name for name in others if not re.search("line|edge|wide", name)):
            raise ValueError(f"the page has no words for the vertices of {strange[0]} in a frame that the GPU culls")
        (each,) = {d["each"] for d in faces}
        clusters = sum(self.frame._amount(d["call"])["vertices"] for d in faces)
        return (
            f"The pass {self.r['frame'][begin]['label']} was asked for {count(every, 'vertex', 'vertices')}. "
            f"Its {number(clusters // each)} clusters take {number(each)} each, together {number(clusters)}. The other "
            f"{number(every - clusters)} belong to lines."
        )

    def traces(self) -> str:
        """Each unit as a signal over the steps: high where it works, half where the hardware may choose."""
        steps, html, never = self.frame.steps, [], []
        for key, name, family in LANES:
            states = [s.lanes.get(key, (OFF, "", ""))[0] for s in steps]
            path, last = "M0 19", 19
            for i, state in enumerate(states):
                y = {OFF: 19, FREE: 10, ON: 2}[state]
                path += (f"V{y}" if y != last else "") + f"H{(i + 1) * 10}"
                last = y
            busy = [str(i + 1) for i, state in enumerate(states) if state]
            if not busy:
                never.append(name.lower())
                continue
            may = "" if ON in states else f", if the {'driver' if key == 'driver' else 'hardware'} chooses"
            said = f"{len(busy)} of {len(steps)} steps{may}"
            html.append(
                f'<div class="trace {family}"><span>{name}</span><em>{said}</em>'
                f'<svg viewBox="0 0 {len(steps) * 10} 21" preserveAspectRatio="none" aria-hidden="true">'
                f'<path class="area" d="{path}V19H0Z"/><path class="edge" d="{path}"/></svg></div>'
            )
        every = 1 if len(steps) <= 20 else 5
        ticks = "".join(f"<i>{s.number if s.number % every == 0 else ''}</i>" for s in steps)
        idle = f'<p class="idle">Not used in this frame: {", ".join(never)}.</p>' if never else ""
        return (
            f'<div class="traces" style="--n:{len(steps)}">{"".join(html)}<div class="ticks" aria-hidden="true">{ticks}</div>'
            f'<div class="cursor" hidden></div></div>{idle}'
        )

    def steps(self) -> str:
        html, begins = [], iter(self.frame.passes)
        for name, about, steps in self.frame.groups:
            image, kind = "", name.split(" ")[0].lower()
            if name.startswith("Render pass"):
                p = self.frame.passes[next(begins)]
                block = max(1, p.width // 160)
                small, width = smaller(p.now, p.width, block)
                size = f'width="{width}" height="{len(small) // width}"'
                image = f'<img src="{whole(small, width, 32)}" {size} loading="lazy" alt="">'
            text = f"<p>{escape(about['text'])}</p>" if "text" in about else ""
            if "empty" in about and not any(hasattr(s, "draws") for s in steps):
                text += f"<p>{escape(about['empty'])}</p>"
            if about.get("order"):
                text += self.order()
            ids = span([steps[0].number, steps[-1].number]) if len(steps) > 1 else str(steps[0].number)
            many = "steps" if len(steps) > 1 else "step"
            html.append(
                f'<details class="phase {kind}"><summary><span class="t">{escape(name).replace("_", "_<wbr>")}<span class="line">{escape(about["line"])}</span>'
                f"<small>{many} {ids}</small></span>{image}</summary>"
                f'<div class="inside">{text}<ol>' + "\n".join(self.step(s) for s in steps) + "</ol></div></details>"
            )
        return "".join(html)

    def order(self) -> str:
        """The fixed order of the draws, with the steps of this frame that belong to each part of it."""
        words, at = self.words.get("order", "draws"), 0
        parts, begin = words["parts"], None
        steps: list[list[int]] = [[] for _ in parts]
        for step in self.frame.steps:
            for draw in getattr(step, "draws", []):
                name, inside = self.frame.pipeline_name(draw["pipe"]), draw["call"]["pass"]
                label = self.r["frame"][inside]["label"]
                if label not in IN_ORDER:
                    continue
                if inside != begin and label == "late":  # faces once more
                    at = next(i for i, part in enumerate(parts) if "adacpp.tri_single" in part["of"])
                begin = inside
                found = next((i for i in range(at, len(parts)) if name in parts[i]["of"]), None)
                if found is None:
                    raise ValueError(
                        f"a draw of {name} comes where the order of the draws in explanations.toml has none"
                    )
                at = found
                if step.number not in steps[at]:
                    steps[at].append(step.number)
        items = "".join(
            (
                f'<li>{escape(part["text"])} <span class="jumps">{self.jumps(found)}</span></li>'
                if found
                else f'<li class="none">{escape(part["text"])} <em>(not in this frame)</em></li>'
            )
            for part, found in zip(parts, steps, strict=True)
        )
        return (
            f'<div class="order"><h4>{escape(words["title"])}</h4><p>{escape(words["text"])}</p><ol>{items}</ol></div>'
        )

    def step(self, s: Step) -> str:
        glyph = "".join(f'<i class="{family} s{s.lanes.get(key, (OFF,))[0]}"></i>' for key, _, family in LANES)
        work, idle = [], []
        for key, name, family in LANES:
            state, why, usual = s.lanes.get(key, (OFF, "", ""))
            if state == OFF:
                idle.append(name.lower() if name != "CPU" else name)
                continue
            who = "driver" if key == "driver" else "hardware"
            tag = "" if state == ON else f' <span class="tag">the {who} chooses</span>'
            more = f'<p class="usual"><span class="tag">Usual, not guaranteed</span> {usual}</p>' if usual else ""
            work.append(f'<li class="{family} s{state}"><b>{name}</b>{tag}<p>{why}</p>{more}</li>')
        rows = "".join(f"<div><dt>{escape(name)}</dt><dd>{value}</dd></div>" for name, value in s.rows)
        source = self.source(s.place) if s.place is not None else ""
        at = s.number
        step_links = []
        if at > 1:
            step_links.append(f'<a href="#s{at - 1}">Step {at - 1}</a>')
        if at < len(self.frame.steps):
            step_links.append(f'<a href="#s{at + 1}">Step {at + 1}</a>')
        exact = f'<h4>Exactly</h4><dl class="rows">{rows}</dl>' if rows else ""
        return (
            f'<li><details id="s{at}" data-step="{at}"><summary><span class="n">{at}</span>'
            f'<span class="t">{escape(s.title)}<small>{s.fact}</small></span><span class="glyph" aria-hidden="true">{glyph}</span></summary>'
            f'<div class="body"><p class="what">{escape(s.text)}</p>{s.figure}<div class="cols"><div><h4>Who does the work</h4><ul class="work">{"".join(work)}</ul>'
            f'<p class="idle">Idle: {", ".join(idle)}.</p></div><div>{exact}{s.extra}{source}</div></div>{s.wide}'
            f'<nav aria-label="Steps">{"".join(step_links)}</nav></div></details></li>'
        )

    def source(self, place: int) -> str:
        found = self.frame.functions(place)
        name, file = found[0]
        callers = "".join(f"<li><code>{escape(n)}</code></li>" for n, _ in found[1:])
        chain = f'<p class="why">Called by, going outwards:</p><ol class="chain">{callers}</ol>' if callers else ""
        return f"<h4>In the source</h4><p><code>{escape(name)}</code> in <code>{escape(file)}</code></p>{chain}"

    def resources(self) -> str:
        frame, steps = self.frame, len(self.frame.steps)
        writes: dict[int, list[int]] = {}
        for c in self.r["before"]:
            if c["call"] == "writeBuffer":
                writes.setdefault(c["buffer"], []).append(c["size"])
            elif c["call"] == "writeTexture":
                writes.setdefault(c["to"]["texture"], []).append(c["size"])
        alike: dict[tuple, list[int]] = {}  # those with the same label, kind and uses are one entry
        for number_, uses in frame.uses.items():
            o = frame.objects[number_]
            key = (o["label"], o["kind"], tuple((step, access) for step, access, _ in uses))
            alike.setdefault(key, []).append(number_)
        cards: dict[tuple[bool, str], list[str]] = {}
        for (label, kind, _), numbers in alike.items():
            uses, objects = frame.uses[numbers[0]], [frame.objects[n] for n in numbers]
            if kind == "buffer":
                size = count(sum(o["size"] for o in objects), "byte") + (" in all" if len(numbers) > 1 else "")
            else:
                size = frame.describe(objects[0])
            by: dict[int, str] = {}
            for step, access, _ in uses:
                by[step] = (
                    access if by.get(step, "bound") in ("bound", access) else "both" if access != "bound" else by[step]
                )
            cells = "".join(f'<i class="{by.get(i + 1, "")}"></i>' for i in range(steps))
            lists = []
            for title, wanted in (
                ("Written in", ("write", "both")),
                ("Read in", ("read", "both")),
                ("Bound, not read", ("bound",)),
            ):
                chosen = [(step, how) for step, access, how in uses if access in wanted]
                if chosen:
                    hows = ", ".join(dict.fromkeys(how for _, how in chosen)) if wanted != ("bound",) else ""
                    at = list(dict.fromkeys(step for step, _ in chosen))
                    lists.append(
                        f'<div><dt>{title}</dt><dd class="jumps">{self.jumps(at)}<span>{hows}</span></dd></div>'
                    )
            old = [n for number_ in numbers for n in writes.get(number_, [])]
            if old:
                lists.append(
                    f"<div><dt>Before the frame</dt><dd>{count(len(old), 'upload')}, {number(sum(old))} bytes in all</dd></div>"
                )
            words = self.words.get(kind, label)
            names = ", ".join(f'<span class="no" id="r{n}">{n}</span>' for n in numbers)
            many = f"{len(numbers)} {kind}s" if len(numbers) > 1 else kind
            cards.setdefault((not words.get("stands_out", False), label), []).append(
                f'<div class="one"><p class="size">{names} {many}, {size}</p>'
                f'<div class="cells" aria-hidden="true">{cells}</div><dl class="rows">{"".join(lists)}</dl></div>'
            )
        html = []
        for (plain, label), ones in sorted(cards.items(), key=lambda c: c[0][0]):
            kinds = [
                k
                for k in ("buffer", "texture")
                if ones and any(o.get("label") == label and o["kind"] == k for o in frame.objects)
            ]
            text = escape(self.words.get(kinds[0], label)["text"])
            html.append(
                f'<li class="res{"" if plain else " out"}"><h3>{escape(label)}</h3><p>{text}</p>{"".join(ones)}</li>'
            )
        return '<ul class="resources">' + "\n".join(html) + "</ul>"

    @staticmethod
    def jumps(steps: list[int]) -> str:
        """Links to steps; a run of them is one link, to its first."""
        runs: list[list[int]] = []
        for step in dict.fromkeys(steps):
            if runs and step == runs[-1][-1] + 1:
                runs[-1].append(step)
            else:
                runs.append([step])
        return "".join(
            f'<a href="#s{r[0]}" aria-label="step {span(r)}">{r[0] if len(r) == 1 else f"{r[0]}–{r[-1]}"}</a>'
            for r in runs
        )

    def before(self) -> str:
        """What the frame uses but does not make, by kind and by the function that made it."""
        names = {
            "buffer": ("Buffers", "Plain stretches of the GPU's memory."),
            "texture": ("Textures", "Pictures in the GPU's memory."),
            "view": ("Views", "Say which part of a texture is meant."),
            "computePipeline": ("Compute pipelines", "A compute shader, ready to run."),
            "sampler": ("Samplers", "Say how a texture is read between its points."),
            "shader": ("Shader modules", "The programs, as text."),
            "renderPipeline": (
                "Render pipelines",
                "Shaders with every fixed setting of a draw. Costly to make, so they are kept.",
            ),
            "bindGroupLayout": ("Bind group layouts", "Say what goes in which place of a bind group."),
            "pipelineLayout": ("Pipeline layouts", "Say which bind groups a pipeline takes."),
            "bindGroup": ("Bind groups", "Buffers and textures tied together, ready for a draw."),
        }
        found: dict[str, dict[tuple[str, str], int]] = {}
        for o in self.r["objects"]:
            if o["made"] != "before" or o["kind"] in ("commandEncoder", "commandBuffer"):
                continue
            label = o["label"]
            if o["kind"] == "view" and not label:
                label = f"of {self.frame.objects[o['texture']]['label']}"
            elif o["kind"] == "bindGroupLayout" and not label:
                label = f"of {self.frame.pipeline_name(self.frame.objects[o['ofPipeline']])}"
            elif not label:
                label = self.frame.pipeline_name(o) if "Pipeline" in o["kind"] else "without a name"
            key = (label, self.frame.functions(o["place"])[0][0])
            kinds = found.setdefault(o["kind"], {})
            kinds[key] = kinds.get(key, 0) + 1
        html = []
        for kind, (name, text) in names.items():
            if kind not in found:
                continue
            made = found.pop(kind)
            items = "".join(
                f"<li>{escape(label)}{f' × {n}' if n > 1 else ''} <small>{escape(function)}</small></li>"
                for (label, function), n in made.items()
            )
            html.append(
                f"<details><summary><span class=t>{name}<small>{text}</small></span><span class=n>{sum(made.values())}</span></summary><ul class=made>{items}</ul></details>"
            )
        if found:
            raise ValueError(f"objects of a kind the page does not know: {', '.join(found)}")
        return "".join(html)

    def shows(self) -> str:
        """Which renderer the page shows (see pages.version)."""
        v = self.version
        at = (
            f"commit <code>{escape(v['commit'][:10])}</code> of {escape(v['date'])}, the last one that changed src/render"
            if v["commit"]
            else "a commit that is not known"
        )
        more = ", with changes that are in no commit" if v["changed"] else ""
        return f"Shows the renderer of version {escape(v['version'])}, at {at}{more}. The code may have moved on since."

    def about(self) -> str:
        a = self.r["about"]
        return f"{a['width']} × {a['height']} pixels, drawn by {escape(a['adapter']['device'])} through {escape(a['adapter']['backend'].capitalize())}"
