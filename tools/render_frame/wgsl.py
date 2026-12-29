"""What a WGSL entry point can do, read from its text: enough of the language for the renderer's own shaders."""

import re


def _block(text: str, at: int) -> int:
    """The index after the brace that closes the one at `at`."""
    depth = 0
    for i in range(at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return i + 1
    raise ValueError("unbalanced braces")


class Shader:
    """A module with its override constants set. Code behind a constant that is off is left out."""

    def __init__(self, text: str, constants: dict[str, float]):
        text = re.sub(r"//[^\n]*", "", text)
        for name, value in constants.items():
            if value == 0:
                text = self._without(text, name)
        self.numbers = {m[1]: int(m[2]) for m in re.finditer(r"\bconst\s+(\w+)\s*:\s*u32\s*=\s*(\d+)u\s*;", text)}
        self.bindings = {
            m[4]: (int(m[1]), int(m[2]), (m[3] or "").replace(" ", ""))
            for m in re.finditer(r"@group\((\d+)\)\s*@binding\((\d+)\)\s*var\s*(<[^>]*>)?\s*(\w+)\s*:", text)
        }
        self.structs = {}
        for m in re.finditer(r"\bstruct\s+(\w+)\s*\{", text):
            self.structs[m[1]] = text[m.end() : _block(text, m.end() - 1) - 1]
        self.functions = {}
        for m in re.finditer(r"\bfn\s+(\w+)\s*\(", text):
            start = text.index("{", m.end())
            self.functions[m[1]] = (text[m.end() : start], text[start : _block(text, start)])
        self.groups = {
            m[2]: m[1]
            for m in re.finditer(r"@workgroup_size\(([^)]*)\)[^{;]*?\bfn\s+(\w+)", text)
            if m[2] in self.functions
        }

    @staticmethod
    def _without(text: str, name: str) -> str:
        """`text` without the blocks that run only if the constant `name` holds."""
        head = re.compile(rf"\bif\s*\(\s*{name}\b(\s*&&[^{{]*)?\s*\)\s*\{{|\bfor\s*\([^;{{]*;\s*{name}\s*&&[^{{]*\{{")
        while m := head.search(text):
            end = _block(text, m.end() - 1)
            if re.match(r"\s*else\b", text[end:]):
                raise ValueError(f"an else after a block of {name}")
            text = text[: m.start()] + text[end:]
        return text

    def reached(self, entry: str) -> list[str]:
        """The functions that `entry` can call, itself first."""
        found = [entry]
        for name in found:
            for called in re.findall(r"\b(\w+)\s*\(", self.functions[name][1]):
                if called in self.functions and called not in found:
                    found.append(called)
        return found

    def _code(self, entry: str) -> str:
        return "\n".join(self.functions[name][1] for name in self.reached(entry))

    def discards(self, entry: str) -> bool:
        return re.search(r"\bdiscard\b", self._code(entry)) is not None

    def _builtin(self, entry: str, name: str) -> bool:
        """Whether the entry point takes or gives the builtin `name`, itself or in a struct."""
        signature = self.functions[entry][0]
        used = [body for struct, body in self.structs.items() if re.search(rf"\b{struct}\b", signature)]
        return any(re.search(rf"@builtin\(\s*{name}\s*\)", part) for part in [signature, *used])

    def writes_depth(self, entry: str) -> bool:
        return self._builtin(entry, "frag_depth")

    def runs_per_sample(self, entry: str) -> bool:
        signature = self.functions[entry][0]
        used = [body for struct, body in self.structs.items() if re.search(rf"\b{struct}\b", signature)]
        return self._builtin(entry, "sample_index") or any(re.search(r"@interpolate\([^)]*\bsample\b", b) for b in used)

    def reads(self, entry: str) -> set[tuple[int, int]]:
        """The (group, binding) of what the entry point's code names. A name of its own hides a global one."""
        found = set()
        for name in self.reached(entry):
            signature, body = self.functions[name]
            own = set(re.findall(r"\b(?:let|var)\s+(\w+)", body)) | set(re.findall(r"(\w+)\s*:", signature))
            for word in set(re.findall(r"(?<![.\w])([A-Za-z_]\w*)", body)) - own:
                if word in self.bindings:
                    found.add(self.bindings[word][:2])
        return found

    def vertices_per_item(self, entry: str) -> int | None:
        """How many vertices the entry point draws an item with, where it divides the vertex number by that."""
        for name in self.reached(entry):
            if m := re.search(r"\bline_at\(\s*vid\s*,\s*(\d+)u\s*\)", self.functions[name][1]):
                return int(m[1])
            if m := re.search(r"\bvid\s*/\s*(?:(\d+)u|([A-Z_]+))", self.functions[name][1]):
                return int(m[1]) if m[1] else self.numbers[m[2]]
        return None

    def items_per_place(self, entry: str) -> int:
        """How many of those items one place in the list of visible things stands for: lines are listed in pieces."""
        found = any(re.search(r"\bline_at\(\s*vid\b", self.functions[name][1]) for name in self.reached(entry))
        return self.numbers["LINE_CHUNK"] if found else 1

    def workgroup(self, entry: str) -> list[int]:
        """How many runs a workgroup of a compute entry point has, in each direction."""
        sizes = [part.strip().rstrip("ui") for part in self.groups[entry].split(",") if part.strip()]
        return ([int(size) if size.isdigit() else self.numbers[size] for size in sizes] + [1, 1])[:3]

    def access(self, entry: str) -> dict[tuple[int, int], str]:
        """What the entry point does with each thing its code names: "read", "write" or "both"."""
        found: dict[tuple[int, int], set[str]] = {}
        for name in self.reached(entry):
            signature, body = self.functions[name]
            own = set(re.findall(r"\b(?:let|var)\s+(\w+)", body)) | set(re.findall(r"(\w+)\s*:", signature))
            for m in re.finditer(r"(?<![.\w])([A-Za-z_]\w*)", body):
                if m[1] in self.bindings and m[1] not in own:
                    found.setdefault(self.bindings[m[1]][:2], set()).update(self._access(body, m.start(), m.end()))
        return {at: "both" if len(how) == 2 else next(iter(how)) for at, how in sorted(found.items()) if how}

    @staticmethod
    def _access(body: str, start: int, end: int) -> set[str]:
        """What the place in the code that names a binding does with it."""
        if re.search(r"\b(textureDimensions|textureNumSamples|textureNumLevels|arrayLength)\(\s*&?$", body[:start]):
            return set()  # asks for its size only
        if called := re.search(r"\b(textureStore|atomic\w+)\(\s*&?$", body[:start]):
            return {"textureStore": {"write"}, "atomicStore": {"write"}, "atomicLoad": {"read"}}.get(
                called[1], {"read", "write"}
            )
        while end < len(body) and (body[end] == "[" or re.match(r"\.\w", body[end:])):
            if body[end] == "[":
                depth = 1
                while depth:
                    end += 1
                    depth += {"[": 1, "]": -1}.get(body[end], 0)
                end += 1
            else:
                end += re.match(r"\.\w+", body[end:]).end()
        if m := re.match(r"\s*(=(?!=)|(?:[-+*/%&|^]|<<|>>)=)", body[end:]):
            return {"write"} if m[1] == "=" else {"read", "write"}
        return {"read"}
