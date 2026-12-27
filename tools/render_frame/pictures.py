"""The pictures of a page: small PNG files with few colours, and what each draw changed.

A pass keeps the picture it starts with and, for each step, only the part that the step changed. The page puts them
on top of one another when a step is opened.
"""

import base64
import struct
import zlib
from collections import Counter

COLOURS = 128  # of a pass, one of them for "not changed here"
Pixels = list[bytes]


def split(raw: bytes, channels: int) -> Pixels:
    """The pixels of a picture, as three bytes each; grey ones too, so that one kind of picture is enough."""
    if channels == 1:
        return [bytes((v, v, v)) for v in raw]
    return [raw[i : i + 3] for i in range(0, len(raw), 3)]


def palette_of(pixels: Counter, size: int) -> dict[bytes, int]:
    """Up to `size` groups of colours by median cut: the group of each colour. Always the same for the same colours."""
    boxes = [sorted(pixels.items())]
    while len(boxes) < size:
        spread = []
        for i, box in enumerate(boxes):
            if len(box) > 1:
                sides = [max(c[k] for c, _ in box) - min(c[k] for c, _ in box) for k in range(3)]
                side = max(range(3), key=lambda k: sides[k])
                spread.append((sides[side] * sum(n for _, n in box) ** 0.4, -i, side))
        if not spread:
            break
        _, i, side = max(spread)
        i = -i
        box = sorted(boxes[i], key=lambda c: (c[0][side], c[0]))
        half, seen, at = sum(n for _, n in box) / 2, 0, 0
        while at < len(box) - 1 and (seen := seen + box[at][1]) < half:
            at += 1
        at = max(1, min(at, len(box) - 1))
        boxes[i : i + 1] = [box[:at], box[at:]]
    return {colour: i for i, box in enumerate(boxes) for colour, _ in box}


def colours_of(groups: dict[bytes, int], pixels: Counter) -> list[bytes]:
    """The mean colour of each group."""
    sums = [[0, 0, 0, 0] for _ in range(max(groups.values()) + 1)]
    for colour, group in groups.items():
        n = pixels[colour]
        for k in range(3):
            sums[group][k] += colour[k] * n
        sums[group][3] += n
    return [bytes((s[k] + s[3] // 2) // s[3] for k in range(3)) for s in sums]


def png(rows: list[bytes], width: int, colours: list[bytes], clear: int | None = None) -> str:
    """A PNG as a data address; `rows` are indices into `colours`, and `clear` the one that shows what is below."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    depth = 4 if len(colours) <= 16 else 8
    if depth == 4:
        rows = [bytes(a << 4 | b for a, b in zip(r[::2], r[1::2] + b"\0" * (len(r) % 2), strict=True)) for r in rows]
    file = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, len(rows), depth, 3, 0, 0, 0))
    file += chunk(b"PLTE", b"".join(colours))
    if clear is not None:
        file += chunk(b"tRNS", b"\xff" * clear + b"\0")
    data = zlib.compress(b"".join(b"\0" + r for r in rows), 9)
    return "data:image/png;base64," + base64.b64encode(file + chunk(b"IDAT", data) + chunk(b"IEND", b"")).decode()


def whole(pixels: Pixels, width: int, colours: int) -> str:
    """One picture on its own."""
    found = Counter(pixels)
    groups = palette_of(found, colours)
    index = bytes(groups[p] for p in pixels)
    return png([index[i : i + width] for i in range(0, len(index), width)], width, colours_of(groups, found))


def smaller(pixels: Pixels, width: int, block: int) -> tuple[Pixels, int]:
    """The picture with the mean of each `block` x `block` pixels."""
    height, out = len(pixels) // width, []
    for y in range(0, height - block + 1, block):
        for x in range(0, width - block + 1, block):
            part = [pixels[(y + j) * width + x + i] for j in range(block) for i in range(block)]
            out.append(bytes(sum(p[k] for p in part) // len(part) for k in range(3)))
    return out, width // block


class PassPictures:
    """The pictures of one render pass, draw by draw."""

    def __init__(self, records: list[dict]):
        first = records[0]
        self.width, self.height = first["width"], first["height"]
        self.start = split(bytes.fromhex(first["hex"]), first["channels"])
        self.now = list(self.start)
        self.draws = {r["draw"]: r for r in records[1:]}
        # Per step: its box, the pixels in it (None: unchanged), how many changed.
        self.steps: list[tuple[int, list[int] | None, list[bytes | None], int]] = []

    def step(self, number: int, draws: list[int]) -> dict:
        """What the draws of one step changed together. Has to be asked for in the order of the frame."""
        old = {}  # by place in the picture
        for d in draws:
            record = self.draws[d]
            if not record["box"]:
                continue
            x, y, w, h = record["box"]
            new = split(bytes.fromhex(record["hex"]), record["channels"])
            for j in range(h):
                at = (y + j) * self.width + x
                for i, p in enumerate(new[j * w : (j + 1) * w], at):
                    if self.now[i] != p:
                        old.setdefault(i, self.now[i])
                        self.now[i] = p
        changed = sorted(i for i, p in old.items() if self.now[i] != p)
        box, pixels = None, []
        if changed:
            xs = [i % self.width for i in changed]
            x, y = min(xs), changed[0] // self.width
            box = [x, y, max(xs) - x + 1, changed[-1] // self.width - y + 1]
            where = set(changed)
            for j in range(y, y + box[3]):
                line = range(j * self.width + x, j * self.width + x + box[2])
                pixels += [self.now[i] if i in where else None for i in line]
        self.steps.append((number, box, pixels, len(changed)))
        records = [self.draws[d] for d in draws]
        return {
            "changed": len(changed),
            "box": box,
            "passed": [r["passed"] for r in records],
            "depth": max((r.get("depth") or 0 for r in records), default=0),
            "stencil": max((r.get("stencil") or 0 for r in records), default=0),
        }

    def follows(self, before: "PassPictures | None") -> bool:
        """Whether this pass starts with what `before` ended with. Rounding may differ by one."""
        if before is None or (before.width, before.height) != (self.width, self.height):
            return False
        return all(
            abs(a - b) <= 1 for p, q in zip(self.start, before.now, strict=True) for a, b in zip(p, q, strict=True)
        )

    def data(self, same: str | None) -> dict:
        """For the page: the start (or the pass whose end it is), and the changed part of each step."""
        found = Counter() if same else Counter(self.start)
        for _, _, pixels, _ in self.steps:
            found.update(p for p in pixels if p is not None)
        out: dict = {"size": [self.width, self.height], "steps": []}
        if same:
            out["same"] = same
        if not found:
            return out
        groups = palette_of(found, COLOURS - 1)
        colours = colours_of(groups, found)
        clear = len(colours)
        if not same:
            index = bytes(groups[p] for p in self.start)
            out["start"] = png(
                [index[i : i + self.width] for i in range(0, len(index), self.width)], self.width, colours
            )
        for number, box, pixels, changed in self.steps:
            if box:
                index = bytes(clear if p is None else groups[p] for p in pixels)
                rows = [index[i : i + box[2]] for i in range(0, len(index), box[2])]
                out["steps"].append([number, *box, changed, png(rows, box[2], [*colours, b"\0\0\0"], clear)])
        return out
