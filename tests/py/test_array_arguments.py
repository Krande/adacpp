"""An array argument of another type or memory layout gives the result of the type the kernel works on.

The kernels read contiguous memory of one type, so any other array is converted first and the converted
copy has to live until the kernel is done. Each function runs in a process of its own, where glibc is told
to overwrite memory as it is freed (MALLOC_PERTURB_): reading a copy that is gone then fails every time and
not only when something else has taken its place. That works above numpy's own cache and glibc's (about
1 KiB), so every array here is larger. A crash ends that process and fails its tests alone.
"""

import functools
import os
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest

from adacpp import cad

WRONG_TYPE = {"f8": np.float32, "f4": np.float64, "i8": np.int32, "i4": np.int64, "u4": np.int64, "u1": np.int32}


def strided(a):
    """Every second row of a larger array, with other values between them."""
    wide = np.ones((2 * len(a), *a.shape[1:]), a.dtype)
    wide[::2] = a
    return wide[::2]


VARIANTS = {
    "dtype": lambda a: a.astype(WRONG_TYPE[a.dtype.str[1:]]),
    "fortran": np.asfortranarray,
    "strided": strided,
    "reversed": lambda a: a[::-1].copy()[::-1],
    "list": lambda a: a.tolist(),
}


def contiguous(make):
    """The arrays of `make` in the layout the kernels read; stacking and indexing columns can give another."""
    return lambda *a: {k: np.ascontiguousarray(v) for k, v in make(*a).items()}


@contiguous
def block(n):
    """n x n x n cells of 8 nodes, and the same block beside it with each cell cut into two wedges."""
    k = np.arange(n + 1)
    grid = np.stack(np.meshgrid(k, k, k, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float64)
    i, j, m = (x.ravel() for x in np.meshgrid(k[:-1], k[:-1], k[:-1], indexing="ij"))
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    conn = np.stack([((i + a) * (n + 1) + j + b) * (n + 1) + m + c for a, b, c in corners], axis=1).astype(np.int64)
    wedges = np.concatenate([conn[:, [0, 1, 2, 4, 5, 6]], conn[:, [0, 2, 3, 4, 6, 7]]]) + len(grid)
    return {
        "nodes": np.concatenate([grid, grid + [n + 2, 0, 0]]),
        "hex_conn": conn,
        "hex_cids": np.arange(len(conn), dtype=np.int64) * 3 + 100,
        "wedge_conn": wedges,
        "wedge_cids": np.arange(len(wedges), dtype=np.int64) * 5 + 7,
    }


@contiguous
def laplace(n, columns):
    """An n x n grid of unknowns, each boundary value beside one of them."""
    ids = np.arange(n * n).reshape(n, n)
    inner = np.concatenate(
        [np.stack([ids[1:].ravel(), ids[:-1].ravel()], 1), np.stack([ids[:, 1:].ravel(), ids[:, :-1].ravel()], 1)]
    )
    rim = np.concatenate([ids[0], ids[-1], ids[:, 0], ids[:, -1]])
    return {
        "edges_ii": inner.astype(np.int64),
        "edges_ib": np.stack([rim, np.arange(len(rim))], 1).astype(np.int64),
        "deg": np.full(n * n, 4.0),
        "rhs_b": np.arange(len(rim) * columns, dtype=np.float64).reshape(-1, columns) % 17,
    }


@contiguous
def cap(n=40):
    """A square grid, half quads and half triangles, with some nodes pushed out of place."""
    ids = np.arange(n * n).reshape(n, n)
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    xy = np.stack([x.ravel(), y.ravel()], 1).astype(np.float64)
    quads = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1)
    left, right = quads[: n // 2].reshape(-1, 4), quads[n // 2 :].reshape(-1, 4)
    pushed = ids[3:-3:5, 3:-3:5].ravel()
    xy[pushed] += [0.875, 0.75]
    fixed = np.zeros((n, n), np.uint8)
    fixed[[0, -1]] = fixed[:, [0, -1]] = 1
    fixed.ravel()[pushed[::3]] = 1
    return {
        "quads": left.astype(np.int32),
        "tris": np.concatenate([right[:, [0, 1, 2]], right[:, [0, 2, 3]]]).astype(np.int32),
        "xy": xy,
        "fixed_mask": fixed.ravel(),
    }


@contiguous
def spike():
    """A flat strip of 400 triangles, and a needle to a vertex far away from it."""
    n = 200
    x = np.repeat(np.arange(n + 1), 2)
    xyz = np.stack([x, np.tile([0, 1], n + 1), x % 3], 1)
    first = np.arange(n) * 2
    tris = np.concatenate([np.stack([first, first + 2, first + 1], 1), np.stack([first + 1, first + 2, first + 3], 1)])
    return {
        "positions": np.append(xyz, [[100, 0, 9000]], 0).astype(np.float32).ravel(),
        "indices": np.append(tris, [[200, 201, len(xyz)]], 0).astype(np.uint32).ravel(),
    }


FUNCTIONS = {
    "extract_mesh_skin": (cad.extract_mesh_skin, functools.partial(block, 6)),
    "solve_laplace": (lambda **kw: cad.solve_laplace(len(kw["deg"]), **kw), functools.partial(laplace, 20, 3)),
    "cap_repair": (functools.partial(cad.cap_repair, qmin=0.3), cap),
    "mesh_spike_stats": (cad.mesh_spike_stats, spike),
}


# Arrays well above the few KiB a call allocates for its result.
NOT_COPIED = {
    "extract_mesh_skin": functools.partial(block, 12),
    "solve_laplace": functools.partial(laplace, 60, 8),
    "cap_repair": functools.partial(cap, 120),
    "mesh_spike_stats": spike,
}


def cases():
    for name, (_, make) in FUNCTIONS.items():
        for arg, a in make().items():
            for variant in VARIANTS:
                if (variant == "fortran" and a.ndim == 1) or (variant == "list" and name == "mesh_spike_stats"):
                    continue  # one axis has one order; mesh_spike_stats takes arrays only
                yield name, arg, variant


# Large enough that freed memory goes back to the system, so that reading it ends the process.
LARGE = {
    "skin-nodes-dtype": ("extract_mesh_skin", functools.partial(block, 20), "nodes", "dtype"),
    "skin-nodes-fortran": ("extract_mesh_skin", functools.partial(block, 20), "nodes", "fortran"),
    "skin-hex_conn-dtype": ("extract_mesh_skin", functools.partial(block, 20), "hex_conn", "dtype"),
    "laplace-edges_ii-dtype": ("solve_laplace", functools.partial(laplace, 142, 1), "edges_ii", "dtype"),
    "laplace-rhs_b-dtype": ("solve_laplace", functools.partial(laplace, 20, 500), "rhs_b", "dtype"),
}


BAD_SPIKE_INPUT = {
    "one-past-the-end": {"indices": np.array([0, 1, 403], np.uint32)},
    "far-outside": {"indices": np.array([0, 1, 400_000_000], np.uint32)},
    "negative": {"indices": np.array([0, 1, -1], np.int64)},
    "indices-not-in-threes": {"indices": np.array([0, 1, 2, 3], np.uint32)},
    "positions-not-in-threes": {"positions": np.zeros(403 * 3 + 1, np.float32)},
    "no-positions": {"positions": np.zeros(0, np.float32)},
}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    return np.array_equal(a, b)


def compare(name, make, picked):
    """Print for each (argument, variant) whether the function gives the result of the right types."""
    call = FUNCTIONS[name][0]
    args = make()
    right = call(**args)
    for arg, variant in picked:
        try:
            result = "same" if same(call(**{**args, arg: VARIANTS[variant](args[arg])}), right) else "other values"
        except (IndexError, TypeError, ValueError) as e:
            result = f"{type(e).__name__}: {e}"
        print(f"{arg}-{variant}={result}", flush=True)


def copies(name):
    """Print for each argument whether a call allocates a copy of it, with the right type and with another.

    numpy reports the memory of its arrays to tracemalloc, so a converted copy shows in the peak.
    """
    call = FUNCTIONS[name][0]
    args = NOT_COPIED[name]()

    def peak(**changed):
        tracemalloc.start()
        try:
            call(**{**args, **changed})
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    peak()  # what the first call allocates once
    quiet = peak()
    for arg, a in args.items():
        other = peak(**{arg: VARIANTS["dtype"](a)})
        ok = quiet < min(v.nbytes for v in args.values()) and other > quiet + 0.9 * a.nbytes
        print(f"{arg}={'only when converted' if ok else f'peak {quiet} bytes, {other} converted'}", flush=True)


def refuse(bad):
    try:
        print(f"{bad}={cad.mesh_spike_stats(**{**spike(), **BAD_SPIKE_INPUT[bad]})}")
    except (IndexError, TypeError, ValueError) as e:
        print(f"{bad}={type(e).__name__}: {e}")


def run(what, **env):
    """The results printed for `what` in a process of its own; a case it didn't reach is missing."""
    p = subprocess.run(
        [sys.executable, __file__, what],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **env},
        check=False,
    )
    return dict(line.split("=", 1) for line in p.stdout.splitlines()), f"exit code {p.returncode}\n{p.stderr[-2000:]}"


@functools.cache
def run_small(name):
    return run(name, MALLOC_PERTURB_="90", MALLOC_MMAP_THRESHOLD_="33554432")


@pytest.mark.parametrize("name, arg, variant", cases())
def test_other_type_or_layout_gives_the_same_result(name, arg, variant):
    results, end = run_small(name)
    assert results.get(f"{arg}-{variant}") == "same", end


@pytest.mark.parametrize("case", LARGE)
def test_large_converted_array(case):
    _, _, arg, variant = LARGE[case]
    results, end = run(case, MALLOC_MMAP_THRESHOLD_="65536")
    assert results.get(f"{arg}-{variant}") == "same", end


def test_inputs_exercise_the_kernels():
    # A comparison says little when the right result is empty or doesn't depend on the arguments.
    assert cad.extract_mesh_skin(**block(6))["skin_area"] == pytest.approx(2 * 6 * 6 * 6)
    c = cap()
    out = cad.cap_repair(**c, qmin=0.3)
    assert len(out["moved"]) and out["nsplit"] and not c["fixed_mask"][out["moved"]].any()
    s = cad.mesh_spike_stats(**spike())
    assert s["spike_tris"] == 1 and s["triangles"] == 401 and s["max_spike"] > 50


@pytest.mark.parametrize("name", FUNCTIONS)
def test_right_types_are_not_copied(name):
    results, end = run(f"copies-{name}")
    assert results == {arg: "only when converted" for arg in FUNCTIONS[name][1]()}, end


@pytest.mark.parametrize("bad", BAD_SPIKE_INPUT)
def test_spike_stats_refuses_bad_input(bad):
    results, end = run(bad)
    assert results.get(bad, "").startswith("ValueError: mesh_spike_stats"), (results, end)


@pytest.mark.parametrize("positions", [np.zeros(0, np.float32), np.zeros(9, np.float32)], ids=["empty", "unused"])
def test_spike_stats_without_triangles(positions):
    s = cad.mesh_spike_stats(positions, np.zeros(0, np.uint32))
    assert s == {"max_spike": 0.0, "spike_tris": 0, "triangles": 0}


INTEGERS = {
    "extract_mesh_skin": ("hex_conn", "hex_cids", "wedge_conn", "wedge_cids"),
    "solve_laplace": ("edges_ii", "edges_ib"),
    "cap_repair": ("quads", "tris", "fixed_mask"),
    "mesh_spike_stats": ("indices",),
}
INTEGER_ARGUMENTS = [(name, arg) for name, names in INTEGERS.items() for arg in names]


def with_first(a, value, dtype):
    """`a` as another type, its first value replaced."""
    out = a.astype(dtype)
    out.flat[0] = value
    return out


def changed_by_conversion(a):
    """Arrays with one value that converting to the type of `a` turns into another one."""
    first, info = int(a.flat[0]), np.iinfo(a.dtype)
    if a.dtype == np.int64:
        yield "too-large", with_first(a, 2**63 + first, np.uint64)
        yield "too-large-float", with_first(a, 2.0**63, np.float64)
        yield "too-small", with_first(a, -(2.0**64), np.float64)
    else:
        span = info.max - info.min + 1
        yield "too-large", with_first(a, span + first, np.int64)
        yield "too-large-float", with_first(a, span + first, np.float64)
        yield "too-small", with_first(a, first - span, np.int64)
    yield "too-large-object", with_first(a, 2**64 + first, object)
    yield "fraction", with_first(a, first + 0.7, np.float64)
    yield "fraction-object", with_first(a, first + 0.7, object)
    yield "nan", with_first(a, np.nan, np.float64)
    yield "nan-float32", with_first(a, np.nan, np.float32)
    yield "infinity", with_first(a, np.inf, np.float64)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("as_list", [False, True], ids=["array", "list"])
@pytest.mark.parametrize("name, arg", INTEGER_ARGUMENTS)
def test_integer_that_conversion_would_change_is_refused(name, arg, as_list):
    call, make = FUNCTIONS[name]
    args = make()
    kept = []
    for what, bad in changed_by_conversion(args[arg]):
        try:
            call(**{**args, arg: bad.tolist() if as_list else bad})
        except ValueError as e:
            if f"{name}: {arg} has a value" in str(e):
                continue
            kept.append(f"{what}: {e}")
        except (IndexError, OverflowError, RuntimeWarning, TypeError) as e:
            kept.append(f"{what}: {type(e).__name__}: {e}")
        else:
            kept.append(f"{what}: accepted")
    assert not kept


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("name, arg", INTEGER_ARGUMENTS)
def test_whole_numbers_of_any_type_are_accepted(name, arg):
    call, make = FUNCTIONS[name]
    args = make()
    right = call(**args)
    a = args[arg]
    forms = [a.astype(t) for t in ("i2", "u2", "u4", "i8", "u8", "f4", "f8", "g", ">i4", object)]
    if arg == "fixed_mask":
        forms.append(a.astype(bool))
    for form in forms:
        assert same(call(**{**args, arg: form}), right), form.dtype
        if name != "mesh_spike_stats":
            assert same(call(**{**args, arg: form.tolist()}), right), f"list of {form.dtype}"


@pytest.mark.filterwarnings("error")
def test_limits_of_the_integer_types_are_accepted():
    ids = np.array([2**63 - 1, 0], np.uint64)
    args = {**block(6), "hex_conn": block(6)["hex_conn"][:2], "hex_cids": ids}
    assert set(cad.extract_mesh_skin(**args)["owners"]) >= {2**63 - 1, 0}
    assert set(cad.extract_mesh_skin(**{**args, "hex_cids": [-(2**63), 0]})["owners"]) >= {-(2**63), 0}
    c = cap()
    full = np.where(c["fixed_mask"] > 0, 255, 0)
    assert same(cad.cap_repair(**{**c, "fixed_mask": full}, qmin=0.3), cad.cap_repair(**c, qmin=0.3))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("dtype", ["i4", "i8", "u8", "f4", "f8", "?", object])
def test_empty_integer_arguments_of_any_type(dtype):
    skin = {**block(6), "wedge_conn": np.zeros((0, 6), dtype), "wedge_cids": np.zeros(0, dtype)}
    assert cad.extract_mesh_skin(**skin)["skin_area"] == pytest.approx(6 * 6 * 6)
    c = {**cap(), "tris": np.zeros(0, dtype)}
    assert same(cad.cap_repair(**c, qmin=0.3), cad.cap_repair(**{**c, "tris": []}, qmin=0.3))
    lap = laplace(1, 1)
    solved = cad.solve_laplace(1, **{**lap, "edges_ii": np.zeros((0, 2), dtype)})
    assert np.array_equal(solved, cad.solve_laplace(1, **lap))
    assert cad.mesh_spike_stats(np.zeros(9, np.float32), np.zeros(0, dtype))["triangles"] == 0


if __name__ == "__main__":
    if sys.argv[1] in LARGE:
        name, make, *picked = LARGE[sys.argv[1]]
        compare(name, make, [picked])
    elif sys.argv[1] in BAD_SPIKE_INPUT:
        refuse(sys.argv[1])
    elif sys.argv[1].startswith("copies-"):
        copies(sys.argv[1].removeprefix("copies-"))
    else:
        compare(sys.argv[1], FUNCTIONS[sys.argv[1]][1], [c[1:] for c in cases() if c[0] == sys.argv[1]])
