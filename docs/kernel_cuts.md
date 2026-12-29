# Exact cuts of solids

`src/kernel` is the one way from the project to a CAD kernel. A caller sees solids in the project's own geometry
(`solid.h`) and results that say how they came about, and never a type, an exception or a tolerance of the kernel
behind it (`kernel.h`).

| Call | For | Checked by |
| --- | --- | --- |
| `cut` (`cut.h`) | one difference, union or intersection of two solids | volumes that add up, and the solids' meshes |
| `cut_all` (`series.h`) | many tools cut out of one solid | a level the caller chooses |

Both give an exact solid where a kernel can make one that passes the check, else a closed mesh and the reason, else
two reasons.

## A series of cuts

The solid is converted to the kernel's form once, stays there through all the cuts, and is converted back once. A tool
of several pieces is cut piece by piece:

- a piece whose box lies beside the solid's is neither converted nor cut;
- pieces whose boxes lie apart from each other go in one operation, as a list;
- pieces that overlap go one after another.

The pieces are sorted by place first, so the caller's order makes no difference. Boxes are taken from the geometry,
without a mesh. They may be larger than the solid, which costs an operation, but not smaller.

`SeriesResult` counts what was done: pieces, those out of reach, operations, conversions each way and meshes.

## What can go wrong, and what is checked

A kernel can overlook that two solids meet, or lose a part of one, without reporting an error. Its own test of the
result finds a valid shape, and even the volumes can add up. So a result is asked for the traces a cut must leave.

| Level | At each cut | Once, at the end |
| --- | --- | --- |
| `None` | nothing | nothing; the faces that the cuts split stay split |
| `Usual` | no face stands in the material; each tool's face is turned away from the tool; a tool that left no face has no point of its faces deep in the solid; beside each new edge the tool's face is where it has to be; no edge is open; the volume lies between what was there and that less the tools | split faces are joined on a copy, which is kept only if it is valid and has the same volume; the whole is valid |
| `Full` | the same | the same, and the volume that was taken away is compared with that of the solids' meshes |

When a check refuses the result, or the kernel fails, the series is done again from the original solids:

1. once at the default tolerance, if the caller gave a larger one. `at_given_tolerance` keeps the reason why the given
   one didn't work, `retries` is 1 and `tolerance` says which one the result has;
2. else, or if that fails too, by mesh. `not_exact` has the reason, with the code `CheckFailed` if it was a check;
3. if the meshes can't be cut either there is no result: `Way::None`, with `not_exact` and `failure`. The solid that was
   refused is never given back.

`Usual` makes no mesh unless it comes to step 2. Its own cost beside the cuts stays the same part of them as the number
of tools grows.

### What `Usual` can't see

- **A small error of volume with every face in its place.** The volume only has to be possible: a cut that loses a bit
  of the solid beside a tool, and less than the tools could have taken, passes.
- **What is too thin for the points.** They keep away from the solid's surface by 20 times the tolerance, and by at
  least a ten thousandth of the size of the smallest solid in the cut. A tool that reaches less far into the solid than
  that can be overlooked.
- **What lies between the points.** There are up to nine on each face of a tool that left no trace. A tool that meets
  the solid in a small part of a large face can be missed.

`Full` is there for these. It needs one mesh of the solid and one of each tool within reach, finer than those of the way
by mesh, and cuts them in as many operations as the exact solids. It has a limit of its own: a difference below the
error of the meshes isn't seen. And a mesh with gaps can't tell anything. `checked` is `Usual` then, not `Full`, and
`unchecked` starts with "not checked by mesh".

### How long it takes

That depends on how the tools lie. `SeriesResult::operations` tells: 1 when all of them lie apart, as many as there are
pieces when each meets every other. Processor seconds, with the kernel's bare cuts beside them:

| Cut | The kernel alone | `None` | `Usual` | `Full` |
| --- | --- | --- | --- | --- |
| 24 round holes that lie apart, in one call | 0.023 | 0.024 | 0.029 | 0.10 |
| 100 | 0.094 | 0.097 | 0.12 | 0.44 |
| 500 | 0.59 | 0.62 | 0.71 | 2.7 |
| 24 round holes in a solid with 24 spline faces | 0.41 | 0.42 | 0.48 | 3.7 |
| one tool, it and the solid with 1,000 faces each | 0.72 | 0.76 | 1.0 | 1.1 |
| 5,000 faces each | 5.1 | 5.4 | 7.1 | 7.6 |
| 20,000 faces each | 29 | 31 | 38 | 43 |
| 100 grooves, the box of each meeting all others | – | – | 1.4 | 4.9 |
| 200 | – | – | 6.3 | 22 |

Most of what `Usual` adds is joining the split faces and finding the whole valid, once at the end. Whoever wants that of
the kernel alone pays about as much for it. In the last kind each
cut takes as long as the solid has faces by then, for the kernel as for the meshes. `Full` makes sense there up to about
a hundred tools; with more, check a part of them with it.

**Give all the tools to one call.** A call for each takes the solid in, joins, checks and gives it back every time, and
the kernel cuts them one after another:

| Round holes | One call, `Usual` | A call for each: the kernel alone | `Usual` | |
| --- | --- | --- | --- | --- |
| 24 | 0.029 | 0.076 | 0.15 | +92 % |
| 100 | 0.12 | 0.83 | 1.9 | +126 % |
| 500 | 0.71 | 22 | 48 | +121 % |
## The tolerance

Gaps up to the tolerance are closed, and what is thinner may vanish. Without one, both calls take a millionth of the
solid's size, from corner to corner of its box. That is

- above the rounding of coordinates written with ten digits, and
- small beside what is cut.

A larger one doesn't make a cut safer. At a ten thousandth of the size the kernel takes for touching what crosses at a
small angle, and results that have lost a part become more frequent; most of the same cuts are right at a millionth.
Give a larger one only for solids whose faces really are that far apart at their edges.

## Far from the origin

A kernel's tolerances are lengths. Where a coordinate is so large that they come near its last digits, it leaves out
cuts, so no kernel sees such a coordinate: along each axis on which the solid is farther from the origin than its own
size, solid and tools are moved to near the origin first and the result is moved back. That holds for `cut` and
`cut_all`, by every kernel. It needs a copy of the solids, which are otherwise read as they are.

The distance is a number with few digits, so that taking it off and adding it again gives the same number. Corners that
no cut touches come back with exactly the coordinates they had, near the origin and far from it. Not so

- corners closer to each other than the tolerance: they become one, at the place of the first;
- a closed spline whose ends meet only within the tolerance: both are moved to their middle;
- the directions of a surface's or a curve's axes, which are made square again and can change in the last digit;
- the coordinates of a tool much farther from the origin than the solid, or much nearer to it, in the last digit.

What moving can't bring back is what the coordinates have lost already. At a million times the solid's size from the
origin they have ten digits left within it, and some cuts that work near the origin end as a mesh.

## Another kernel

A new kernel is a class that implements `Kernel` in a directory of its own under `src/kernel`, and a registration file
that makes it the one of the build. `subtract` has to say in `Checked::doubt` what it finds wrong with its own result;
what is checked with volumes and meshes is the same for every kernel. The tests in `tests/cad` run with each.
