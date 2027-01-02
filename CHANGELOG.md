# CHANGELOG


## v0.64.0 (2027-01-01)

### Bug Fixes

- **cad**: Keep a mesh cut of flat faces from slowing down with the square of their triangles
  ([#181](https://github.com/Krande/adacpp/pull/181),
  [`7e8bb90`](https://github.com/Krande/adacpp/commit/7e8bb904fa7141dd9073f265d97148c854bc24cd))

- **cad**: Keep a solid with many cuts in a row from grouping its faces at every cut
  ([#185](https://github.com/Krande/adacpp/pull/185),
  [`a184852`](https://github.com/Krande/adacpp/commit/a18485284c19599e23764587560564ddd9ca76ca))

- **cad**: Keep long chains of cuts, and leave out solids that refer to themselves
  ([#183](https://github.com/Krande/adacpp/pull/183),
  [`455f195`](https://github.com/Krande/adacpp/commit/455f19592f3b23ab868a13d90eb6e7cea99a4e36))

- **cad**: Keep the imprint of many plates from slowing down with their number
  ([#174](https://github.com/Krande/adacpp/pull/174),
  [`ecbcfc0`](https://github.com/Krande/adacpp/commit/ecbcfc062e300a72d20d094858615d245cd85294))

- **cad**: Keep the reading cost of a solid independent of the size of the model
  ([#172](https://github.com/Krande/adacpp/pull/172),
  [`b3884f1`](https://github.com/Krande/adacpp/commit/b3884f11d2233d9db16ee6a5c862325b4aeaf184))

- **cad**: Keep the unit of STEP reads independent of earlier calls
  ([#182](https://github.com/Krande/adacpp/pull/182),
  [`c0a6373`](https://github.com/Krande/adacpp/commit/c0a6373aa040453356ba4783187fb151a0770177))

- **cad**: Write open shells as surfaces, not as solids
  ([#179](https://github.com/Krande/adacpp/pull/179),
  [`87db9cb`](https://github.com/Krande/adacpp/commit/87db9cb03c0cfe339f27d8fa8ce6a56b396e1231))

- **diff**: Compare GLBs by whole elements, where their nodes place them
  ([#191](https://github.com/Krande/adacpp/pull/191),
  [`7f35a49`](https://github.com/Krande/adacpp/commit/7f35a4981624581a2b1602436488408febf539b4))

- **diff**: Match elements by the distance of their centres, not by a grid cell
  ([#197](https://github.com/Krande/adacpp/pull/197),
  [`886e22d`](https://github.com/Krande/adacpp/commit/886e22d194c65aae38a7a2815613943c94a02676))

- **ifc**: Keep circles, fillets and arcs of profiles round
  ([#175](https://github.com/Krande/adacpp/pull/175),
  [`5b00646`](https://github.com/Krande/adacpp/commit/5b00646fd6cb2e34b25312f90cc16a10485c1ff6))

- **kernel**: Keep the way to OCCT from slowing down for faces across the x axis
  ([#190](https://github.com/Krande/adacpp/pull/190),
  [`c9a128e`](https://github.com/Krande/adacpp/commit/c9a128ead88566e58a9b4f92fbc2c299ebd2f1f4))

- **mesh**: Read chained curves right as the profile of a swept face
  ([#194](https://github.com/Krande/adacpp/pull/194),
  [`547a3de`](https://github.com/Krande/adacpp/commit/547a3dedc6775efb9014ba43b32773ca86cbfdb5))

- **render**: Keep the particle pipelines when the sample count changes
  ([#195](https://github.com/Krande/adacpp/pull/195),
  [`7eff422`](https://github.com/Krande/adacpp/commit/7eff42278f727fb7c65695ac71e8180333d2ea53))

- **step**: Keep the second operand of a cut whose first one has many faces
  ([#177](https://github.com/Krande/adacpp/pull/177),
  [`0dae682`](https://github.com/Krande/adacpp/commit/0dae6827f11bac943fe41a250ee8162b9d99be08))

- **step**: Place assembly parts right whichever way the file names them
  ([#186](https://github.com/Krande/adacpp/pull/186),
  [`94344b7`](https://github.com/Krande/adacpp/commit/94344b73fb4f96ffb967d953857b08dc8aaff495))

- **step**: Read every valid form of a swept solid, and count every shape that is left out
  ([#170](https://github.com/Krande/adacpp/pull/170),
  [`5489f7f`](https://github.com/Krande/adacpp/commit/5489f7fa69f03c77a5f47f2e5f09e8f4f9c7656c))

- **step**: Read splines whose knots are implied ([#167](https://github.com/Krande/adacpp/pull/167),
  [`2e73087`](https://github.com/Krande/adacpp/commit/2e7308701afbddf6e90f2196ba0c5a2959ca8d20))

- **step**: Write extrusions as exact faces that CAD kernels read as solids
  ([#168](https://github.com/Krande/adacpp/pull/168),
  [`0dfbd3a`](https://github.com/Krande/adacpp/commit/0dfbd3aa0671c77600a2eea51851abbe6fca8c0f))

- **tess**: Mesh the right part of round faces cut beside their poles
  ([#178](https://github.com/Krande/adacpp/pull/178),
  [`90b826b`](https://github.com/Krande/adacpp/commit/90b826bec5e8b6395ab9e86373b6bde7ce06df74))

### Chores

- **ci**: Pin the actions to commits and give each job only the rights it uses
  ([#162](https://github.com/Krande/adacpp/pull/162),
  [`06282a5`](https://github.com/Krande/adacpp/commit/06282a519297634c53080fa42c23972d9a8c999a))

- **ci**: Run the checks once, cache compiles and leave out what a change can't affect
  ([#153](https://github.com/Krande/adacpp/pull/153),
  [`32490bc`](https://github.com/Krande/adacpp/commit/32490bc8c81887ccfc292b4b030f69ae409698bf))

- **deps**: Bump prefix-dev/setup-pixi from 0.11.3 to 0.11.4 in the dependencies group
  ([#198](https://github.com/Krande/adacpp/pull/198),
  [`b53ea8d`](https://github.com/Krande/adacpp/commit/b53ea8d3d1fdacb999eeae25b814e7bcc6f5b168))

- **kernel**: Add a layer for CAD kernels, with exact cuts as its first operations
  ([#151](https://github.com/Krande/adacpp/pull/151),
  [`a3c4a8d`](https://github.com/Krande/adacpp/commit/a3c4a8d0eaf2c0a001da4062d4b48aa6d1776c53))

- **kernel**: Count uses of an adapter's own headers in the kernel use test
  ([#184](https://github.com/Krande/adacpp/pull/184),
  [`634816a`](https://github.com/Krande/adacpp/commit/634816a62138dbcf2f4325b267b3be2c3a7d66c4))

- **render**: Print a summary of the edge scenes before the other times
  ([#173](https://github.com/Krande/adacpp/pull/173),
  [`1d01457`](https://github.com/Krande/adacpp/commit/1d01457b4f9810c51628629f0ebd236e45fdd7b4))

- **render**: Run the tests of the renderer's Python module instead of skipping them
  ([#196](https://github.com/Krande/adacpp/pull/196),
  [`3343879`](https://github.com/Krande/adacpp/commit/3343879e6c358ec3d02b7bf54c582d4801fb1489))

- **render**: Time a scene of small parts far away, and count edge vertices as drawn
  ([#166](https://github.com/Krande/adacpp/pull/166),
  [`3fd10a2`](https://github.com/Krande/adacpp/commit/3fd10a29e668e70b406f5419d33368bb1b64a880))

- **visit**: Mesh boxes like cad.tessellate and remove unused mesh helpers
  ([#193](https://github.com/Krande/adacpp/pull/193),
  [`bf22256`](https://github.com/Krande/adacpp/commit/bf2225635f58429ffc1b09b0216426c07f6f1533))

### Features

- **build**: Build folders can share one copy of the fetched sources
  ([#180](https://github.com/Krande/adacpp/pull/180),
  [`1d8873e`](https://github.com/Krande/adacpp/commit/1d8873e1c34964f05c6012111d23fa36e211e20d))

- **cad**: Check the results of boolean and cut_surfaces, and warn of wrong ones
  ([#188](https://github.com/Krande/adacpp/pull/188),
  [`6af0f2c`](https://github.com/Krande/adacpp/commit/6af0f2c1675d1afb6c3d6b77e3a3eb225df2e8ce))

- **step**: Make the shapes of read_step_shapes from the native reader when asked
  ([#176](https://github.com/Krande/adacpp/pull/176),
  [`bf6fe52`](https://github.com/Krande/adacpp/commit/bf6fe5292d5311dee5d40b6520a07179ec093aae))


## v0.63.1 (2026-12-28)

### Bug Fixes

- **clash**: Refuse malformed input instead of crashing or measuring it
  ([#161](https://github.com/Krande/adacpp/pull/161),
  [`92d2735`](https://github.com/Krande/adacpp/commit/92d2735de569d75da2b4e6fde22b9b5b8c046afa))

- **mesh**: Keep small details far from the origin in OBJ files
  ([#156](https://github.com/Krande/adacpp/pull/156),
  [`4c8a786`](https://github.com/Krande/adacpp/commit/4c8a78684d28c38546f0a77cf4b1ea1c39593637))

- **render**: Keep section caps working with one sample a pixel
  ([#137](https://github.com/Krande/adacpp/pull/137),
  [`beb7762`](https://github.com/Krande/adacpp/commit/beb7762ac6c95e426913279a20e29bb26b7c5a9b))

- **render**: Refuse damaged GLBs instead of reading or writing outside memory
  ([#160](https://github.com/Krande/adacpp/pull/160),
  [`eca46a6`](https://github.com/Krande/adacpp/commit/eca46a63a739dcab75e5533e6355b7a58a86eafc))

- **step**: Keep products, names and colours, and write readable solids from IFC
  ([#164](https://github.com/Krande/adacpp/pull/164),
  [`1eb7167`](https://github.com/Krande/adacpp/commit/1eb7167456b6e59da0ed269787479018e4118cb7))

- **step,ifc**: Refuse damaged B-splines instead of crashing, and read IFC surface weights
  ([#159](https://github.com/Krande/adacpp/pull/159),
  [`787fc9a`](https://github.com/Krande/adacpp/commit/787fc9ae035fee1b062a66435a2f150538981d4c))

### Chores

- **render**: Add pages that explain a recorded frame, call by call
  ([#163](https://github.com/Krande/adacpp/pull/163),
  [`e05e678`](https://github.com/Krande/adacpp/commit/e05e678aeb1c9827fb2c5bff17e0d7755a15ca8b))

- **render**: Time and count scenes whose cost lies in the edges
  ([#165](https://github.com/Krande/adacpp/pull/165),
  [`1c00187`](https://github.com/Krande/adacpp/commit/1c0018770209f0f01402a5f6e06945e2463e51fe))


## v0.63.0 (2026-12-27)

### Bug Fixes

- **cad**: Declare the length unit of files that are not in an SI unit
  ([#126](https://github.com/Krande/adacpp/pull/126),
  [`b1a3774`](https://github.com/Krande/adacpp/commit/b1a3774efed49a0765b6a5f8e5c9a2ee088659c5))

- **cad**: Keep converted arrays alive in the mesh functions
  ([#143](https://github.com/Krande/adacpp/pull/143),
  [`8630037`](https://github.com/Krande/adacpp/commit/863003703272d53579225e2070e08b97a193f5a6))

- **cad**: Probe the faces of very small cells on the right side
  ([#157](https://github.com/Krande/adacpp/pull/157),
  [`9f476a5`](https://github.com/Krande/adacpp/commit/9f476a5741b1cbeb2a9c6146195cee3dba82e165))

- **cad**: Raise an error for an empty shape instead of ending the process
  ([#145](https://github.com/Krande/adacpp/pull/145),
  [`3954127`](https://github.com/Krande/adacpp/commit/3954127b8f080875d93680e298e4df16ade666f3))

- **cad**: Read and write any character in the names of STEP and IFC files
  ([#134](https://github.com/Krande/adacpp/pull/134),
  [`1c68d7f`](https://github.com/Krande/adacpp/commit/1c68d7fe3259f9e96af822604055377a336ffa5f))

- **cad**: Refuse malformed edge records, formats and placements
  ([#148](https://github.com/Krande/adacpp/pull/148),
  [`f495d6f`](https://github.com/Krande/adacpp/commit/f495d6f4022aa2cfc63b2576bf94a81434f266eb))

- **cad**: Write full turns, many-sided sections and every boolean operand to STEP and IFC
  ([#135](https://github.com/Krande/adacpp/pull/135),
  [`2291675`](https://github.com/Krande/adacpp/commit/22916757b8a5066e750daf7025580edd090bae8a))

- **conda**: Build against occt 8.0.2 and the rocksdb ifcopenshell was built with
  ([#158](https://github.com/Krande/adacpp/pull/158),
  [`200fa18`](https://github.com/Krande/adacpp/commit/200fa18b7748df19fab7c44c590e088ebfae7072))

- **fea**: Refuse bad arguments and damaged headers
  ([#142](https://github.com/Krande/adacpp/pull/142),
  [`d2f2397`](https://github.com/Krande/adacpp/commit/d2f23973858baf3cf55bcc8f6e7a1ba7a987928a))

- **geom2d**: Offset touching polygons inwards as one region and refuse points that are not finite
  ([#133](https://github.com/Krande/adacpp/pull/133),
  [`f55ba14`](https://github.com/Krande/adacpp/commit/f55ba14050b6df1468a2f2017d6e0c3abc5a0334))

- **ifc**: Give every placement of a solid its own GlobalId
  ([#136](https://github.com/Krande/adacpp/pull/136),
  [`16fa0f7`](https://github.com/Krande/adacpp/commit/16fa0f74a66b925e2ec6faa8766ace9403053638))

- **ifc**: Give flat faces their own plane when they are read
  ([#154](https://github.com/Krande/adacpp/pull/154),
  [`07c3270`](https://github.com/Krande/adacpp/commit/07c327053b171decbb3a3bcf8fd19c46c86b71bc))

- **ifc**: Keep the scale and the mirror of a placement when writing IFC
  ([#131](https://github.com/Krande/adacpp/pull/131),
  [`1bf5c5e`](https://github.com/Krande/adacpp/commit/1bf5c5e0c31e83fa8ae87e4714d6591d3545d398))

- **ifc**: Place mapped shapes and swept solids where the file says
  ([#155](https://github.com/Krande/adacpp/pull/155),
  [`f587ca7`](https://github.com/Krande/adacpp/commit/f587ca74bb72ee69a1b871143fd4c1e2e3108ee1))

- **ifc**: Read scaled and mirrored bodies and mapped openings
  ([#144](https://github.com/Krande/adacpp/pull/144),
  [`d4e27e3`](https://github.com/Krande/adacpp/commit/d4e27e35642530e4e835a45e4fb82edfa73398e5))

- **ifc**: Report products that are read only in part, and leave them out of STEP
  ([#128](https://github.com/Krande/adacpp/pull/128),
  [`4d8484b`](https://github.com/Krande/adacpp/commit/4d8484b36f1a312bafbeec7d4b5a2173095984aa))

- **ngeom**: Check counts, lengths and references when reading a buffer
  ([#149](https://github.com/Krande/adacpp/pull/149),
  [`89587d8`](https://github.com/Krande/adacpp/commit/89587d872b2a61f2d276cfe85b21be24218f0362))

- **render**: Draw scenes beyond 2000 units with a given camera, and take an empty box
  ([#146](https://github.com/Krande/adacpp/pull/146),
  [`66175e0`](https://github.com/Krande/adacpp/commit/66175e007eb3d5cb699a286af6ba512f593659a6))

- **render**: Run the calls on one offscreen renderer one after another
  ([#152](https://github.com/Krande/adacpp/pull/152),
  [`bdbe09e`](https://github.com/Krande/adacpp/commit/bdbe09ee0bba46c0c9487e890a8e5044e5bd85bb))

- **step**: Cut out the cavities of solids instead of adding them
  ([#150](https://github.com/Krande/adacpp/pull/150),
  [`4aec441`](https://github.com/Krande/adacpp/commit/4aec441554645c5cbad1b29a3a2d5eb8f117a6c3))

- **step**: Keep holes, mirrors and extrusion directions when writing STEP
  ([#127](https://github.com/Krande/adacpp/pull/127),
  [`6bd7221`](https://github.com/Krande/adacpp/commit/6bd72211b2bf16ce47ac4bb2297bb2ec452a3fb1))

- **step**: Refuse deeply nested lists instead of overflowing the stack
  ([#129](https://github.com/Krande/adacpp/pull/129),
  [`e43d268`](https://github.com/Krande/adacpp/commit/e43d2684164a9048eb38074afc1aa62dc604a183))

- **step**: Write names outside ASCII as valid strings in the OCCT writers
  ([#139](https://github.com/Krande/adacpp/pull/139),
  [`c55ec4a`](https://github.com/Krande/adacpp/commit/c55ec4a457489b671cda54651f7ed2b364198733))

- **step**: Write shared edges once so that solids open as solids
  ([#141](https://github.com/Krande/adacpp/pull/141),
  [`d728c91`](https://github.com/Krande/adacpp/commit/d728c915cfb6d2b317fb7144d3ecd970d140dd13))

- **tess**: Give swept and revolved solids with holes their inner walls
  ([#132](https://github.com/Krande/adacpp/pull/132),
  [`2f4d7e1`](https://github.com/Krande/adacpp/commit/2f4d7e1f00d0a9b726312d6b4f316301c839eeec))

- **tess**: Weld meshes with shared vertices by the triangles that use each vertex
  ([#130](https://github.com/Krande/adacpp/pull/130),
  [`98f3a8e`](https://github.com/Krande/adacpp/commit/98f3a8ea88f88fa552217be227509e100c588fbf))

### Chores

- **render**: Alternate the frames with and without edges in the cost test
  ([#140](https://github.com/Krande/adacpp/pull/140),
  [`c3c784a`](https://github.com/Krande/adacpp/commit/c3c784a205454ecc436597c193f875f2d3384a4e))

- **render**: Choose the adapter and measure frame times in the render scene test
  ([#124](https://github.com/Krande/adacpp/pull/124),
  [`deedde0`](https://github.com/Krande/adacpp/commit/deedde05235a160c653ddba8c11675a669408949))

- **render**: Time a start and a second, later measurement in the render scene test
  ([#125](https://github.com/Krande/adacpp/pull/125),
  [`f7b60b1`](https://github.com/Krande/adacpp/commit/f7b60b16c8d14649a70762ba11ff5cc48b3439e2))

### Features

- **cad**: Let read_step_shapes list each solid once
  ([#147](https://github.com/Krande/adacpp/pull/147),
  [`ff47492`](https://github.com/Krande/adacpp/commit/ff474928524306eaedff808cc048119fc8503c8d))

- **render**: A presentation mode with an ocean and painted steel, off by default
  ([#122](https://github.com/Krande/adacpp/pull/122),
  [`c77fd8f`](https://github.com/Krande/adacpp/commit/c77fd8f9f3d068e2ad687645e8787b8442c0d735))

- **step**: Write swept solids of any section, with a reason for every skipped solid
  ([#123](https://github.com/Krande/adacpp/pull/123),
  [`88f37e8`](https://github.com/Krande/adacpp/commit/88f37e87aacd805f16b0c51cdfa23e2e9b0e7ea3))


## v0.62.0 (2026-12-21)

### Features

- **cad**: Decompose_face returns any face's surface, ordered wires, 3D edge curves and pcurve
  senses ([#120](https://github.com/Krande/adacpp/pull/120),
  [`5031973`](https://github.com/Krande/adacpp/commit/503197328c303f379f2ce0a504f44b8179413832))


## v0.61.1 (2026-12-19)

### Bug Fixes

- One bounds-checked GLB reader for diff and clash, and imprint_planar_faces no longer fuses axes
  that lie on outline edges ([#119](https://github.com/Krande/adacpp/pull/119),
  [`9f82792`](https://github.com/Krande/adacpp/commit/9f827923fe758fb9a05dd62acede5ed5cdcb6286))


## v0.61.0 (2026-12-18)

### Chores

- **tests**: Remove redundant Python tests and merge duplicates
  ([#118](https://github.com/Krande/adacpp/pull/118),
  [`110fe5a`](https://github.com/Krande/adacpp/commit/110fe5aa6d105e34f2d8497d65f8519d012ce819))

### Features

- **render**: Leave out feature edges whose faces are under a pixel wide
  ([#117](https://github.com/Krande/adacpp/pull/117),
  [`784d998`](https://github.com/Krande/adacpp/commit/784d998d1eeb80ad681b5f08b39e7b78a29fcdce))


## v0.60.1 (2026-12-18)

### Bug Fixes

- GLB reader bounds checks, wasm exceptions in every embind module, converters raise with a reason
  ([#116](https://github.com/Krande/adacpp/pull/116),
  [`c287051`](https://github.com/Krande/adacpp/commit/c28705186c9389c4fd0b8ba892da9063cde6bf39))


## v0.60.0 (2026-12-18)

### Features

- **render**: Load GLBs off the drawing thread with a prepare/commit split, cull and simplify line
  overlays ([#115](https://github.com/Krande/adacpp/pull/115),
  [`cf13499`](https://github.com/Krande/adacpp/commit/cf1349943caaa25da35bc8e2d064a512eaebc795))


## v0.59.0 (2026-12-16)

### Features

- **geom2d**: 2D polygon module on Clipper2 for Python and wasm
  ([#114](https://github.com/Krande/adacpp/pull/114),
  [`45fe7f4`](https://github.com/Krande/adacpp/commit/45fe7f42105466ed4f1741e6dcd00d35c38f5cc2))


## v0.58.5 (2026-12-16)

### Bug Fixes

- **step**: Resolve CONVERSION_BASED_UNIT length units in the native STEP reader
  ([#113](https://github.com/Krande/adacpp/pull/113),
  [`6aedac2`](https://github.com/Krande/adacpp/commit/6aedac263814f044e4342f69785acbd157029385))


## v0.58.4 (2026-12-15)

### Bug Fixes

- **render**: Overlay faces win over the faces they lie on, with an optional world-space reach
  ([#112](https://github.com/Krande/adacpp/pull/112),
  [`e74ee2b`](https://github.com/Krande/adacpp/commit/e74ee2bfe3a9b7e9a0986ad857d4be6a6e3713bd))


## v0.58.3 (2026-12-15)

### Bug Fixes

- Feature edges stay behind thin plates, and double-sided solids get section caps
  ([#111](https://github.com/Krande/adacpp/pull/111),
  [`2ac3daa`](https://github.com/Krande/adacpp/commit/2ac3daa8fb7be17658255ed88481c7eca48645fc))


## v0.58.2 (2026-12-14)

### Bug Fixes

- Every corner of a B-rep is its own vertex in the native IFC and STEP writers
  ([#110](https://github.com/Krande/adacpp/pull/110),
  [`7802e2a`](https://github.com/Krande/adacpp/commit/7802e2abda612b399d9336dd73c18e3381359d47))

### Chores

- Build the OCCT and gmsh wasm base images only when their inputs change
  ([#109](https://github.com/Krande/adacpp/pull/109),
  [`ec97416`](https://github.com/Krande/adacpp/commit/ec97416007833193b1505410ddcabfde68aa17df))

- Clang-tidy ground rules, checked on the C++ lines a pull request changes
  ([#108](https://github.com/Krande/adacpp/pull/108),
  [`d4b449e`](https://github.com/Krande/adacpp/commit/d4b449eff715b9d447b03d1241b0d564dea8cb17))

- **deps**: Bump prefix-dev/setup-pixi from 0.11.2 to 0.11.3 in the dependencies group across 1
  directory ([#95](https://github.com/Krande/adacpp/pull/95),
  [`0d4de9b`](https://github.com/Krande/adacpp/commit/0d4de9b2239bdc6a4039bb69ced3d9429e7dc9c0))


## v0.58.1 (2026-12-13)

### Bug Fixes

- **perf,render**: Tier 3 WebGPU renderer, WGSL shader, GLB, and WASM optimizations
  ([#107](https://github.com/Krande/adacpp/pull/107),
  [`eb3ab8a`](https://github.com/Krande/adacpp/commit/eb3ab8aeb68bb2eb4eaebda851dc86f2c303da3d))


## v0.58.0 (2026-12-11)

### Features

- Replace_face_plane (move planar faces onto an exact plane)
  ([#106](https://github.com/Krande/adacpp/pull/106),
  [`f663ded`](https://github.com/Krande/adacpp/commit/f663ded13643825a9991d1e127dd5576b465ac2d))


## v0.57.0 (2026-12-09)

### Features

- Exact curve evaluation on edges (edge_samples, edge_values, edge_parameter_range)
  ([#105](https://github.com/Krande/adacpp/pull/105),
  [`8819e43`](https://github.com/Krande/adacpp/commit/8819e43a84c8558f07ad2abdedd539ef26d49d69))


## v0.56.0 (2026-12-08)

### Features

- Named-solid STEP writer and per-edge validity analysis
  ([#104](https://github.com/Krande/adacpp/pull/104),
  [`e9123c3`](https://github.com/Krande/adacpp/commit/e9123c3f5f14be8c6c248a38b4202c3f94fd144d))


## v0.55.0 (2026-12-08)

### Features

- Native plate partition core, exact IFC sweeps and tolerance/boolean robustness
  ([#103](https://github.com/Krande/adacpp/pull/103),
  [`a48df8d`](https://github.com/Krande/adacpp/commit/a48df8df379cf600682951e4cc7765c07cea0eff))


## v0.54.1 (2026-12-04)

### Bug Fixes

- Stream tessellation tracks mesh the exact solid far from the origin, close hollow caps and honour
  the angle on occ/cgal ([#102](https://github.com/Krande/adacpp/pull/102),
  [`d42a0fb`](https://github.com/Krande/adacpp/commit/d42a0fb20aa88645e2957413f339a218257d7678))


## v0.54.0 (2026-12-04)

### Features

- **ifc**: Entity values, grid axes, cuts on any body, wire bodies, unused materials and schema
  queries in the native IFC writer ([#101](https://github.com/Krande/adacpp/pull/101),
  [`2a9c296`](https://github.com/Krande/adacpp/commit/2a9c296f4dfdb32fcac28ac78ee9d90cfae17e0e))


## v0.53.1 (2026-12-03)

### Bug Fixes

- Load gmsh only when meshing, not on import adacpp
  ([#100](https://github.com/Krande/adacpp/pull/100),
  [`9ad8f4c`](https://github.com/Krande/adacpp/commit/9ad8f4ce4ba62089c463722df71d55da72930b56))


## v0.53.0 (2026-12-03)

### Features

- **ifc**: CSG primitives, tessellated face sets and mapped items in the native IFC writer
  ([#99](https://github.com/Krande/adacpp/pull/99),
  [`1b4fe59`](https://github.com/Krande/adacpp/commit/1b4fe595b3db6fdc497744b154e383eac17063d7))


## v0.52.0 (2026-12-03)

### Features

- **ifc**: Material profile sets, parametric and shared profiles, valid tapered profiles in the
  native IFC writer ([#98](https://github.com/Krande/adacpp/pull/98),
  [`d25e6d7`](https://github.com/Krande/adacpp/commit/d25e6d74bd79bef40bf739ce86af56426459d048))


## v0.51.0 (2026-12-03)

### Chores

- **ci**: Run deputy on pull_request and push instead of pull_request_target
  ([#96](https://github.com/Krande/adacpp/pull/96),
  [`7541dc6`](https://github.com/Krande/adacpp/commit/7541dc6eac2e54b9d1914919019028f17aa60deb))

### Features

- **ifc**: Full native IFC writer -- model description, any product class, spatial structure,
  groups, types, relations ([#97](https://github.com/Krande/adacpp/pull/97),
  [`e0e4a59`](https://github.com/Krande/adacpp/commit/e0e4a597923633c2d34ab1a356cb32a8f8730e70))


## v0.50.1 (2026-11-30)

### Bug Fixes

- **clash**: A contact patch no longer depends on the order of a mesh's vertices
  ([#94](https://github.com/Krande/adacpp/pull/94),
  [`e1a29f5`](https://github.com/Krande/adacpp/commit/e1a29f58228b92565e4347ba7a2f13b2a39a94f2))


## v0.50.0 (2026-11-30)

### Features

- **fea**: The SIN record index in C++ and as a browser wasm module (adacpp_sin)
  ([#93](https://github.com/Krande/adacpp/pull/93),
  [`0d259a6`](https://github.com/Krande/adacpp/commit/0d259a6b0d1366ee8d0e13caed062d8571bd248d))


## v0.49.0 (2026-11-28)

### Features

- **ifc,ngeom**: IFC length units, attributes and escapes; TRI_MESH records; B-spline faces without
  p-curves build ([#92](https://github.com/Krande/adacpp/pull/92),
  [`c658573`](https://github.com/Krande/adacpp/commit/c6585731adf0d0e2bceebeb5529dd907aac8eda0))


## v0.48.0 (2026-11-27)

### Features

- **ifc**: Native IFC member scan and writer carry cuts, profiles, materials and property sets
  ([#91](https://github.com/Krande/adacpp/pull/91),
  [`13c01ee`](https://github.com/Krande/adacpp/commit/13c01ee5494749663eb42174b9620852c5a825a7))


## v0.47.0 (2026-11-27)

### Features

- **wasm**: The pyodide wheel carries gmsh 4.15.2 (static, inside adacpp's extension); libgmsh.a
  cached as a base image ([#90](https://github.com/Krande/adacpp/pull/90),
  [`f524c96`](https://github.com/Krande/adacpp/commit/f524c96f2d4d7e0ea72902c1fdcb2a508a574b0d))


## v0.46.0 (2026-11-27)

### Features

- **cad**: Triangulate_polygon, a constrained-Delaunay planar triangulation (detria) for native and
  pyodide ([#88](https://github.com/Krande/adacpp/pull/88),
  [`9f0b703`](https://github.com/Krande/adacpp/commit/9f0b703cb8ce9fd62afab17bb6420f23548f73c8))


## v0.45.0 (2026-11-23)

### Features

- **render**: HDR target, tone mapping and bloom, image-based lighting, point lights with flicker,
  emissive ramps and particle emitters ([#87](https://github.com/Krande/adacpp/pull/87),
  [`a27f0a4`](https://github.com/Krande/adacpp/commit/a27f0a4fc485516364216b14e37607feb288b732))


## v0.44.0 (2026-11-20)

### Features

- **render**: Transparency sorted as three.js sorts it, render order, sRGB vertex colours and snap
  points in picks ([#86](https://github.com/Krande/adacpp/pull/86),
  [`4c5ef27`](https://github.com/Krande/adacpp/commit/4c5ef27508b9c2ae87ebfc3e8adaebf5e5bbcc33))


## v0.43.0 (2026-11-20)

### Features

- **cad**: Solid_from_polygons / solid_from_mesh build a faceted B-rep solid directly, and in
  parallel in batches ([#85](https://github.com/Krande/adacpp/pull/85),
  [`19ea410`](https://github.com/Krande/adacpp/commit/19ea41022da5a5ad9afd697c3aea086ccabe10b4))


## v0.42.2 (2026-11-15)

### Bug Fixes

- **step**: Project vertices orthogonally onto ELLIPSE edges so a short arc cannot wrap the long way
  ([#84](https://github.com/Krande/adacpp/pull/84),
  [`07bd57b`](https://github.com/Krande/adacpp/commit/07bd57bb4612b1e9b59e1c5a4349848605147627))


## v0.42.1 (2026-11-12)

### Bug Fixes

- **render**: Reversed-Z with a 32-bit float depth buffer, and a ground grid that stays under the
  model ([#83](https://github.com/Krande/adacpp/pull/83),
  [`54ade4e`](https://github.com/Krande/adacpp/commit/54ade4efe0c5c05aa14d84a6c9c33b63c8473923))


## v0.42.0 (2026-11-11)

### Features

- **render**: GLB offset applied in double before float, glbBounds, a camera clip range, and the GLB
  reader split into modules ([#82](https://github.com/Krande/adacpp/pull/82),
  [`5465ef6`](https://github.com/Krande/adacpp/commit/5465ef6aac9fdc26120fd99dce754b87b5c54310))


## v0.41.0 (2026-11-11)

### Features

- Node animation, Draco meshes and textured world-space quads in the WebGPU renderer
  ([#81](https://github.com/Krande/adacpp/pull/81),
  [`cccbc2e`](https://github.com/Krande/adacpp/commit/cccbc2e6861d5ff7840b8103abcba0f3eefc0bbe))


## v0.40.0 (2026-11-10)

### Features

- The GLB reader can mark solids so their section cut is filled
  ([#80](https://github.com/Krande/adacpp/pull/80),
  [`aaf67cc`](https://github.com/Krande/adacpp/commit/aaf67ccf031585af5b6fa6a1390b39ad62abac85))


## v0.39.0 (2026-11-10)

### Features

- Scene graph from the GLB reader and a camera controller in the WebGPU renderer
  ([#79](https://github.com/Krande/adacpp/pull/79),
  [`a70d320`](https://github.com/Krande/adacpp/commit/a70d3207707c45f9bd72fe2b7e6869295841c582))


## v0.38.0 (2026-11-10)

### Features

- Section caps, sprites, point picking and on-top drawing in the WebGPU renderer
  ([#78](https://github.com/Krande/adacpp/pull/78),
  [`1d902ed`](https://github.com/Krande/adacpp/commit/1d902eda5b72905a8709914c480ce91385d3042c))


## v0.37.0 (2026-11-08)

### Features

- One GLB reader for the browser and Python, feature edges, polygonOffset(1, 1)
  ([#77](https://github.com/Krande/adacpp/pull/77),
  [`375622a`](https://github.com/Krande/adacpp/commit/375622ab8df758cf2043f6e3c5059db86bb0027d))


## v0.36.0 (2026-10-30)

### Features

- WebGPU renderer (native headless + browser) and adacpp._render
  ([#75](https://github.com/Krande/adacpp/pull/75),
  [`2e1e9bd`](https://github.com/Krande/adacpp/commit/2e1e9bd8b3f997887c2400f653c58fa4ec288695))


## v0.35.0 (2026-10-29)

### Features

- Adacpp.fea.sin, native loops for a SIN result reader
  ([#74](https://github.com/Krande/adacpp/pull/74),
  [`f6b7067`](https://github.com/Krande/adacpp/commit/f6b706709b55c9b3b496d22c491599364a2b6790))


## v0.34.0 (2026-10-24)

### Features

- Convex-contact clash detection on coal, for Python and the browser
  ([#73](https://github.com/Krande/adacpp/pull/73),
  [`161d2d2`](https://github.com/Krande/adacpp/commit/161d2d2b615442cf39a9ad0d8597aa9bdc66aece))


## v0.33.0 (2026-10-09)

### Features

- One STEP/IFC->GLB conversion across N browser workers, faster IFC reading, parallel huge roots
  ([#72](https://github.com/Krande/adacpp/pull/72),
  [`73b2beb`](https://github.com/Krande/adacpp/commit/73b2beb45a8cda7630f1a49ac44734d2df0f440d))


## v0.32.0 (2026-10-08)

### Features

- FEA result kernels (wasm + Python), optimised wasm builds, a thread-free OPFS mount
  ([#71](https://github.com/Krande/adacpp/pull/71),
  [`07d5b25`](https://github.com/Krande/adacpp/commit/07d5b250683e99379e552bb90121d058d37979d1))


## v0.31.1 (2026-09-30)

### Bug Fixes

- Explain taxonomy failures, expect the osx-64 ifcopenshell 0.9 OCC failure
  ([#70](https://github.com/Krande/adacpp/pull/70),
  [`4bae686`](https://github.com/Krande/adacpp/commit/4bae686e4052f570abf17e48940d68babef80997))


## v0.31.0 (2026-09-30)

### Features

- Build against ifcopenshell 0.9 ([#69](https://github.com/Krande/adacpp/pull/69),
  [`4ea8400`](https://github.com/Krande/adacpp/commit/4ea8400686d217a6b5ab5393d0b57120590c1138))


## v0.30.1 (2026-09-24)

### Bug Fixes

- **clash**: A joint's members come back in a reproducible order
  ([#68](https://github.com/Krande/adacpp/pull/68),
  [`d287c59`](https://github.com/Krande/adacpp/commit/d287c595fcf37999fb42d0f000a0f265d4b6247b))


## v0.30.0 (2026-09-24)

### Features

- **wasm**: The IFC member scan reaches the browser as JSONL
  ([#67](https://github.com/Krande/adacpp/pull/67),
  [`9ed92fe`](https://github.com/Krande/adacpp/commit/9ed92fef94320e83aafbae3d110228900f6bee72))


## v0.29.0 (2026-09-24)

### Features

- **cad**: IfcMemberScan reports each member's material
  ([#66](https://github.com/Krande/adacpp/pull/66),
  [`b7909b0`](https://github.com/Krande/adacpp/commit/b7909b004959315aef460d0281902511dee01fec))


## v0.28.0 (2026-09-23)

### Features

- **cad**: Read_step_shapes applies an import-time transform
  ([#65](https://github.com/Krande/adacpp/pull/65),
  [`5232dea`](https://github.com/Krande/adacpp/commit/5232deae4c6754bc456f4c168ff28fc5db2b00fe))


## v0.27.0 (2026-09-23)

### Features

- **ifc**: The member scan carries the swept area's outline and plane
  ([#64](https://github.com/Krande/adacpp/pull/64),
  [`e990f1e`](https://github.com/Krande/adacpp/commit/e990f1e39c4eb1917f9dea9b2efd2237808bb0ca))


## v0.26.0 (2026-09-23)

### Features

- **ifc**: Read what a product IS, without tessellating it
  ([#63](https://github.com/Krande/adacpp/pull/63),
  [`fd769fe`](https://github.com/Krande/adacpp/commit/fd769fe4f0141a7c3773d5c5efb0281569b3f000))


## v0.25.5 (2026-09-23)

### Bug Fixes

- **cad**: Face_id keys on TShape AND Location, matching IsSame
  ([#62](https://github.com/Krande/adacpp/pull/62),
  [`a77d412`](https://github.com/Krande/adacpp/commit/a77d412d6203eb27ae0588b89906a79948a39aeb))


## v0.25.4 (2026-09-23)

### Bug Fixes

- **cad**: Edges() reports each edge once, and keeps located copies apart
  ([#61](https://github.com/Krande/adacpp/pull/61),
  [`85277d5`](https://github.com/Krande/adacpp/commit/85277d50c3f571a6edc58235b25780b5840f3a86))


## v0.25.3 (2026-09-22)

### Bug Fixes

- **build**: Export only PyInit from the native extension
  ([#60](https://github.com/Krande/adacpp/pull/60),
  [`3ff38b0`](https://github.com/Krande/adacpp/commit/3ff38b042499b0a0a214e0aff48a2c0b55378177))


## v0.25.2 (2026-09-21)

### Bug Fixes

- **ci**: Derive the release asset list instead of restating it
  ([#59](https://github.com/Krande/adacpp/pull/59),
  [`3709f18`](https://github.com/Krande/adacpp/commit/3709f182a1ef00145718e44826ac6f108a8c2b5e))


## v0.25.1 (2026-09-21)

### Bug Fixes

- **occt**: Keep the global mesher thread pool usable across fork()
  ([#58](https://github.com/Krande/adacpp/pull/58),
  [`68ec39f`](https://github.com/Krande/adacpp/commit/68ec39f651b00334b59b67ab9980b6710ca1ac2f))


## v0.25.0 (2026-09-21)

### Features

- **cad**: Replay a stored section table, and sweep without analysis data
  ([#57](https://github.com/Krande/adacpp/pull/57),
  [`b7c5887`](https://github.com/Krande/adacpp/commit/b7c588755920a307c33f007b2197d401efad6608))


## v0.24.0 (2026-09-21)

### Features

- **ifc**: Stream_ifc_to_glb(include_guids=...) for subset streaming
  ([#56](https://github.com/Krande/adacpp/pull/56),
  [`56a8701`](https://github.com/Krande/adacpp/commit/56a8701dcca68c87744716c143e801d9cf1672cc))


## v0.23.0 (2026-09-21)

### Chores

- **ci**: Put both deputy pins on v0.8.1, and correct the stale one
  ([#54](https://github.com/Krande/adacpp/pull/54),
  [`6edcbf0`](https://github.com/Krande/adacpp/commit/6edcbf00f02afd6d95c381690ebb67b3e5e260dc))

### Features

- Prismatic extrusion core, curved-face imprint, grid-fitted B-spline faces
  ([#55](https://github.com/Krande/adacpp/pull/55),
  [`e27d83c`](https://github.com/Krande/adacpp/commit/e27d83c6139a7b4306f53b1514d09502aa29ec47))


## v0.22.0 (2026-09-17)

### Chores

- Bump deputy pin to v0.5.6 ([#51](https://github.com/Krande/adacpp/pull/51),
  [`cbe2ff1`](https://github.com/Krande/adacpp/commit/cbe2ff11264c840d7498a85510991135038f2133))

- Bump nanobind to 3.0.1, cmake to 4.4.3, tinygltf to 2.9.1
  ([#50](https://github.com/Krande/adacpp/pull/50),
  [`c09b1a3`](https://github.com/Krande/adacpp/commit/c09b1a3bd277343b2e352918e3a439f6e7f0fd7b))

### Features

- Oblique tapered solids, and a torus builder ([#53](https://github.com/Krande/adacpp/pull/53),
  [`97419cb`](https://github.com/Krande/adacpp/commit/97419cb9b82c39f8dc5ffcb4f1b18bec9ff0dac6))

- Wasm OCCT to V8_0_0, lint tooling bumps, setup-pixi 0.10.2
  ([#52](https://github.com/Krande/adacpp/pull/52),
  [`9a70961`](https://github.com/Krande/adacpp/commit/9a709618f5f0771a33bd2cb4a5c028b37e558a11))


## v0.21.0 (2026-09-04)

### Chores

- Migrate CI from action-toolbox to deputy ([#49](https://github.com/Krande/adacpp/pull/49),
  [`43580ee`](https://github.com/Krande/adacpp/commit/43580ee3783423f11778fc83dc220957c3f7e54f))

### Features

- Build against OCCT 8.0.0 ([#48](https://github.com/Krande/adacpp/pull/48),
  [`fdfeb02`](https://github.com/Krande/adacpp/commit/fdfeb0268d9171afc832c7ba14caee186b73cce8))


## v0.20.0 (2026-08-07)

### Features

- Native is_planar_face verb for loft face parity ([#46](https://github.com/Krande/adacpp/pull/46),
  [`2b824f5`](https://github.com/Krande/adacpp/commit/2b824f528c2f5970a2266eecb44b121398394e71))


## v0.19.0 (2026-07-26)

### Features

- Weld thick curved-shell cap-wall seams via boundary-first CDT
  ([#45](https://github.com/Krande/adacpp/pull/45),
  [`3d321fc`](https://github.com/Krande/adacpp/commit/3d321fc311a45f4685d36bb2e2ad90e410934f6d))


## v0.18.0 (2026-07-20)

### Features

- AP242 mapped instancing and closed-B-spline tessellation fixes
  ([#44](https://github.com/Krande/adacpp/pull/44),
  [`1192c30`](https://github.com/Krande/adacpp/commit/1192c307dbcdb57af7ddddd610cf8c000bf78911))


## v0.17.1 (2026-07-18)

### Bug Fixes

- Keep faces whose inner (hole) loop is empty in the B-rep emitters
  ([#43](https://github.com/Krande/adacpp/pull/43),
  [`b7135e4`](https://github.com/Krande/adacpp/commit/b7135e423aa2b5c92a454381a144b02f87f814a8))


## v0.17.0 (2026-07-17)

### Features

- Attach OCC-free wasm modules to releases + adacpp CLI with STEP/IFC conversion paths
  ([#42](https://github.com/Krande/adacpp/pull/42),
  [`0805d9d`](https://github.com/Krande/adacpp/commit/0805d9d01b6f7a694003a4cce11a51f08fc6f450))


## v0.16.1 (2026-07-17)

### Bug Fixes

- Per-face STEP colours without --face-regions, plus CLI positional args + pipeline validation
  ([#41](https://github.com/Krande/adacpp/pull/41),
  [`aada2a1`](https://github.com/Krande/adacpp/commit/aada2a1066c62674f51c3ce37aadba0a067d35c2))


## v0.16.0 (2026-07-17)

### Features

- Native OCC-free STEP/IFC to GLB with tessellation tracks and colour/curved-surface fidelity
  ([#40](https://github.com/Krande/adacpp/pull/40),
  [`3e5f9fc`](https://github.com/Krande/adacpp/commit/3e5f9fc4fd5a087f7a4a8d8f6763854b68d98225))


## v0.15.0 (2026-07-15)

### Features

- Add imprint_planar_faces; fix the win-64 build and the cad API generator's encoding
  ([#38](https://github.com/Krande/adacpp/pull/38),
  [`ac3f0fa`](https://github.com/Krande/adacpp/commit/ac3f0fa703ecab58570ec5700d74be9bbea63d14))


## v0.14.0 (2026-07-15)

### Features

- Selectable tessellation tracks — boundary pinning by default + a watertight CDT track
  ([#39](https://github.com/Krande/adacpp/pull/39),
  [`3095175`](https://github.com/Krande/adacpp/commit/309517567fd6ea9354ccceddc378e6cd92ac430e))


## v0.13.2 (2026-07-14)

### Bug Fixes

- Guard file-based glb_diff binding out of the wasm build
  ([#37](https://github.com/Krande/adacpp/pull/37),
  [`d46bdd9`](https://github.com/Krande/adacpp/commit/d46bdd925f350a17693a3f3f3f03ab114fad566b))


## v0.13.1 (2026-07-13)

### Bug Fixes

- Put json.hpp on the pyodide + glbdiff wasm include path
  ([#36](https://github.com/Krande/adacpp/pull/36),
  [`6dcd182`](https://github.com/Krande/adacpp/commit/6dcd1824ae9dc5e3697e76add3f4f855dd6f7950))


## v0.13.0 (2026-07-13)

### Features

- Pure-C++ IFC reader/writer, zero-copy NGEOM streams, tessellation perf
  ([#35](https://github.com/Krande/adacpp/pull/35),
  [`d0ba3a6`](https://github.com/Krande/adacpp/commit/d0ba3a60773063525c6349a059346097396d9180))


## v0.12.0 (2026-07-03)

### Features

- Native IFC4x3 alignment swept-area solid (no OCC)
  ([#33](https://github.com/Krande/adacpp/pull/33),
  [`037d026`](https://github.com/Krande/adacpp/commit/037d026323d02fdb4cf6a79cf21cda2c8ed64011))


## v0.11.0 (2026-06-30)

### Features

- Native dep-free STEP/IFC geometry pipeline (OCC-free reader, writers, full ng:: coverage)
  ([#32](https://github.com/Krande/adacpp/pull/32),
  [`1e7ee04`](https://github.com/Krande/adacpp/commit/1e7ee041d02214d29036ed14a04745e952ebe078))


## v0.10.1 (2026-06-25)

### Bug Fixes

- OCC AdvancedFace build for closed-revolution + near-planar faces
  ([#31](https://github.com/Krande/adacpp/pull/31),
  [`fc3e084`](https://github.com/Krande/adacpp/commit/fc3e0847d100f8837a9cba2d8070a4d367931486))


## v0.10.0 (2026-06-24)

### Features

- OCC-free NGEOM geometry layer + libtess2 tessellator + ifcopenshell taxonomy kernel
  ([#30](https://github.com/Krande/adacpp/pull/30),
  [`d6b89cd`](https://github.com/Krande/adacpp/commit/d6b89cddeccd5005eab0f41eec40dbe2aa0ec1df))


## v0.9.0 (2026-06-15)

### Features

- Wasm conversion engine — STEP write, OCCT isolation, IFC serialize (pyodide 0.29.4)
  ([#29](https://github.com/Krande/adacpp/pull/29),
  [`d7948e7`](https://github.com/Krande/adacpp/commit/d7948e754c52224c32069c152c86d1c3d36e1dba))


## v0.8.0 (2026-06-14)

### Features

- Add build_swept_disk_solid for IfcSweptDiskSolid parity
  ([#27](https://github.com/Krande/adacpp/pull/27),
  [`cb36bb3`](https://github.com/Krande/adacpp/commit/cb36bb3a1a9ed2e16193910b24000f3e253b1fd4))


## v0.7.0 (2026-06-08)

### Features

- Cylindrical/conical/toroidal AdvancedFace builders
  ([#26](https://github.com/Krande/adacpp/pull/26),
  [`90b4247`](https://github.com/Krande/adacpp/commit/90b4247e5bceac14594acdcc93c982cbebeb8a17))


## v0.6.0 (2026-06-07)

### Features

- Sew_faces + ShapeFix p-curve tessellation retry ([#25](https://github.com/Krande/adacpp/pull/25),
  [`642d5f2`](https://github.com/Krande/adacpp/commit/642d5f2f2d7d7223cd75495d908a5f0d1b6dc03f))


## v0.5.0 (2026-06-05)

### Features

- Zero-copy NumPy mesh buffers + batch tessellation
  ([#24](https://github.com/Krande/adacpp/pull/24),
  [`9027eb0`](https://github.com/Krande/adacpp/commit/9027eb0cc6b223a609d6942e5d9b8024e60baefe))


## v0.4.2 (2026-06-03)

### Bug Fixes

- Bump setup-pixi to v0.9.6 across CI workflows ([#23](https://github.com/Krande/adacpp/pull/23),
  [`7262ad4`](https://github.com/Krande/adacpp/commit/7262ad4c0fb394bb0985512a9d58ec6d0b43427f))

### Chores

- Publish pyodide wasm base image to ghcr on tag ([#22](https://github.com/Krande/adacpp/pull/22),
  [`49bce65`](https://github.com/Krande/adacpp/commit/49bce65aeb642e53977fed6ba32f711ad4077165))


## v0.4.1 (2026-06-03)

### Bug Fixes

- Cad backend parity ([#21](https://github.com/Krande/adacpp/pull/21),
  [`b2c63dc`](https://github.com/Krande/adacpp/commit/b2c63dc2e411fdfb449d1fc100d98e4eaca68645))


## v0.4.0 (2026-06-02)

### Features

- Cad handler ([#20](https://github.com/Krande/adacpp/pull/20),
  [`e32f97d`](https://github.com/Krande/adacpp/commit/e32f97dd2434ff39775a3024bf84e270d4c4fc81))


## v0.3.0 (2026-04-30)

### Chores

- Bump the dependencies group with 2 updates ([#18](https://github.com/Krande/adacpp/pull/18),
  [`9d60d04`](https://github.com/Krande/adacpp/commit/9d60d0420184b3e7e224abb8676f2d66e61dae86))

### Features

- Remove scikit-build-core in favor of using only cmake
  ([#17](https://github.com/Krande/adacpp/pull/17),
  [`6bb17d8`](https://github.com/Krande/adacpp/commit/6bb17d839e411e836bfa2ec734290225db1ea082))


## v0.2.1 (2025-11-28)

### Bug Fixes

- Improve GMSH library detection and enhance STEP file reader para…
  ([#16](https://github.com/Krande/adacpp/pull/16),
  [`7c55a3a`](https://github.com/Krande/adacpp/commit/7c55a3ac5f92ffca984e4bd3b1595937c94930df))

### Chores

- Bump prefix-dev/setup-pixi from 0.8.10 to 0.8.14 in the dependencies group
  ([#12](https://github.com/Krande/adacpp/pull/12),
  [`993c351`](https://github.com/Krande/adacpp/commit/993c3514642fa37414e1e3c4c555df0e002b8d44))

- Bump prefix-dev/setup-pixi from 0.8.2 to 0.8.3 in the dependencies group
  ([#9](https://github.com/Krande/adacpp/pull/9),
  [`02c5305`](https://github.com/Krande/adacpp/commit/02c5305d477baba3e8a84a3b150283474f74f9a6))

- Bump prefix-dev/setup-pixi from 0.8.3 to 0.8.8 in the dependencies group
  ([#10](https://github.com/Krande/adacpp/pull/10),
  [`a1aa818`](https://github.com/Krande/adacpp/commit/a1aa8180b1961fcd0cbd07bb6d1fe4d889ab62bd))

- Bump prefix-dev/setup-pixi from 0.8.8 to 0.8.10 in the dependencies group
  ([#11](https://github.com/Krande/adacpp/pull/11),
  [`cda452a`](https://github.com/Krande/adacpp/commit/cda452ad48180f835a2058564e98c17482f6ef7f))

- Bump prefix-dev/setup-pixi from 0.9.0 to 0.9.1 in the dependencies group
  ([#14](https://github.com/Krande/adacpp/pull/14),
  [`d42c93a`](https://github.com/Krande/adacpp/commit/d42c93acd9810c84ed8ebc08da146b9029dd02e7))

- Bump prefix-dev/setup-pixi from 0.9.1 to 0.9.2 in the dependencies group
  ([#15](https://github.com/Krande/adacpp/pull/15),
  [`cb9fac3`](https://github.com/Krande/adacpp/commit/cb9fac36f22ec5be3fb82338af6916a3a9258ca4))

- Bump the dependencies group with 2 updates ([#13](https://github.com/Krande/adacpp/pull/13),
  [`07cd9bf`](https://github.com/Krande/adacpp/commit/07cd9bf3fba0a8d89e3c56f1b4b80c71aac109d9))


## v0.2.0 (2025-02-14)

### Features

- Add test wasm output and major refactor ([#8](https://github.com/Krande/adacpp/pull/8),
  [`276e3c9`](https://github.com/Krande/adacpp/commit/276e3c9902948b8912aea2ce6f3f95cdecffeba4))


## v0.1.1 (2024-09-04)

### Bug Fixes

- Ifco v08 support ([#6](https://github.com/Krande/adacpp/pull/6),
  [`539d503`](https://github.com/Krande/adacpp/commit/539d5037af0bdbee8ab3fcc407bb9a5e8369d14d))


## v0.1.0 (2024-01-24)

### Chores

- Update pr-review.yaml ([#3](https://github.com/Krande/adacpp/pull/3),
  [`704fcf8`](https://github.com/Krande/adacpp/commit/704fcf8a97bf61342ead3047c5a7f703d111600b))

### Features

- New CI tooling, local dev setup and stp to glb parser
  ([#4](https://github.com/Krande/adacpp/pull/4),
  [`a2df512`](https://github.com/Krande/adacpp/commit/a2df5129f8cce0b711627a5535dbf93e720a4df5))
