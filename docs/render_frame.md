# One frame of the WebGPU renderer

What the renderer in `src/render` asks the GPU to do for one picture, and why in this order. This is the overview. Four pages show it call by call, made from recordings of real frames:

| Page | What its scene shows |
| --- | --- |
| [render-frame-small.html](explain/render-frame-small.html) | a small model: one pass, culled on the CPU |
| [render-frame-large.html](explain/render-frame-large.html) | over two million triangles, culled on the GPU in two passes |
| [render-frame-mixed.html](explain/render-frame-mixed.html) | cut faces, see-through parts, particles, overlays, sprites |
| [render-frame-sea.html](explain/render-frame-sea.html) | shadows, mirroring and water around the model |

Each page is one file that loads nothing else: download it and open it in a browser. Start with the small one.

The four pages show the renderer of version 0.63.0, at commit `e05e678aeb`. The code may have moved on since.

## The passes

A pass is a run of work that writes to the same pictures. No frame has all of these. The names are the labels that the passes have in the code, in a graphics debugger and on the pages.

```mermaid
flowchart TD
  subgraph sea["With a sea: before the model"]
    evolve["adacpp.ocean_evolve<br/>move the waves on"] --> rows["adacpp.ocean_fft_rows<br/>add them up along the rows"]
    rows --> cols["adacpp.ocean_fft_cols<br/>and along the columns"]
    cols --> foot["adacpp.ocean_foot<br/>what stands on the seabed"]
    foot --> wshadow["adacpp.ocean_shadow<br/>the model from the sun, for the water"]
  end
  wshadow --> cast["adacpp.shadow_cast<br/>the model from the sun, for the model: up to three times"]
  cast --> mirror["adacpp.ocean_reflection<br/>the model mirrored in the water"]
  mirror --> how{"many triangles?"}
  how -->|"no: culled on the CPU"| main["adacpp.main<br/>the model"]
  subgraph gpu["yes: culled on the GPU"]
    cull1["adacpp.cull_early<br/>what was visible in the last frame?"] --> early["early<br/>draw it"]
    early --> cull2["adacpp.hzb_cull_late<br/>what else is visible?"]
    cull2 --> late["late<br/>draw that, then lines and edges"]
  end
  how --> cull1
  main --> water["adacpp.ocean<br/>with a sea: the water"]
  late --> water
  water --> after["after_ocean<br/>with a sea: what comes in front of the water"]
  after --> post["adacpp.post<br/>with HDR: bloom and tone mapping"]
```

A small model without any extras has only `adacpp.main`.

## Inside the main pass

The draws of `adacpp.main` come in this order. `early` and `late` share them out between them: `early` has the first two groups, `late` has faces again and all that follows. With a sea, the water comes before the see-through parts, so everything from there on is in `after_ocean`.

```mermaid
flowchart TD
  sky["1. The sky, with a sea<br/>adacpp.ocean_sky_pipeline"] --> under["2. Lines under the model, such as a ground grid<br/>adacpp.lines, adacpp.wide"]
  under --> faces["3. Solid faces<br/>adacpp.tri_single, adacpp.tri_double, adacpp.tri_single_back, adacpp.tri_single_front"]
  faces --> lines["4. Edges, lines and points<br/>adacpp.edge, adacpp.edge_line_culled, adacpp.edge_far_culled, adacpp.edge_culled, adacpp.wide, adacpp.wide_culled, adacpp.lines, adacpp.lines_culled, adacpp.points"]
  lines --> caps["5. Cut faces of a section<br/>adacpp.cap_count, adacpp.cap_fill, adacpp.cap_reset"]
  caps --> bed["6. The seabed, with a sea<br/>adacpp.ocean_seabed"]
  bed --> water["7. The water, in a pass of its own<br/>adacpp.ocean_surface, adacpp.ocean_volume"]
  water --> blend["8. See-through parts, from far to near<br/>adacpp.tri_blend_inner, adacpp.tri_blend_cull, adacpp.wide_blend, adacpp.lines_blend"]
  blend --> particles["9. Smoke and sparks<br/>fs_alpha, fs_additive"]
  particles --> quads["10. Pictures lying in the scene<br/>adacpp.quad_tested, adacpp.quad_front"]
  quads --> top["11. What is drawn over everything<br/>adacpp.top_single, adacpp.top_double, adacpp.top_wide, adacpp.top_lines, adacpp.top_points, adacpp.top_blend_inner, adacpp.top_blend_cull, adacpp.top_wide_blend, adacpp.top_lines_blend"]
  top --> topquads["12. Pictures over everything<br/>adacpp.quad_untested"]
  topquads --> sprites["13. Sprites<br/>adacpp.sprite_tested, adacpp.sprite_untested"]
```

## Why this order

**Lines under the model come first.** The shader moves them a hair away from the camera. A face in the same plane is then nearer and covers them.

**Edges come after the faces.** The depth test lets a fragment pass when it is as near as what is there. So at equal depth, what is drawn later wins, and an edge stays visible on its face. Edges are mixed with what is behind them, because they fade where they would run together on screen, as in a grating far away.

**Cut faces come after the solid model.** First, all faces of the solid along the line of sight are counted in the stencil, without a depth test: up for a face seen from the back, down for one seen from the front. Where the count does not end at zero, the camera looks through the cut into the solid, and there the cut face is filled. The filling does test the depth, like any other face, so a part in front hides it.

**See-through parts come late, from far to near.** They are mixed with what is behind them, so that has to be there already, and another order would give another colour. The program can ask for a certain order for some objects; that goes first. They test depth but do not write it. Of a see-through solid, the far side is drawn before the near side.

**What is on top comes near the end.** It ignores the depth. Anything drawn after it could cover it.

**The water comes between the solid and the see-through parts.** It shows the model through its surface, so the solid model has to be finished. It reads the model's colour from a copy and its depth from the depth texture itself. The pass therefore cannot write depth. That is why the water has a pass of its own, and why what follows needs another one.

**The views from the sun, from above the seabed and in the water's mirror come before the model.** The model and the water read them. The slice at the seabed and the sun's view for the water are kept from frame to frame, so a frame in which nothing has changed goes without them.

## Two culling passes

Drawing something hidden costs time and changes nothing. To know what is hidden, one needs the depth of what hides it, and that depth only exists after drawing. With a large model, the renderer solves this with a guess:

1. `adacpp.cull_early` picks the clusters (small groups of triangles) that were visible in the last frame. It leaves out those that are now outside the view or face away.
2. `early` draws them. The result is most of the picture, and its depth.
3. `adacpp.hzb_cull_late` makes a pyramid from that depth: smaller and smaller copies in which each point holds the farthest depth of its area. Then it tests every cluster against the pyramid. It picks those that are visible but not drawn yet, and notes for the next frame what is visible.
4. `late` draws the newly picked ones, then the lines and edges.

If only the first step were done, whatever comes into view would be missing for a frame. The [page of the large scene](explain/render-frame-large.html) shows which buffer carries what from one pass to the next.

The test can keep a cluster that turns out to be hidden, but it does not drop a visible one: it compares the nearest point of the ball around the cluster with the farthest depth behind it.

## The post chain

With HDR on, the passes above draw into a texture that can hold more light than a screen shows. Then `adacpp.post` maps it to the range of the screen. With bloom, it first runs several more times: it takes the bright parts out, makes them smaller step by step and adds them up again on the way back. The last run mixes this glow with the picture. See [render_effects.md](render_effects.md).

## What the pages don't cover

The pages are not complete. No recorded scene has these:

- **HDR, bloom and tone mapping:** the passes named `adacpp.post`
- **Picking:** finding what is under the pointer is a small rendering of its own, `adacpp.pick`, and not a part of the frame
- **Shapes that change into another shape** (morph targets): the vertex shader mixes two sets of positions
- **Colours for each vertex**, and point lights
- **Setting up:** the surroundings to reflect (`adacpp.env_pass`), the foam and the starting waves are worked out once, before the recorded frame
- **A picture without multisampling**, where nothing has to be resolved. Edges up to a pixel wide are then drawn twice, as two pixels side by side that share their darkness (`SMOOTH` in the shader), so that slanted ones are not staircases
- **A water that is cut open**, or a camera under water
- **What the driver and the GPU do on their own**, such as waiting between passes. The pages say where that is so.

## How the pages are made

```sh
pixi run -e render explain-render
```

This records the scenes of `tests/cpp/render_frame_scenes.h` and writes the pages. It needs Linux, git's history and a graphics adapter; a software one will do. The calls, states, sizes and counts come from the recording, and the explanations from `tools/render_frame/explanations.toml`. Each page says at its top which version of the renderer it shows, and which commit was the last to change `src/render`.

The pages may be older than the code, and no test compares them with it. With new pages, change the sentence below the table at the top of this document.

The explanations and the order in this document do follow the code:

- `tests/py/test_explain_pages.py` finds passes, pipelines, buffers and shaders without a text, and texts of things that are gone. It needs no adapter.
- The test `render_frame_pages` records the scenes and makes the pages in a temporary folder. It fails if that is not possible, if a text is not used, or if a frame has another order than this document. To run it: `ctest --test-dir build-render -R render_frame_pages`.
