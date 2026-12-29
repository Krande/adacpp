# Native IFC writer: records and model description

`adacpp.cad.stream_ngeom_to_ifc` writes IFC4 / IFC4X3_ADD2 files from a stream of NGEOM records,
without ifcopenshell (also in the Pyodide wheel). This page is the field reference for what a
record and the `model` argument can carry.

```python
adacpp.cad.stream_ngeom_to_ifc(records, out_path, schema="IFC4X3_ADD2", unit_scale=1.0,
                               deflection=2.0, angular_deg=20.0, model=None, strict=False)
```

## Capability levels

Callers gate on the probes; a build without a probe has level 0.

| probe | level | what it means |
|---|---|---|
| `ifc_member_records_version()` | 1 | a record's sixth element may be a **member** description (IfcBeam / IfcColumn / IfcMember / IfcPlate / IfcSlab / IfcBuildingElementProxy with axis, profile, cuts, material, property sets) |
| `ifc_writer_records_version()` | 1 | the `model` argument (project, owner history, spatial structure, groups and systems, types, relationships); **product** descriptions of any class; tapered extrusion, sweep and revolve bodies; quantity sets, ports, openings on any product; `strict` and the `skipped` report |
| `ifc_writer_records_version()` | 2 | adds `material_profile` (a member's material through `IfcMaterialProfileSetUsage`), `"parametric"` profiles of any `IfcProfileDef` class, profiles shared by `key`, and a tapered extrusion's end profile written as an `IfcDerivedProfileDef` of its start when it is the start scaled (released in 0.52.0) |
| `ifc_writer_records_version()` | 3 | adds product bodies given as `items` (CSG primitives `IfcBlock` / `IfcRightCircularCylinder` / `IfcRightCircularCone` / `IfcSphere` / `IfcRectangularPyramid`, tessellated `IfcTriangulatedFaceSet` / `IfcPolygonalFaceSet`), `mapped_items` (`IfcMappedItem` of a shared `IfcRepresentationMap` of another product's body), TRI_MESH blobs written as `IfcTriangulatedFaceSet`, and point lists stated per schema (no `TagList` in IFC4) (released in 0.53.0) |
| `ifc_writer_records_version()` | 4 | adds **entity values** for any attribute of any entity (see below): curves -- trimmed circles and ellipses, composite and alignment curves -- in profiles (`"parametric"` profiles of any class, e.g. `IfcArbitraryClosedProfileDef` with an `IfcCompositeCurve` outer curve), in the `Axis` representation (`axis`) and as a sweep's `directrix`; `grid_axes` for `IfcGrid` containers; `items` of kind `"entity"` (any representation item) and `"curve"` (wire bodies); `cuts` on any solid body; `model["materials"]`; and the schema queries `ifc_schema_entity` / `ifc_schema_enum` |

## Entity values (level 4)

Wherever an attribute value is accepted (`attributes` of any object, `"parametric"` profile
attributes, relation attributes) and in `axis`, `sweep.directrix` and `items[].entity`, a value may
be an entity to write:

* `{"ifc_class": "IfcTrimmedCurve", "attributes": {"BasisCurve": {...}, "Trim1": [...], ...}}` -- any
  non-abstract entity of the schema, its attributes by name, nested to any depth (written bottom-up,
  each instance once per occurrence);
* `{"type": "IfcParameterValue", "value": 0.5}` -- a defined-type value where the attribute is a
  select (`IfcTrimmingSelect`, `IfcCurveMeasureSelect`, `IfcValue`, ...);
* a list of either, for list attributes (nested lists for lists of lists).

Each value is checked against the schema: the attribute must accept the entity (its declared entity,
or a member of its select), the defined type must be a member of the select, mandatory attributes
must be given, enumeration items must be the schema's. The schema table now holds every entity,
select, defined type and enumeration of IFC4 and IFC4X3_ADD2.

`grid_axes` on an `IfcGrid` container: `{"u": [{"tag", "points": [(x, y, z), ...], "same_sense"?}],
"v": [...], "w"?: [...]}` -> `UAxes` / `VAxes` / `WAxes` of `IfcGridAxis` with an `IfcPolyline`.

`model["materials"]`: material dicts (as a product's `material`) written as `IfcMaterial` whether
or not a product uses them (one per name, shared with the products' own).

Schema queries (no ifcopenshell needed, also in the browser):

* `adacpp.cad.ifc_schema_entity(schema, name)` -> `{name, abstract, supertype, supertypes,
  is_product, is_element, is_spatial, attributes: [{name, kind, optional, derived, ref_type}],
  predefined_items}` or None;
* `adacpp.cad.ifc_schema_enum(schema, name)` -> the enumeration's items or None.

Adding an optional key does not bump a level; a change of meaning does.

## Two modes

* `model=None` (legacy): the fixed header (project `adacpp model`, length and plane-angle units),
  record paths written as nested `IfcSpatialZone`s, member descriptions as before. A product
  description without a profile body is rejected here (`ValueError`): pass `model=`.
* `model={...}`: the full writer described below.

In both modes nothing is dropped silently: anything that could not be written is reported in the
audit dict's `"skipped"` list (`{name, guid, reason}`) and as a `RuntimeWarning`, or raised as
`RuntimeError` when `strict=True`. Invalid descriptions (an unknown or abstract class, an attribute
the class does not have, a value of the wrong kind, an enumeration item the schema does not list,
a missing mandatory attribute, a missing or malformed GUID, a GUID used twice) raise `ValueError`.

## Classes and attributes

Any non-abstract class of the schema is accepted where it fits (products are `IfcProduct`
subtypes, groups `IfcGroup`, types `IfcTypeObject`, relations `IfcRelationship`). Attributes are
given by their schema name and placed by the class's attribute layout. The layouts come from a table
generated from ifcopenshell's schema definitions at development time
(`tools/gen_ifc_schema_table.py` -> `src/cad/ifc_schema_table.h`); ifcopenshell is not needed at run
time.

## The object fields (`Obj`)

Used for containers, products, ports, openings, groups and types.

| key | meaning |
|---|---|
| `ifc_class` | the class (default per use: `IfcBuildingStorey`, `IfcBuildingElementProxy`, `IfcDistributionPort`, `IfcOpeningElement`, `IfcGroup`, ...) |
| `guid` | the caller's 22-character IFC GUID (required) |
| `name` | `Name` |
| `description`, `object_type`, `tag`, `long_name`, `predefined_type` | shortcuts, written where the class has the attribute |
| `attributes` | `{AttributeName: value}`: any other attribute (strings, numbers, bools, enumeration items as strings, lists of simple values) |
| `placement` | 16 floats, column-major 4x4 **world** matrix in model units; written relative to the parent's placement. A scale or a mirror in it is kept (see [Scaled and mirrored placements](#scaled-and-mirrored-placements)) |
| `parent` | GUID of the container: spatial elements aggregate spatial elements and contain elements; elements aggregate their parts |
| `psets` | `{set: {name: value}}`; a value is str / float / int / bool / None (written as empty text) / list (`IfcPropertyListValue`) / dict (`IfcComplexProperty`) |
| `qsets` | `{set: {name: (kind, value)}}`, kind `length` `area` `volume` `count` `weight` `time` (`number` in IFC4X3) -> `IfcElementQuantity` |
| `ports` | list of `Obj` (default `IfcDistributionPort`; e.g. `attributes={"FlowDirection": "SINK", "SystemType": ...}`), nested on the object by `IfcRelNests` |

### Scaled and mirrored placements

An `IfcLocalPlacement` holds a right-handed rotation and a move. What a matrix has beyond that, up to a relative
1e-5, is written with the body:

* **a scale or a mirror**: the body is an `IfcMappedItem` with an `IfcCartesianTransformationOperator3D`
  (`...3DnonUniform` where the three scales differ), and so is an opening's. The points of an `axis` polyline are
  scaled; an `axis` given as an entity is mapped as well. A `material_profile` states the section's size, so with a
  scaled body the plain material is written instead, and that is reported.
* **a shear** (axes that are not square to each other) or a flattened matrix: no operator holds it. The body, the
  opening or the mapped copy is left out and reported; the product itself is written.
* **an object without a body** (a container, a port) keeps the origin, z and x of its matrix. Only a sheared or
  flattened one is reported.

What is placed below such an object is placed by its own world matrix, as always.

## `model`

| key | meaning |
|---|---|
| `project` | `Obj` (`IfcProject`): `guid`, `name`, `psets`, attributes. Every GUID the writer has to make up (relationships, property sets) is derived from the project GUID, so models with different project GUIDs never share one; without a project GUID a random one is used |
| `owner_history` | `{"person": {"identification", "family_name", "given_name", "middle_names", "prefix_titles", "suffix_titles", "roles"}, "organization": {"identification", "name", "description"}, "application": {"version", "full_name", "identifier"}, "state", "change_action", "creation_date", "last_modified_date"}`; omitted: no owner history |
| `file` | SPF header: `name`, `time_stamp`, `author`, `organization`, `preprocessor_version`, `originating_system`, `authorization`, `description` |
| `spatial` | list of `Obj`: the containers (`IfcSite`, `IfcBuilding`, `IfcBuildingStorey`, `IfcSpace`, `IfcSpatialZone`, an element such as an `IfcPump` that other products are parts of). `parent` None: aggregated by the project. Any order |
| `groups` | list of `Obj` + `members` (GUIDs), `services` (GUIDs of spatial elements, for an `IfcSystem`), `assign_name` -> the group (`IfcGroup`, `IfcDistributionSystem`, ...) + `IfcRelAssignsToGroup` (+ `IfcRelServicesBuildings`) |
| `types` | list of `Obj` + `objects` (GUIDs) -> the type (its `psets` as `HasPropertySets`) + `IfcRelDefinesByType` |
| `relations` | list of `{"ifc_class", "guid", "name", "description", "attributes"}`: any relationship; reference attributes take GUIDs (a list for a set) |

Units: length, area, volume, plane angle (radian). `unit_scale` is metres per model unit: m, dm, cm,
mm, km and um are SI units with that prefix; any other scale (inch, foot, ...) is an
`IfcConversionBasedUnit` over the metre with that factor, and the area and volume units are its square
and cube over the square and cubic metre. Nothing is rescaled: coordinates and `qsets` values are
written as given, so lengths, areas and volumes are in the model's unit, its square and its cube.
Contexts: `Model` with `Body`, `Axis` and `Box` subcontexts.

Products without a `parent` (and without a record path) go to the first root container; with no
containers at all, into one `IfcSpatialZone` `Model`.

## Records

`(name, blob, rgba|None, transforms|None, paths|None, product|None)`

* With a `product` description (`Obj` plus the keys below): one product of its class with its
  GUID. Its body is the blob (in the product's own coordinates, relative to `placement`; without a
  `placement` the record's single transform is the placement, and more than one transform is an
  error), or a profile body. A product with neither has no representation.
* Without one: an `IfcBuildingElementProxy` per transform (geometry shared through `IfcMappedItem`
  when there are several), placed in the container its record path names.

| product key | meaning |
|---|---|
| `material` | `{"name", "category", "guid", "properties_name", "properties": [(name, value, ifc_type)]}`; materials are shared by name, one `IfcRelAssociatesMaterial` each (its GUID: the material's `guid`) |
| `color` | 4 floats (else the record's rgba) |
| `openings` | `[{"guid", "name", "blob", "placement" (world), "predefined_type"?}]` -> `IfcOpeningElement` + `IfcRelVoidsElement` |
| `axis` | `[(x, y, z), ...]` product-local polyline -> `Axis` / `Curve3D` representation, written before the body (a weld's path) |
| `profile` + `extrusion` | `{"origin", "axis", "ref", "direction", "depth"}` -> `IfcExtrudedAreaSolid`; with `extrusion.end_profile` -> `IfcExtrudedAreaSolidTapered` |
| `sweep` | `{"profile", "directrix": curve, "fixed_reference": (x, y, z), "position"?}` -> `IfcFixedReferenceSweptAreaSolid` |
| `revolve` | `{"profile", "axis": ((x, y, z), (dx, dy, dz)), "angle": radians, "position"?}` -> `IfcRevolvedAreaSolid` |
| `cuts` | half-space cuts as for member records -> `IfcBooleanClippingResult` |
| `material_profile` | (level 2) `{"name", "description", "category", "priority", "set_name", "set_description", "cardinal_point"}` -> the `material` and the body's profile as `IfcMaterialProfile` in an `IfcMaterialProfileSet`, associated through `IfcMaterialProfileSetUsage` (`CardinalPoint`) instead of the bare material. Sets and usages are shared by identical statements; one `IfcRelAssociatesMaterial` per usage |
| `items` | (level 3) the body as representation items, in the product's own frame (instead of the blob): `{"kind": "block", "position"?, "x_length", "y_length", "z_length"}`, `{"kind": "cylinder", "position"?, "height", "radius"}`, `{"kind": "cone", "position"?, "height", "bottom_radius"}`, `{"kind": "sphere", "position"?, "radius"}`, `{"kind": "pyramid", "position"?, "x_length", "y_length", "height"}` (representation type `CSG`, the primitives as adapy's writer states them, not wrapped in `IfcCsgSolid`); `{"kind": "triangulated", "coordinates": [(x, y, z)], "faces": [[i, j, k]], "closed"?}` and `{"kind": "polygonal", "coordinates", "faces": [[i, ...]], "inner_faces"?: per face [[i, ...]], "closed"?}` (0-based indices; `Tessellation`). Each item may carry its own `color` |
| `mapped_items` | (level 3) `[{"source": guid, "transform"?: 16 floats}]`: the body as `IfcMappedItem`s of one shared `IfcRepresentationMap` (identity origin) of the source product's Body, each by an `IfcCartesianTransformationOperator3DnonUniform` (axes normalised, their lengths the scales) in this product's frame; representation type `MappedRepresentation`. The source must be written earlier in the stream and have a body of its own |
| `items` (level 4) | `{"kind": "entity", "entity": <entity value>, "rep_type"?}`: any representation item written as given (an `IfcBooleanResult` tree, an `IfcAdvancedFace`, a curve ...); the representation type defaults by class (`Curve3D` for curves, `CSG`, `SweptSolid`, `AdvancedSweptSolid`, `Tessellation`, `AdvancedBrep`, `Brep`, `SurfaceModel` ...). `{"kind": "curve", "curve": <polyline / indexed curve>}`: a `Curve3D` item. Items that are all curves make a wire-only body |
| `cuts` (level 4) | on any product whose body is a solid (blob or `items`, not only profile bodies): each `{"origin", "normal", "xdir"?, "agreement"}` an `IfcHalfSpaceSolid` (`AgreementFlag` true: the normal points away from the half-space's material) subtracted from every body item -- by `IfcBooleanClippingResult` for a swept solid (`Clipping`), else by `IfcBooleanResult` (`CSG`) |
| `axis` (level 4) | may also be an entity value: the `Axis` representation's curve (e.g. a revolved beam's `IfcTrimmedCurve` on an `IfcCircle`) |

A blob root that is a pre-triangulated body (NGEOM TRI_MESH) is written as an
`IfcTriangulatedFaceSet` (level 3); B-rep roots, including B-spline faces, are written as an
`IfcAdvancedBrep` (as before: a curved plate's thick shell is a product with that blob).

Profiles and curves are the member records' forms: a profile is
`{"kind": "curves" | "circle" | "circle_hollow" | "parametric", "name", "outer", "inners", "radius",
"wall_thickness", "properties", "ifc_class", "attributes", "key"}`, a curve `{"kind": "polyline" | "indexed", "points",
"segments": [("line" | "arc", (1-based indices))]}`. `position` is `{"origin", "axis", "ref"}`.

* `"parametric"` (level 2, model mode): any `IfcProfileDef` class by `ifc_class` with its attributes by
  name, e.g. `{"kind": "parametric", "ifc_class": "IfcIShapeProfileDef", "name": "IPE300",
  "attributes": {"OverallWidth": 0.15, "OverallDepth": 0.3, "WebThickness": 0.0071,
  "FlangeThickness": 0.0107}}`; `ProfileType` defaults to `AREA`, `ProfileName` is `name`.
* `key` (level 2): profiles with the same key are written once (with their `properties`) and shared
  by every member that names it -- one profile per section, as a model writer states it.
* Tapered extrusions (level 2): IFC requires the end profile to be of the start's parametric type, or
  an `IfcDerivedProfileDef` of the start (`IfcTaperedSweptAreaProfiles`). Give parametric profiles of
  one class at both ends, or curve profiles: when the end is the start scaled along x and y (arcs:
  uniformly) it is written as an `IfcDerivedProfileDef` with an
  `IfcCartesianTransformationOperator2DnonUniform`; otherwise it is written as given.

A weld, for example, is a product `{"ifc_class": "IfcFastener", "predefined_type": "WELD",
"axis": path, "psets": {"Pset_FastenerWeld": {...}}}` with its bead as the blob.
