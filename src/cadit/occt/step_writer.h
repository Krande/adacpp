#ifndef NANO_OCCT_STEP_WRITER_H
#define NANO_OCCT_STEP_WRITER_H

#include <filesystem>
#include <string>
#include <vector>
#include <STEPCAFControl_Writer.hxx>
#include <TopoDS_Shape.hxx>
#include "../../geom/Color.h"

void write_boxes_to_step(const std::string &filename, const std::vector<std::vector<float>> &box_origins,
                         const std::vector<std::vector<float>> &box_dims);

void write_box_to_step(const std::string &filename, const std::vector<float> &box_origin,
                       const std::vector<float> &box_dims);

std::string step_writer_to_string(STEPCAFControl_Writer &writer);

// Write arbitrary shapes (with per-shape name + color) to a STEP file via the
// OCAF/XCAF document model. Backs adapy's StepWriter under the adacpp backend.
void write_shapes_to_step(const std::string &filename, const std::vector<TopoDS_Shape> &shapes,
                          const std::vector<std::string> &names, const std::vector<Color> &colors,
                          const std::string &unit, const std::string &schema, const std::string &top_level_name);

// Write each shape as its own named STEP product (a free shape, no assembly root unless
// `assembly_name` is non-empty). The shapes are in metres; `unit` ("m" or "mm") is the
// length unit the file declares, and "mm" scales the geometry by 1000 so the numbers match
// it. `colors` is empty (no colours) or one per shape. `file_name` and `file_description`
// fill the header's FILE_NAME / FILE_DESCRIPTION (`file_name` defaults to the file's name).
// `schema` is AP214 (default), AP203 or AP242.
void write_named_solids_to_step(const std::string &filename, const std::vector<TopoDS_Shape> &shapes,
                                const std::vector<std::string> &names, const std::vector<Color> &colors,
                                const std::string &unit, const std::string &file_name,
                                const std::string &file_description, const std::string &author,
                                const std::string &organization, const std::string &assembly_name,
                                const std::string &schema);

#endif // NANO_OCCT_STEP_WRITER_H