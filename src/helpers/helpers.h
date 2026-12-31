#ifndef NANO_OCCT_HELPERS_H
#define NANO_OCCT_HELPERS_H

#include <vector>
#include <TopoDS_Solid.hxx>
#include <TDF_Label.hxx>
#include <XCAFDoc_ColorTool.hxx>
#include <optional>
#include "../geom/Color.h"

TopoDS_Solid create_box(const std::vector<float> &box_origin, const std::vector<float> &box_dims);

// Throw std::invalid_argument, naming the argument and the box, unless every box has an origin and a size of 3 numbers.
void check_box_arguments(const std::vector<float> &box_origin, const std::vector<float> &box_dims);
void check_box_arguments(const std::vector<std::vector<float>> &box_origins,
                         const std::vector<std::vector<float>> &box_dims);

Color random_color();

void set_name(const TDF_Label &label, const std::optional<std::string> &name);

void set_color(const TDF_Label &label, const Color &color, const Handle(XCAFDoc_ColorTool) & tool);

#endif // NANO_OCCT_HELPERS_H
