// The length unit a STEP or IFC file declares for a scale in metres per unit: the one mapping every
// writer of a file header uses. Dep-free.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

namespace adacpp::units {

// The length unit a header declares. ng:: geometry is kept in the file's NATIVE units (the mesh/glb
// path scales by unit_scale at bake time; the B-rep writers emit native coords), so the header has to
// name the unit those coordinates are in. unit_scale = metres per file unit. A scale with an SI prefix
// is one SI unit record; any other (inch, foot, ...) is a conversion-based unit: its exact factor over
// the plain metre.
struct LengthUnit {
    const char *si_prefix = "$"; // of the SI metre; "$" = none. Only when !conversion
    bool conversion = false;
    double factor = 1.0;                        // metres per unit
    const char *step_name = "", *ifc_name = ""; // of the conversion-based unit
};

inline LengthUnit length_unit(double unit_scale) {
    auto close = [&](double b, double rel) { return std::abs(unit_scale - b) <= rel * b; };
    LengthUnit u;
    if (!std::isfinite(unit_scale) || unit_scale <= 0.0)
        return u; // no usable scale: metres
    static constexpr std::pair<double, const char *> SI[] = {{1.0, "$"},       {1e-3, ".MILLI."}, {1e-2, ".CENTI."},
                                                             {1e-1, ".DECI."}, {1e3, ".KILO."},   {1e-6, ".MICRO."}};
    for (const auto &[scale, prefix] : SI)
        if (close(scale, 1e-9)) {
            u.si_prefix = prefix;
            return u;
        }
    u.conversion = true;
    u.factor = unit_scale;
    u.step_name = u.ifc_name = "USER DEFINED LENGTH";
    // Named only when equal but for rounding: the US survey foot is 2e-6 from the foot.
    struct Named {
        double scale;
        const char *step_name, *ifc_name;
    };
    static constexpr Named NAMED[] = {
        {0.0254, "INCH", "inch"}, {0.3048, "FOOT", "foot"}, {0.9144, "YARD", "yard"}, {1609.344, "MILE", "mile"}};
    for (const Named &n : NAMED)
        if (close(n.scale, 1e-12)) {
            u.factor = n.scale;
            u.step_name = n.step_name;
            u.ifc_name = n.ifc_name;
        }
    return u;
}

// A conversion factor as an SPF REAL. With 17 digits it reads back as the same double; 15 leave out the
// rounding error of a computed one (0.0254 squared).
inline std::string exact_real(double x, int max_digits = 17) {
    char buf[40];
    for (int digits = 12; digits <= max_digits; ++digits) {
        std::snprintf(buf, sizeof(buf), "%.*g", digits, x);
        if (std::strtod(buf, nullptr) == x)
            break;
    }
    std::string s(buf);
    if (s.find('.') == std::string::npos)
        s.insert(std::min(s.find_first_of("eE"), s.size()), ".");
    for (char &c : s)
        if (c == 'e')
            c = 'E';
    return s;
}

} // namespace adacpp::units
