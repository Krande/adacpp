// What the clash passes ask of the numbers they are given, in one place: coordinates are finite, lengths
// and tolerances are finite and not negative. A NaN fails every comparison, so without the check it does
// not stop a pass but changes its answer.
//
// Each throws std::invalid_argument: ValueError in Python, the module's own error in the browser.

#ifndef ADACPP_CLASH_INPUT_CHECKS_H
#define ADACPP_CLASH_INPUT_CHECKS_H

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace adacpp::clash::checks {

inline std::string text(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", v);
    return buf;
}

inline bool finite3(const double *p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

//! For a point that failed finite3. Apart from the test, so a loop builds `what` only for the bad point.
[[noreturn]] inline void throw_not_finite3(const double *p, const std::string &what) {
    throw std::invalid_argument(what + " is (" + text(p[0]) + ", " + text(p[1]) + ", " + text(p[2]) +
                                "), expected finite numbers");
}

inline void require_finite(double v, const std::string &what) {
    if (!std::isfinite(v))
        throw std::invalid_argument(what + " is " + text(v) + ", expected a finite number");
}

inline void require_not_negative(double v, const std::string &what) {
    if (!std::isfinite(v) || v < 0.0)
        throw std::invalid_argument(what + " is " + text(v) + ", expected a finite number, 0 or more");
}

} // namespace adacpp::clash::checks

#endif // ADACPP_CLASH_INPUT_CHECKS_H
