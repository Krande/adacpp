// For builds that link OCCT: the native Python module and the pyodide wheel.
#include "kernel.h"
#include "occt/occt_kernel.h"

const adacpp::kernel::Kernel *adacpp::kernel::exact_kernel() {
    return &occt_kernel();
}
