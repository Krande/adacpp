// For builds without a CAD kernel: exact operations take their other way, and say so.
#include "kernel.h"

const adacpp::kernel::Kernel *adacpp::kernel::exact_kernel() {
    return nullptr;
}
