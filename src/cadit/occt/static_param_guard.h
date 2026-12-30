#ifndef ADACPP_STATIC_PARAM_GUARD_H
#define ADACPP_STATIC_PARAM_GUARD_H

#include <Interface_Static.hxx>
#include <string>

// Makes OCCT enter its STEP parameters, with their defaults, into the Interface_Static table. It does that by itself
// only when the first STEP reader or writer is made: before, every parameter reads as empty or 0 and can't be set.
// Call it before reading the table without a reader or writer at hand. Defined in step_writer.cpp.
void ensure_step_params_registered();

// RAII snapshot/restore for an OCCT Interface_Static C-string parameter.
//
// OCCT's Interface_Static table is process-global. A STEP read/write that sets
// e.g. "write.step.schema" or "xstep.cascade.unit" and does not restore it leaks
// that setting into every later OCC operation in the same process — surfacing as
// order-dependent, hard-to-reproduce behaviour. Wrap each parameter you set in a
// guard so the previous value is restored on scope exit (including exceptions).
// The guard registers the parameters first: a value saved before that would be empty, which OCCT refuses when it is
// put back, and the value set in between would stay.
class InterfaceStaticCValGuard {
public:
    explicit InterfaceStaticCValGuard(const char *key) : key_(key) {
        ensure_step_params_registered();
        const char *cur = Interface_Static::CVal(key);
        saved_ = (cur != nullptr) ? cur : "";
    }
    // Saves the value and sets another one for the scope.
    InterfaceStaticCValGuard(const char *key, const char *value) : InterfaceStaticCValGuard(key) {
        Interface_Static::SetCVal(key, value);
    }
    ~InterfaceStaticCValGuard() {
        Interface_Static::SetCVal(key_, saved_.c_str());
    }

    InterfaceStaticCValGuard(const InterfaceStaticCValGuard &) = delete;
    InterfaceStaticCValGuard &operator=(const InterfaceStaticCValGuard &) = delete;

private:
    const char *key_;
    std::string saved_;
};

#endif // ADACPP_STATIC_PARAM_GUARD_H
