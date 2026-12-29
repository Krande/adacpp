// The one way to a CAD kernel. An adapter (src/kernel/<name>/) implements Kernel; everything else sees a kernel
// only as this interface: no kernel header, type, exception or tolerance leaves an adapter.
//
// A new kernel is one new adapter, its line in a registration file (exact_kernel below) and one more run of
// the tests in tests/cad/test_kernel.cpp. No caller changes.
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "solid.h"

namespace adacpp::kernel {

struct Error {
    enum class Code {
        None,
        BadInput,     // not a closed solid with its faces turned out of the material, or no usable tolerance
        NotAvailable, // there is no kernel, or it has no such operation
        ForeignShape, // a shape of another kernel
        Unsupported,  // a kind of surface or curve the kernel can't take or give
        Failed,       // the kernel tried and could not
        CheckFailed,  // there was a result and it is wrong
    };
    Code code = Code::None;
    std::string detail; // for people
};

template <class T> class Outcome {
public:
    // NOLINTNEXTLINE(google-explicit-constructor): a function returns its value or its Error as it is
    Outcome(T value) : v_(std::move(value)) {}
    // NOLINTNEXTLINE(google-explicit-constructor): as above
    Outcome(Error error) : v_(std::move(error)) {}

    explicit operator bool() const {
        return v_.index() == 0;
    }
    const T &operator*() const {
        return std::get<0>(v_);
    }
    const T *operator->() const {
        return &std::get<0>(v_);
    }
    const Error &error() const {
        return std::get<1>(v_);
    }

private:
    std::variant<T, Error> v_;
};

enum class Op { Difference, Union, Intersection };

class Kernel;

// A solid held by a kernel. Closed: only the kernel that made it can open it. It may be kept and copied freely, but
// not used after its kernel is gone.
class Shape {
    friend class Kernel;
    Shape(const Kernel *owner, std::shared_ptr<const void> data) : owner_(owner), data_(std::move(data)) {}
    const Kernel *owner_;
    std::shared_ptr<const void> data_;
};

// A shape an operation made, and why the kernel's own check doubts it: empty if it doesn't, or was not asked.
struct Checked {
    Shape shape;
    std::string doubt;
    bool kept_split = false; // by finish: joining the faces would have changed the solid
};

// The public functions are the contract, the same for every adapter: a foreign shape is an error and no exception
// gets out. An adapter overrides those of the private ones it can do; the others answer NotAvailable.
class Kernel {
public:
    virtual ~Kernel() = default;
    Kernel() = default;
    Kernel(const Kernel &) = delete;
    Kernel &operator=(const Kernel &) = delete;

    virtual const char *name() const = 0;

    // Gaps up to `tolerance` (a length in the solid's unit) are taken as closed.
    Outcome<Shape> take_in(const Solid &s, double tolerance) const;
    // Edges that two faces share have one edge_id.
    Outcome<Solid> give_back(const Shape &s) const;
    // One shape per entry of `ops`, each a op b. Asked together because they rest on the same intersection. Where
    // a and b are closer than `tolerance` they may be taken as touching.
    Outcome<std::vector<Shape>> boolean(const Shape &a, const Shape &b, const std::vector<Op> &ops,
                                        double tolerance) const;
    Outcome<double> volume(const Shape &s) const;

    // a less all the tools, in one operation. Each tool is one piece, and they lie apart from each other: their boxes
    // don't meet. Faces that one surface was split into may stay split. With `check` the result is held against what
    // each tool should have left in it.
    Outcome<Checked> subtract(const Shape &a, const std::vector<Shape> &tools, double tolerance, bool check) const;
    // The last step of a series: split faces joined again, unless that changes the solid, and the whole found valid.
    // `s` stays as it is.
    Outcome<Checked> finish(const Shape &s) const;

protected:
    template <class T> Shape wrap(T data) const {
        return Shape(this, std::make_shared<const T>(std::move(data)));
    }
    // What wrap<T> was given. Only for shapes that reached a do_ function, which are this kernel's own.
    template <class T> static const T &open(const Shape &s) {
        return *static_cast<const T *>(s.data_.get());
    }

private:
    virtual Outcome<Shape> do_take_in(const Solid &s, double tolerance) const;
    virtual Outcome<Solid> do_give_back(const Shape &s) const;
    virtual Outcome<std::vector<Shape>> do_boolean(const Shape &a, const Shape &b, const std::vector<Op> &ops,
                                                   double tolerance) const;
    virtual Outcome<double> do_volume(const Shape &s) const;
    virtual Outcome<Checked> do_subtract(const Shape &a, const std::vector<Shape> &tools, double tolerance,
                                         bool check) const;
    virtual Outcome<Checked> do_finish(const Shape &s) const;

    Error lacks(const char *what) const;
    template <class T, class F> Outcome<T> guarded(const std::vector<const Shape *> &shapes, F &&f) const;
};

// The kernel of this build for exact operations, or null. Which one is decided at link time, by the registration
// file in the target's sources: registration_occt.cpp or registration_none.cpp.
const Kernel *exact_kernel();

} // namespace adacpp::kernel
