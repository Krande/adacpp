#include "kernel.h"

#include <exception>

namespace adacpp::kernel {

Error Kernel::lacks(const char *what) const {
    return {Error::Code::NotAvailable, std::string(name()) + " can't " + what};
}

template <class T, class F> Outcome<T> Kernel::guarded(std::initializer_list<const Shape *> shapes, F &&f) const {
    for (const Shape *s : shapes)
        if (s->owner_ != this)
            return Error{Error::Code::ForeignShape, std::string("a shape that ") + name() + " did not make"};
    try {
        return f();
    } catch (const std::exception &e) {
        return Error{Error::Code::Failed, std::string(name()) + ": " + e.what()};
    } catch (...) {
        return Error{Error::Code::Failed, std::string(name()) + ": unknown exception"};
    }
}

Outcome<Shape> Kernel::take_in(const Solid &s, double tolerance) const {
    return guarded<Shape>({}, [&] { return do_take_in(s, tolerance); });
}
Outcome<Solid> Kernel::give_back(const Shape &s) const {
    return guarded<Solid>({&s}, [&] { return do_give_back(s); });
}
Outcome<std::vector<Shape>> Kernel::boolean(const Shape &a, const Shape &b, const std::vector<Op> &ops,
                                            double tolerance) const {
    return guarded<std::vector<Shape>>({&a, &b}, [&] { return do_boolean(a, b, ops, tolerance); });
}
Outcome<double> Kernel::volume(const Shape &s) const {
    return guarded<double>({&s}, [&] { return do_volume(s); });
}

Outcome<Shape> Kernel::do_take_in(const Solid &, double) const {
    return lacks("take in a solid");
}
Outcome<Solid> Kernel::do_give_back(const Shape &) const {
    return lacks("give back a solid");
}
Outcome<std::vector<Shape>> Kernel::do_boolean(const Shape &, const Shape &, const std::vector<Op> &, double) const {
    return lacks("cut solids");
}
Outcome<double> Kernel::do_volume(const Shape &) const {
    return lacks("measure a volume");
}

} // namespace adacpp::kernel
