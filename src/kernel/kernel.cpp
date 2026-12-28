#include "kernel.h"

#include <exception>

namespace adacpp::kernel {

Error Kernel::lacks(const char *what) const {
    return {Error::Code::NotAvailable, std::string(name()) + " can't " + what};
}

template <class T, class F> Outcome<T> Kernel::guarded(const std::vector<const Shape *> &shapes, F &&f) const {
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
Outcome<Checked> Kernel::subtract(const Shape &a, const std::vector<Shape> &tools, double tolerance, bool check) const {
    std::vector<const Shape *> all{&a};
    for (const Shape &t : tools)
        all.push_back(&t);
    return guarded<Checked>(all, [&] { return do_subtract(a, tools, tolerance, check); });
}
Outcome<Checked> Kernel::finish(const Shape &s) const {
    return guarded<Checked>({&s}, [&] { return do_finish(s); });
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
Outcome<Checked> Kernel::do_subtract(const Shape &, const std::vector<Shape> &, double, bool) const {
    return lacks("cut a series");
}
Outcome<Checked> Kernel::do_finish(const Shape &) const {
    return lacks("finish a series");
}

} // namespace adacpp::kernel
