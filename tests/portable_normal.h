// Box-Muller normals over mt19937: test data is the same with every standard library (std::normal_distribution differs
// between libstdc++ and libc++), so quality bounds measured on one host hold on the others.
#pragma once
#include <cmath>
#include <random>

class PortableNormal {
 public:
  float operator()(std::mt19937& random) {
    if (has_spare_) {
      has_spare_ = false;
      return spare_;
    }
    constexpr double two_pi = 6.283185307179586;
    constexpr double inverse_range = 1.0 / 4294967296.0;
    const double uniform_open = (double(random()) + 0.5) * inverse_range;
    const double angle = two_pi * double(random()) * inverse_range;
    const double radius = std::sqrt(-2.0 * std::log(uniform_open));
    spare_ = float(radius * std::sin(angle));
    has_spare_ = true;
    return float(radius * std::cos(angle));
  }

 private:
  float spare_ = 0;
  bool has_spare_ = false;
};
