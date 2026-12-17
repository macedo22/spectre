// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/GeneralizedHarmonic/SpecConstraintNorms.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "Options/ParseError.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"

namespace gh::spec {
std::vector<double> FinalizeRms::operator()(std::vector<double> values,
                                            const double measure) const {
  if (not values.empty() and (not std::isfinite(measure) or measure <= 0.)) {
    ERROR("ObserveSpecConstraints requires a positive finite total measure.");
  }
  for (auto& value : values) {
    value = std::sqrt(value / measure);
  }
  return values;
}

EnergyOptions::EnergyOptions(
    const std::array<double, 4> in_energy_coefficients,
    const std::array<double, 3> in_normalization_coefficients,
    const bool in_energy_square_root, const bool in_normalization_square_root,
    const Options::Context& context)
    : energy_coefficients(in_energy_coefficients),
      normalization_coefficients(in_normalization_coefficients),
      energy_square_root(in_energy_square_root),
      normalization_square_root(in_normalization_square_root) {
  const auto invalid = [](double x) { return not std::isfinite(x) or x < 0.; };
  if (std::any_of(energy_coefficients.begin(), energy_coefficients.end(),
                  invalid) or
      std::any_of(normalization_coefficients.begin(),
                  normalization_coefficients.end(), invalid)) {
    PARSE_ERROR(context,
                "Constraint energy coefficients must be finite and "
                "nonnegative.");
  }
}

void EnergyOptions::pup(PUP::er& p) {
  p | energy_coefficients;
  p | normalization_coefficients;
  p | energy_square_root;
  p | normalization_square_root;
}

Scalar<DataVector> constraint_energy(
    const tnsr::a<DataVector, 3>& c1, const tnsr::a<DataVector, 3>& f,
    const tnsr::ia<DataVector, 3>& c2, const tnsr::iaa<DataVector, 3>& c3,
    const tnsr::iaa<DataVector, 3>& c4,
    const tnsr::ii<DataVector, 3>& spatial_metric,
    const tnsr::II<DataVector, 3>& inverse_spatial_metric,
    const Scalar<DataVector>& det_spatial_metric,
    const Scalar<DataVector>& lapse, const EnergyOptions& options) {
  Scalar<DataVector> result{get(lapse).size(), 0.};
  auto& q = get(result);
  const auto& k = options.energy_coefficients;
  const DataVector four_index_factor =
      2. * k[3] / (get(lapse) * get(det_spatial_metric));
  for (size_t a = 0; a < 4; ++a) {
    q += k[0] * square(c1.get(a)) + k[1] * square(f.get(a));
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        q += k[1] * inverse_spatial_metric.get(i, j) * c2.get(i, a) *
             c2.get(j, a);
        for (size_t b = 0; b < 4; ++b) {
          q += k[2] * inverse_spatial_metric.get(i, j) * c3.get(i, a, b) *
                   c3.get(j, a, b) +
               four_index_factor * spatial_metric.get(i, j) * c4.get(i, a, b) *
                   c4.get(j, a, b);
        }
      }
    }
  }
  if (options.energy_square_root) {
    q = sqrt(q);
  }
  return result;
}

Scalar<DataVector> constraint_energy_normalization(
    const tnsr::iaa<DataVector, 3>& d_metric,
    const tnsr::iaa<DataVector, 3>& d_pi,
    const tnsr::ijaa<DataVector, 3>& d_phi,
    const tnsr::II<DataVector, 3>& inverse_spatial_metric,
    const EnergyOptions& options) {
  Scalar<DataVector> result{d_metric.begin()->size(), 0.};
  auto& q = get(result);
  const auto& k = options.normalization_coefficients;
  for (size_t a = 0; a < 4; ++a) {
    for (size_t b = 0; b < 4; ++b) {
      for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
          q += inverse_spatial_metric.get(i, j) *
               (k[0] * d_metric.get(i, a, b) * d_metric.get(j, a, b) +
                k[1] * d_pi.get(i, a, b) * d_pi.get(j, a, b));
          for (size_t m = 0; m < 3; ++m) {
            for (size_t n = 0; n < 3; ++n) {
              q += k[2] * inverse_spatial_metric.get(i, j) *
                   inverse_spatial_metric.get(m, n) * d_phi.get(i, m, a, b) *
                   d_phi.get(j, n, a, b);
            }
          }
        }
      }
    }
  }
  if (options.normalization_square_root) {
    q = sqrt(q);
  }
  return result;
}

tnsr::abb<DataVector, 3> three_index_constraint(
    const tnsr::iaa<DataVector, 3>& constraint) {
  tnsr::abb<DataVector, 3> result{constraint.begin()->size(), 0.};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t a = 0; a < 4; ++a) {
      for (size_t b = a; b < 4; ++b) {
        result.get(i + 1, a, b) = constraint.get(i, a, b);
      }
    }
  }
  return result;
}

namespace {
template <typename TensorType>
DataVector magnitude_impl(const TensorType& tensor,
                          const tnsr::aa<DataVector, 3>& metric) {
  constexpr size_t rank = TensorType::rank();
  constexpr size_t size = two_to_the(2 * rank);
  const size_t points = tensor.begin()->size();
  // Expand symmetries, then apply the matrix one index at a time. This costs
  // O(rank * 4^(rank+1)), rather than a double loop over all tensor indices.
  std::vector<DataVector> original(size);
  for (size_t s = 0; s < size; ++s) {
    auto remainder = s;
    std::array<size_t, rank> index{};
    for (size_t d = 0; d < rank; ++d) {
      index[d] = remainder % 4;
      remainder /= 4;
    }
    original[s] = tensor.get(index);
  }
  auto transformed = original;
  std::vector<DataVector> next(size, DataVector(points, 0.));
  size_t stride = 1;
  for (size_t d = 0; d < rank; ++d) {
    for (size_t s = 0; s < size; ++s) {
      const size_t i = (s / stride) % 4;
      next[s] = 0.;
      for (size_t j = 0; j < 4; ++j) {
        next[s] += metric.get(i, j) * transformed[s - i * stride + j * stride];
      }
    }
    transformed.swap(next);
    stride *= 4;
  }
  DataVector result(points, 0.);
  for (size_t s = 0; s < size; ++s) {
    result += original[s] * transformed[s];
  }
  if (min(result) < 0.) {
    ERROR(
        "MetricForTensors produced a negative squared magnitude. A "
        "Lorentzian metric does not in general define a real norm.");
  }
  return sqrt(result);
}
}  // namespace

DataVector magnitude(const tnsr::a<DataVector, 3>& tensor,
                     const tnsr::aa<DataVector, 3>& metric) {
  return magnitude_impl(tensor, metric);
}
DataVector magnitude(const tnsr::abb<DataVector, 3>& tensor,
                     const tnsr::aa<DataVector, 3>& metric) {
  return magnitude_impl(tensor, metric);
}
}  // namespace gh::spec
