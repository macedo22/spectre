// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>

#include "DataStructures/Tensor/EagerMath/Norms.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Constraints.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/SpecConstraintNorms.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Utilities/ConstantExpressions.hpp"

namespace {
void test_energy() {
  const size_t n = 2;
  tnsr::a<DataVector, 3> c1{n, 0.}, f{n, 0.};
  tnsr::ia<DataVector, 3> c2{n, 0.};
  tnsr::iaa<DataVector, 3> c3{n, 0.}, c4{n, 0.};
  tnsr::ii<DataVector, 3> metric{n, 0.};
  tnsr::II<DataVector, 3> inverse{n, 0.};
  for (size_t i = 0; i < 3; ++i) {
    metric.get(i, i) = square(static_cast<double>(i + 2));
    inverse.get(i, i) = 1. / metric.get(i, i);
  }
  const Scalar<DataVector> det{n, 576.};
  const Scalar<DataVector> lapse{DataVector{0.5, 2.}};
  c1.get(0) = 2.;
  f.get(1) = 3.;
  c2.get(0, 1) = 4.;
  // Off-diagonal spacetime components must be counted twice.
  c3.get(1, 0, 2) = 6.;
  c4.get(2, 0, 1) = 3.;
  const std::array<DataVector, 4> terms{
      {DataVector(n, 4.), DataVector(n, 13.), DataVector(n, 8.),
       DataVector{2. * 16. * 2. * 9. / (0.5 * 576.),
                  2. * 16. * 2. * 9. / (2. * 576.)}}};
  for (size_t term = 0; term < 4; ++term) {
    gh::spec::EnergyOptions options{};
    options.energy_coefficients.fill(0.);
    options.energy_coefficients[term] = 2.5;
    for (const bool take_root : {false, true}) {
      options.energy_square_root = take_root;
      DataVector expected = 2.5 * terms[term];
      if (take_root) {
        expected = sqrt(expected);
      }
      CHECK_ITERABLE_APPROX(
          get(gh::spec::constraint_energy(c1, f, c2, c3, c4, metric, inverse,
                                          det, lapse, options)),
          expected);
    }
  }
  gh::spec::EnergyOptions defaults{};
  CHECK_ITERABLE_APPROX(
      get(gh::spec::constraint_energy(c1, f, c2, c3, c4, metric, inverse, det,
                                      lapse, defaults)),
      sqrt(terms[0] + terms[1] + terms[2] + terms[3]));
  // The compatibility calculation must not alter the native definition.
  CHECK_ITERABLE_APPROX(
      get(gh::constraint_energy(c1, f, c2, c3, c4, inverse, det)),
      DataVector(n, 4. + 13. + 8. + 2. * 576. / 16. * 2. * 9.));

  tnsr::iaa<DataVector, 3> d_metric{n, 0.}, d_pi{n, 0.};
  tnsr::ijaa<DataVector, 3> d_phi{n, 0.};
  d_metric.get(0, 0, 1) = 2.;
  d_pi.get(1, 2, 2) = 3.;
  d_phi.get(2, 0, 0, 1) = 4.;
  const std::array<double, 3> denominator_terms{{2., 1., 0.5}};
  for (size_t term = 0; term < 3; ++term) {
    auto options = defaults;
    options.normalization_coefficients.fill(0.);
    options.normalization_coefficients[term] = 3.;
    for (const bool take_root : {false, true}) {
      options.normalization_square_root = take_root;
      const double expected = take_root
                                  ? std::sqrt(3. * denominator_terms[term])
                                  : 3. * denominator_terms[term];
      CHECK_ITERABLE_APPROX(get(gh::spec::constraint_energy_normalization(
                                d_metric, d_pi, d_phi, inverse, options)),
                            DataVector(n, expected));
    }
  }
  const auto parsed = TestHelpers::test_creation<gh::spec::EnergyOptions>(
      "EnergyCoefficients: [1, 2, 3, 4]\n"
      "NormalizationCoefficients: [5, 6, 7]\n"
      "EnergySquareRoot: false\nNormalizationSquareRoot: true\n");
  const auto restored = serialize_and_deserialize(parsed);
  CHECK(restored.energy_coefficients ==
        std::array<double, 4>{{1., 2., 3., 4.}});
  CHECK(restored.normalization_coefficients ==
        std::array<double, 3>{{5., 6., 7.}});
  CHECK_FALSE(restored.energy_square_root);
  CHECK(restored.normalization_square_root);
}

void test_contractions() {
  const size_t n = 2;
  tnsr::iaa<DataVector, 3> c3{n, 0.};
  c3.get(0, 0, 1) = 2.;
  c3.get(1, 1, 2) = -3.;
  const auto padded = gh::spec::three_index_constraint(c3);
  for (size_t a = 0; a < 4; ++a) {
    for (size_t b = 0; b < 4; ++b) {
      CHECK(padded.get(0, a, b) == DataVector(n, 0.));
      for (size_t i = 0; i < 3; ++i) {
        CHECK(padded.get(i + 1, a, b) == c3.get(i, a, b));
      }
    }
  }
  tnsr::aa<DataVector, 3> metric{n, 0.};
  for (size_t a = 0; a < 4; ++a) {
    metric.get(a, a) = 1.;
  }
  CHECK_ITERABLE_APPROX(gh::spec::magnitude(padded, metric),
                        DataVector(n, std::sqrt(26.)));
  CHECK_ITERABLE_APPROX(gh::spec::magnitude(padded, metric),
                        get(pointwise_l2_norm(c3)));
  // A positive definite, nondiagonal matrix tests cross terms as well as
  // multiplicities. Independently evaluate the full six-index contraction.
  metric.get(0, 1) = 0.2;
  metric.get(1, 2) = -0.3;
  metric.get(2, 2) = 2.;
  DataVector expected(n, 0.);
  for (size_t a = 0; a < 4; ++a) {
    for (size_t b = 0; b < 4; ++b) {
      for (size_t c = 0; c < 4; ++c) {
        for (size_t d = 0; d < 4; ++d) {
          for (size_t e = 0; e < 4; ++e) {
            for (size_t f = 0; f < 4; ++f) {
              expected += padded.get(a, b, c) * padded.get(d, e, f) *
                          metric.get(a, d) * metric.get(b, e) *
                          metric.get(c, f);
            }
          }
        }
      }
    }
  }
  CHECK_ITERABLE_APPROX(gh::spec::magnitude(padded, metric), sqrt(expected));
  tnsr::a<DataVector, 3> c1{n, 0.};
  c1.get(0) = 2.;
  c1.get(1) = -3.;
  CHECK_ITERABLE_APPROX(gh::spec::magnitude(c1, metric),
                        DataVector(n, std::sqrt(4. + 9. - 2.4)));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.GeneralizedHarmonic.SpecConstraintNorms",
                  "[Unit][Evolution]") {
  test_energy();
  test_contractions();
  CHECK_THROWS_WITH((gh::spec::FinalizeRms{}({1.}, 0.)),
                    Catch::Matchers::ContainsSubstring("positive finite"));
}
