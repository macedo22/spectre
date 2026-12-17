// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <pup.h>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Options/Context.hpp"
#include "Options/String.hpp"
#include "Utilities/TMPL.hpp"

namespace gh::spec {
/// Finalize a global RMS only after summing its numerator and measure.
struct FinalizeRms {
  std::vector<double> operator()(std::vector<double> values,
                                 double measure) const;
};

/// Options corresponding to SpEC's constraint-energy compute items.
struct EnergyOptions {
  struct EnergyCoefficients {
    using type = std::array<double, 4>;
    static constexpr Options::String help =
        "Coefficients of the gauge, two-index/F, three-index, and four-index "
        "terms, in that order.";
  };
  struct NormalizationCoefficients {
    using type = std::array<double, 3>;
    static constexpr Options::String help =
        "Coefficients of the derivatives of the metric, Pi, and Phi.";
  };
  struct EnergySquareRoot {
    using type = bool;
    static constexpr Options::String help =
        "SpEC's Sqrt option for GhCe (normally true).";
  };
  struct NormalizationSquareRoot {
    using type = bool;
    static constexpr Options::String help =
        "SpEC's Sqrt option for GhCeDenom (normally true).";
  };
  using options = tmpl::list<EnergyCoefficients, NormalizationCoefficients,
                             EnergySquareRoot, NormalizationSquareRoot>;
  static constexpr Options::String help =
      "SpEC energy conventions. NormalizedGhCe is GhCe/(1.e-10+GhCeDenom).";

  EnergyOptions() = default;
  EnergyOptions(std::array<double, 4> energy_coefficients,
                std::array<double, 3> normalization_coefficients,
                bool energy_square_root, bool normalization_square_root,
                const Options::Context& context = {});
  void pup(PUP::er& p);

  std::array<double, 4> energy_coefficients{{1., 1., 1., 1.}};
  std::array<double, 3> normalization_coefficients{{1., 1., 1.}};
  bool energy_square_root{true};
  bool normalization_square_root{true};
};

/*!
 * \brief SpEC's GhCe, including its four-index contraction and optional root.
 *
 * With default coefficients the squared quantity is
 * \f$C_a C_a + F_a F_a + \gamma^{ij} C_{ia} C_{ja}
 * + \gamma^{ij} C_{iab} C_{jab}
 * + 2\gamma_{ij} B_{iab}B_{jab}/(\alpha\det\gamma)\f$,
 * where \f$B_{iab}=\epsilon_i{}^{jk}\partial_j\Phi_{kab}\f$ uses the
 * Cartesian Levi-Civita symbol. This deliberately reproduces SpEC's
 * `GhConstraintEnergy` implementation, including its lapse factor; it does
 * not change `gh::constraint_energy`. All components are inertial.
 */
Scalar<DataVector> constraint_energy(
    const tnsr::a<DataVector, 3>& gauge_constraint,
    const tnsr::a<DataVector, 3>& f_constraint,
    const tnsr::ia<DataVector, 3>& two_index_constraint,
    const tnsr::iaa<DataVector, 3>& three_index_constraint,
    const tnsr::iaa<DataVector, 3>& four_index_constraint,
    const tnsr::ii<DataVector, 3>& spatial_metric,
    const tnsr::II<DataVector, 3>& inverse_spatial_metric,
    const Scalar<DataVector>& spatial_metric_determinant,
    const Scalar<DataVector>& lapse, const EnergyOptions& options);

/// SpEC's GhCeDenom: derivative contractions, optionally square rooted,
/// without a spatial volume factor.
Scalar<DataVector> constraint_energy_normalization(
    const tnsr::iaa<DataVector, 3>& d_spacetime_metric,
    const tnsr::iaa<DataVector, 3>& d_pi,
    const tnsr::ijaa<DataVector, 3>& d_phi,
    const tnsr::II<DataVector, 3>& inverse_spatial_metric,
    const EnergyOptions& options);

/// SpEC stores 3Con with a zero temporal first-index slice.
tnsr::abb<DataVector, 3> three_index_constraint(
    const tnsr::iaa<DataVector, 3>& constraint);

/// Fully contract all indices with the supplied 4 by 4 matrix, then take
/// the square root. Includes all symmetry multiplicities, as in SpEC's
/// MetricForTensors. The matrix's index valences are deliberately not used.
DataVector magnitude(const tnsr::a<DataVector, 3>& tensor,
                     const tnsr::aa<DataVector, 3>& metric);
DataVector magnitude(const tnsr::abb<DataVector, 3>& tensor,
                     const tnsr::aa<DataVector, 3>& metric);
}  // namespace gh::spec
