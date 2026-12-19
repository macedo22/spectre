// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "NumericalAlgorithms/SphericalHarmonics/SpherepackCache.hpp"

#include <cstddef>
#include <vector>

#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/SpherepackIterator.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/StaticCache.hpp"

namespace ylm {
const Spherepack& get_spherepack_cache(const size_t l_max,
                                     const size_t number_of_phi_points) {
  const size_t n_phi = number_of_phi_points == 0 ? 2 * l_max + 1
                                               : number_of_phi_points;
  if (n_phi != 2 * l_max + 1 and n_phi != 2 * l_max + 2) {
    ERROR("Spherical-harmonic meshes require n_phi = 2*l_max+1 or "
          "2*l_max+2. Got l_max=" << l_max << ", n_phi=" << n_phi);
  }
  static const auto spherepack_cache =
      make_static_cache<CacheRange<2, 151>, CacheRange<0, 2>>(
          [](const size_t l, const size_t extra_phi_point) {
            return ylm::Spherepack(l, l, 2 * l + 1 + extra_phi_point);
          });
  return spherepack_cache(l_max, n_phi - (2 * l_max + 1));
}

const SphericalHarmonicModesByDegree& get_modes_by_degree_cache(
    const size_t l_max) {
  // Note the arbitrary max cache size
  static const auto cache =
      make_static_cache<CacheRange<2, 151>>([](const size_t l) {
        SphericalHarmonicModesByDegree result;
        result.l_start.assign(l + 2, 0);

        // Count modes per degree
        SpherepackIterator iter{l, l};
        while (iter) {
          ++result.l_start[iter.l() + 1];
          ++iter;
        }
        // Build prefix sums
        for (size_t ell = 1; ell <= l + 1; ++ell) {
          result.l_start[ell] += result.l_start[ell - 1];
        }
        // Fill offsets using write positions initialised from the prefix sums
        result.offsets.resize(result.l_start[l + 1]);
        std::vector<size_t> write_pos(
            result.l_start.begin(),
            result.l_start.begin() + static_cast<std::ptrdiff_t>(l + 1));
        iter.reset();
        while (iter) {
          result.offsets[write_pos[iter.l()]++] = iter();
          ++iter;
        }
        return result;
      });
  return cache(l_max);
}
}  // namespace ylm
