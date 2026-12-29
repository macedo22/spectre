// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <pup.h>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/Magnitude.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Domain/Block.hpp"
#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/Creators/CylindricalBinaryCompactObject.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/OptionTags.hpp"
#include "Domain/Creators/TimeDependentOptions/BinaryCompactObject.hpp"
#include "Domain/Creators/TimeDependentOptions/RotationMap.hpp"
#include "Domain/Creators/TimeDependentOptions/ShapeMap.hpp"
#include "Domain/Domain.hpp"
#include "Domain/ExcisionSphere.hpp"
#include "Domain/FunctionsOfTime/FixedSpeedCubic.hpp"
#include "Domain/FunctionsOfTime/PiecewisePolynomial.hpp"
#include "Domain/FunctionsOfTime/QuaternionFunctionOfTime.hpp"
#include "Domain/Structure/ObjectLabel.hpp"
#include "Framework/TestCreation.hpp"
#include "Helpers/Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Helpers/Domain/Creators/TestHelpers.hpp"
#include "Helpers/Domain/DomainTestHelpers.hpp"
#include "Informer/InfoFromBuild.hpp"
#include "NumericalAlgorithms/SphericalHarmonics/Spherepack.hpp"
#include "Utilities/CartesianProduct.hpp"
#include "Utilities/GetOutput.hpp"
#include "Utilities/MakeArray.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/TMPL.hpp"

namespace {
using ExpirationTimeMap = std::unordered_map<std::string, double>;
using CylBCO = ::domain::creators::CylindricalBinaryCompactObject;
using InnerSphere = CylBCO::InnerSphere;
using OuterSphereOptions = CylBCO::OuterSphereOptions;
using TimeDepOptions = domain::creators::bco::TimeDependentMapOptions<true>;
using RefinementMap =
    std::unordered_map<std::string,
                       std::variant<std::array<size_t, 2>, size_t>>;
using GridPointsMap = std::unordered_map<
    std::string, std::variant<std::array<size_t, 3>, std::array<size_t, 2>>>;
using Distribution = domain::CoordinateMaps::Distribution;

std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
create_inner_boundary_condition() {
  // TestHelpers::domain::BoundaryConditions::TestBoundaryCondition
  // takes a direction and a block_id in its constructor.  In this
  // test, these parameters are not used for anything (other than when
  // comparing different BoundaryCondition objects using operator==)
  // and they have no relationship with any actual boundary directions
  // or block_ids in the Domain.  So we fill them with arbitrarily
  // chosen values, making sure that the parameters are chosen
  // differently for the inner and outer boundary conditions.
  return std::make_unique<
      TestHelpers::domain::BoundaryConditions::TestBoundaryCondition<3>>(
      Direction<3>::upper_xi(), 463);
}

std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
create_outer_boundary_condition() {
  // TestHelpers::domain::BoundaryConditions::TestBoundaryCondition
  // takes a direction and a block_id in its constructor.  In this
  // test, these parameters are not used for anything (other than when
  // comparing different BoundaryCondition objects using operator==)
  // and they have no relationship with any actual boundary directions
  // or block_ids in the Domain.  So we fill them with arbitrarily
  // chosen values, making sure that the parameters are chosen
  // differently for the inner and outer boundary conditions.
  return std::make_unique<
      TestHelpers::domain::BoundaryConditions::TestBoundaryCondition<3>>(
      Direction<3>::upper_eta(), 314);
}

std::pair<std::vector<std::string>,
          std::unordered_map<std::string, std::unordered_set<std::string>>>
block_names_and_groups(const bool include_inner_sphere_A,
                       const bool include_inner_sphere_B) {
  std::vector<std::string> block_names{
      "CAFilledCylinder", "CACylinder", "EAFilledCylinder", "EACylinder",
      "EBFilledCylinder", "EBCylinder", "MAFilledCylinder", "MBFilledCylinder",
      "CBFilledCylinder", "CBCylinder"};
  std::unordered_map<std::string, std::unordered_set<std::string>> block_groups{
      {"Outer",
       {{"CAFilledCylinder", "CBCylinder", "CBFilledCylinder", "CACylinder"}}},
      {"InnerA", {"EAFilledCylinder", "MAFilledCylinder", "EACylinder"}},
      {"InnerB", {"EBFilledCylinder", "MBFilledCylinder", "EBCylinder"}}};

  if (include_inner_sphere_A) {
    block_names.insert(block_names.end(), {"InnerAShell0"});
    block_groups.insert({"InnerSphereA", {"InnerAShell0"}});
  }
  if (include_inner_sphere_B) {
    block_names.insert(block_names.end(), {"InnerBShell0"});
    block_groups.insert({"InnerSphereB", {"InnerBShell0"}});
  }
  block_names.insert(block_names.end(), {"OuterShell0"});
  block_groups.insert({"OuterSphere", {"OuterShell0"}});

  return std::make_pair(block_names, block_groups);
}

// Explicit equivalent of the former single-number grid specification.
GridPointsMap uniform_grid_points(const size_t value, const bool inner_a,
                                  const bool inner_b) {
  GridPointsMap result;
  for (const auto& name : block_names_and_groups(inner_a, inner_b).first) {
    result[name] = std::array<size_t, 3>{
        value, value,
        name.find("Shell") != std::string::npos ? 2 * value + 1 : value};
    if (name.find("FilledCylinder") != std::string::npos) {
      result[name] = std::array<size_t, 3>{value, 4 * value - 3, value};
    }
  }
  return result;
}

static constexpr int precision = std::numeric_limits<double>::max_digits10;

std::string stringize(const double t) {
  std::stringstream ss{};
  ss << std::setprecision(precision) << t;
  return ss.str();
}

std::string stringize(const std::array<double, 3>& t) {
  std::stringstream result{};
  result << std::setprecision(precision) << "[";
  bool first = true;
  for (const auto& item : t) {
    if (not first) {
      result << ", ";
    }
    result << item;
    first = false;
  }
  result << "]";
  return result.str();
}

std::string create_option_string(
    const bool add_time_dependence,
    const bool with_additional_outer_radial_refinement,
    const bool with_additional_grid_points, const bool include_inner_sphere_A,
    const bool include_inner_sphere_B, const Distribution radial_distribution_A,
    const Distribution radial_distribution_B, const bool add_boundary_condition,
    const std::array<double, 3>& center_objectA,
    const std::array<double, 3>& center_objectB,
    const double inner_radius_objectA, const double inner_radius_objectB,
    const double outer_radius,
    const std::optional<double> z_cut_ea_upper = std::nullopt,
    const std::optional<double> z_cut_eb_upper = std::nullopt,
    const std::optional<double> z_cut_ca_lower = std::nullopt,
    const std::optional<double> z_cut_cb_lower = std::nullopt) {
  const std::string time_dependence{
      add_time_dependence ? ("  TimeDependentMaps:\n"
                             "    GridCenters:\n"
                             "      ScaleInspiralRateBy: 0.8\n"
                             "      SpecEvolutionParametersPerlFile: "s +
                             unit_test_src_path() +
                             "/../InputFiles/GrMhd/GhValenciaDivClean/"
                             "EvolutionParameters.perl\n"
                             "    InitialTime: 1.0\n"
                             "    ExpansionMap: None\n"
                             "    RotationMap:\n"
                             "      InitialAngularVelocity: [0.0, 0.0, -0.2]\n"
                             "    TranslationMap: None\n"
                             "    SkewMap: None\n"
                             "    ShapeMapA:\n"
                             "      LMax: 8\n"
                             "      CoefficientTruncationLimit: 0.\n"
                             "      InitialValues: Spherical\n"
                             "      SizeInitialValues: [1.1, 0.0, 0.0]\n"
                             "    ShapeMapB:\n"
                             "      LMax: 8\n"
                             "      CoefficientTruncationLimit: 0.\n"
                             "      InitialValues: Spherical\n"
                             "      SizeInitialValues: [1.2, 0.0, 0.0]\n")
                          : "  TimeDependentMaps: None\n"};

  const std::string boundary_conditions{
      add_boundary_condition ? std::string{"  BoundaryConditions:\n"
                                           "    InnerBoundary:\n"
                                           "      TestBoundaryCondition:\n"
                                           "        Direction: upper-xi\n"
                                           "        BlockId: 463\n"
                                           "    OuterBoundary:\n"
                                           "      TestBoundaryCondition:\n"
                                           "        Direction: upper-eta\n"
                                           "        BlockId: 314\n"}
                             : ""};

  // is_h_refinement = true: we're constructing h-refinement
  // is_h_refinement = false: we're constructing p-refinement (grid points)
  const auto initial_structure = [&include_inner_sphere_A,
                                  &include_inner_sphere_B](
                                     const bool is_h_refinement,
                                     const bool include_extra,
                                     const size_t value) {
    const std::string same =
        "[" + get_output(value) + "," + get_output(value) + "]";
    const std::string sphere_one_more =
        is_h_refinement
            ? get_output(value + 1)
            : "[" + get_output(value + 1) + "," + get_output(value) + "," +
                  get_output(2 * value + 2) + "]";
    const std::string cyl_one_more =
        "[" + get_output(value) + "," + get_output(value + 1) + "]";
    std::string result{};
    if (include_extra) {
      result += "\n    Outer: " + cyl_one_more;
      result += "\n    InnerA: " + same;
      result += "\n    InnerB: " + cyl_one_more;
      if (include_inner_sphere_A) {
        result += "\n    InnerSphereA: " +
                  (is_h_refinement
                       ? get_output(value)
                       : "[" + get_output(value) + "," + get_output(value) +
                             "," + get_output(2 * value + 1) + "]");
      }
      if (include_inner_sphere_B) {
        result += "\n    InnerSphereB: " + sphere_one_more;
      }
      result += "\n    OuterSphere: " + sphere_one_more;
    } else if (is_h_refinement) {
      result = " " + get_output(value);
    } else {
      for (const auto& [name, points] : uniform_grid_points(
               value, include_inner_sphere_A, include_inner_sphere_B)) {
        const auto& extents = std::get<std::array<size_t, 3>>(points);
        result += "\n    " + name + ": [" + get_output(extents[0]) + "," +
                  get_output(extents[1]) + "," + get_output(extents[2]) + "]";
      }
    }
    return result;
  };

  const std::string outer_sphere_options{
      "  OuterSphere:\n"
      "    OuterRadius: " +
      stringize(outer_radius) + "\n"};
  const std::string inner_sphere_A{
      include_inner_sphere_A ? ("  InnerSphereA:\n"
                                "    OuterRadius: Auto\n"
                                "    RadialDistribution: " +
                                get_output(radial_distribution_A) + "\n")
                             : "  InnerSphereA: None\n"};
  const std::string inner_sphere_B{
      include_inner_sphere_B ? ("  InnerSphereB:\n"
                                "    OuterRadius: Auto\n"
                                "    RadialDistribution: " +
                                get_output(radial_distribution_B) + "\n")
                             : "  InnerSphereB: None\n"};

  return "CylindricalBinaryCompactObject:"
         "\n  CenterA: " +
         stringize(center_objectA) +
         "\n  RadiusA: " + stringize(inner_radius_objectA) +
         "\n  CenterB: " + stringize(center_objectB) +
         "\n  RadiusB: " + stringize(inner_radius_objectB) + "\n" +
         outer_sphere_options + inner_sphere_A + inner_sphere_B +
         "  ZCutEAUpper: " +
         (z_cut_ea_upper.has_value() ? stringize(*z_cut_ea_upper) : "Auto") +
         "\n  ZCutEBUpper: " +
         (z_cut_eb_upper.has_value() ? stringize(*z_cut_eb_upper) : "Auto") +
         "\n  ZCutCALower: " +
         (z_cut_ca_lower.has_value() ? stringize(*z_cut_ca_lower) : "Auto") +
         "\n  ZCutCBLower: " +
         (z_cut_cb_lower.has_value() ? stringize(*z_cut_cb_lower) : "Auto") +
         "\n" + "\n  InitialRefinement:" +
         initial_structure(true, with_additional_outer_radial_refinement, 0) +
         "\n  InitialGridPoints:" +
         initial_structure(false, with_additional_grid_points, 3) + "\n" +
         time_dependence + boundary_conditions;
}

TimeDepOptions construct_time_dependent_options() {
  constexpr double expected_time = 1.0;  // matches InitialTime: 1.0 above

  // Matches RotationMap:InitialAngularVelocity above
  const DataVector initial_angular_velocity{{0.0, 0.0, -0.2}};

  // Hardcoded in CylindricalBinaryCompactObject.cpp
  const std::array<DataVector, 1> initial_quaternion_coefs{
      {{1.0, 0.0, 0.0, 0.0}}};

  // Matches SizeMap{A,B}::InitialValues above
  const std::array<DataVector, 4> initial_size_A_coefs{
      {{1.1}, {0.0}, {0.0}, {0.0}}};
  const std::array<DataVector, 4> initial_size_B_coefs{
      {{1.2}, {0.0}, {0.0}, {0.0}}};

  // No expansion map options because of above option string
  return TimeDepOptions{
      expected_time,
      std::nullopt,
      domain::creators::time_dependent_options::RotationMapOptions<false>{
          std::array{initial_angular_velocity[0], initial_angular_velocity[1],
                     initial_angular_velocity[2]}},
      std::nullopt,
      std::nullopt,
      domain::creators::time_dependent_options::ShapeMapOptions<
          false, domain::ObjectLabel::A>{
          8_st,
          std::nullopt,
          {{initial_size_A_coefs[0][0], initial_size_A_coefs[1][0],
            initial_size_A_coefs[1][0]}}},
      domain::creators::time_dependent_options::ShapeMapOptions<
          false, domain::ObjectLabel::B>{
          8_st,
          std::nullopt,
          {{initial_size_B_coefs[0][0], initial_size_B_coefs[1][0],
            initial_size_B_coefs[1][0]}}},
      std::nullopt};
}

void test_construction(
    const CylBCO& creator, const bool with_boundary_conditions,
    const bool include_inner_sphere_A, const bool include_inner_sphere_B,
    const double inner_radius_objectA, const double inner_radius_objectB,
    const double outer_radius, const std::array<double, 3>& center_objectA,
    const std::array<double, 3>& center_objectB,
    const std::vector<double>& times_to_check) {
  const auto domain = TestHelpers::domain::creators::test_domain_creator(
      creator, with_boundary_conditions, false, times_to_check);

  const auto& [block_names, block_groups] =
      block_names_and_groups(include_inner_sphere_A, include_inner_sphere_B);

  CHECK(creator.block_names() == block_names);
  CHECK(creator.block_groups() == block_groups);

  const auto& grid_anchors = creator.grid_anchors();
  CHECK(grid_anchors.size() == 3);
  const auto& grid_anchor_center_a = grid_anchors.at("CenterA");
  const auto& grid_anchor_center_b = grid_anchors.at("CenterB");
  const auto& grid_anchor_center = grid_anchors.at("Center");
  for (size_t i = 0; i < 3; ++i) {
    CHECK(grid_anchor_center_a.get(i) == center_objectA.at(i));
    CHECK(grid_anchor_center_b.get(i) == center_objectB.at(i));
    CHECK_ITERABLE_APPROX(grid_anchor_center.get(i),
                          0.5 * (center_objectA.at(i) + center_objectB.at(i)));
  }

  CHECK(domain.excision_spheres().size() == 2);
  const auto& excision_sphere_a =
      domain.excision_spheres().at("ExcisionSphereA");
  CHECK(excision_sphere_a.radius() == inner_radius_objectA);
  const auto& excision_sphere_b =
      domain.excision_spheres().at("ExcisionSphereB");
  CHECK(excision_sphere_b.radius() == inner_radius_objectB);
  for (size_t i = 0; i < 3; ++i) {
    CHECK(excision_sphere_a.center().get(i) == center_objectA.at(i));
    CHECK(excision_sphere_b.center().get(i) == center_objectB.at(i));
  }
  const auto& blocks = domain.blocks();
  const auto& block = blocks[0];
  CHECK(block.is_time_dependent() == excision_sphere_a.is_time_dependent());
  CHECK(block.is_time_dependent() == excision_sphere_b.is_time_dependent());

  if (block.is_time_dependent()) {
    // Taken from option string above
    const double initial_time = 1.0;
    const double time = 2.0;
    const double z_angle = (time - initial_time) * -0.2;
    const auto functions_of_time = creator.functions_of_time();
    const auto& center_a = excision_sphere_a.center();
    const auto& center_b = excision_sphere_b.center();
    const auto& map_a = excision_sphere_a.moving_mesh_grid_to_inertial_map();
    const auto& map_b = excision_sphere_b.moving_mesh_grid_to_inertial_map();

    const auto mapped_point_a = map_a(center_a, time, functions_of_time);
    const auto mapped_point_b = map_b(center_b, time, functions_of_time);

    // Just a rotation
    const tnsr::I<double, 3> expected_mapped_point_a{
        {get<0>(center_a) * cos(z_angle) - get<1>(center_a) * sin(z_angle),
         get<0>(center_a) * sin(z_angle) + get<1>(center_a) * cos(z_angle),
         get<2>(center_a)}};
    const tnsr::I<double, 3> expected_mapped_point_b{
        {get<0>(center_b) * cos(z_angle) - get<1>(center_b) * sin(z_angle),
         get<0>(center_b) * sin(z_angle) + get<1>(center_b) * cos(z_angle),
         get<2>(center_b)}};

    CHECK_ITERABLE_APPROX(expected_mapped_point_a, mapped_point_a);
    CHECK_ITERABLE_APPROX(expected_mapped_point_b, mapped_point_b);

    // Check that blocks have expected time dependent maps
    constexpr double xi_min = 0.25;
    const double expected_xi = std::max(
        xi_min, std::abs(center_objectA[0]) / (std::abs(center_objectA[0]) +
                                               std::abs(center_objectB[0])));

    // Build expected time dependent maps to check against
    const double expected_cut_spheres_offset_factor = 0.99;
    const double expected_cutting_plane =
        expected_cut_spheres_offset_factor *
        ((1.0 - expected_xi) * center_objectB[0] +
         expected_xi * center_objectA[0]);
    const double expected_outer_radius_A =
        inner_radius_objectA +
        0.5 * (std::abs(expected_cutting_plane - center_objectA[0]) -
               inner_radius_objectA);
    const double expected_outer_radius_B =
        inner_radius_objectB +
        0.5 * (std::abs(expected_cutting_plane - center_objectB[0]) -
               inner_radius_objectB);
    const double expected_inner_common_radius =
        3.0 * (center_objectA[0] - center_objectB[0]);
    TimeDepOptions time_dep_options = construct_time_dependent_options();
    time_dep_options.build_maps(
        std::array{center_objectA, center_objectB}, std::nullopt, std::nullopt,
        std::array{expected_cutting_plane,
                   0.5 * (center_objectA[1] + center_objectB[1]),
                   0.5 * (center_objectA[2] + center_objectB[2])},
        std::array{inner_radius_objectA, expected_outer_radius_A},
        std::array{inner_radius_objectB, expected_outer_radius_B}, false, false,
        expected_inner_common_radius, outer_radius);

    for (size_t i = 0; i < blocks.size(); i++) {
      const std::string block_name = gsl::at(block_names, i);
      if (block_groups.at("InnerSphereA").contains(block_name)) {
        const auto& moving_mesh_grid_to_inertial_map =
            blocks[i].moving_mesh_grid_to_inertial_map();
        const auto& moving_mesh_grid_to_distorted_map =
            blocks[i].moving_mesh_grid_to_distorted_map();
        const auto& moving_mesh_distorted_to_inertial_map =
            blocks[i].moving_mesh_distorted_to_inertial_map();

        const auto& expected_grid_to_inertial_map =
            time_dep_options.grid_to_inertial_map<domain::ObjectLabel::A>(true,
                                                                          true);
        const auto& expected_grid_to_distorted_block_maps =
            time_dep_options.grid_to_distorted_map<domain::ObjectLabel::A>(
                true);
        const auto& expected_distorted_to_inertial_map =
            time_dep_options.distorted_to_inertial_map<domain::ObjectLabel::A>(
                true, true);

        CHECK(moving_mesh_grid_to_inertial_map ==
              *expected_grid_to_inertial_map);
        CHECK(moving_mesh_grid_to_distorted_map ==
              *expected_grid_to_distorted_block_maps);
        CHECK(moving_mesh_distorted_to_inertial_map ==
              *expected_distorted_to_inertial_map);

      } else if (block_groups.at("InnerSphereB").contains(block_name)) {
        const auto& moving_mesh_grid_to_inertial_map =
            blocks[i].moving_mesh_grid_to_inertial_map();
        const auto& moving_mesh_grid_to_distorted_map =
            blocks[i].moving_mesh_grid_to_distorted_map();
        const auto& moving_mesh_distorted_to_inertial_map =
            blocks[i].moving_mesh_distorted_to_inertial_map();

        const auto& expected_grid_to_inertial_map =
            time_dep_options.grid_to_inertial_map<domain::ObjectLabel::B>(true,
                                                                          true);
        const auto& expected_grid_to_distorted_block_maps =
            time_dep_options.grid_to_distorted_map<domain::ObjectLabel::B>(
                true);
        const auto& expected_distorted_to_inertial_map =
            time_dep_options.distorted_to_inertial_map<domain::ObjectLabel::B>(
                true, true);

        CHECK(moving_mesh_grid_to_inertial_map ==
              *expected_grid_to_inertial_map);
        CHECK(moving_mesh_grid_to_distorted_map ==
              *expected_grid_to_distorted_block_maps);
        CHECK(moving_mesh_distorted_to_inertial_map ==
              *expected_distorted_to_inertial_map);

      } else if (block_groups.at("OuterSphere").contains(block_name)) {
        const auto& moving_mesh_grid_to_inertial_map =
            blocks[i].moving_mesh_grid_to_inertial_map();
        const auto& expected_grid_to_inertial_map =
            time_dep_options.grid_to_inertial_map<domain::ObjectLabel::None>(
                false, false);
        CHECK(moving_mesh_grid_to_inertial_map ==
              *expected_grid_to_inertial_map);
      } else {
        const auto& moving_mesh_grid_to_inertial_map =
            blocks[i].moving_mesh_grid_to_inertial_map();
        const auto& expected_grid_to_inertial_map =
            time_dep_options.grid_to_inertial_map<domain::ObjectLabel::None>(
                false, true);
        CHECK(moving_mesh_grid_to_inertial_map ==
              *expected_grid_to_inertial_map);
      }
    }
  }
}

void test_parse_errors() {
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{1.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring("OuterRadius is too small"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, InnerSphere{0.9, Distribution::Linear},
          InnerSphere{1.0, Distribution::Linear}, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "The outer radius for InnerSphereA is smaller"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, InnerSphere{1.5, Distribution::Logarithmic},
          InnerSphere{0.3, Distribution::Logarithmic}, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "The outer radius for InnerSphereB is smaller"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-2.0, 0.05, 0.0}, 1.0, 1.0, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, InnerSphere{2.1, Distribution::Logarithmic},
          InnerSphere{1.0, Distribution::Logarithmic}, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "The outer radius for InnerSphereA is greater"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-2.0, 0.05, 0.0}, 1.0, 1.0, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, InnerSphere{1.0, Distribution::Inverse},
          InnerSphere{2.1, Distribution::Inverse}, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "The outer radius for InnerSphereB is greater"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{-2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "The x-coordinate of the input CenterA is expected to be positive"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {5.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "The x-coordinate of the input CenterB is expected to be negative"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, -1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring("RadiusA and RadiusB are expected "
                                         "to be positive"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 1.0, -0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring("RadiusA and RadiusB are expected "
                                         "to be positive"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 0.15, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "RadiusA should not be smaller than RadiusB"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-1.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring("We expect |x_A| <= |x_B|"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{4.0, 0.0, 0.0}}, {-4.0, 0.0, 0.0}, 1.0, 1.0, 1_st,
          uniform_grid_points(3, false, false), OuterSphereOptions{25.0},
          std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt,
          TimeDepOptions{
              0.0, std::nullopt,
              domain::creators::time_dependent_options::RotationMapOptions<
                  false>{std::array{0.0, 0.0, 0.0}},
              std::nullopt, std::nullopt, std::nullopt, std::nullopt,
              std::nullopt},
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "To use the CylindricalBBH domain with time-dependent maps"));
  // Boundary condition errors
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(),
          std::make_unique<TestHelpers::domain::BoundaryConditions::
                               TestPeriodicBoundaryCondition<3>>()),
      Catch::Matchers::ContainsSubstring("Cannot have periodic boundary "
                                         "conditions with a binary domain"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          std::make_unique<TestHelpers::domain::BoundaryConditions::
                               TestPeriodicBoundaryCondition<3>>(),
          create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring("Cannot have periodic boundary "
                                         "conditions with a binary domain"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt, nullptr,
          create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "Must specify either both inner and outer boundary "
          "conditions or neither."));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-5.0, 0.05, 0.0}, 1.0, 0.4, 1_st, 3_st,
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(), nullptr),
      Catch::Matchers::ContainsSubstring(
          "Must specify either both inner and outer boundary "
          "conditions or neither."));
  // InitialGridPoints
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-3.0, 0.05, 0.0}, 1.0, 0.4, 1_st,
          uniform_grid_points(4, false, false), OuterSphereOptions{25.0},
          std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, create_inner_boundary_condition(),
          create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring("odd number of angular grid points"));
  // Keep all other blocks valid so this test is independent of the order in
  // which the creator validates the blocks.
  auto too_few_radial_points = uniform_grid_points(3, false, false);
  too_few_radial_points["EAFilledCylinder"] = std::array<size_t, 3>{1, 1, 3};
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-3.0, 0.05, 0.0}, 1.0, 0.4, 1_st,
          too_few_radial_points, OuterSphereOptions{25.0}, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, create_inner_boundary_condition(),
          create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "must have more than 2 radial grid points"));
  CHECK_THROWS_WITH(
      domain::creators::CylindricalBinaryCompactObject(
          {{2.0, 0.05, 0.0}}, {-3.0, 0.05, 0.0}, 1.0, 0.4, 1_st,
          GridPointsMap{{"Outer", std::array<size_t, 3>{3, 15, 5}},
                        {"InnerA", std::array<size_t, 2>{3, 5}},
                        {"InnerB", std::array<size_t, 2>{3, 5}},
                        {"OuterSphere", std::array<size_t, 3>{3, 6, 13}}},
          OuterSphereOptions{25.0}, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, std::nullopt, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition()),
      Catch::Matchers::ContainsSubstring(
          "(4 * num_r_points - 3) >= num_theta_points"));
}

// This matches the structure in the option string
RefinementMap make_initial_refinement(const size_t initial_value,
                                      const bool include_inner_sphere_A,
                                      const bool include_inner_sphere_B) {
  RefinementMap initial_map;
  const std::array<size_t, 2> same{initial_value, initial_value};
  const std::array<size_t, 2> one_more{initial_value, initial_value + 1};

  initial_map["Outer"] = one_more;
  initial_map["InnerA"] = same;
  initial_map["InnerB"] = one_more;
  if (include_inner_sphere_A) {
    initial_map["InnerSphereA"] = initial_value;
  }
  if (include_inner_sphere_B) {
    initial_map["InnerSphereB"] = initial_value + 1;
  }
  initial_map["OuterSphere"] = initial_value + 1;

  return initial_map;
}

// This matches the structure in the option string
std::unordered_map<std::string,
                   std::variant<std::array<size_t, 3>, std::array<size_t, 2>>>
make_initial_grid_points(const size_t initial_value,
                         const bool include_inner_sphere_A,
                         const bool include_inner_sphere_B) {
  std::unordered_map<std::string,
                     std::variant<std::array<size_t, 3>, std::array<size_t, 2>>>
      initial_map;

  const std::array<size_t, 2> same{initial_value, initial_value};
  const std::array<size_t, 3> sphere_one_more{initial_value + 1, initial_value,
                                              2 * initial_value + 2};
  const std::array<size_t, 2> cyl_one_more{initial_value, initial_value + 1};

  initial_map["Outer"] = cyl_one_more;
  initial_map["InnerA"] = same;
  initial_map["InnerB"] = cyl_one_more;
  if (include_inner_sphere_A) {
    initial_map["InnerSphereA"] = std::array<size_t, 3>{
        initial_value, initial_value, 2 * initial_value + 1};
  }
  if (include_inner_sphere_B) {
    initial_map["InnerSphereB"] = sphere_one_more;
  }
  initial_map["OuterSphere"] = sphere_one_more;

  return initial_map;
}

void test_cylindrical_bbh() {
  MAKE_GENERATOR(gen);

  const std::vector<double> times_to_check{{1.0, 2.3}};

  constexpr size_t refinement = 0;
  constexpr size_t grid_points = 3;

  const double separation = 9.0;
  const double y_offset = 0.05;

  // When we add sphere_e support we will make the following
  // loop go over {true, false}
  const bool with_sphere_e = false;
  for (auto [include_inner_sphere_A, include_inner_sphere_B,
             radial_distribution_A, radial_distribution_B,
             with_additional_outer_radial_refinement,
             with_additional_grid_points, with_time_dependence,
             with_control_systems, with_boundary_conditions] :
       random_sample<5>(
           cartesian_product(
               make_array(true, false), make_array(true, false),
               make_array(Distribution::Linear, Distribution::Logarithmic,
                          Distribution::Inverse),
               make_array(Distribution::Linear, Distribution::Logarithmic,
                          Distribution::Inverse),
               make_array(true, false), make_array(true, false),
               make_array(true, false), make_array(true, false),
               make_array(true, false)),
           make_not_null(&gen))) {
    CAPTURE(with_sphere_e);
    CAPTURE(with_boundary_conditions);
    CAPTURE(with_additional_outer_radial_refinement);
    CAPTURE(with_additional_grid_points);
    CAPTURE(with_time_dependence);
    if (with_time_dependence) {
      include_inner_sphere_A = true;
      include_inner_sphere_B = true;
    } else {
      // With no time dependence, can't have control systems
      with_control_systems = false;
    }
    CAPTURE(include_inner_sphere_A);
    CAPTURE(include_inner_sphere_B);
    CAPTURE(with_control_systems);

    const double outer_radius = 100.0;
    const double mass_ratio = with_sphere_e ? 4 : 1.2;
    // Set centers so that the Newtonian COM is at the origin,
    // except offset slightly in the y direction.
    const std::array<double, 3> center_objectA = {
        separation / (1.0 + mass_ratio), y_offset, 0.0};
    const std::array<double, 3> center_objectB = {
        -separation * mass_ratio / (1.0 + mass_ratio), y_offset, 0.0};

    // Set radius = 2m for each object.
    // Formula comes from assuming m_A+m_B=1.
    const double inner_radius_objectA = 2.0 * mass_ratio / (1.0 + mass_ratio);
    const double inner_radius_objectB = 2.0 / (1.0 + mass_ratio);

    const std::optional<InnerSphere> inner_sphere_A =
        include_inner_sphere_A ? std::optional<InnerSphere>{InnerSphere{
                                     std::nullopt, radial_distribution_A}}
                               : std::nullopt;
    const std::optional<InnerSphere> inner_sphere_B =
        include_inner_sphere_B ? std::optional<InnerSphere>{InnerSphere{
                                     std::nullopt, radial_distribution_B}}
                               : std::nullopt;

    CylBCO::InitialRefinement::type initial_refinement{};
    CylBCO::InitialGridPoints::type initial_grid_points{};

    if (with_additional_outer_radial_refinement) {
      initial_refinement = make_initial_refinement(
          refinement, include_inner_sphere_A, include_inner_sphere_B);
    } else {
      initial_refinement = refinement;
    }
    if (with_additional_grid_points) {
      initial_grid_points = make_initial_grid_points(
          grid_points, include_inner_sphere_A, include_inner_sphere_B);
    } else {
      initial_grid_points = uniform_grid_points(
          grid_points, include_inner_sphere_A, include_inner_sphere_B);
    }

    CylBCO cyl_binary_compact_object{};
    std::optional<TimeDepOptions> time_dep_opts{};
    if (with_time_dependence) {
      time_dep_opts = construct_time_dependent_options();
    }
    cyl_binary_compact_object = CylBCO{
        center_objectA,
        center_objectB,
        inner_radius_objectA,
        inner_radius_objectB,
        initial_refinement,
        initial_grid_points,
        OuterSphereOptions{outer_radius},
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        inner_sphere_A,
        inner_sphere_B,
        std::move(time_dep_opts),
        with_boundary_conditions ? create_inner_boundary_condition() : nullptr,
        with_boundary_conditions ? create_outer_boundary_condition() : nullptr};

    test_construction(cyl_binary_compact_object, with_boundary_conditions,
                      include_inner_sphere_A, include_inner_sphere_B,
                      inner_radius_objectA, inner_radius_objectB, outer_radius,
                      center_objectA, center_objectB, times_to_check);
    TestHelpers::domain::creators::test_creation(
        create_option_string(
            with_time_dependence, with_additional_outer_radial_refinement,
            with_additional_grid_points, include_inner_sphere_A,
            include_inner_sphere_B, radial_distribution_A,
            radial_distribution_B, with_boundary_conditions, center_objectA,
            center_objectB, inner_radius_objectA, inner_radius_objectB,
            outer_radius),
        cyl_binary_compact_object, with_boundary_conditions);
  }
}

// Make sure initial refinement and initial grid points for different blocks
// are set to the correct values based on the input
void test_initial_extents_and_refinement() {
  const std::array<double, 3> center_A{{2.0, 0.05, 0.0}};
  const std::array<double, 3> center_B{{-2.0, 0.05, 0.0}};
  const double radius_A = 1.0;
  const double radius_B = radius_A;
  const bool include_inner_sphere_A = true;
  const bool include_inner_sphere_B = true;
  const double outer_radius = 100.0;

  // Set uniform h and p refinement, specifying shell phi counts explicitly.
  const size_t global_refinement = 1;
  const size_t global_grid_points = 13;

  // Set h and p refinement locally per block group
  const RefinementMap local_refinement =
      RefinementMap{{"InnerA", std::array<size_t, 2>{1, 1}},
                    {"InnerB", std::array<size_t, 2>{1, 0}},
                    {"Outer", std::array<size_t, 2>{0, 1}},
                    {"InnerSphereA", size_t{0}},
                    {"InnerSphereB", size_t{1}},
                    {"OuterSphere", size_t{2}}};
  const GridPointsMap local_grid_points =
      GridPointsMap{{"InnerA", std::array<size_t, 2>{5, 7}},
                    {"InnerB", std::array<size_t, 3>{7, 23, 9}},
                    {"Outer", std::array<size_t, 2>{9, 11}},
                    {"InnerSphereA", std::array<size_t, 3>{4, 6, 13}},
                    {"InnerSphereB", std::array<size_t, 3>{6, 8, 18}},
                    {"OuterSphere", std::array<size_t, 3>{8, 10, 22}}};

  const OuterSphereOptions outer_sphere_options{outer_radius};
  const std::optional<InnerSphere> inner_sphere_A =
      include_inner_sphere_A ? std::optional<InnerSphere>{InnerSphere{
                                   std::nullopt, Distribution::Linear}}
                             : std::nullopt;
  const std::optional<InnerSphere> inner_sphere_B =
      include_inner_sphere_B ? std::optional<InnerSphere>{InnerSphere{
                                   std::nullopt, Distribution::Linear}}
                             : std::nullopt;

  // Domain created from global h and p refinement
  const auto cbco_global_creator =
      domain::creators::CylindricalBinaryCompactObject(
          center_A, center_B, radius_A, radius_B, global_refinement,
          uniform_grid_points(global_grid_points, true, true),
          outer_sphere_options, std::nullopt, std::nullopt, std::nullopt,
          std::nullopt, inner_sphere_A, inner_sphere_B, std::nullopt,
          create_inner_boundary_condition(), create_outer_boundary_condition());
  const std::vector<std::array<size_t, 3>> global_initial_refinement_levels =
      cbco_global_creator.initial_refinement_levels();
  const std::vector<std::array<size_t, 3>> global_initial_extents =
      cbco_global_creator.initial_extents();
  const Domain<3> cbco_global = cbco_global_creator.create_domain();
  const auto& blocks_local = cbco_global.blocks();

  // Domain created from local h and p refinement
  const auto cbco_local_creator =
      domain::creators::CylindricalBinaryCompactObject(
          center_A, center_B, radius_A, radius_B, local_refinement,
          local_grid_points, outer_sphere_options, std::nullopt, std::nullopt,
          std::nullopt, std::nullopt, inner_sphere_A, inner_sphere_B,
          std::nullopt, create_inner_boundary_condition(),
          create_outer_boundary_condition());
  const std::vector<std::array<size_t, 3>> local_initial_refinement_levels =
      cbco_local_creator.initial_refinement_levels();
  const std::vector<std::array<size_t, 3>> local_initial_extents =
      cbco_local_creator.initial_extents();
  const Domain<3> cbco_local = cbco_local_creator.create_domain();
  const auto& blocks_global = cbco_local.blocks();

  // Expected block groups containing block names
  const auto& [_, block_groups] =
      block_names_and_groups(include_inner_sphere_A, include_inner_sphere_B);

  for (size_t i = 0; i < blocks_global.size(); i++) {
    const std::string block_name_global = gsl::at(blocks_global, i).name();
    const std::string block_name_local = gsl::at(blocks_local, i).name();
    ASSERT(block_name_global == block_name_local,
           "This test assumes both test domains have the same block names in "
           "the same order.");
    CAPTURE(block_name_global);

    std::array<size_t, 3> expected_refinement_from_global{};
    std::array<size_t, 3> expected_extents_from_global{};
    std::array<size_t, 3> expected_refinement_from_local{};
    std::array<size_t, 3> expected_extents_from_local{};
    // Set expected h and p refinement
    if (block_groups.at("InnerSphereA").contains(block_name_global)) {
      expected_refinement_from_global = {{1, 0, 0}};
      expected_extents_from_global = {{13, ylm::Spherepack::n_theta_points(13),
                                       ylm::Spherepack::n_phi_points(13)}};
      expected_refinement_from_local = {{0, 0, 0}};
      expected_extents_from_local = {{4, ylm::Spherepack::n_theta_points(6),
                                      ylm::Spherepack::n_phi_points(6)}};
    } else if (block_groups.at("InnerSphereB").contains(block_name_global)) {
      expected_refinement_from_global = {{1, 0, 0}};
      expected_extents_from_global = {{13, ylm::Spherepack::n_theta_points(13),
                                       ylm::Spherepack::n_phi_points(13)}};
      expected_refinement_from_local = {{1, 0, 0}};
      expected_extents_from_local = {
          {6, ylm::Spherepack::n_theta_points(8), 18}};
    } else if (block_groups.at("OuterSphere").contains(block_name_global)) {
      expected_refinement_from_global = {{1, 0, 0}};
      expected_extents_from_global = {{13, ylm::Spherepack::n_theta_points(13),
                                       ylm::Spherepack::n_phi_points(13)}};
      expected_refinement_from_local = {{2, 0, 0}};
      expected_extents_from_local = {
          {8, ylm::Spherepack::n_theta_points(10), 22}};
    } else if (block_groups.at("InnerA").contains(block_name_global)) {
      expected_refinement_from_global = {{1, 0, 1}};
      expected_refinement_from_local = {{1, 0, 1}};
      expected_extents_from_local = {{5, 17, 7}};
      if (block_name_global.find("Filled") != std::string::npos) {
        expected_extents_from_global = {{13, 49, 13}};
      } else {
        expected_extents_from_global = {{13, 13, 13}};
      }
    } else if (block_groups.at("InnerB").contains(block_name_global)) {
      expected_refinement_from_global = {{1, 0, 1}};
      expected_refinement_from_local = {{1, 0, 0}};
      expected_extents_from_local = {{7, 23, 9}};
      if (block_name_global.find("Filled") != std::string::npos) {
        expected_extents_from_global = {{13, 49, 13}};
      } else {
        expected_extents_from_global = {{13, 13, 13}};
      }
    } else if (block_groups.at("Outer").contains(block_name_global)) {
      expected_refinement_from_global = {{1, 0, 1}};
      expected_refinement_from_local = {{0, 0, 1}};
      expected_extents_from_local = {{9, 33, 11}};
      if (block_name_global.find("Filled") != std::string::npos) {
        expected_extents_from_global = {{13, 49, 13}};
      } else {
        expected_extents_from_global = {{13, 13, 13}};
      }
    } else {
      ERROR("Block name " << block_name_global
                          << " not found in block groups.");
    }

    // Get actual h and p refinement constructed
    const auto& refinement_from_global =
        gsl::at(global_initial_refinement_levels, i);
    const auto& extents_from_global = gsl::at(global_initial_extents, i);
    const auto& refinement_from_local =
        gsl::at(local_initial_refinement_levels, i);
    const auto& extents_from_local = gsl::at(local_initial_extents, i);

    // Check constructed vs expected h and p refinement
    CHECK(refinement_from_global == expected_refinement_from_global);
    CHECK(extents_from_global == expected_extents_from_global);
    CHECK(refinement_from_local == expected_refinement_from_local);
    CHECK(extents_from_local == expected_extents_from_local);
  }
}
void test_e_cylinder_cuts() {
  const std::array<double, 3> center_a{{4.0, 0.0, 0.0}};
  const std::array<double, 3> center_b{{-4.0, 0.0, 0.0}};
  // With inner shells, their Auto outer radius is (4 + 1)/2 = 2.5.
  // Without inner shells, the E cylinders start at the excision radius 1.
  for (const bool inner_shells : {false, true}) {
    const auto create = [&](const std::optional<double> cut_a,
                            const std::optional<double> cut_b) {
      const auto inner = inner_shells
                             ? std::optional<InnerSphere>{InnerSphere{
                                   std::nullopt, Distribution::Logarithmic}}
                             : std::nullopt;
      return CylBCO{center_a,
                    center_b,
                    1.0,
                    1.0,
                    0_st,
                    uniform_grid_points(3, inner_shells, inner_shells),
                    OuterSphereOptions{30.0},
                    cut_a,
                    cut_b,
                    std::nullopt,
                    std::nullopt,
                    inner,
                    inner};
    };
    const double radius = inner_shells ? 2.5 : 1.0;
    const double auto_a = 4.0 + 0.7 * radius;
    const double auto_b = -4.0 - 0.7 * radius;
    const auto automatic = create(std::nullopt, std::nullopt).create_domain();
    CHECK(automatic == create(auto_a, auto_b).create_domain());

    for (const auto& [cut_a, cut_b] :
         std::array<std::pair<std::optional<double>, std::optional<double>>, 3>{
             {{4.0 + 0.8 * radius, std::nullopt},
              {std::nullopt, -4.0 - 0.6 * radius},
              {4.0 + 0.8 * radius, -4.0 - 0.6 * radius}}}) {
      CAPTURE(inner_shells, cut_a, cut_b);
      const auto creator = create(cut_a, cut_b);
      const auto domain =
          TestHelpers::domain::creators::test_domain_creator(creator, false);
      TestHelpers::domain::creators::test_creation(
          create_option_string(false, false, false, inner_shells, inner_shells,
                               Distribution::Logarithmic,
                               Distribution::Logarithmic, false, center_a,
                               center_b, 1.0, 1.0, 30.0, cut_a, cut_b),
          creator, false);
      for (size_t i = 0; i < domain.blocks().size(); ++i) {
        const auto& block = domain.blocks()[i];
        const auto& name = block.name();
        const bool changed_a =
            cut_a.has_value() and
            (name == "EACylinder" or name == "EAFilledCylinder");
        const bool changed_b =
            cut_b.has_value() and
            (name == "EBCylinder" or name == "EBFilledCylinder");
        CHECK((block.stationary_map() ==
               automatic.blocks()[i].stationary_map()) ==
              not(changed_a or changed_b));

        // Evaluate the shared rim on the inner sphere. The B maps reverse
        // their logical z direction before reflecting back to grid x.
        if (name == "EAFilledCylinder" or name == "EBFilledCylinder" or
            name == "EACylinder" or name == "EBCylinder") {
          const bool side_a =
              name == "EACylinder" or name == "EAFilledCylinder";
          const bool filled = name.find("Filled") != std::string::npos;
          const tnsr::I<double, 3, Frame::BlockLogical> rim{
              {{filled ? 1.0 : -1.0, M_PI / 2.0,
                (side_a == filled) ? -1.0 : 1.0}}};
          const auto mapped = block.stationary_map()(rim);
          CHECK(get<0>(mapped) == approx(side_a ? cut_a.value_or(auto_a)
                                                : cut_b.value_or(auto_b)));
          const auto inverse = block.stationary_map().inverse(mapped);
          REQUIRE(inverse.has_value());
          CHECK_ITERABLE_APPROX(*inverse, rim);
        }
      }
    }

    // Invalid cuts should produce an option error in release builds too.
    for (const double fraction :
         {0.0, 0.2, 0.95, 1.0, 1.1, std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::quiet_NaN()}) {
      CHECK_THROWS_WITH(create(4.0 + fraction * radius, std::nullopt),
                        Catch::Matchers::ContainsSubstring("ZCutEAUpper"));
      CHECK_THROWS_WITH(create(std::nullopt, -4.0 - fraction * radius),
                        Catch::Matchers::ContainsSubstring("ZCutEBUpper"));
    }
    if (inner_shells) {
      // Within the angular bounds, but too close to the fixed C cuts.
      CHECK_THROWS_WITH(create(4.0 + 0.88 * radius, std::nullopt),
                        Catch::Matchers::ContainsSubstring("CA cut"));
      CHECK_THROWS_WITH(create(std::nullopt, -4.0 - 0.88 * radius),
                        Catch::Matchers::ContainsSubstring("CB cut"));
    }
  }
}
void test_shared_ec_cuts() {
  const std::array<double, 3> center_a{{4.0, 0.05, 0.0}};
  const std::array<double, 3> center_b{{-4.0, 0.05, 0.0}};
  const double e_center = 0.99 * center_a[0];
  const double e_radius = std::sqrt(2.0) * e_center;
  const double auto_a = 1.6 * e_center;
  const double auto_b = -auto_a;
  for (const bool inner_shells : {false, true}) {
    const double inner_radius = inner_shells ? 2.5 : 1.0;
    const auto create =
        [&](const std::optional<double> cut_a,
            const std::optional<double> cut_b,
            const std::optional<double> inner_cut_a = std::nullopt,
            const std::optional<double> inner_cut_b = std::nullopt) {
          const auto inner = inner_shells
                                 ? std::optional<InnerSphere>{InnerSphere{
                                       std::nullopt, Distribution::Logarithmic}}
                                 : std::nullopt;
          return CylBCO{center_a,
                        center_b,
                        1.0,
                        1.0,
                        0_st,
                        uniform_grid_points(3, inner_shells, inner_shells),
                        OuterSphereOptions{30.0},
                        inner_cut_a,
                        inner_cut_b,
                        cut_a,
                        cut_b,
                        inner,
                        inner};
        };
    const auto automatic = create(std::nullopt, std::nullopt).create_domain();
    CHECK(automatic == create(auto_a, auto_b).create_domain());

    // Independent overrides, then both together. The last case makes the
    // outer E cuts symmetric about their own sphere centers (not the entire
    // E cylinders, whose inner and outer spheres have different centers).
    for (const auto& [cut_a, cut_b] :
         std::array<std::pair<std::optional<double>, std::optional<double>>, 4>{
             {{7.5, std::nullopt},
              {std::nullopt, -7.8},
              {7.5, -7.8},
              {2.0 * e_center, -2.0 * e_center}}}) {
      CAPTURE(inner_shells, cut_a, cut_b);
      const auto creator = create(cut_a, cut_b);
      const auto domain =
          TestHelpers::domain::creators::test_domain_creator(creator, false);
      TestHelpers::domain::creators::test_creation(
          create_option_string(false, false, false, inner_shells, inner_shells,
                               Distribution::Logarithmic,
                               Distribution::Logarithmic, false, center_a,
                               center_b, 1.0, 1.0, 30.0, std::nullopt,
                               std::nullopt, cut_a, cut_b),
          creator, false);
      CHECK(creator.initial_extents() ==
            create(std::nullopt, std::nullopt).initial_extents());
      CHECK(creator.initial_refinement_levels() ==
            create(std::nullopt, std::nullopt).initial_refinement_levels());

      for (size_t i = 0; i < domain.blocks().size(); ++i) {
        const auto& block = domain.blocks()[i];
        const auto& name = block.name();
        const bool changed_a =
            cut_a.has_value() and
            (name == "EACylinder" or name == "EAFilledCylinder" or
             name == "CACylinder" or name == "CAFilledCylinder");
        const bool changed_b =
            cut_b.has_value() and
            (name == "EBCylinder" or name == "EBFilledCylinder" or
             name == "CBCylinder" or name == "CBFilledCylinder");
        CHECK((block.stationary_map() ==
               automatic.blocks()[i].stationary_map()) ==
              not(changed_a or changed_b));

        // Changing the shared E/C cuts leaves the E blocks' inner spherical
        // surfaces pointwise unchanged, not just the rim's x coordinate.
        if (name == "EACylinder" or name == "EBCylinder" or
            name == "EAFilledCylinder" or name == "EBFilledCylinder") {
          const bool filled = name.find("Filled") != std::string::npos;
          const bool side_a =
              name == "EACylinder" or name == "EAFilledCylinder";
          for (const double phi : {0.3, 1.2, 4.5}) {
            const tnsr::I<double, 3, Frame::BlockLogical> point{
                {{filled ? 0.4 : -1.0, phi,
                  filled ? (side_a ? -1.0 : 1.0) : 0.3}}};
            CHECK_ITERABLE_APPROX(
                block.stationary_map()(point),
                automatic.blocks()[i].stationary_map()(point));
          }
        }
      }

      // All four maps on each side must meet at the requested shared rim.
      for (const bool side_a : {true, false}) {
        const std::string e_prefix = side_a ? "EA" : "EB";
        const std::string c_prefix = side_a ? "CA" : "CB";
        const double sign = side_a ? 1.0 : -1.0;
        const double cut =
            side_a ? cut_a.value_or(auto_a) : cut_b.value_or(auto_b);
        for (const double phi : {0.3, 1.2, 4.5}) {
          std::optional<tnsr::I<double, 3, Frame::Inertial>> shared_point{};
          size_t number_of_matches = 0;
          for (const auto& block : domain.blocks()) {
            const auto& name = block.name();
            const bool is_e = name == e_prefix + "Cylinder" or
                              name == e_prefix + "FilledCylinder";
            const bool is_c = name == c_prefix + "Cylinder" or
                              name == c_prefix + "FilledCylinder";
            if (not(is_e or is_c)) {
              continue;
            }
            ++number_of_matches;
            const bool filled = name.find("Filled") != std::string::npos;
            const tnsr::I<double, 3, Frame::BlockLogical> rim{
                {{(filled or is_e) ? 1.0 : -1.0, phi,
                  (filled and is_c) ? -sign : sign}}};
            const auto mapped = block.stationary_map()(rim);
            CHECK(get<0>(mapped) == approx(cut));
            if (shared_point.has_value()) {
              CHECK_ITERABLE_APPROX(mapped, *shared_point);
            } else {
              shared_point = mapped;
            }
            const auto inverse = block.stationary_map().inverse(mapped);
            REQUIRE(inverse.has_value());
            CHECK_ITERABLE_APPROX(*inverse, rim);
          }
          CHECK(number_of_matches == 4);
        }
      }
    }

    // Both types of cut can be set together without changing either option's
    // meaning. Include parsing and full domain checks for this combination.
    const double inner_cut_a = 4.0 + 0.8 * inner_radius;
    const double inner_cut_b = -4.0 - 0.6 * inner_radius;
    const auto combined = create(7.5, -7.8, inner_cut_a, inner_cut_b);
    TestHelpers::domain::creators::test_domain_creator(combined, false);
    TestHelpers::domain::creators::test_creation(
        create_option_string(false, false, false, inner_shells, inner_shells,
                             Distribution::Logarithmic,
                             Distribution::Logarithmic, false, center_a,
                             center_b, 1.0, 1.0, 30.0, inner_cut_a, inner_cut_b,
                             7.5, -7.8),
        combined, false);

    for (const double fraction : {-1.0, 0.0, 0.2, 0.95, 1.0, 1.1,
                                  std::numeric_limits<double>::infinity(),
                                  std::numeric_limits<double>::quiet_NaN()}) {
      CHECK_THROWS_WITH(create(e_center + fraction * e_radius, std::nullopt),
                        Catch::Matchers::ContainsSubstring("ZCutCALower"));
      CHECK_THROWS_WITH(create(std::nullopt, -e_center - fraction * e_radius),
                        Catch::Matchers::ContainsSubstring("ZCutCBLower"));
    }
    if (inner_shells) {
      // Within the shared cut's angular bounds but too close to the inner cut.
      CHECK_THROWS_WITH(create(5.9, std::nullopt),
                        Catch::Matchers::ContainsSubstring("ZCutCALower"));
      CHECK_THROWS_WITH(create(std::nullopt, -5.9),
                        Catch::Matchers::ContainsSubstring("ZCutCBLower"));
    }
  }

  // Unequal objects put the central cutting plane away from zero. Check the
  // Auto formulas and custom cuts in this geometry as well.
  const std::array<double, 3> unequal_center_b{{-5.0, 0.05, 0.0}};
  const auto create_unequal = [&](const std::optional<double> cut_a,
                                  const std::optional<double> cut_b) {
    const InnerSphere inner{std::nullopt, Distribution::Logarithmic};
    return CylBCO{center_a,
                  unequal_center_b,
                  1.0,
                  0.8,
                  0_st,
                  uniform_grid_points(3, true, true),
                  OuterSphereOptions{30.0},
                  std::nullopt,
                  std::nullopt,
                  cut_a,
                  cut_b,
                  inner,
                  inner};
  };
  const double xi = center_a[0] / (center_a[0] - unequal_center_b[0]);
  const double central_cut =
      0.99 * ((1.0 - xi) * unequal_center_b[0] + xi * center_a[0]);
  CHECK(create_unequal(std::nullopt, std::nullopt).create_domain() ==
        create_unequal(
            central_cut + 1.6 * (0.99 * center_a[0] - central_cut),
            central_cut + 1.6 * (0.99 * unequal_center_b[0] - central_cut))
            .create_domain());
  const auto unequal = create_unequal(8.5, -8.5);
  TestHelpers::domain::creators::test_domain_creator(unequal, false);
  TestHelpers::domain::creators::test_creation(
      create_option_string(false, false, false, true, true,
                           Distribution::Logarithmic, Distribution::Logarithmic,
                           false, center_a, unequal_center_b, 1.0, 0.8, 30.0,
                           std::nullopt, std::nullopt, 8.5, -8.5),
      unequal, false);
}
}  // namespace

// [[TimeOut, 80]]
SPECTRE_TEST_CASE("Unit.Domain.Creators.CylindricalBinaryCompactObject",
                  "[Domain][Unit]") {
  test_initial_extents_and_refinement();
  test_cylindrical_bbh();
  test_parse_errors();
  test_e_cylinder_cuts();
  test_shared_ec_cuts();
}
