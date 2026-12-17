// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesTag.hpp"
#include "Domain/CoordinateMaps/Affine.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/Structure/Topology.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Events/ObserveSpecConstraints.hpp"
#include "Framework/ActionTesting.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "NumericalAlgorithms/Spectral/LogicalCoordinates.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Utilities/ProtocolHelpers.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"

namespace {
struct TestMetric : db::SimpleTag {
  using type = tnsr::AA<DataVector, 3>;
};
struct TestWeight : db::SimpleTag {
  using type = Scalar<DataVector>;
};
struct TestMask : db::SimpleTag {
  using type = Scalar<DataVector>;
};
using DMetric = ::Tags::deriv<gr::Tags::SpacetimeMetric<DataVector, 3>,
                              tmpl::size_t<3>, Frame::Inertial>;
using DPi = ::Tags::deriv<gh::Tags::Pi<DataVector, 3>, tmpl::size_t<3>,
                          Frame::Inertial>;
using DPhi = ::Tags::deriv<gh::Tags::Phi<DataVector, 3>, tmpl::size_t<3>,
                           Frame::Inertial>;
using TensorTags = tmpl::list<gh::Tags::GaugeConstraint<DataVector, 3>,
                              gh::Tags::FConstraint<DataVector, 3>,
                              gh::Tags::TwoIndexConstraint<DataVector, 3>,
                              gh::Tags::ThreeIndexConstraint<DataVector, 3>,
                              gh::Tags::FourIndexConstraint<DataVector, 3>,
                              gr::Tags::SpatialMetric<DataVector, 3>,
                              gr::Tags::InverseSpatialMetric<DataVector, 3>,
                              gr::Tags::DetSpatialMetric<DataVector>,
                              gr::Tags::SqrtDetSpatialMetric<DataVector>,
                              gr::Tags::Lapse<DataVector>, DMetric, DPi, DPhi,
                              TestMetric, TestWeight, TestMask>;
using Observe = gh::Events::ObserveSpecConstraints<TensorTags, tmpl::list<>>;

Domain<3> make_domain() {
  using Affine = domain::CoordinateMaps::Affine;
  using Map = domain::CoordinateMaps::ProductOf3Maps<Affine, Affine, Affine>;
  std::vector<std::unique_ptr<
      domain::CoordinateMapBase<Frame::BlockLogical, Frame::Inertial, 3>>>
      maps{};
  for (size_t i = 0; i < 2; ++i) {
    maps.push_back(
        domain::make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            Map{Affine{-1., 1., 3. * static_cast<double>(i),
                       3. * static_cast<double>(i) + 1.},
                Affine{-1., 1., 0., 1.}, Affine{-1., 1., 0., 1.}}));
  }
  return Domain<3>{std::move(maps), {}, {"A", "B"}, {{"Both", {"A", "B"}}}};
}

auto make_box(const size_t extent = 5, const size_t block = 0) {
  const Mesh<3> mesh{extent, Spectral::Basis::Legendre,
                     Spectral::Quadrature::GaussLobatto};
  const auto x = logical_coordinates(mesh);
  const DataVector u = 2. + get<0>(x);
  const size_t n = mesh.number_of_grid_points();
  Variables<TensorTags> vars{n, 0.};
  get<gh::Tags::GaugeConstraint<DataVector, 3>>(vars).get(0) = -u;
  get<gh::Tags::GaugeConstraint<DataVector, 3>>(vars).get(1) = 3. * u;
  get<gh::Tags::ThreeIndexConstraint<DataVector, 3>>(vars).get(0, 0, 1) = u;
  for (size_t i = 0; i < 3; ++i) {
    get<gr::Tags::SpatialMetric<DataVector, 3>>(vars).get(i, i) = 1.;
    get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(vars).get(i, i) = 1.;
  }
  get<gr::Tags::SpatialMetric<DataVector, 3>>(vars).get(2, 2) = square(u);
  get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(vars).get(2, 2) =
      1. / square(u);
  get(get<gr::Tags::DetSpatialMetric<DataVector>>(vars)) = square(u);
  get(get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(vars)) = u;
  get(get<gr::Tags::Lapse<DataVector>>(vars)) = 0.7;
  get<DMetric>(vars).get(0, 0, 0) = 2.;
  get<DPi>(vars).get(1, 1, 1) = 3.;
  get<DPhi>(vars).get(0, 1, 0, 1) = 1.;
  for (size_t a = 0; a < 4; ++a) {
    get<TestMetric>(vars).get(a, a) = 1.;
  }
  get<TestMetric>(vars).get(0, 1) = 0.2;
  get(get<TestWeight>(vars)) = 3. + get<0>(x);
  auto& mask = get(get<TestMask>(vars));
  for (size_t p = 0; p < n; ++p) {
    mask[p] = get<0>(x)[p] >= 0. ? 1. : 0.;
  }
  InverseJacobian<DataVector, 3, Frame::ElementLogical, Frame::Grid> inv_jac{
      n, 0.};
  inv_jac.get(0, 0) = 1. / u;
  inv_jac.get(1, 1) = 1.;
  inv_jac.get(2, 2) = 1.;
  const Scalar<DataVector> det_inv_jac{1. / (u * (3. + get<0>(x)))};
  return db::create<db::AddSimpleTags<
      ::Events::Tags::ObserverMesh<3>,
      ::Events::Tags::ObserverDetInvJacobian<Frame::ElementLogical,
                                             Frame::Inertial>,
      domain::Tags::InverseJacobian<3, Frame::ElementLogical, Frame::Grid>,
      ::Tags::Variables<TensorTags>, domain::Tags::Domain<3>,
      domain::Tags::Element<3>>>(
      mesh, det_inv_jac, inv_jac, std::move(vars), make_domain(),
      Element<3>{ElementId<3>{block}, {}, domain::topologies::hypercube<3>});
}

std::string options(const std::string& measure = "Points",
                    const std::string& weight = "None",
                    const std::string& metric = "None",
                    const std::string& mask = "None",
                    const std::string& scope = "WholeDomain",
                    const std::string& blocks = "All") {
  return "SubfileName: SpecConstraints\n"
         "TensorsToObserve: [GhCe, NormalizedGhCe, 3Con, 1Con]\n"
         "Norms: [L2Norm, Linf]\nMetricForTensors: " +
         metric + "\nL2Measure: " + measure + "\nVolumeWeight: " + weight +
         "\nMask: " + mask + "\nEnergy: Auto\nBlocksToObserve: " + blocks +
         "\nReductionScope: " + scope + "\n";
}

void test_reductions() {
  auto box = make_box();
  auto obs_box = make_observation_box<tmpl::list<>>(make_not_null(&box));
  const auto& mesh = db::get<::Events::Tags::ObserverMesh<3>>(box);
  const auto x = logical_coordinates(mesh);
  const DataVector u = 2. + get<0>(x);
  const size_t n = u.size();
  const double mean_u_squared = alg::accumulate(square(u), 0.) / n;
  const std::array<double, 4> factors{
      {std::sqrt(12.), std::sqrt(12.) / (1.e-10 + std::sqrt(15.)),
       std::sqrt(2.), std::sqrt(10.)}};
  for (const std::string measure : {"Points", "GridVolume", "InertialVolume"}) {
    const auto event = serialize_and_deserialize(
        TestHelpers::test_creation<Observe>(options(measure)));
    auto [legend, reduction] = event.local_reduction(obs_box, {"Time", 1.});
    reduction.finalize();
    CHECK(legend.size() == 11);
    CHECK(legend[3] == "L2Norm(GhCe)");
    CHECK(legend[7] == "Linf(GhCe)");
    const double rms_u = std::sqrt(measure == "Points"       ? mean_u_squared
                                   : measure == "GridVolume" ? 5.
                                                             : 5.4);
    CHECK(std::get<1>(reduction.data()) == n);
    CHECK(std::get<2>(reduction.data()) ==
          approx(measure == "Points"       ? static_cast<double>(n)
                 : measure == "GridVolume" ? 16.
                                           : 152. / 3.));
    for (size_t i = 0; i < factors.size(); ++i) {
      CHECK(std::get<3>(reduction.data())[i] == approx(factors[i] * rms_u));
      CHECK(std::get<4>(reduction.data())[i] == approx(factors[i] * 3.));
    }
  }
  // A named weight can reproduce the grid-to-inertial determinant. Proper
  // volume must give the same result in either integration frame.
  for (const auto& [measure, weight, rms_squared] :
       std::vector<std::tuple<std::string, std::string, double>>{
           {"GridVolume", "TestWeight", 5.4},
           {"GridVolume", "GridToInertialJacobian", 5.4},
           {"InertialVolume", "InertialToGridJacobian", 5.},
           {"GridVolume", "ProperVolume", 1273. / 215.},
           {"InertialVolume", "ProperVolume", 1273. / 215.}}) {
    const auto event =
        TestHelpers::test_creation<Observe>(options(measure, weight));
    auto reduction = event.local_reduction(obs_box, {"Time", 1.}).second;
    reduction.finalize();
    CHECK(std::get<3>(reduction.data())[3] ==
          approx(std::sqrt(10. * rms_squared)));
  }
  // Named tensor metric; the negative time component produces a cross term.
  const auto metric_event = TestHelpers::test_creation<Observe>(
      options("Points", "None", "TestMetric"));
  auto metric_result =
      metric_event.local_reduction(obs_box, {"Time", 1.}).second;
  metric_result.finalize();
  CHECK(std::get<3>(metric_result.data())[3] ==
        approx(std::sqrt(8.8 * mean_u_squared)));

  const auto components = TestHelpers::test_creation<Observe>(
      options("Points", "None", "ComponentsSeparately"));
  auto [names, component_result] =
      components.local_reduction(obs_box, {"Time", 1.});
  component_result.finalize();
  // Two scalars, forty 3Con components (including its ten zeros), four 1Con.
  CHECK(std::get<3>(component_result.data()).size() == 46);
  const auto gauge_t = std::find(names.begin(), names.end(), "Linf(1Con_t)");
  REQUIRE(gauge_t != names.end());
  CHECK(
      std::get<4>(
          component_result
              .data())[static_cast<size_t>(gauge_t - names.begin()) - 3 - 46] ==
      approx(3.));

  const auto masked = TestHelpers::test_creation<Observe>(
      options("Points", "None", "None", "TestMask"));
  auto masked_result = masked.local_reduction(obs_box, {"Time", 1.}).second;
  masked_result.finalize();
  const auto& mask = get(db::get<TestMask>(box));
  CHECK(std::get<2>(masked_result.data()) == approx(static_cast<double>(n)));
  CHECK(std::get<3>(masked_result.data())[3] ==
        approx(std::sqrt(10. * alg::accumulate(square(u * mask), 0.) / n)));

  // Unequal element sizes must be combined before normalizing.
  auto small_box = make_box(2);
  auto small_obs =
      make_observation_box<tmpl::list<>>(make_not_null(&small_box));
  const auto points_event = TestHelpers::test_creation<Observe>(options());
  auto combined = points_event.local_reduction(obs_box, {"Time", 1.}).second;
  combined.combine(
      points_event.local_reduction(small_obs, {"Time", 1.}).second);
  combined.finalize();
  CHECK(std::get<3>(combined.data())[3] ==
        approx(std::sqrt(10. * (n * mean_u_squared + 8. * 5.) / (n + 8.))));

  const Observe squared{
      "Squared",
      {"NormalizedGhCe"},
      {"L2Norm", "Linf"},
      "None",
      "Points",
      "None",
      "None",
      gh::spec::EnergyOptions{{{1., 1., 1., 1.}}, {{1., 1., 1.}}, false, false},
      std::nullopt,
      "WholeDomain"};
  auto squared_result = squared.local_reduction(obs_box, {"Time", 1.}).second;
  squared_result.finalize();
  CHECK(std::get<3>(squared_result.data())[0] ==
        approx(12. / (15. + 1.e-10) *
               std::sqrt(alg::accumulate(square(square(u)), 0.) / n)));
  CHECK(std::get<4>(squared_result.data())[0] == approx(108. / (15. + 1.e-10)));

  db::mutate<DMetric, DPi, DPhi>(
      [](const auto d_metric, const auto d_pi, const auto d_phi) {
        for (auto& v : *d_metric) {
          v = 0.;
        }
        for (auto& v : *d_pi) {
          v = 0.;
        }
        for (auto& v : *d_phi) {
          v = 0.;
        }
      },
      make_not_null(&box));
  // Rebuild the observation box after mutating its underlying DataBox.
  auto zero_derivs_obs =
      make_observation_box<tmpl::list<>>(make_not_null(&box));
  auto floor_result =
      points_event.local_reduction(zero_derivs_obs, {"Time", 1.}).second;
  floor_result.finalize();
  CHECK(std::get<3>(floor_result.data())[1] ==
        approx(std::sqrt(12. * mean_u_squared) / 1.e-10));
}

void test_registration_and_errors() {
  auto box = make_box();
  for (const auto& [scope, blocks, suffix] :
       std::vector<std::tuple<std::string, std::string, std::string>>{
           {"WholeDomain", "All", ""},
           {"ByBlock", "All", "/A"},
           {"ByBlockOrGroup", "[Both]", "/Both"},
           {"ByElement", "All", "/" + get_output(ElementId<3>{0})}}) {
    const auto event = TestHelpers::test_creation<Observe>(
        options("Points", "None", "None", "None", scope, blocks));
    const auto registration =
        event.get_observation_type_and_key_for_registration(box);
    REQUIRE(registration.has_value());
    CHECK(registration->first == observers::TypeOfObservation::Reduction);
    CHECK(registration->second ==
          observers::ObservationKey("/SpecConstraints" + suffix + ".dat"));
  }
  const auto excluded = TestHelpers::test_creation<Observe>(
      options("Points", "None", "None", "None", "WholeDomain", "[B]"));
  CHECK_FALSE(
      excluded.get_observation_type_and_key_for_registration(box).has_value());
  CHECK_THROWS_WITH(TestHelpers::test_creation<Observe>(options("Wrong")),
                    Catch::Matchers::ContainsSubstring("Unknown selection"));
  CHECK_THROWS_WITH(
      TestHelpers::test_creation<Observe>(options("Points", "ProperVolume")),
      Catch::Matchers::ContainsSubstring("VolumeWeight must be None"));
  CHECK_THROWS_WITH(
      TestHelpers::test_creation<Observe>(options("GridVolume", "Missing")),
      Catch::Matchers::ContainsSubstring("Unknown scalar VolumeWeight"));
  CHECK_THROWS_WITH(
      TestHelpers::test_creation<Observe>(options("Points", "None", "Missing")),
      Catch::Matchers::ContainsSubstring("MetricForTensors"));
}

struct MockContribute {
  static inline std::optional<Observe::ReductionData> result{};  // NOLINT
  template <typename Component, typename DbTags, typename Metavariables,
            typename ArrayIndex>
  static void apply(db::DataBox<DbTags>& /*box*/,
                    Parallel::GlobalCache<Metavariables>& /*cache*/,
                    const ArrayIndex& /*index*/,
                    const observers::ObservationId& /*observation*/,
                    const Parallel::ArrayComponentId& /*sender*/,
                    const std::string& path,
                    const std::vector<std::string>& legend,
                    Observe::ReductionData&& reduction) {
    CHECK(path == "/SpecConstraints");
    CHECK(legend.size() == 11);
    result = std::move(reduction);
  }
};
template <typename Metavariables>
struct ElementComponent {
  using component_being_mocked = void;
  using metavariables = Metavariables;
  using chare_type = ActionTesting::MockArrayChare;
  using array_index = ElementId<3>;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<Parallel::Phase::Initialization, tmpl::list<>>>;
};
template <typename Metavariables>
struct ObserverComponent {
  using component_being_mocked = observers::Observer<Metavariables>;
  using replace_these_simple_actions =
      tmpl::list<observers::Actions::ContributeReductionData>;
  using with_these_simple_actions = tmpl::list<MockContribute>;
  using metavariables = Metavariables;
  using chare_type = ActionTesting::MockGroupChare;
  using array_index = int;
  using phase_dependent_action_list = tmpl::list<
      Parallel::PhaseActions<Parallel::Phase::Initialization, tmpl::list<>>>;
};
struct Metavariables {
  static constexpr size_t volume_dim = 3;
  using component_list = tmpl::list<ElementComponent<Metavariables>,
                                    ObserverComponent<Metavariables>>;
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<tmpl::pair<Event, tmpl::list<Observe>>>;
  };
};
void test_event() {
  register_factory_classes_with_charm<Metavariables>();
  std::istringstream option_lines{options()};
  std::string yaml = "ObserveSpecConstraints:\n";
  for (std::string line; std::getline(option_lines, line);) {
    yaml += "  " + line + "\n";
  }
  const auto event =
      TestHelpers::test_creation<std::unique_ptr<Event>, Metavariables>(yaml);
  auto box = make_box();
  auto obs_box = make_observation_box<tmpl::list<>>(make_not_null(&box));
  ActionTesting::MockRuntimeSystem<Metavariables> runner{{}};
  using Element = ElementComponent<Metavariables>;
  using Observer = ObserverComponent<Metavariables>;
  const ElementId<3> id{0};
  ActionTesting::emplace_component<Element>(make_not_null(&runner), id);
  ActionTesting::emplace_group_component<Observer>(make_not_null(&runner));
  event->run(make_not_null(&obs_box), ActionTesting::cache<Element>(runner, id),
             id, static_cast<Element*>(nullptr), {"Time", 1.});
  ActionTesting::invoke_queued_simple_action<Observer>(make_not_null(&runner),
                                                       0);
  REQUIRE(MockContribute::result.has_value());
  MockContribute::result->finalize();
  CHECK(std::get<4>(MockContribute::result->data())[3] ==
        approx(3. * std::sqrt(10.)));
  MockContribute::result.reset();
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.ObserveSpecConstraints",
                  "[Unit][Evolution]") {
  test_reductions();
  test_registration_and_errors();
  test_event();
}
