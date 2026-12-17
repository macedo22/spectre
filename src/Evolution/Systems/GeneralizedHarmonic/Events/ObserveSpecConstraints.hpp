// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/MetavariablesTag.hpp"
#include "DataStructures/DataBox/ObservationBox.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/DataBox/TagName.hpp"
#include "DataStructures/Tensor/EagerMath/Determinant.hpp"
#include "DataStructures/Tensor/EagerMath/Norms.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Tags.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/Constraints.hpp"
#include "Evolution/Systems/GeneralizedHarmonic/SpecConstraintNorms.hpp"
#include "IO/Observer/Helpers.hpp"
#include "IO/Observer/ObserverComponent.hpp"
#include "IO/Observer/ReductionActions.hpp"
#include "IO/Observer/TypeOfObservation.hpp"
#include "NumericalAlgorithms/LinearOperators/DefiniteIntegral.hpp"
#include "Options/Auto.hpp"
#include "Options/ParseError.hpp"
#include "Parallel/ArrayIndex.hpp"
#include "Parallel/GlobalCache.hpp"
#include "Parallel/Invoke.hpp"
#include "Parallel/Local.hpp"
#include "Parallel/Reduction.hpp"
#include "Parallel/TypeTraits.hpp"
#include "ParallelAlgorithms/Events/ReductionScope.hpp"
#include "ParallelAlgorithms/Events/Tags.hpp"
#include "ParallelAlgorithms/EventsAndTriggers/Event.hpp"
#include "PointwiseFunctions/GeneralRelativity/Tags.hpp"
#include "Utilities/Functional.hpp"
#include "Utilities/GetOutput.hpp"
#include "Utilities/Numeric.hpp"
#include "Utilities/OptionalHelpers.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/Serialization/PupStlCpp17.hpp"

namespace gh::Events {
/*!
 * \brief Observe GH constraints with SpEC's pointwise and norm conventions.
 *
 * See \ref spec_constraint_norms for input examples and the precise mapping to
 * SpEC. This event is independent of `Events::ObserveNorms` and the existing
 * `gh::Tags::ConstraintEnergy` and `gh::Tags::NormalizedConstraintEnergy`.
 * Tensor components and derivatives are inertial, including when integrating
 * over grid-coordinate volume. Available named metrics, weights, and masks
 * come from ObservableTensorTags. All tensor indices are contracted with the
 * selected matrix, exactly as in SpEC's MetricForTensors option.
 */
template <typename ObservableTensorTags, typename NonTensorComputeTags>
class ObserveSpecConstraints : public Event {
 public:
  struct SubfileName {
    using type = std::string;
    static constexpr Options::String help = "Reduction subfile without .dat.";
  };
  struct TensorsToObserve {
    using type = std::vector<std::string>;
    static constexpr Options::String help =
        "Any of GhCe, NormalizedGhCe, GhCeDenom, 3Con, 1Con.";
  };
  struct Norms {
    using type = std::vector<std::string>;
    static constexpr Options::String help = "Any of L2Norm, Linf.";
  };
  struct MetricForTensors {
    using type = std::string;
    static constexpr Options::String help =
        "None (Euclidean), ComponentsSeparately, or the name of an observable "
        "symmetric 4 by 4 tensor. Ignored for scalar fields.";
  };
  struct L2Measure {
    using type = std::string;
    static constexpr Options::String help =
        "Points, GridVolume, or InertialVolume. L2 is normalized by the "
        "point count or weighted volume. Linf is independent of this choice.";
  };
  struct VolumeWeight {
    using type = std::string;
    static constexpr Options::String help =
        "None, ProperVolume, GridToInertialJacobian, InertialToGridJacobian, "
        "or an observable scalar name. Multiplies both volume integrands. "
        "ProperVolume uses the spatial metric in the integration frame.";
  };
  struct Mask {
    using type = std::string;
    static constexpr Options::String help =
        "None or an observable scalar name. Multiplies fields before norms, "
        "without changing point count or volume, like SpEC's Ext fields.";
  };
  struct Energy {
    using type = Options::Auto<spec::EnergyOptions>;
    static constexpr Options::String help =
        "Auto selects SpEC defaults: unit coefficients and both square roots. "
        "Otherwise specify energy and normalization coefficients and roots.";
  };
  struct BlocksToObserve {
    using type =
        Options::Auto<std::vector<std::string>, Options::AutoLabel::All>;
    static constexpr Options::String help = "All or a list of blocks/groups.";
  };
  struct ReductionScope {
    using type = std::string;
    static constexpr Options::String help =
        "WholeDomain, ByBlock, ByBlockOrGroup, or ByElement.";
  };
  using options = tmpl::list<SubfileName, TensorsToObserve, Norms,
                             MetricForTensors, L2Measure, VolumeWeight, Mask,
                             Energy, BlocksToObserve, ReductionScope>;
  static constexpr Options::String help =
      "Observe SpEC-compatible GH constraint energies and constraints. "
      "L2Norm is RMS and Linf is the maximum absolute value. "
      "MetricForTensors and spatial weighting are independent.";

  using ReductionData = Parallel::ReductionData<
      Parallel::ReductionDatum<double, funcl::AssertEqual<>>,
      Parallel::ReductionDatum<size_t, funcl::Plus<>>,
      Parallel::ReductionDatum<double, funcl::Plus<>>,
      Parallel::ReductionDatum<std::vector<double>,
                               funcl::ElementWise<funcl::Plus<>>,
                               spec::FinalizeRms, std::index_sequence<2>>,
      Parallel::ReductionDatum<std::vector<double>,
                               funcl::ElementWise<funcl::Max<>>>>;
  using observed_reduction_data_tags =
      observers::make_reduction_data_tags<tmpl::list<ReductionData>>;
  using compute_tags_for_observation_box =
      tmpl::append<ObservableTensorTags, NonTensorComputeTags>;
  using return_tags = tmpl::list<>;
  using argument_tags = tmpl::list<::Tags::ObservationBox>;
  using observation_registration_tags = tmpl::list<::Tags::DataBox>;
  using is_ready_argument_tags = tmpl::list<>;

  ObserveSpecConstraints() = default;
  explicit ObserveSpecConstraints(CkMigrateMessage* msg) : Event(msg) {}
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(ObserveSpecConstraints);  // NOLINT

  ObserveSpecConstraints(std::string subfile_name,
                         std::vector<std::string> tensors,
                         std::vector<std::string> norms, std::string metric,
                         std::string measure, std::string weight,
                         std::string mask,
                         std::optional<spec::EnergyOptions> energy,
                         std::optional<std::vector<std::string>> blocks,
                         std::string scope,
                         const Options::Context& context = {})
      : subfile_path_("/" + subfile_name),
        tensors_(std::move(tensors)),
        norms_(std::move(norms)),
        metric_(std::move(metric)),
        measure_(std::move(measure)),
        weight_(std::move(weight)),
        mask_(std::move(mask)),
        energy_(energy.value_or(spec::EnergyOptions{})),
        blocks_(std::move(blocks)),
        scope_(std::move(scope)) {
    const auto validate_list = [&context](const auto& entries,
                                          const auto& allowed) {
      if (entries.empty()) {
        PARSE_ERROR(context, "Observation lists must not be empty.");
      }
      for (auto entry = entries.begin(); entry != entries.end(); ++entry) {
        if (std::find(allowed.begin(), allowed.end(), *entry) ==
            allowed.end()) {
          PARSE_ERROR(context, "Unknown selection '" << *entry << "'.");
        }
        if (std::find(entries.begin(), entry, *entry) != entry) {
          PARSE_ERROR(context, "Duplicate selection '" << *entry << "'.");
        }
      }
    };
    validate_list(tensors_,
                  std::vector<std::string>{"GhCe", "NormalizedGhCe",
                                           "GhCeDenom", "3Con", "1Con"});
    validate_list(norms_, std::vector<std::string>{"L2Norm", "Linf"});
    validate_list(
        std::vector<std::string>{measure_},
        std::vector<std::string>{"Points", "GridVolume", "InertialVolume"});
    validate_list(std::vector<std::string>{scope_},
                  std::vector<std::string>{"WholeDomain", "ByBlock",
                                           "ByBlockOrGroup", "ByElement"});
    if (measure_ == "Points" and weight_ != "None") {
      PARSE_ERROR(context, "VolumeWeight must be None for L2Measure: Points.");
    }
    if (metric_ != "None" and metric_ != "ComponentsSeparately" and
        not is_named_field<true>(metric_)) {
      PARSE_ERROR(context,
                  "MetricForTensors '"
                      << metric_
                      << "' is not an observable symmetric 4 by 4 tensor.");
    }
    if (weight_ != "None" and weight_ != "ProperVolume" and
        weight_ != "GridToInertialJacobian" and
        weight_ != "InertialToGridJacobian" and
        not is_named_field<false>(weight_)) {
      PARSE_ERROR(context, "Unknown scalar VolumeWeight '" << weight_ << "'.");
    }
    if (mask_ != "None" and not is_named_field<false>(mask_)) {
      PARSE_ERROR(context, "Unknown scalar Mask '" << mask_ << "'.");
    }
  }

  /// Local contribution, factored out to test the mathematical reduction
  /// independently of parallel communication. Finalization is global.
  template <typename Box>
  std::pair<std::vector<std::string>, ReductionData> local_reduction(
      const Box& box, const ObservationValue& observation) const {
    const auto& mesh = get<::Events::Tags::ObserverMesh<3>>(box);
    if (mesh.basis(2) == Spectral::Basis::Cartoon) {
      ERROR("ObserveSpecConstraints requires a full three-dimensional mesh.");
    }
    const size_t points = mesh.number_of_grid_points();
    DataVector integration_factor(points, 1.);
    if (measure_ != "Points") {
      const DataVector inertial_jacobian =
          1. / abs(get(get<::Events::Tags::ObserverDetInvJacobian<
                           Frame::ElementLogical, Frame::Inertial>>(box)));
      const DataVector grid_jacobian =
          1. / abs(get(determinant(
                   get<domain::Tags::InverseJacobian<3, Frame::ElementLogical,
                                                     Frame::Grid>>(box))));
      integration_factor =
          measure_ == "GridVolume" ? grid_jacobian : inertial_jacobian;
      if (weight_ == "ProperVolume") {
        integration_factor =
            inertial_jacobian *
            get(get<gr::Tags::SqrtDetSpatialMetric<DataVector>>(box));
      } else if (weight_ == "GridToInertialJacobian") {
        integration_factor *= inertial_jacobian / grid_jacobian;
      } else if (weight_ == "InertialToGridJacobian") {
        integration_factor *= grid_jacobian / inertial_jacobian;
      } else if (weight_ != "None") {
        integration_factor *= named_field<false>(weight_, box);
      }
      for (const double factor : integration_factor) {
        if (not std::isfinite(factor) or factor < 0.) {
          ERROR("VolumeWeight must define a finite nonnegative measure.");
        }
      }
    }
    const double measure = measure_ == "Points"
                               ? static_cast<double>(points)
                               : definite_integral(integration_factor, mesh);
    const DataVector mask = mask_ == "None" ? DataVector(points, 1.)
                                            : named_field<false>(mask_, box);
    std::vector<std::string> field_names{};
    std::vector<DataVector> fields{};
    const auto append_tensor = [&](const auto& tensor,
                                   const std::string& name) {
      if (metric_ == "ComponentsSeparately") {
        auto [names, components] = tensor.get_vector_of_data();
        for (size_t i = 0; i < names.size(); ++i) {
          field_names.push_back(name + "_" + names[i]);
          fields.push_back(std::move(components[i]));
        }
      } else {
        field_names.push_back(name);
        fields.push_back(
            metric_ == "None"
                ? get(pointwise_l2_norm(tensor))
                : spec::magnitude(tensor, named_field<true>(metric_, box)));
      }
    };
    std::optional<Scalar<DataVector>> energy{};
    std::optional<Scalar<DataVector>> denominator{};
    for (const auto& name : tensors_) {
      if (name == "1Con") {
        append_tensor(get<gh::Tags::GaugeConstraint<DataVector, 3>>(box), name);
      } else if (name == "3Con") {
        append_tensor(
            spec::three_index_constraint(
                get<gh::Tags::ThreeIndexConstraint<DataVector, 3>>(box)),
            name);
      } else {
        if (name != "GhCeDenom" and not energy.has_value()) {
          energy = spec::constraint_energy(
              get<gh::Tags::GaugeConstraint<DataVector, 3>>(box),
              get<gh::Tags::FConstraint<DataVector, 3>>(box),
              get<gh::Tags::TwoIndexConstraint<DataVector, 3>>(box),
              get<gh::Tags::ThreeIndexConstraint<DataVector, 3>>(box),
              get<gh::Tags::FourIndexConstraint<DataVector, 3>>(box),
              get<gr::Tags::SpatialMetric<DataVector, 3>>(box),
              get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(box),
              get<gr::Tags::DetSpatialMetric<DataVector>>(box),
              get<gr::Tags::Lapse<DataVector>>(box), energy_);
        }
        if (name != "GhCe" and not denominator.has_value()) {
          denominator = spec::constraint_energy_normalization(
              get<::Tags::deriv<gr::Tags::SpacetimeMetric<DataVector, 3>,
                                tmpl::size_t<3>, Frame::Inertial>>(box),
              get<::Tags::deriv<gh::Tags::Pi<DataVector, 3>, tmpl::size_t<3>,
                                Frame::Inertial>>(box),
              get<::Tags::deriv<gh::Tags::Phi<DataVector, 3>, tmpl::size_t<3>,
                                Frame::Inertial>>(box),
              get<gr::Tags::InverseSpatialMetric<DataVector, 3>>(box), energy_);
        }
        field_names.push_back(name);
        if (name == "GhCe") {
          fields.push_back(get(*energy));
        } else if (name == "GhCeDenom") {
          fields.push_back(get(*denominator));
        } else {
          fields.push_back(get(*energy) / (1.e-10 + get(*denominator)));
        }
      }
    }
    std::vector<std::string> legend{
        observation.name, "NumberOfPoints",
        measure_ == "Points" ? "PointCountMeasure" : "WeightedVolume"};
    std::vector<double> l2{}, linf{};
    for (auto& field : fields) {
      if (field.size() != points or mask.size() != points) {
        ERROR("ObserveSpecConstraints fields and mesh have different sizes.");
      }
      field *= mask;
      for (const double x : field) {
        if (not std::isfinite(x)) {
          ERROR("ObserveSpecConstraints encountered a nonfinite field.");
        }
      }
    }
    if (std::find(norms_.begin(), norms_.end(), "L2Norm") != norms_.end()) {
      for (size_t i = 0; i < fields.size(); ++i) {
        l2.push_back(measure_ == "Points"
                         ? alg::accumulate(square(fields[i]), 0.)
                         : definite_integral(
                               square(fields[i]) * integration_factor, mesh));
        legend.push_back("L2Norm(" + field_names[i] + ")");
      }
    }
    if (std::find(norms_.begin(), norms_.end(), "Linf") != norms_.end()) {
      for (size_t i = 0; i < fields.size(); ++i) {
        linf.push_back(max(abs(fields[i])));
        legend.push_back("Linf(" + field_names[i] + ")");
      }
    }
    return {std::move(legend), ReductionData{observation.value, points, measure,
                                             std::move(l2), std::move(linf)}};
  }

  template <typename ComputeTags, typename DbTags, typename Metavariables,
            typename Component>
  void operator()(const ObservationBox<ComputeTags, db::DataBox<DbTags>>& box,
                  Parallel::GlobalCache<Metavariables>& cache,
                  const ElementId<3>& id, const Component* const /*meta*/,
                  const ObservationValue& observation) const {
    const auto path = path_for_element(get<domain::Tags::Domain<3>>(box), id);
    if (not path.has_value()) {
      return;
    }
    auto [legend, reduction] = local_reduction(box, observation);
    auto& observer = *Parallel::local_branch(
        Parallel::get_parallel_component<
            tmpl::conditional_t<Parallel::is_nodegroup_v<Component>,
                                observers::ObserverWriter<Metavariables>,
                                observers::Observer<Metavariables>>>(cache));
    const observers::ObservationId observation_id{observation.value,
                                                  *path + ".dat"};
    const Parallel::ArrayComponentId array_id{
        static_cast<Component*>(nullptr),
        Parallel::ArrayIndex<ElementId<3>>(id)};
    if constexpr (Parallel::is_nodegroup_v<Component>) {
      Parallel::threaded_action<
          observers::ThreadedActions::CollectReductionDataOnNode>(
          observer, observation_id, array_id, *path, std::move(legend),
          std::move(reduction));
    } else {
      Parallel::simple_action<observers::Actions::ContributeReductionData>(
          observer, observation_id, array_id, *path, std::move(legend),
          std::move(reduction));
    }
  }

  template <typename DbTags>
  std::optional<
      std::pair<observers::TypeOfObservation, observers::ObservationKey>>
  get_observation_type_and_key_for_registration(
      const db::DataBox<DbTags>& box) const {
    const auto path =
        path_for_element(db::get<domain::Tags::Domain<3>>(box),
                         db::get<domain::Tags::Element<3>>(box).id());
    if (not path.has_value()) {
      return std::nullopt;
    }
    return {{observers::TypeOfObservation::Reduction,
             observers::ObservationKey(*path + ".dat")}};
  }

  template <typename Metavariables, typename ArrayIndex, typename Component>
  bool is_ready(Parallel::GlobalCache<Metavariables>& /*cache*/,
                const ArrayIndex& /*id*/, const Component* /*meta*/) const {
    return true;
  }
  bool needs_evolved_variables() const override { return true; }
  void pup(PUP::er& p) override {
    Event::pup(p);
    p | subfile_path_;
    p | tensors_;
    p | norms_;
    p | metric_;
    p | measure_;
    p | weight_;
    p | mask_;
    p | energy_;
    p | blocks_;
    p | scope_;
  }

 private:
  template <bool IsMetric, typename Tag>
  static constexpr bool usable_field() {
    using T = std::decay_t<decltype(value(std::declval<typename Tag::type>()))>;
    if constexpr (IsMetric) {
      return std::is_same_v<T, tnsr::aa<DataVector, 3>> or
             std::is_same_v<T, tnsr::AA<DataVector, 3>>;
    } else {
      return std::is_same_v<T, Scalar<DataVector>>;
    }
  }
  template <bool IsMetric>
  static bool is_named_field(const std::string& name) {
    bool found = false;
    tmpl::for_each<ObservableTensorTags>([&](auto tag_v) {
      using Tag = tmpl::type_from<decltype(tag_v)>;
      if constexpr (usable_field<IsMetric, Tag>()) {
        found = found or name == db::tag_name<Tag>();
      }
    });
    return found;
  }
  template <bool IsMetric, typename Box>
  static auto named_field(const std::string& name, const Box& box) {
    using Result =
        std::conditional_t<IsMetric, tnsr::aa<DataVector, 3>, DataVector>;
    std::optional<Result> result{};
    tmpl::for_each<ObservableTensorTags>([&](auto tag_v) {
      using Tag = tmpl::type_from<decltype(tag_v)>;
      if constexpr (usable_field<IsMetric, Tag>()) {
        if (name == db::tag_name<Tag>()) {
          const auto& field = get<Tag>(box);
          if (not has_value(field)) {
            ERROR("Observable field '" << name << "' is unavailable.");
          }
          if constexpr (IsMetric) {
            result.emplace(value(field).begin()->size());
            for (size_t i = 0; i < 4; ++i) {
              for (size_t j = i; j < 4; ++j) {
                result->get(i, j) = value(field).get(i, j);
              }
            }
          } else {
            result = get(value(field));
          }
        }
      }
    });
    if (not result.has_value()) {
      ERROR("Observable field '" << name << "' was not found.");
    }
    return std::move(*result);
  }
  std::optional<std::string> path_for_element(const Domain<3>& domain,
                                              const ElementId<3>& id) const {
    using Scope = ::Events::ReductionScope;
    const auto scope = scope_ == "ByBlock"          ? Scope::ByBlock
                       : scope_ == "ByBlockOrGroup" ? Scope::ByBlockOrGroup
                                                    : Scope::WholeDomain;
    const auto suffix = ::Events::reduction_subfile_suffix(
        scope, blocks_, domain.blocks().at(id.block_id()).name(),
        domain.block_names(), domain.block_groups());
    if (not suffix.has_value()) {
      return std::nullopt;
    }
    return subfile_path_ + *suffix +
           (scope_ == "ByElement" ? "/" + get_output(id) : "");
  }

  std::string subfile_path_{};
  std::vector<std::string> tensors_{}, norms_{};
  std::string metric_{}, measure_{}, weight_{}, mask_{};
  spec::EnergyOptions energy_{};
  std::optional<std::vector<std::string>> blocks_{};
  std::string scope_{};
};

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
template <typename ObservableTensorTags, typename NonTensorComputeTags>
PUP::able::PUP_ID ObserveSpecConstraints<ObservableTensorTags,
                                         NonTensorComputeTags>::my_PUP_ID = 0;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)
}  // namespace gh::Events
