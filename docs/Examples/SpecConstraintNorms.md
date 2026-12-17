\cond NEVER
Distributed under the MIT License.
See LICENSE.txt for details.
\endcond
# Comparing GH constraint norms with SpEC {#spec_constraint_norms}

`ObserveSpecConstraints` is available in the three-dimensional vacuum GH
executables, including `EvolveGhBinaryBlackHole`. It reproduces the conventions
of SpEC's `AddGhConstraintItems` and `NormOfTensor` for these fields:

| Name | SpEC quantity |
|---|---|
| `GhCe` | Constraint energy, with SpEC's four-index term and default square root |
| `NormalizedGhCe` | `GhCe / (1.e-10 + GhCeDenom)` point by point |
| `GhCeDenom` | Derivative normalization, with default square root |
| `3Con` | Three-index constraint, including SpEC's zero temporal first-index slice |
| `1Con` | Gauge constraint |

The existing `ObserveNorms`, `ConstraintEnergy`, and
`NormalizedConstraintEnergy` retain their existing definitions. The new event
uses inertial tensor components and derivatives. Choosing grid volume changes
the spatial integration measure, not those components or derivatives.

## Unweighted RMS and maximum

Add this event under an existing trigger's `Events` list:

```yaml
- ObserveSpecConstraints:
    SubfileName: SpecConstraints/Points
    TensorsToObserve: [GhCe, NormalizedGhCe, 3Con, 1Con]
    Norms: [L2Norm, Linf]
    MetricForTensors: None
    L2Measure: Points
    VolumeWeight: None
    Mask: None
    Energy: Auto
    BlocksToObserve: All
    ReductionScope: WholeDomain
```

This corresponds to SpEC:

```text
NormOfTensor(
  Input=GhCe,NormalizedGhCe,3Con,1Con;
  Op=L2,Linf;
  MetricForTensors=None;
  Filename=Constraints.dat;
)
```

`L2Norm` is `sqrt(sum(q*q)/NumberOfPoints)` and `Linf` is `max(abs(q))`.
For tensors, `q` is the pointwise magnitude selected by `MetricForTensors`.
All symmetry multiplicities are included. There is no division by the number
of tensor components. Contributions from all selected elements are summed
before normalizing. Shared element-boundary points count separately.

Output goes to `SpecConstraints/Points.dat` in the HDF5 reduction file configured
by `Observers.ReductionFileName`. Columns are the observation value (usually
time), `NumberOfPoints`, `PointCountMeasure` or `WeightedVolume`, followed by
the requested L2 columns and then Linf columns. Read the dataset's legend for
the precise column ordering. No square roots or other conversion are needed
in postprocessing.

## Spatial integration

Make additional copies of the event with distinct `SubfileName`s to record
several choices simultaneously. `L2Measure` and `VolumeWeight` affect L2 only;
Linf always takes the maximum absolute value of the same pointwise field.

| `L2Measure` | `VolumeWeight` | Measure used in numerator and denominator |
|---|---|---|
| `Points` | `None` | Equal weight per collocation point; SpEC `Op=L2` |
| `GridVolume` | `None` | Grid-coordinate volume; SpEC `VolLp(p=2;SqrtDetg=None)` |
| `InertialVolume` | `None` | Inertial-coordinate volume |
| Either volume frame | `ProperVolume` | Proper spatial volume, including the grid-to-inertial Jacobian where necessary |
| `GridVolume` | `GridToInertialJacobian` | Inertial-coordinate volume |
| `InertialVolume` | `InertialToGridJacobian` | Grid-coordinate volume |
| Either volume frame | Observable scalar name | Coordinate volume multiplied by that scalar |

For example:

```yaml
- ObserveSpecConstraints:
    SubfileName: SpecConstraints/ProperVolume
    TensorsToObserve: [GhCe, NormalizedGhCe, 3Con, 1Con]
    Norms: [L2Norm, Linf]
    MetricForTensors: None
    L2Measure: GridVolume
    VolumeWeight: ProperVolume
    Mask: None
    Energy: Auto
    BlocksToObserve: All
    ReductionScope: WholeDomain
```

For a volume measure, the event computes
\f$\sqrt{\int q^2 W\,dV/\int W\,dV}\f$ with spectral quadrature. In SpEC,
`SqrtDetg` can name an arbitrary scalar; use that scalar's SpECTRE observable
name for `VolumeWeight` to reproduce its exact meaning. In particular,
`VolumeWeight: SqrtDetSpatialMetric` uses the *inertial* spatial-metric
determinant even with `GridVolume`. Use `ProperVolume` when the desired factor
is the spatial-metric determinant in the integration frame. Weights must be
finite and nonnegative, and the total measure must be positive.

## Tensor contractions

`MetricForTensors` is independent of the integration measure:

- `None`: Euclidean contraction of all indices, with symmetry multiplicities.
- `ComponentsSeparately`: separate norms for every stored component. `3Con`
  has 40 components, including its ten zero components with first index `t`.
- A named observable symmetric 4 by 4 tensor: contract every index with this
  matrix, following SpEC. Upper/lower index annotations do not change the
  supplied matrix. For example, `InverseSpacetimeMetric` uses that matrix
  literally, including its off-diagonal entries.

A Lorentzian matrix does not necessarily produce a nonnegative squared
magnitude. The event reports an error for negative contractions rather than
silently writing an invalid norm. Scalars (`GhCe`, `NormalizedGhCe`, and
`GhCeDenom`) are unaffected by `MetricForTensors`.

Named metrics, scalar weights, and masks must be present in the executable's
observable tensor list. The option parser rejects unknown names; adding a
custom observable compute tag makes it selectable by name without modifying
this event.

## Energy conventions

`Energy: Auto` selects SpEC's defaults. To use the compute items' `Coefs` and
`Sqrt` options explicitly, replace it with:

```yaml
Energy:
  EnergyCoefficients: [1.0, 1.0, 1.0, 1.0]
  NormalizationCoefficients: [1.0, 1.0, 1.0]
  EnergySquareRoot: true
  NormalizationSquareRoot: true
```

The four energy coefficients multiply the gauge term, the combined F/two-index
term, the three-index term, and the four-index term. The three normalization
coefficients multiply derivatives of the spacetime metric, Pi, and Phi.
Coefficients must be finite and nonnegative. The normalization is pointwise,
with the floor `1.e-10` applied *after* any square root. It is not a ratio of
spatially reduced norms, and contains no additional metric volume factor.

In particular, the squared four-index energy contribution intentionally
reproduces SpEC's implemented expression
\f$2\gamma_{ij}B_{iab}B_{jab}/(\alpha\det\gamma)\f$, where
\f$B_{iab}=\epsilon_i{}^{jk}\partial_j\Phi_{kab}\f$ and the epsilon is the
Cartesian symbol. This differs from the existing SpECTRE constraint energy.
The shared gauge, three-index, F, and two-index constraints are used with
SpEC's contraction, coefficient, and square-root conventions.

## Regions, masks, and individual subdomains

`BlocksToObserve` accepts `All` or a list of block/group names.
`ReductionScope` accepts `WholeDomain`, `ByBlock`, `ByBlockOrGroup`, or
`ByElement`. The latter writes a subfile per element and corresponds to
separate SpEC subdomain output when comparing individual discretization
domains. The actual partitions need not agree between the two codes.

`Mask` accepts `None` or an observable scalar name. It multiplies each field
before either norm, preserving the full normalization measure. This matches
SpEC's masked `*Ext` fields. The event does not construct apparent-horizon
masks itself: supply the same mask as an observable field for such a comparison.
Selecting blocks, by contrast, restricts both the numerator and denominator.

Use matching observation times, inertial component conventions, and physical
regions in both runs. Unweighted RMS still depends on each run's sampling
distribution, and Linf is a maximum over sampled points, not a continuous
optimization over space. This event currently requires a full three-dimensional
mesh; Cartoon symmetry reductions are not supported.
