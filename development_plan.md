# lab_UW development plan

## Current operating state

The [interactive architecture map](docs/architecture.html) links target
responsibilities to reviewed changes and planned interventions. Select a
commit to highlight objects or an object to find related work. Git owns
history and this plan owns decisions. The map is a view of both.


This is the sole active plan. The original operational baseline was commit
`36b77b7f2e5072b76b95c7896cf90869c24f2376` on
`validation/dds-numerical`. The sibling archive
`../lab_UW_current_20261214_190313.o1EKBQ.zip` preserves the withdrawn
calibration experiment for consultation (SHA-256
`3257a53fc9f1d35956461f41d32395be86e1253105999a31c582ed8d9d6e4fb4`).
Intervention numbering is limited to five levels. Keep the current
identifiers intact and use descriptive headings for work within them.
Do not subdivide the current numbering further.

The ten interventions below govern the rewrite. The domain sections retain
scientific contracts and historical evidence. Use the ownership table for
the intended destination of each responsibility.

- **Existing** means an executable capability at the stated scope. **Partial**
  means a working subset, a candidate, or evidence limited to particular
  inputs. **To develop** means a required capability with no completed
  implementation at the stated scope.
- Common inspection primitives, separate numerical forward and inverse
  components, DDS preparation and restart, saved-result analysis, and
  development checks already exist. An earlier refactoring separated
  publication of accepted local results from plotting. It preserved DDS
  state, partial writes on error, and five PNGs in a synthetic Agg replay.
- The S homogeneous-block numerical chain is reproducible. In the archived
  fixed-parameter comparison at 100 ns, no packet passed the screening
  criteria. Instrument correction by numerical
  inversion, complete calibration export and calibrated DDS coupling
  remain to develop.
- Numerical validation remains open. Forward benchmark results apply to
  their stated problems and operators. The S10938 grid campaign is suspended
  with no qualified grid. Recovery and resolution with the transferred
  measurement chain remain open.
- Interventions 1–3 are complete. Inspection phase B includes the approved
  dependency migration. The cumulative patch is `../inspection.patch`
  against `8ed0e9a`. The design baseline for intervention 4 is
  `22abfbe`. 4A is committed as `95d21a3`. Through 4B.2a and instrumental cleanup
  the implementation is committed. Optimizer controls and the projection
  correction are committed in `0064205`. The redistribution is committed in
  `ea65de4`. Prepared modeler operations are committed in `da2e3b0`
  after comparison with the reviewed patch. The ordinary suite passed
  (736 tests), as did the architecture gate and Sphinx. The map is published in
  `5d62706`. The local material rewrite and prescribed gain
  are committed as `f0eed32`. Individual structural metrics are checked
  since `494c3ed`, the review base for DDS adaptation and reuse (4B.2b.4).
  Independent review closed 4B.2b.4 in `2270e66`. Strategy `57e9802` is the
  base for 4B.2c (closed in `212a1c7`). Product consumers in 7–8 own reconstruction.
  The autonomous products below are planned, not current interfaces.
  Domain section numbers
  below are independent of the rewrite intervention numbers.
  The earlier inspection entry has the user's desktop picking confirmation.

## Target and hand-offs

**Cross-cutting uncertainty requirement (future work beyond 4B.2).**
Track measurement, calibration and mounting uncertainty, physical model
assumptions, numerical discretization error and inversion uncertainty
and resolution separately. Propagate sensitivities and covariance
(`J C J.T`) where local linearization is justified. Use perturbations or
Monte Carlo for nonlinear effects and compare alternative assumptions
explicitly. For DDS study `h1 = h_mean + epsilon_m + epsilon_a` and
`h2 = h_mean + epsilon_m - epsilon_a`. The mean measurement error shifts
both layers. Partition uncertainty preserves total thickness. Specify
their distributions, possible correlation and temporal dependence
separately. Keep thicknesses physical. Add no partition control in 4B.2.

### External suite and configuration

Each root script exposes its scientific procedure and has its own complete
configuration, defaults and examples. A consumer reads published inputs
without rerunning its producer or importing its script. Working names:

| Intervention and script | Inputs | Product and owner |
|---|---|---|
| 5 · `calibrate_instrument.py` | Block measurements, physical chain, packet selection and independent checks | Calibration owns the HDF5 instrument response, Tx/Rx pair, emitted source, validity and uncertainties. Keep standalone packet extraction. |
| 6 · `select_waveforms.py` | Raw UW and mechanical data, synchronization, block metadata and processing criteria | Acquisition handlers own the prepared dataset and selection evidence. Reference 5 only for calibration actually applied during preparation. |
| 7 · `global_inversion.py` | Dataset 6, ordered acquisition choice, applicable instrument from 5 and search settings | Global search owns scored candidates and reconstructible physical seeds. |
| 8 · `local_inversion.py` | Same dataset and instrument, seed from 7, campaign settings and accepted predecessor or checkpoint | Local inversion owns accepted profiles, fits, lineage and resumable state. |
| 9 · `analyze_results.py` | Dataset 6 and results 7–8, linked calibration 5 for uncertainty | Analysis owns derived observables, uncertainty estimates, figures and their source references. |

Keep `inspect_waveforms.py` for raw or prepared inspection, spectra, figures
and picks. Use `validate_numerics.py` for controlled numerical studies.

**Exchange convention (target).** Use
`<root>/<experiment_id>/<kind>/<product_id>/` with kinds
`instrument`, `dataset`, `global`, `local` and `analysis`. Name the primary
payload after its kind and group record outputs by stable acquisition ID
(experiment, channel, record and UW index). Assign a unique immutable ID
per published revision. Reference parents by kind, ID and checksum across
directories. Paths, worker numbers and table positions are not identities.
Record schema version, producing revision, effective settings, source
checksums, axes, units, processing history and applicability in each
product. Separate scientific identity from file checksums and presentation
options. Preserve old revisions and link resumed publications to their
predecessors. Readers validate compatibility before use. Verify each
handoff by reopening the product in a separate process.

Configuration order: input (data directory first, then filenames), output
(directory and products), selection, processing, procedure-specific settings,
plots. Use a complete default and complete examples with matching structure.

### Ownership

| Location | Responsibility |
|---|---|
| `data_io` | Data classes and their read, write and access methods. Preserve channel and multichannel representations, raw samples, identifiers, units and distinct acquisition and waveform times. Read restart state here. |
| `processing` | One implementation of each signal operation on explicit arrays and axes. A channel convenience method delegates to it. Preserve access to raw and prepared data. |
| `visualization` | Render explicit data and collect picks. Extend the existing PlotStyle with shared semantic colours, publication dimensions, typography and export settings applied explicitly at startup. |
| `modeling` | Physical chain, constitutive PZT equations and compatible solvers as defined in intervention 4 below. |
| Calibration | The root script orchestrates. Shared identification functions may warrant one calibration module. Construct the medium and predict signals through modeling. Estimate parameters and residual correction against measured calibration data. |
| `inversion` | Search methods, objective, derivative, optimizer and scientific checks for reuse and restart. External scripts order the acquisitions and operations. |
| `analysis` | Saved results, mechanical observations and scientific interpretation. |
| `configuration` | Read controls, resolve paths and record effective settings. |
| Root `validation/` and `data/` | External validation applications and shared data for examples, installation and scientific checks. Library code cannot depend on the external suite. |

### Design approval before implementation

Apply both phases to every intervention and each proposed commit in 4.
The intervention order and scientific objectives remain as agreed.

- **A. Design and approve the public interface.** Identify the domain
  entities, responsibilities, invariants and collaborations. Review
  existing classes, write the intended script and public signatures
  first, and make data ownership, units, mutation and outputs explicit.
  Present actual calling code, attributes, public methods, ownership of
  each calculation, implementations to replace or remove, numerical
  equivalence checks and expected complexity and dependency changes.
  Apply AGENTS.md throughout. Keep procedures in external scripts and
  avoid new workflow packages, orchestration layers and compatibility facades.
  Obtain the software author's explicit approval of the scientific
  abstractions and public interface before phase B.
- **B. Implement and verify the approved interface.** Implement the
  necessary methods and reuse independent mathematical kernels. Verify
  the approved usage, scientific contracts, affected callers and
  equivalence. Retire superseded code after verification.

Future quality extensions, pending separate implementation and review:

- Incremental Pyright with the same configuration in local checks and CI.
- Report functions with more than five arguments, excluding `self` and `cls`.
- Check for technical operations in external scripts' scientific procedures.
- Review dictionaries used to transport intermediate computational state.
- Measure dependencies and call chains along real user operations.

### Rewrite in reviewable commits

1. **Governance.** Update this plan and AGENTS. Extend the existing local/CI gate.
   Reject new nested definitions, forbidden import directions and architectural
   cycles. Exercise positive and negative cases. Characterize existing code
   separately from new violations. On one inspection run trace the routes from
   entry to filtering and rendering (internal module transitions, forwarding
   calls and distinct target modules per function). Label unresolved or
   unexercised dispatch. Establish measurements before setting call-depth limits.
2. **Data classes and processing.** Read a channel from TSV and HDF5; filter
   and compute spectra through its API. Verify axes, units, and retained raw data.
3. **Inspection and style (phase B, complete).** Channel-owned waveforms and
   spectra, selective processing, prepared DDS input, picks and images are
   covered by the inspection checks below.
4. **Physical measurement chain.** Review 4A–4D below separately.
5. **Calibration.** Publish the instrument product after checking reserved
   packets and applicability. Preserve standalone extraction.
6. **Experimental dataset.** Reuse preselection and verify the autonomous
   dataset against in-memory inputs, including absent stress.
7. **Global search.** Score one band on the first chosen acquisition.
   Reconstruct and publish the absolute minimum over evaluated candidates.
8. **Local inversion and restart.** Rebuild the physical seed on the local
   discretization, then advance sequentially from accepted solutions.
   Verify gradients, rejection, interruption and restart.
9. **Analysis and uncertainty.** Link saved results to mechanics, quantify
   uncertainty and resolution, and preserve timestamp conventions.
10. **Validation and distribution.** Put controlled studies outside the library,
    relocate shared example data, verify installed use, retire superseded paths.

Retire `execution` and `workflows` incrementally. Move calculations and
invariants to their domain owners, serialization to data I/O and the
scientific sequence to root scripts. Remove each obsolete path and its
allowances at the last caller, including the combined DDS driver in 7–8.
Each implementation commit migrates callers and updates the relevant
English guide. The coupled numerical block forward, measured residual
correction, full transfer to DDS and its consistent derivative are open
scientific work. They are separate from equivalence of the migration.

### Physical measurement chain (intervention 4)

Review 4A, 4B.1, 4B.2, 4C and 4D as separate commits.
The same physical description supports analytical and numerical predictions,
calibration experiments and DDS inversions. Define it independently of grids,
optimizers and rendering. Preserve behavior at fixed inputs throughout the
rewrite. Future studies and changes of scientific defaults require separate
comparisons.

#### 4A. Physical media, geometry and DDS assembly

Limit 4A to four immutable scientific classes. `HomogeneousMedium`,
`GougeLayer` and `DDS` inherit from `Medium`. The base owns physical
length and ordered regions in cm, shared material validation and reusable
constitutive calculations on explicit inputs. Only material-bearing
constituents expose local velocity, modulus, impedance and dynamic
viscosity. DDS has no unique effective material independent of the
transition representation. It composes three homogeneous solids and two
gouge layers and owns all DDS-specific operations.

Keep geometry, dimensions, toothed faces, tooth height and bonding datum
on `HomogeneousMedium`. No geometry or contact-surface class is needed.
Transverse dimensions may be absent until a solution requires them.
Defer half-cylinder geometry for aluminium laser vibrometry, spatial
wavefield mapping, independent Tx/Rx identification, oblique incidence
and different polarizations.

Construct geometry-only gouge layers before material identification.
`GougeLayer.with_properties` accepts `normalized_position` together with
scalar or profile properties. Preserve omitted values, validate the
resulting coordinates and shapes and prevent mutation through shared
arrays. Use `DDS.with_gouges` for material replacements at fixed geometry.
Use `DDS.with_gouge_thicknesses` for geometric evolution under 4B's
transport rules. Require an explicit transport decision for changed
profile-bearing layers. All replacements preserve the previous model.
Use `core_travel_time_us` for solid core contributions excluding transitions.

Resolve physical lengths and boundaries independently of `Grid1D`.
The selection adapter supplies measured gaps to `geometry.layer_dimensions`.
For catalog assemblies this projects DDS dimensions without a new dependency
cycle. Grid1D partitions ordered regions and MaterialModel1D samples fields.
Move record selection to the external driver in intervention 6.

- Order from Tx to Rx is `side1, gouge1, central, gouge2, side2`. Each
  solid is a homogeneous medium with its own geometry, material and toothed
  contact faces. The central block has two such faces. JSON metadata must
  declare full dimensions, face references, coordinate origin, positive
  direction and units separately from the acoustic path.
- At normal incidence the 1D path runs between PZT bonding surfaces.
  Each lateral `bonding_to_tips_cm` runs from the bond to the tooth tips.
  A rectangular prism approximates this acoustic volume. Full mechanical
  envelope dimensions do not describe the substantial rear recesses
  and other cavities. The approximation cannot resolve scattering,
  lateral modes or load variations caused by these features. Sum both
  lateral acoustic lengths, full central thickness and both gouge gaps. Tooth
  heights are already included in the solids. Subtract them once per
  toothed face to obtain the homogeneous cores. Rear recesses for PZT,
  spring-loaded pin and circuit board lie outside this path and contain
  no gouge. The explicit stack extends the path only through the PZTs.
- Define each free layer's thickness provisionally as the mean distance
  between opposing tooth tips. Check this datum against the specimen
  geometry and mechanical measurements. Compare the nine mechanical
  regions, core and full travel times and predicted windows with the
  existing assembly, including unequal lateral blocks.

**4A implementation and migration.** `modeling/medium.py` and `modeling/dds.py`
implement the physical contract. See `docs/experiment_control.md` for the
executable example and field migration. The three DDS controls select
`configs/modeling/blocks.json` version 1. `BlockMetadataHandler.open`
reads units, local axes, sensor and mounting identities. Catalog lookup
supplies independent metadata to `HomogeneousMedium.from_metadata`.
Lateral +z points from bond to tips. Reverse side2 in DDS. Retain the
legacy control order side1, side2, central only when decoding old controls.
Record catalog SHA-256, placement and selected mounts separately from
the control digest. Regenerate incompatible preselections and restarts.
Active lateral block, sensor and mount IDs use MDS_side1 and MDS_side2.
Check provenance entries against the original keys and source digests.
Preserve the S10938 archive, its path mappings and checksums. Historical
reference replay may read original bench files. Equivalence of the Q80
steel template to external on_bench_STF2 remains unverified.

- Per-block transducers have independent IDs and measured bonding records.
  Catalog labels are local. Only P inherits the former PZT speeds. S is
  PIC255 with unknown speeds. Use effective surface for S pending measurements.
  No PLA remains in active inputs, layers, velocity bounds or plots.
  Confirmed sizes in mm are P 5 × 7 × 0.5 and S 5 × 5 × 0.25. The four
  SI instrumentation profiles use the S dimensions. Their constants
  belong to those model hypotheses. Neither they nor the P speeds
  establish measured S constants on the MDS mounts.
- All eleven dds.json revisions on the ancestry of f8d95c3 and both
  gain-scan controls at that base select effective_surface. This is
  configuration evidence only. Actual campaigns require saved settings.
  At the FD boundary preserve unknown solid nu separately from explicit
  zero and reject nonzero nu. Variable-density explicit DDS stacks use
  matching PZT rho from the catalog. Unknown rho blocks that operation.
  No explicit layers participate in effective_surface.
- Keep the FD and saved-state field projection in `modeling.geometry`
  through 4B and inversion migrations 7–8. The workflows adapter resolves
  experiment roles until its driver migration. Retain legacy reference
  inputs for archived validation. Preserving historical elastic block
  behavior does not imply a measured zero viscosity.
- Compared against `f8d95c3` with exact array equality on 95 outputs.
  Use default 002_runin_S, record 10938, each thickness below, S speeds
  0.11/0.14/0.17 cm/µs in both gaps, nu 0.0002, rho 1.9, PPW 4, velocity
  limits 0.1–0.32, maximum damping 0.0005, normalized 18 < t < 28 µs
  clipped at 24.96 µs. Compared trace, dimensions, event windows, times,
  grids, fields, sources, predictions and objectives. At 0.14 the respective
  objectives for rgt_lt_mm and lt_ec_mm were 0.5629232 and 0.7336574.
  A synthetic effective-surface joint step (test_effective_surface_modeler
  assembly 0.38, sine at 1 MHz, 0.02 µs sampling, 3–6 µs window, PPW 12,
  2 MHz, unnormalized, dc 0.001, da 0.00001) reduced J from 1.831432 to
  1.829400 identically. No full experimental inversion was repeated.
- Explicit endpoint exception. For 0.5 cm steel at 0.5 cm/µs and two
  0.05 cm PZTs at 0.425 cm/µs the synthetic P reference agreed for free
  and legacy_fixed ends. A deliberately synthetic endpoint probe used
  1/16 cm (0.0625 cm) per PZT so the total 0.625 cm was exactly
  representable in binary. No sensor has that thickness. The endpoint changed
  from zero-width PLA (0.27) to PZT (0.425). Relative waveform L2 changes
  were 49.38% and 66.63% respectively. Using S thickness 0.025 cm and
  synthetic speed 0.19 cm/µs gave 35.78% and 45.97% respectively, again
  with only the final speed changed from 0.27. Free steel agreed throughout.
  These synthetic results compare against f8d95c3. They do not measure
  experimental errors. A separate FD defect copied the penultimate node
  over the receiver when only one PZT node was resolved. The final node
  now retains its own velocity and density in both material handlers.
  Reproduce with reference objective test calibration, 8 PPW, 2 MHz,
  0.025 µs sampling over [0,7), sin(14t) exp(−4t) on [0,0.7) shifted
  by 1 µs. Removing unused backing can also raise the minimum speed.
  The separate full S PZT numerical reference passed 5243 frequency bins.
  These checks establish software behavior only.
- Quality review (root scripts and library). Physical Python lines
  45,575 → 45,972. Functions over an individual limit 117 → 106.
  Among changed or removed definitions versus changed or added ones,
  maxima went from 287 lines, C901 23 and depth 4 to 80, 9 and 3.
  Responsibility cycle edges stayed at 130 and forbidden imports at 25.
  The gate found no increases. The earlier ordinary suite passed 600
  tests with two PCA plotting warnings. The final targeted run passed
  149 tests including 21 physical media cases. Independent pre-commit
  verification passed all 616 tests. The 95 comparisons
  remained exact. Sphinx and diff checks passed.

**Materials.** Allow scalars and spatial profiles. In DDS units, density
`rho` is in g/cm³, wave speed `c` in cm/µs and kinematic viscosity `nu`
in cm²/µs. Convert to SI at the PZT boundary using factors 1000, 10000 and
100 respectively, lengths in cm by 0.01 and times in µs by 1e-6. Check
round trips and preserve both physical and constitutive inversion
coordinates. In SI derive modulus `M = rho * c**2` (Pa), dynamic
viscosity `eta = rho * nu` (Pa s) and specific acoustic impedance
`Z = rho * c` (Pa s/m). Label the shear modulus G in figures and text.
For Kelvin–Voigt material the loss tangent is
`tan(delta) = omega * nu / c**2` with `omega = 2*pi*f`. Future conversions
to frequency-dependent Q, inverse Q or attenuation must state frequency
and definition before equating any of these measures.

**Toothed contacts.** The solid faces own tooth geometry. DDS describes
the material in the spaces between teeth separately from freely deforming
gouge between opposing tips. The experimental interpretation is
“Uncomminuted gouge material trapped between the teeth.” Microstructural
observations support this interpretation locally. Sliding of the central
block can carry material into and out of these regions. Assess how much
space and time post-experimental microscopy actually samples.

Every physical DDS includes teeth. Numerical solvers own the following
effective representations independently of the material hypothesis.

| Representation | Numerical meaning and limits |
|---|---|
| `homogenized` | Uniform metal–gouge transition with volume fractions from actual geometry. Density may use volume averaging. Justify and validate modulus and dissipation laws separately. Do not average velocities arithmetically. |
| `ramp` | Depth-dependent effective properties from tooth geometry. Preserve the existing oriented linear interpolation of squared speed followed by a square root, linear density and kinematic viscosity ramps, endpoint choices and single-node rules in `assign_groove_*`. With variable density this need not interpolate modulus linearly. |
| `transfer_matrix` | Equivalent response from propagation through the two-dimensional toothed geometry. Validate the generator and its reduction separately. |

Allow initialization from adjacent gouge, retention of onset-of-shear
properties or independently prescribed confined material. Only inversion
configuration may request independent estimation of effective transition
properties. Preserve local inversion updates within
the four transition regions in `inversion/medium_properties.py`. Include
dependence on adjacent inverted parameters in derivatives whenever the
transition law links them. Report effective and intrinsic properties
separately throughout inversion and analysis. No subtraction of metal
velocity is justified without a validated homogenization law.

#### 4B.1. Spatial and temporal discretization and material assignment

**Three independent discretizations.** Physical profiles describe measured
or prescribed properties at their own coordinates. The propagation grid
resolves the shortest wavelength, interfaces and numerical error budget.
The inverse problem may estimate fewer parameters on another spatial
basis. Refine the propagation grid independently of the inverse resolution.
Keep the propagation grid fixed during material trials when appropriate.

- `modeling/grid.py` owns the closed spatial axis, region memberships and
  the observation-aligned Kelvin–Voigt clock. See the executable examples
  and units in `docs/experiment_control.md`. A prescribed dx bounds the
  realized spacing from above. Physical lengths stay unchanged.
- `modeling/materials.py` replaces VelocityModel1DBase and both subclasses
  with MaterialModel1D. Sample prescribed profiles linearly at local
  physical positions within their support. Scalar properties remain
  uniform. Independently assigned nodal transition fields are allowed.
  This sampling step implies no transport law between acquisitions.
- The modeler uses the physical DDS for unsnapped catalog assemblies
  with scalar material inputs. Existing numerical records, snapped or
  already nodal models and diagnostic transfer-matrix partitions use
  the same partition and material kernels through the remaining
  `geometry.build_material_model` decoder. The homogeneous reference uses
  the common block assignment with normalized density. Multimodal traces
  still come from the transfer matrices. Their nodal ramps are diagnostic.
- Migrated the local material renderer and the two time-bound reports.
  Read the old checkpoint clock key max_alpha as maximum_nu only at
  the persistence boundary. No optimizer or grid evolution changes.
- Verification against `95d21a3` repeats the 95 comparisons in 4A.
  A second comparison covers 730 arrays including memberships,
  c, rho, nu and axes. Use both embeddings, scalar and nodal gouge
  fields, lateral teeth 0.05/0.08 cm, 8 to 640 intervals, PPW
  4/8/12/16/64 and maximum nu 0/0.00005/0.0002. Tests cover prescription,
  rejected domains, isolated trial fields, single-node transitions,
  endpoints and checkpoint decoding. Sixteen further outputs cover the
  0.025 cm S sensor with synthetic velocity and the synthetic 0.0625 cm
  endpoint probe. Of 841 outputs, 827 match exactly. The 14 changed arrays
  contain 18 intentional corrections to speed and kinematic viscosity at
  single-node exits (groove_cb1 and groove_sb2). Use the last sampled
  gouge node there, preserving the starting density. The historical code
  used the first sample in both directions. All forward and local inversion
  comparisons in this set remain exact. This does not validate resolution.
- Both clocks reject observations off the simulation ticks (tolerance
  1e-8 ticks), preventing automatic truncation of the final observation.
  If the original automatic estimate fails, retry using the mean interval
  over the full duration and require a constant integer stride. At 12,000
  observations spaced by 0.01 µs, origins 0 and -5 µs retain their original
  axes. Origins 18 and 100 µs recover a stable step of 0.00125 µs for
  dx = 0.003 cm, maximum speed 0.32 cm/µs and maximum nu 0.0005 cm²/µs.
  All 37 focused cases passed. The gate found no new or increased findings.
  The remaining geometry module spans 651 lines (previously 1,444) and
  retains the legacy consumers described below.

#### 4B.2. Grid evolution, material transfer and remaining consumers

**4B.2a candidate on `d561f52`.** For the measured thickness of one layer,
use `h1 = h2 = h_measured` in cm. Independent thickness changes are a
numerical capability for future studies, not two measured time series.

```python
next_medium = medium.with_gouge_thicknesses(h, h)
next_modeler = modeler.with_medium(next_medium, transfer="central_boundary")
```

Omit the keyword for the new API default `"affine"`. The operational
inversion keeps its initialization pending a separate scientific review.
See `docs/experiment_control.md` for direct use and current limitations.

**Coordinates and adaptation.** Fix z to the transmitting lateral block.
For rigid blocks, Tx and its teeth stay fixed. The central block and its
teeth move by dh1, Rx and its teeth by dh1 + dh2. Boundaries follow the
solid surfaces. Under affine deformation at local material coordinate xi
in [0, 1], z1_new = z1_old + xi * dh1 and
z2_new = z2_old + dh1 + xi * dh2. These are physical positions. Propagation
nodes remain on a separate lattice anchored at Tx.

- `grid.adapt(next_medium)` derives both layer spans independently from
  absolute physical thicknesses. Retain dx if resolution and stability
  permit. Check each layer against its realized span on every update,
  including sub-grid changes and opposing changes at fixed total length.
  Preserve the measured and physical values even when node counts stay
  fixed. Never round increments cumulatively or write snapping back to DDS.
  Preserve solid and tooth partitions by local index and rebuild memberships,
  coordinates and endpoints. Require explicit rediscretization if dx fails.
- Apply the 0.51 dx deadband per layer. Preserve the initial subcell
  offset of rigid interfaces. Subtract this offset in grid units before
  rounding the target count to nearest-even (minimum one).
  Distinguish intervals from owned samples, including shared legacy nodes.
  The historical total-length guard and counts based on owned samples
  can disagree with this rule. Report those cases separately against
  d561f52, especially compensated changes and rounding ties.
- `accepted_model.transfer_to(next_grid, method="affine")` initializes
  c, rho and nu by piecewise linear interpolation within each gouge for
  contraction or growth. Use local normalized positions on each realized
  layer, accounting for node ownership. Hold
  the nearest sampled value outside sampled support within the layer,
  extend a singleton as constant and reject missing source samples.
  Copy unchanged partitions exactly. Preserve independently inverted
  transitions, solids and PZT values without fitting new ramps. Resolve
  shared nodes by existing field ownership. Sampling a prescribed physical
  profile in 4B.1 still requires coverage of its evaluation points.
- `"central_boundary"` restricts the old nodal fields by removing the
  rightmost nodes of gouge 1 and leftmost nodes of gouge 2. Compare with
  the historical contraction on identical partitions, including Tx/Rx.
  Reject requested node insertion under this policy pending an explicit
  extension law. The default supports mixed growth and contraction.
- Neither initialization predicts deformation or conserves mass by
  construction. Density interpolation imposes no constitutive law.
  Approximately uniform compaction may be plausible during normal loading.
  After microstructure develops, compaction or dilation may concentrate
  in shear bands or principal slip zones, possibly across multiple active
  bands. Affine transfer can distort their widths and repeated interpolation
  can smooth them. Future heterogeneous maps may draw on microscopy and
  constitutive models such as CNS. Do not implement them here.

**Coordinated replacement.** In 4B.2 limit `UltrasonicModeler.with_medium`
to a prepared numerical DDS chain. Prepare a candidate grid, fields and
Source and Receiver operators, preserving support relative to each block,
weights and time functions. Validate boundaries, dimensions, clock and
stability. Invalidate obsolete wavefields, predictions and derived caches.
Require origin identity or matching geometry, placement, embedding, dx,
axis and partition. Release temporary maps after use. Retain no parent
chain. Inversion prepares compatible masks and bounds and owns optimizer
state. Publish only after all checks pass. Preserve the accepted state
on failure. Full physical composition, solver selection and analytical
parity remain in 4D after the 4C instrument work.

**Review boundaries.** Preserve the public inversion contracts.
The five callers below span 1,887 lines at d561f52. Rewritten functions
must meet the gate even when only their geometry handling changes.
Keep optimizer arithmetic, order, stopping and rollback unchanged.

1. **4B.2a implemented.** Grid1D checks the
   originating generation and partition digest. The material and spatial
   operators use that grid directly. The replacement carries no previous
   model, wavefield or optimization state. Exclude private grid data from
   the existing checkpoint payload. No operational migration in this step.
2. **4B.2b, instrumental cleanup.** Retire the unused joint instrument
   and STF-only inversions, their modeler entry points, dedicated plot
   and calibration grid contraction. The latter suppressed failures and
   omitted density. No calibration replacement is part of 4B. Retain the
   operational forward, adjoints, spatial operators and wavelet extraction.
   Material transfer and reuse are closed in the 4B.2b.4 card below.
3. **4B.2c completed in `212a1c7`.** Make DDS the sole source of physical dimensions,
   regions, interfaces and derived lengths. Verify consistent travel
   times, grids and operator placement for the same specimen. Grid1D
   owns numerical realization. Apply the individual structural metrics
   established at `494c3ed` to existing callers. Rewrite a caller only
   when a deliberate change requires it and record its contract,
   equivalence evidence and affected metrics. Do not rewrite an existing
   out-of-limit caller automatically. Defer replacement of
   `rebuild_saved_model` and permanent restart formats to the consumers
   in 7–8.

**Reconstruction and transfer.** Check the exact physical region sequence
and lengths against the DDS used for this generation. Verify the prepared
numerical partition and its origin token independently, including lattice
offsets. Never compare the quantized boundaries directly to the new
physical boundaries. Geometry-only updates require identical prescribed
rho, c_s, c_p, nu and normalized profile coordinates in both layers.
Accepted nodal fields, including inverted transitions, can differ from
these prescriptions. To replace a prescription, rebuild with
`MaterialModel1D.from_medium` on a physically compatible partition.
The replacement owns a separately bound grid. Continue from its grid.
Keep the accepted model, its medium and operators unchanged.

**4B.2a verification.** The 40 focused cases include both embeddings,
opposing and same-direction changes, rigid and inverted transition
values, missing samples, stale grids and failed replacement. All 841
unchanged reference outputs matched d561f52 exactly (95 geometry,
forward and inversion results, 730 grid and field arrays and 16 PZT
endpoint outputs). These checks do not establish
scientific equivalence of the two inversion initializations.

- From 512 intervals at record 10938, the trial pairs (0.06, 0.06),
  (0.09, 0.09), (0.06, 0.09812934) and (0.0791, 0.0791) cm give
  508, 514, 512 and 512 intervals respectively without explicit PZT.
  In both embeddings, rebuilding uniform S properties exactly reproduced
  transferred c, rho and nu. Reject even a one-ULP thickness discrepancy.
  Also verified four successive adaptations with 0.05 cm P transducers,
  unit density and endpoint speeds of 0.425 cm/µs.
- With the synthetic blocks in `tests/test_grid_adaptation.py`, dx = 1/64
  cm, initial spans 8/8, restriction to 6/4 gives identical disjoint
  memberships and fields (315 nodes). Closed legacy ownership gives 315
  nodes versus 313 historically because two shared endpoints survive.
  At 10/6 both axes have 321 nodes but the old total-length test leaves
  the gaps at 8/8. At 9/9 the new grid grows to 323 versus 321.
  From 6 and 7, a request of 6.5 dx preserves each prior span. The
  overlap [6.49, 6.51] dx is numerical hysteresis.
- Independent synthetic check on the same specimen with dx = 1/512 cm.
  Initialize gap 1 with c = 0.16 - 0.06 exp(-0.5 ((xi - 0.375)/0.035)^2)
  cm/µs. Cycle 64 → 49 → 64 disjoint nodes 100 times, keeping gap 2
  fixed. At each return the span is 1.25 mm. Contrast drops from 0.0600
  to 0.01727 cm/µs. Linearly interpolated half-contrast width increases
  from 0.1035 to 0.2546 mm. Sampled minimum moves from 0.46875 to
  0.48828 mm. Relative L2 error against the initial velocity is 6.43%.
  A constant field and the 64 → 63.6 → 64 dx subcell control remain
  exact. With 48 instead of 49, the minimum stays aligned and contrast
  remains 0.0600 despite 1.15% relative L2 error. This measures repeated
  interpolation, independent of inversion and physical evolution.
  Repeated resampling alone can mimic band broadening, contrast loss
  and migration. Check sensitivity to grid alignment before interpreting
  localization or PCA modes. In future, retain inversion parameters on
  an independent normalized layer grid and project them directly to each
  propagation grid using the parameter maps in intervention 8. This would
  avoid repeatedly resampling already interpolated fields. Test against
  the cycle controls before adoption. No such mapping is implemented here.
- 5,000 replacements on the test modeler, both layers cycling through
  0.125 cm and ± one dx. Weak references confirmed release of each old
  grid. Live traced bytes were 48,006 at 1,000 and 48,661 at 5,000.
  Process RSS was 180,192 and 180,384 KiB respectively. This is a
  bounded-run observation. Review UltrasonicModeler above 800 lines
  for coordination only. Keep full physical composition in 4D.
- Prepared the effective-surface S model for record 10938 at c = 0.14
  cm/µs and PPW 4. Trial pairs (0.06, 0.06), (0.09, 0.09) and
  (0.06, 0.10) cm produced 1,525, 1,541 and 1,535 nodes respectively.
  These are synthetic updates of a measured starting geometry.
- The ordinary suite passed 693 tests with two existing PCA warnings.
  Sphinx and the quality gate passed. Application lines increased by
  282. The largest changed function spans 71 lines. Maximum C901 is 9
  and maximum control depth is 3. Cycle edges and forbidden directions
  remained at 129 and 24. UltrasonicModeler grew from 774 to 833 lines
  (nine public members), provisionally accepted pending 4D redistribution.
- For 4B.2b compare policies on identical inputs and grids using predicted
  traces, objective histories and recovered profiles. Verify masks, bounds,
  rollback, density and independent optimizer state before rollout.

**4B.2c geometry cleanup.**

- Replaced `build_material_model`, `model_grid_length` and the modeler's
  coordinate and membership setters. DDS composes catalog solids with
  measured gaps. The five saved dimensions describe a projection or a
  prescribed numerical state for snapped grids and nodal profiles.
  Compact inputs without catalog metadata retain their numerical lengths.
  The homogeneous block path uses the block key consistently.
- Solid timing shares the historical summation order before and after
  gap assignment. Acoustic timing retains four separate ramp contributions
  and the constant-time kernel. Against `57e9802`, asymmetric P/S cases
  with unequal gaps in both embeddings preserved times, operator positions,
  grid, sampled fields and wavefields. The selection regression checks
  stale projections. Adaptation tests cover hysteresis and rejection.
- The ordinary suite exposed a compact restart without catalog metadata.
  Rechecked material search and ordinary preflight after restoring numerical
  domain validation for this input. No individual metric allowance grew.
  Review the 845-line UltrasonicModeler, including the block sampling path.
  This checks software equivalence only. Persistent reconstruction remains
  in 7–8.
- Validate interface convergence before changing legacy inclusive
  overlaps or disjoint effective intervals. Check grid phase, exact
  coordinates, adjacent floating-point values, both endpoints, zero
  and one-node layers, ramp sampling, density, damping and face flux.
  Test reflection, transmission, timing, amplitudes and adjoint consistency
  with refinement and both boundary conditions. Endpoint assignment
  alone does not establish adequate resolution.
- `data_io.adaptive_results._gouge_profiles` copies speed and damping
  using only `idx_dict["gouge_1"]` and `idx_dict["gouge_2"]`, with scalar
  thickness and normalized coordinate `eta` (distinct from viscosity).
  Effective-surface intervals are disjoint, with the final endpoint
  included. Legacy closed intervals can share boundary nodes with grooves.
  Verify both conventions when comparing extracted interiors.
- In 7–8 compare initialization from an accepted seed, reuse without a new
  solve (`execution.reuse`), exact checkpoint restoration of state and
  operators, and transfer onto a different grid separately. Check physical
  coordinate interpolation and domain rejection in `workflows.continuation`
  against saved profiles. Interpolated continuation cannot certify exact
  restart.

#### 4C. Source, receiver and instrumental responses

**4C physical catalogs, committed in `52cbef5`.** Keep the three sibling files
in `configs/modeling/` together. `BlockMetadataHandler.open` resolves block
and transducer materials from `materials.json`, plate models and individual
mounts from `blocks.json` v2 and removable contacts from `instruments.json`.
The digest covers all three files. Roles are assigned per experiment.
Use explicit sensor IDs for the opposing P or S pair on the reference block.
The scalar reference projection requires a common model for each pair.

Keep DDS and reference steel velocities distinct. The DDS example remains
a hashed historical source. PIC255 shear constants follow the SI reference
relations. The signed coupling requires orientation. Electrode thickness,
bond measurements, terminal voltage and individual axes remain unknown.
The historical Q80 magnitude fit at 100 ns has no validated phase.
Its fitted circuit, bond and gain parameters stay in the model profile.
All 742 ordinary tests passed, including frozen analytical responses
(two PCA warnings). Original block geometry, material values and DDS
sensor fields match `212a1c7`. This checks numerical reproduction only.
The quality gate still reports the two long comments in calibrated_source.py
and the 401-line workflows/dds.py already present at that revision.

**4C–4D candidate based on `52cbef5`.** The experimental block is a
`HomogeneousMedium`. Resolved mounts, material provenance and geometry
stay on the component. `DDS.select_transducers` returns the acquisition
with a matched pair, leaving preliminary geometry independent of selection.
`Calibration` owns the steel specimen and selected Source and Receiver.
The modeler receives the experiment by composition. Effective FD cases
retain their existing call convention.

The application API needs no test fixture. The validation command
`poetry run validate-reference pzt-block` keeps the independent SI replay
as its default. To reproduce the two modeler solutions and the optional
observed trace comparison from the repository root, run

```bash
tsv=../experiments_on_bench/STF_pfake500_s250_multichannel/uw_data/data_tsv_files/only_s/s_70V_100nm.bscan.tsv
poetry run validate-reference pzt-block \
  --config configs/reference_validation/pzt_block_s.json \
  --output /tmp/pzt-s --propagation --plot --observed "$tsv" --record 0
```

Omit `--observed` and `--record` for propagation alone. Reference checks
read the archived mobility and receiver samples after the solve. Use
`--no-compare` for a fixture-free calculation. The comparison writes
`comparison.json` and the selected observed and simulated traces to
`s-calibration.npz` when a TSV is supplied. `visualization.pzt` renders
the reference, propagation and direct-record figures from explicit arrays.
The general calibration script and interpretation of the apparent delay
remain in intervention 5.

Each port accepts the shared device
index as a keyword argument, outside the installed sensor metadata.
Mistras supports both roles. Generator and acquisition-only devices are
restricted to their respective roles. The fit represents lumped wiring.

```python
experiment = Calibration(steel, source, receiver)
# config and profile are the decoded pzt_block_s and reference_Q80 inputs.
settings = dict(fft=config["fft"], quadrature=config["quadrature"],
                clock=config["clock"], profile=profile, uniform_full_area=True,
                common_tangent=True, command_is_thevenin=True, analysis_filter=True)
modeler = UltrasonicModeler(experiment, analytical=settings)
synthetic = modeler.forward_simulation(
    method="analytical", propagation="finite_aperture", simulation_time=clock
)
```

On each solve, use the actual slab dimensions, density and speeds, plate
dimensions, PIC255 density, permittivity, d15 and k15 and adhesive data.
Derive the shear constants and series resonance again. These take precedence
over frozen profile copies. Only the sign of e15 comes from the profile.
Layer and circuit hypotheses include gold, glue stiffness and thickness,
losses and fitted electrical elements. Incompatible measured thicknesses
are rejected. This model assumes matched, aligned 25 mm² contacts.
The replay uses the common notch direction, negative
signed e15 and outer minus bonded electrode voltage. Identifying the
nominal command with Thévenin voltage is a model assumption. Terminal
voltage remains load dependent and unmeasured.

`Pulse` lives in `instrumentation.pulses`. Individual `compute_response`
methods take s in 1/s and the SI model properties. The condensed mount
kernel returns the force or sensitivity factor and impedance. With
s = σ + 2πif, two-port mobility Y in (m/s)/N and contact-average velocities,
the instrument voltage ratio is

    H = H_T H_R Y_RT / ((1 + Z_T Y_TT)(1 + Z_R Y_RR) - Z_T Z_R Y_TR Y_RT)

The inverse uses irfft divided by dt in seconds, removes numerical padding
and compensates Laplace damping. The handler contains one trace in volts
and the requested µs axis. The fitted gain 44.518868945726965 is external.
For 100 ns the recalculated finite-aperture matrix agrees with the archived
5,243-bin mobility to 1.25e-13 relative L2. The 371 receiver samples agree
to 8.04e-14 relative L2 before gain.
Changing length, modulus, density and permittivity scales by factors
1.3, 0.7, 1.5 and 2.1 and using 17 V as voltage scale changed the four
individual responses by at most 2.41e-14 relative L2. This tests software
equivalence only. The exploratory phase has no experimental validation.

The effective path retains independent STF samples, spatial transfer and
fixed calibrated gain. UWFrame validates persisted source identity.
Source and Receiver own their numerical placement. The modeler exposes
`source` and `receiver`. Existing checkpoint field names remain stable.
Cable identifiers are unknown. Individual fit parameters remain in the
calculation profile. Review the 846-line UltrasonicModeler and
the 34 direct public members of UltrasonicDataHandler explicitly.
The modeler selects the solution. Instrumentation owns the Laplace
contour and loaded voltage ratio. The data handler builds the simulated
trace with the receiver voltage metadata defined in the data schema.

The ordinary suite passed 751 tests with two PCA plotting warnings.
NPZ preselection reload restores the calibrated UWFrame before reuse.
The quality gate still reports two E501 comments in calibrated_source.py
and 401 lines in workflows/dds.py. All three diagnostics match 52cbef5.
No baseline was raised.

**Remaining instrumental work.** Separate the commanded pulse (currently nominal −70 V with a 100 ns
plateau), voltage actually applied, electromechanical Tx response and
emitted mechanical drive. Allow future record-dependent settings and
arbitrary TiePie voltage waveforms. Support surface traction and distributed
body force with explicit area or volume normalization. Rx converts bond
surface velocity or displacement in 1D into voltage. Declare Fourier sign,
normalization, axes and response units (V per m/s or V per m). Defer
general spatial sensitivity and directional response to multiple dimensions.

Distinguish explicitly modeled transducers, condensed responses with
mechanical loads, and a simplified effective source. Condensation can
exclude PZT and bond layers from the propagation mesh. In a frequency
domain convention with positive drive into the medium and reaction
opposing local port velocity, the equivalent forces satisfy

    F_T = H_T * V_in - Z_T * v_T
    F_R = -Z_R * v_R

Map each local orientation to the solver axis. Document the voltage
reference, drive response (N/V), mechanical impedances (N s/m), velocities
(m/s), forces (N) and area for conversion to traction (Pa) against the
implemented signs. Check both reactions against `instrumentation/coupled.py`.
Precompute excitation and drive only where justified. Total force can
depend on the medium response at both mounts.

#### 4D. UltrasonicModeler composition and analytical/numerical solvers

The modeler accepts Calibration for analytical S transmission and DDS
for effective numerical propagation. Dynamic FD loading, analytical DDS,
longitudinal PZT models and experimental identification remain pending.

**S propagation comparison.** `instrumentation.mobility.slab_mobility`
uses external tangential forces A μ (−u′(0), u′(L)) and velocities s u.
For q = s L / cS, the even and odd eigenvalues are coth(q/2) and
tanh(q/2) divided by ρ cS A. Here A is the plate area used as the
uniform 1D section. The rigid translation pole is retained. The vector
calculation projects the laterally infinite slab over the square aperture
and divides the dimensionless mobility by the reference mechanical
impedance. Both solve on σ = 60,000/s, without changing either port.

Full slab including echoes, finite divided by plane, evaluated at the
specified frequencies rather than rounded FFT bins. Phases use the
principal argument of the ratio. Nonfinite bins and amplitudes at or
below 1e-8 of each series maximum are excluded.

| MHz | Y_RT modulus ratio | Phase (°) | H modulus ratio | Phase (°) |
|---:|---:|---:|---:|---:|
| 3.5 | 0.53237 | +60.932 | 0.52142 | +61.715 |
| 4.3 | 0.54276 | +46.309 | 0.55349 | +47.074 |
| 5.2 | 0.70416 | +44.158 | 0.70207 | +44.874 |

The rectangular direct window (15–18.7 µs, 10 ns spacing) gives absolute
peaks 0.492984 and 0.221218 V (plane, finite) and relative L2 difference
0.854586 against plane. No alignment, scaling or timing inference from
maxima. Both direct FFT peaks fall at 4.31267 MHz. From 3.5 to 5.2 MHz
the relative complex and magnitude differences are 0.786461 and 0.437951.

Quadrature checks at the three probes use (Δk, kmax in m⁻¹, angular order).
At (5, 60000, 192), halving Δk changes Y_RT by 1.05e-5 relative L2,
down from 4.13e-5 for 10 to 5. Raising kmax to 90000 changes the full
matrix by 1.36e-4, mainly diagonal terms. Increasing angular order to
288 changes it by 1.1e-15 or less. Against (1.25, 120000, 384), standard
errors are 1.84e-4 for Y, 1.32e-5 for Y_RT and 2.79e-5 for H.
These are refinement differences at three frequencies only.
Observed wall times for the two 5,243-bin solves with one OpenBLAS thread
were 0.0074 and 17.98 s before plotting, excluding the three extra probes.
Concurrent verification increased these to 0.0082 and 30.56 s.
Timing is machine dependent.

**Measured S comparison.** `s_calibration_data` resolves the installed
pair and verifies the ch1 input digest, offset (0.11 µs) and sample times.
Filter all 100 records at 0.1–6 MHz (Butterworth order 4, forward and
backward) before selecting the inclusive direct window. Use record 0
throughout. `pzt_comparison` removes the mean for the observed comparison
spectra only, applies Tukey α = 0.1, then takes a 2048-point rFFT.
Normalize each trace by its absolute maximum and each modulus by its
own maximum. For plane and finite respectively, relative waveform
errors are 1.17937 and 1.74780. Magnitude errors over 0–12 MHz are
0.49244 and 0.14190. Wrapped model minus measured RMS phase differences
are 76.08° and 127.37° over 3.5–5.2 MHz, weighted by the modulus product
where both normalized magnitudes reach 0.1. Preserve raw and filtered
counts separately from synthetic volts. The additional
`s-calibration-assumed_adc_conversion.png` applies prescribed gain
44.518868945726965 to the models and divides by the assumed ADC scale
70/2048 V per count. Neither the ADC scale nor the phase is calibrated.

Compare analytical and numerical predictions for compatible
geometries and loads. Keep `Grid1D` and `SimulationTime` numerical. Allow
prescribed resolution or derive it from bandwidth, points per wavelength
and stability constraints. Keep grids stable across inversion trials
where appropriate and isolate trial state from the accepted model.
Declare supported free, fixed, absorbing and instrumental load boundaries.

Compare time axes, electrical excitation, applied mechanical source,
displacement, velocity, predicted receiver voltage and optional wavefields
where available. Verify the homogeneous block and DDS forward paths,
units, timing and amplitudes at unchanged inputs. Move the remaining
figure export request to the external caller, preserving distances when
output is disabled. Review the concrete STF annotation in
`forward_simulation` against the approved source inputs. Keep rendering
outside the modeler.

### Governance update for the inspection review

The rule change uses committed tree `d780cf6` alone. Its measurements
supersede the historical counts below. Inspection changes are measured
separately against `8ed0e9a`. Apply the following decisions to the numbered **rewrite
interventions** above. Scientific sequences stay in the external scripts.
Configuration owns validated parameters, paths and derived requirements.
No generic replacement package may absorb those sequences.

Mirror data and graphics modules by entity when separating classes, e.g.
`data_io/ultrasonic.py` and `visualization/ultrasonic.py`, similarly for
mechanics. Keep common style in `visualization/_style.py`. Intervention 3
renamed `DataPlotter` to `UltrasonicPlotter` alongside
`UltrasonicDataHandler`. Preserve the approved channel procedure and DDS
in-memory path.

| Intervention | Retiring module under lab_uw | Final ownership |
|---|---|---|
| 3 | `workflows/inspection_files.py`, `workflows/inspection.py` | File and channel loops in `inspect_waveforms.py`, channel operations in data I/O and processing, rendering in visualization. DDS supplies prepared data. |
| 5 | `workflows/wavelet.py` | Sequence in `calibrate_instrument.py`, packet and decay calculations in processing, figures in visualization, reference export in data I/O. |
| 6 | `workflows/adaptive_preselection.py`, `workflows/acquisition_differences.py` | Chronological comparisons and export in `select_waveforms.py`, noise and difference calculations in processing, records in data I/O. |
| 4, 6–8 | `workflows/dds.py` | In 4 move physical assembly to DDS. In 6 move source and mechanical input and pairing to data I/O and expose construction in the selection script. In 7 move search settings and `workflows.dds._optional_stages` to configuration, expose stage order in external scripts and move forward prediction to modeling. Migrate remaining local callers in 8. |
| 4, 6, 8 | `execution/selection.py` | In 4 separate geometry updates from record fields. In 6 move settings to configuration, pairing and export to data I/O, gate operations to processing. In 8 move restart identity and reuse decisions to inversion. |
| 7 | `workflows/source_gain_scan.py` | Grid sequence in `global_inversion.py`, candidate scoring in inversion and prediction in modeling. |
| 8 | `execution/local.py`, `execution/independent.py`, `execution/sequential.py` | Record order and resumption in `local_inversion.py`, single-record refinement and worker resources behind inversion APIs. |
| 8 | `execution/reuse.py`, `workflows/ordinary_resume.py`, `workflows/continuation.py` | Restart and reuse invariants in inversion, checkpoint I/O in data I/O, model reconstruction in modeling, continuation sequence in the local script. |
| 8–9 | `workflows/local_report.py` | Read saved fields through data I/O, summarize in analysis, publish from `analyze_results.py`. Preserve local result publication in 8. |
| 8, 9 | `execution/__init__.py`, `workflows/__init__.py` | Complete removal of both packages and their allowances with their last callers and implementations. Intervention 10 checks their absence from the distribution. |

These assignments supersede temporary reuse instructions in the domain
sections. Remove replaced implementations and their allowances incrementally.
The gate freezes Python module paths and static imports into both packages
by caller file, qualified scope, requested target and multiplicity, including
relative and local imports in tests. Review dynamic imports, re-exports,
computed attributes and equivalent generic modules manually.

The gate checks 80 physical lines per function, Ruff C901 at 10, control
depth at 3 and zero nested definitions. A module gets 400 lines, 600 for
multiple behavioral classes or 1200 for exactly one spanning at least half
the file, including decorators. The AST criteria in AGENTS exclude accessory
records and interfaces conservatively. Review classes above 800 lines or
25 public names, counting direct and statically inherited names separately.
No application import is needed. A fingerprint of the ordered AST binds each
historical limit to its original path and qualified name. Comments and
formatting can preserve structural allowances when the syntax tree remains
equivalent and the measured violation does not grow. Ruff still checks
formatting independently. Declared rewrites receive no structural allowance.

The sole structural fingerprint migration covers the direct absolute import of
`inspect_selected` in `local_optimization_FWI_velocity_1D.py:process_uw_file`
from `lab_uw.workflows.inspection` to `lab_uw.analysis.dds_inspection`.
The gate normalizes this unaliased single name on a private syntax tree
for fingerprinting only. Order, statement context, aliases, level and all
other imports remain significant. Dependency checks see the actual source.
The real driver retains 441 lines, C901 36, depth 5 and the existing
`queue_selection` definition. Remove this authorization with the driver.
The check establishes syntax compatibility only. It cannot certify the
behavior of the replacement import.

The clean remeasurement used only tracked Python sources at `d780cf6`.
It found 39 modules over their applicable limits, 121 function length,
71 complexity and 42 depth violations across 150 functions. Including
owners of 119 nested definitions gives 208 distinct functions. The
architecture baseline also records 4 external method bindings, 17 retiring
modules, 146 imports into them, 26 forbidden imports and 134 cycle edges.
Only the committed sources supplied historical allowances. A nested
definition uses its enclosing function's fingerprint. The 62 gate tests
cover boundaries, inherited members, aliases, migration and rewrites.
The rules alone introduce zero regressions against this tree. Separate
negative checks rejected a raised C901 allowance, a substituted fingerprint
and an additional execution module.

### Governance review evidence

The Poetry gate used by CI checks nested definitions by qualified name,
forbidden imports by source scope and target, and cycles by the concrete
cross-responsibility dependencies that participate in them. Modeling does
not import inversion and data I/O does not import visualization. The gate
checks both directions independently of cycles. Declare rewritten functions
by path and qualified name in `tool.lab-uw.quality.rewritten-functions`
in `pyproject.toml`. Declared functions must meet the function length,
C901 and control-depth limits and have no nested definitions, even where
a finding matches the historical baseline. Modeling and
instrumentation share one responsibility for this measurement. The checks
read Python syntax, including function-local and relative imports, in
root scripts, `lab_uw` and external validation scripts. Dynamic imports
and the order of runtime initialization remain review topics.
The baseline measured at the operational commit records 60 nested
definitions, 26 forbidden imports and 134 dependencies on responsibility
cycles. The pre-existing Ruff baseline is unchanged.

An Agg run invoked `inspect_waveforms.py:main` on the original S 100 ns
TSV. It selected channel ch1, full-record example 0 and the preset
15–18.7 µs highlight. The run read 100 traces, filtered the selected
full trace once with the preset 5 MHz low-pass and saved one PNG.
The call trace confirmed both branches below. Reading the source identified
the dispatch decisions and the argument forwarding.

| Step | File and symbol sequence | Physical lines / C901 / control depth |
|---|---|---|
| Entry and dispatch | `inspect_waveforms.py:main` → `workflows/inspection_files.py:main` → `_inspect_files` → `_inspect_file` | 5/1/0 → 23/4/2 → 43/8/2 → 36/7/2 |
| Read | `data_io/data_io.py:UltrasonicDataHandler.open` → `read_tsv` → `data_io/readers/tsv_reader.py:read_tsv` | 8/3/1 → 10/2/1 → 63/14/4 |
| Prepare and filter | `workflows/inspection.py:process_channel` → `_channel_products` → `data_io/data_io.py:UltrasonicDataHandler.bandpass` → `processing/filters.py:butterworth_sos` | 94/7/3 → 296/30/4 → 79/11/1 → 10/3/1 |
| Render the prepared trace | `workflows/inspection.py:_render_products` → `_render` → `visualization/data.py:DataPlotter.signal_vs_filtered_signal_plot` → `visualization/_style.py:PlotStyle.output_path_choice` | 124/17/3 → 8/2/2 → 67/4/1 → 62/6/4 |

Paths in the table are relative to `lab_uw`, except the root script.
The root wrapper only delegates; the partial bound in `_inspect_files`
forwards channel arguments from `_inspect_file` to `process_channel`.
`_render` forwards plotting arguments and owns figure cleanup. The reader
wrapper also constructs the channel representation. The filter designs
the SOS with SciPy `butter` and applies it with `sosfiltfilt`. The rendering
branch reaches Matplotlib `Figure.savefig`. There are four internal file
transitions on each main route from the entry to the filter designer or
the plot exporter. At the branch, `_inspect_file` calls two distinct
project modules (reader and inspection), while `_channel_products`,
`bandpass`, `_render` and the selected plot method each call one other
project module on these routes. The trace excludes picking, HDF5, DDS
preprocessed data, other plot modes and desktop dispatch.

The existing quality command passed with no new or increased findings.
Twenty-one gate tests passed. They exercised acceptance and rejection via
the same CLI used by CI. The remote CI and scientific campaigns were
outside this review.

### Data classes and processing review evidence

From `UltrasonicDataHandler.open`, the TSV reader returns `UWFrame` or
`MultiChannelUWFrame`. The latter is exposed as channel-indexed handlers.
The HDF5 acquisition reader selects a channel by its one-based index and
returns a `UWFrame`. The separate STF reader keeps the existing HDF5 layout.
For filtering, the handler reads the sample interval and calls
`processing.filters.apply_zero_phase_butterworth`. The spectrum method
supplies the interval and, for optional processing, the waveform axis to
`processing.spectra.real_spectrum`. This replaces both FFT branches in the
handler and also supplies the FFT used by the direct-arrival shape diagnostic.
The inspection streaming FFT and renderer are unchanged until intervention 3.

`bandpass` still replaces samples on the same handler and records the flat
filter metadata used by the reference readers and writers. DDS can still
ignore its return value. The spectrum method still exposes the returned
arrays on the handler. Legacy `sampling_rate` is an interval in µs per
sample. Use `sampling_interval_us` to distinguish it from the sampling
frequency in MHz. `copy_trace` copies one row and its acquisition time for
independent processing and shares the waveform axis. HDF5 reads the selected
channel row directly from each requested cycle.

| Function | Physical lines / C901 / control depth before → after |
|---|---|
| `UltrasonicDataHandler.bandpass` | 79/11/1 → 32/4/2 |
| `UltrasonicDataHandler.compute_amplitude_phase_spectrum` | 68/16/2 → 32/2/1 |
| `UltrasonicDataHandler.sampling_interval_us` | new 6/2/1 |
| `UltrasonicDataHandler.copy_trace` | new 12/2/1 |
| `readers.hdf5_reader.read_hdf5` | 106/10/4 → 51/5/3 |
| `hdf5_reader._matching_groups` | new 10/2/1 |
| `hdf5_reader._selected_cycles` | new 8/3/2 |
| `hdf5_reader._read_cycle_channel` | new 20/5/1 |
| `hdf5_reader._stack_traces` | new 6/2/1 |
| `filters.apply_zero_phase_butterworth` | new 19/4/1 |
| `spectra.real_spectrum` | new 36/9/2 |
| `spectra._validate_time_axis` | new 8/3/1 |
| `spectra._amplitude_spectrum` | 21/1/0 → 22/1/0 |

Net production change is +5 lines across the four modules. The main
data I/O module falls from 652 to 589 lines. The HDF5 reader separates
group selection, sampling metadata and trace assembly. The filter and
FFT reject nonpositive and nonfinite sample intervals before calculation,
including the default FFT. The gate rejects length, C901 and nesting
violations in declared functions regardless of historical allowances.
Both technical baselines remain unchanged.

Separate base and candidate processes reproduced 199 arrays exactly and
matched channel identity and filter metadata. The comparison used the
original S 100 ns TSV, a small two-channel HDF5 acquisition fixture and the
bundled historical S HDF5 packet. It covered no-op, low-pass, high-pass
and band-pass filtering, plus FFT defaults, mean removal, taper, padding
and combined options. A Python call trace observed both readers and the
filter and FFT calls. The actual DDS preprocessing caller reproduced
eight arrays exactly on the bundled run-in S acquisition with ordinary
and calibrated filter ordering, using synthetic mechanical times.

The guide example ran on the S TSV and Sphinx built with warnings as
errors. After the corrections, 132 tests passed in the targeted selection,
including the invalid intervals, HDF5 concatenation and gate exemptions.
The same four
DDS driver/exporter cases failed on baseline and candidate because the
test tried to list a missing `dds-images` directory. No inversion or
scientific campaign was run.

The final HDF5 correction validates one-based integer channel indices,
dataset shape and sampling frequency for every selected cycle, including
cycles within a single group. The metadata precedence stays dataset
`fs`, cycle `sample_rate_Hz`, then 5 MHz. The existing interval
compatibility tolerance is retained. The final targeted run passed 54
tests and the same 199 valid-input arrays and metadata matched exactly.

### Inspection and publication style review evidence (previous candidate)

Intervention 3 starts at `825b47d9dd21324897a2dd2e56c2e18164b255e1`.
The root script now declares the procedure. `inspect_waveforms(config)`
opens acquisitions through the channel API, selects examples and windows,
runs bounded preparation and FFT, renders products and saves optional picks.
The old `workflows/inspection_files.py` and `workflows/inspection.py` are
retired. Their replaced responsibilities now have these owners:

| Responsibility | Owner |
|---|---|
| Input and output control, options and validation | `configuration/inspection.py:read_inspection_config` |
| Channel axes and an inclusive waveform slice | `data_io/schema.py:inspection_metadata` and `processing/windows.py:trace_window_slice` |
| Full-record filtering, window and spectra, differences across blocks and temporary arrays | `processing/inspection.py:channel_products` |
| FFT preprocessing and transforms | `processing/spectra.py:real_spectrum`, `block_spectrum` and shared `_prepare_fft_samples` |
| Publication profile and figure dispatch | `visualization/_style.py` and `visualization/inspection.py:render_channel_figures` |
| Mechanical association, selected record manifest and render of borrowed DDS input | `analysis/dds_inspection.py:inspect_selected` |

The DDS caller stays at the same point in the driver. Its inspection
borrows already prepared samples, copies the selected rows in bounded
blocks, and uses the same product and rendering APIs with filtering
disabled. The publication profile inherits the palette, semantic colors,
font sizes, line weights and export conventions from `PlotStyle`, scoped
to one inspection. Plot methods still use the previous axis, legend and
unit conventions. Personal PNG/PDF settings were migrated with the same
values, while default and demonstration profiles export only PNG.

| Path or symbol | Physical lines / C901 / control depth |
|---|---|
| Entry `main` | 5/1/0 → 19/4/2 |
| Standalone procedure | legacy `_inspect_files` 43/8/2 and `_inspect_file` 36/7/2 → `inspect_waveforms` 76/5/3 and `_open_channels` 29/5/3 |
| Channel axis preparation | 51/6/1 → `inspection_metadata` 44/6/1 |
| Channel processing | `_channel_products` 296/30/4 → `channel_products` 75/3/1 and `_fill_products` 43/8/3 |
| FFT | `real_spectrum` 36/9/2 → 34/7/2, plus `block_spectrum` 14/1/0 and shared preprocessing 8/3/1 |
| Figure dispatch | `_render_products` 124/17/3 → `render_channel_figures` 39/2/1 |
| Figure groups | waveforms 64/5/2, maps 37/5/1, spectra 33/2/1, differences 39/5/2 |
| Prepared DDS entry | `inspect_selected` 153/10/1 → 79/3/2 |

The observed S TSV trace from `main` to the Butterworth designer now takes
six calls and two file transitions. At the immediate base the same trace
took eight calls and four file transitions. The Governance trace counted
four file transitions through the handler to the designer. The new route
runs through `inspect_waveforms`, `channel_products`, `_fill_products`,
`_filter_block`, `apply_zero_phase_butterworth` and `butterworth_sos`.
The FFT is dispatched from the block loop to `block_spectrum` in
`processing/spectra.py`. The route to `PlotStyle.output_path_choice`
takes six calls and three file transitions, compared with eight calls
and four transitions at the immediate base and four file transitions
in Governance. It runs through `render_channel_figures`, the waveform
group, the figure lifetime guard and `DataPlotter`. The root procedure
has two observed cross-file targets on these filter and figure routes.
The previous per-file dispatch switched between reader and workflow
before the channel procedure. Measured callable complexity falls while
the production diff grows by 212 physical lines, including the expanded
configuration reader, explicit procedure and scoped resource handling.

The two original TSV presets reproduced their waveform and spectral
arrays, windows and axes and all 186 PNG names and pixels. A synthetic
multichannel TSV covered all direct products and one-row block
boundaries with identical arrays and 22 PNGs. Selective waveform and
spectrum output matched two PNGs. The prepared DDS comparison matched
11 arrays and 10 PNGs under sentinels for reads and filtering. The
targeted suite passed 140 tests, including filtering once, cleanup
on failure and a simulated picker callback. The desktop interaction
through the revised entry was not repeated. The quality gate and Sphinx
with warnings as errors passed. The file reader can open HDF5, but
inspection still requires recorded acquisition times for its time-based
plots. No inversion, propagation or calibration campaign was run.

The review corrections retain the first occurrence of each requested
example in user order. Selective batches and map batches reproduce the
same example and picker order. Recognized format suffixes are stripped
from figure names. Inputs with the same stem get separate output
subdirectories, and export reserves both figure and pick paths
exclusively. Ordinary output names are unchanged.

Pyright 1.1.414 with Python 3.11 analysis, basic checks and
`reportDeprecated` enabled found zero diagnostics in the five affected
production files and the new regression module. The earlier inspection
candidate had two type errors and three deprecated context-manager
annotations. The committed base had 12 type errors in the corresponding
inspection paths, mainly optional array access and the Matplotlib
backend registry. These are resolved on the migrated paths.
A later gate could pin Pyright, run the same configuration locally and
in CI, and expand its scope after characterizing existing diagnostics.
This intervention installs no project dependency for type checking.

The hand-off is acquisition and mechanics → prepared dataset →
global starting models → local results and checkpoints → final analysis.
Calibration supplies a separately versioned source and instrument contract.
Numerical validation tests the forward and inverse methods under declared
conditions. A comparison to a laboratory calibration addresses a different
question. Installation checks exercise the distributed product.

Use one data collection outside the library for examples, installation
checks and numerical validation. Provide a manifest with identities,
digests, units, licensing or access conditions, and the derivation of
subsets. Keep raw originals immutable. Give generated outputs and cached
derivations distinct identities and locations. Existing bundled examples,
test fixtures and external laboratory files remain in place until their
consumers have been migrated and verified.

Write user documentation in English. Include commands with external
configurations, short articles derived from implemented equations, and
reproducible validation cases with sources, assumptions and limits.

## 1. Inspection

**Approved ownership.** Waveforms own samples, waveform and
acquisition axes, metadata and their complex spectral representation.
Magnitude and phase are derived from the same complex values. Define
validity by source samples, selected records, sampling and window, and
spectrum parameters. Invalidate the affected spectrum when any of these
change. Reuse the channel and frame classes before proposing a new
scientific abstraction. Acquisition APIs take general file and channel
inputs. The script owns the experiment's file, acquisition and channel
sequence.

**Completed against 8ed0e9a.** The script exposes the acquisition and
channel loops (29 lines, C901 4, depth 3) and channel procedure (38/7/3).
Data and visualization now have matching ultrasonic and mechanical modules.
Block metadata is separate. The private channel protocol keeps plotting
independent of concrete readers. The picker shares style without inheriting
model and inversion plots. Configuration resolves paths and products. Kernels
share numerical parameters, FFT sample preparation and bounded storage.
Observed calls reached `filtered → filter_records → apply_zero_phase_butterworth`,
`compute_spectrum → transform_records → block_spectrum` and
`plot_spectra → _render → filtered_amp_and_phase_spectrum_plot → output_path_choice`.

Full S 100 ns and DDS S run-in 002 matched 186 archived PNGs pixel for pixel.
Both TSVs processed sequentially with all nine products, three examples
and 48 dpi matched the preceding candidate on 70 array hashes and 32 PNGs.
Peak RSS from GNU time was 714.46 → 714.71 MiB. Concurrent cache NPY sizes
sampled every 50 ms peaked at 122.71 MiB in both runs. These are observations,
not bounds. Five successive reads of the S file released each sample array
before the next read without explicit collection in the script. One-row
multichannel blocks matched 22 PNGs. Prepared DDS matched 11 arrays and 10
PNGs with read and filter sentinels. Agg recovered 1.25 µs and cancellation
left no pick file. Desktop interaction was not repeated.

Migrated callers also include reference loading, STF export and gain plots.
One S trace with a fixed 15–18.7 µs pick reproduced STF datasets, calibration
JSON and figures. Only the two HDF5 creation timestamps differed. A synthetic
gain scan reproduced the CSV and six PNGs. No tracked serialized reference was
found to the retired paths. External Python pickles may require conversion.

**Dependency review.** The renderer receives four required arguments and an
optional DDS flag. Configuration resolves names and display settings. Each
selection supplies the effective products after dropping unavailable pairs.
The filter kernel and the response curve use the same channel settings.
The two diagnostic spectra now have one export policy in `UltrasonicPlotter`.
Application Python is +182 lines from `8ed0e9a` and −40 from the reviewed candidate.
The individual threshold count fell from 150 to 129. Rewritten maxima are
79 lines, C901 10 and depth 3. The handler has 522 lines and 33 public
members. The ultrasonic plotter has 1,067 lines and 23 direct plus nine
inherited public members. The composite inherits 42. The modeler has 857 lines.

The original 17 findings covered 14 imports. Removing the modeler's direct
spectral renderer import retires one direction and one cycle finding.
Static checks matched the other 13 imports to 8ed0e9a by file, scope,
symbol (including the approved plotter rename), alias and relative level.
They account for 13 responsibility-cycle and two direction findings. No
concrete return path was found between the individual modules.

The approved conversion replaces 12 entries with 15 symbol-specific entries
and removes both old modeler renderer entries. DDS splits one import into
three and wavelet splits one into two. Each retained import has multiplicity
one. The normal check validates the exact caller, scope, symbol, alias and
relative level even without a comparison revision. The conversion table in
`tools/allowances.py` can be retired once CI comparisons no longer cross
the migration. The symbol checks must remain. Obsolete allowances for
retired implementations and rewritten units were removed. The architectural
baseline now tracks 130 cycle entries, 25 direction entries, 101 nested
definitions, two external method bindings, 15 retiring modules and 138
imports of retiring packages. No limits changed.

The full CI command `poetry run python tools/check.py --against` with the
full SHA of `8ed0e9a` passed with zero new or increased findings, 590 tests,
two existing PCA grid warnings and a warning-free Sphinx build. All 83
gate tests also passed separately. In a clean checkout the CLI rejected
eight altered DDS import sets and two attempts to restore broad allowances.
Against the older upstream snapshot `a199baa`, both the
unmodified `8ed0e9a` check and this revision report the same 16 structural
baseline increases from earlier changes. This comparison still fails.
No allowance for that earlier history was added.

The previous 567-test run, full preset and memory measurements above are
retained as prior evidence. The dependency revision passed 80 targeted
tests and Sphinx with warnings as errors. Fresh comparisons matched both
model diagnostics, four STF figures, six gain figures and their CSV, 22
multichannel PNGs and 11 prepared DDS arrays plus ten PNGs. Agg again
recovered 1.25 µs. These checks cover software equivalence only.

- **User objective.** Inspect ultrasonic or mechanical acquisitions and
  accepted results through one viewer, including the exact data passed
  to inversion.
- **Existing / partial / to develop.** The inspection script supplies
  `inspect_waveforms.py --config` for raw calibration and DDS inputs with the
  shared viewer and external configuration. The DDS driver still sends its
  preprocessed synchronized data directly to the shared inspection API.
  Desktop picking and the images were confirmed by the user.
- **Inputs and products.** Acquisition/channel, axes, filter, windows,
  association and plot options → traces, maps, spectra, picks and images.
  Preserve the distinction between raw input and already prepared data.
- **Migration.** Route `visual_ispection_standard.py`, DDS inspection and
  calibration viewing through the same viewer and renderer contracts.
  Migrate the editable block to external configuration before retiring it.
  Keep interactive picking and bounded-memory/memmap handling. As part of
  this first application intervention, replace the retired plan reference
  in `lab_uw/validation/synthetic/cli.py` with `development_plan.md` and
  verify the updated help or diagnostic text.
- **Demonstration and acceptance.** Replay S 100 ns and DDS S run-in 002
  with matching options. Compare arrays, channel labels, selected windows
  and existing images. Check filtering once only, cleanup after error and
  picking with the supported desktop backend. Past PNG and headless
  event equivalence remains separate from the user's desktop check.

**Historical candidate evidence.** The local settings, including the experiment
directory, filter, channel windows, phase and output options, were verified
against the original standalone script and moved to
`configs/inspection/local.json`. The two demonstration configurations read
the full original TSVs in the shared experiment collection. They introduce
no duplicate datasets. The packaged DDS copy still serves the installed
example. The old script was retired after equivalence on both inputs:
matching arrays, channels and windows, 24 pixel-identical PNGs and matching
PDF filenames at matched replay settings (three display examples and
reduced DPI). The previous full-record run also checked the PDF option.
The distributed presets now export only PNG; `local.json` retains PNG
and PDF. The demo input paths are relative to the declared shared
collection root. A fresh full-record run of each revised preset produced
93 PNGs without PDFs, with the same names and pixels as the PNGs from
the previous run. The CLI and DDS both call `process_channel`; DDS keeps
its in-memory input with `already_preprocessed=True`.

The review reused the evidence from the 78 targeted tests, import and
validation checks, and full Sphinx build with warnings as errors.
The simulated picker callback was exercised locally in Agg. The user
separately confirmed picking on the desktop and confirmed the images.
The [inspection guide](docs/experiment_control.md#standalone-inspection)
gives the desktop command.


## 2. Calibration

**Before intervention 5**, review the ordinary test suite by scientific
invariant, public contract and demonstrated regression. Identify temporary
migration checks and redundant coverage, preserve unique cases for explicit
review and keep scientific campaigns separate from routine integration.
Include the remaining size excess in `tests/test_material_search_execution.py`
(641 lines, previously 644). Preserve its DDS restart and failure coverage.

Record correlated response and mounting uncertainties, including
remounting variability and excitation applicability, for transfer to DDS.

**Inspection dependencies.** Retire the `workflows.wavelet` imports of block metadata, ultrasonic inputs
and the ultrasonic plotter when the calibration script takes over reading,
reflection displays and export.

**Intervention 5.** Calibration is an experimental analysis separate from
numerical validation. The PZT calibration remains scientifically open.
Software equivalence alone cannot establish predictive accuracy.
Design any instrumental correction from first principles in intervention 5.
Distinguish `source_amplitude`, the multiplier on the injected excitation
or effective mechanical drive, from `gain`, the prescribed observation
scale converting the predicted response to the measurement convention.
Their product alone may be identifiable for a linear chain. Establish units
and calibration provenance separately and avoid applying a correction twice.
Source owns the temporal mechanical forcing and its spatial distribution.
Receiver owns the mechanical-to-electrical response and spatial sensitivity.
Expose this sequence in `calibrate_instrument.py`.

1. Inspect measured direct arrivals and reflections.
2. Construct the homogeneous reference experiment described in 4A–4D.
3. Reproduce the measured response with the analytical model.
4. Identify physically justified parameters, including velocity if unknown.
5. Compare analytical and numerical forwards and resolve propagation errors.
6. If needed, invert constrained corrections to transmitter and receiver
   responses against measured calibration data using the equivalent
   numerical forward. Initialize amplitude, phase and timing from the
   analytical reconstruction. Never absorb propagation errors into the
   correction. Separate Tx and Rx responses may be non-identifiable even
   when their combined response is well constrained.
7. Test prediction on observations excluded from estimation.
8. Export the transferable calibration.

Distinguish separately identifiable Tx and Rx responses from a combined
response. Transfer to DDS assumes equivalent transducers, mounting and
bonding. Record evidence, mount variability and limits of validity under
changed coupling and loads. Select either electrical input through Tx
or calibrated mechanical forcing explicitly in the DDS forward. Apply
the Tx drive response exactly once across preparation and prediction.

- **Mounting and instrumentation (intervention 5).** Bind the calibration
  to the 4C instrument configuration, selected sensors and mounting IDs.
  Rebonding creates a new mounting ID and requires reassessing applicability.
  Keep measured adhesive and protocol data in the block catalog. Store
  effective fitted bonding parameters only in the calibration HDF5.
- **Existing / partial / to develop.** Historical reference replay, wavelet
  picking/export and scalar STF calibration remain available.
  The coupled PZT model and Green-to-voltage reconstruction are verified
  numerically. The fixed-profile S 100 ns experiment is archived.
  Numerical instrument correction for this coupled chain, complete
  source/Tx/Rx/load export and its connection to DDS remain to develop.
  P calibration is a separate polarisation and modal reduction.
- **Inputs and products.** Original B-scans and repeat statistics, trigger,
  geometry, mount/circuit metadata, nominal electrical command and windows
  → identified packets, assigned or estimated medium velocity with its
  uncertainty, measured and predicted traces and spectra, fitted
  family with uncertainty, correction with stated domain, and a
  single HDF5 file per sensor pair and mounting configuration with
  multiple excitation settings. Include source, receiver, excitation,
  reference medium, calibration results, validity conditions, observations
  and provenance. In this same file preserve both analytical and corrected
  instrumental responses and their effective mechanical sources. Record the
  inversion method, parameterization, constraints, regularization, convergence,
  held-out validation and applicability, both loads, axes, units, orientation,
  usable bandwidth, operators, assumptions and uncertainties. For each response, applicability metadata must
  distinguish an excitation-independent instrumental response supported
  by evidence from an effective calibration valid only for specified
  excitation settings. Record the applicable settings and enforce them
  on reuse. Identification across excitations may fail.
- **Migration.** Reuse `workflows.wavelet`, the shared S preparation and
  `lab_uw.instrumentation`. Separate report I/O from prediction when
  reuse requires it. Keep the historical HDF5 received packet and NPZ
  scalar-STF readers with their provenance. Retire only duplicated paths
  after migration. Keep the DDS gain scan as a separate diagnostic.
- **Demonstration and acceptance.** Begin with the 50 mm S block and 100 ns
  direct packet. Freeze windows, filter, timing and scale policy before
  estimation. Assign the medium velocity from a declared reference, or
  estimate it from the direct arrival and multiple reflections using the
  known geometry and propagation distances. State the timing assumptions
  and propagate velocity uncertainty to the instrument estimate.
  Record each packet's role in picking and window definition, velocity
  estimation, instrument estimation and independent verification. Record
  overlaps. Packets used for picking, window definition or velocity
  estimation can check the instrument fit conditionally, but are not
  independent checks of the whole protocol. Preserve independent packets
  or acquisitions where available. In the S demonstration, use the direct
  100 ns for instrument estimation and reserve 10, 250 and 500 ns for
  checks across durations. Declare echo roles case by case. Check waveform,
  complex spectrum, phase, arrival and amplitude using declared denominators,
  with the calibrated gain, time and sign conventions fixed on held-out data.
  Start with an identifiable effective
  glue combination. Release thickness, modulus, circuits, Qm or loads
  separately only with discriminating evidence and declared bounds.
  Compare simultaneous, condensed and serialized prediction on the
  reference and with the medium replaced. Recompute the feedback and
  verify tolerances for the complex response.
- **Physical contract.** Preserve sign conventions, including negative
  shear `e15` in the present oriented convention, the nominal −70 V
  command and plateau/front times, force versus traction conversion and
  explicit coupling to the measured observable. The Tx and Rx loads both
  react on the medium. Independent scalar filters require a validated
  approximation bound. The legacy received wavelet already includes
  propagation on the block. The explicit electrical path starts at the declared
  voltage reference.

### Coupled Green-to-voltage reproduction

The full block reconstruction used 5,243 full bins with relative L2 errors of at most
`9.30e-16` for mobility, `5.20e-16` for complex transfer and `5.78e-16`
for voltage against repository fixtures; the complete run was reproduced
without inputs from the fixture directory. The 42-bin quick case checks
only its sparse projection. A zero reference norm fails that comparison.
These checks establish numerical reproduction at the stated quadrature.
Sensitivity to refinement and physical adequacy remain open.

### Archived fixed-profile S comparison at 100 ns

The archived experiment used the original S ch1 TSV, 100 repeats at
100 MHz, with the archived digest
`c4ac995dffef741e1298df73e63191c7347717b6f10ef2461912ec266b27136b`.
Filter the full repeats at 0.1–6 MHz (fourth-order zero-phase Butterworth)
before averaging and windowing. Filter the full synthesized trace with
the same operator. Preserve the 0.11 µs acquisition offset, assume
nominal command zero equals TSV time zero, and retain the original signs.
ADC conversion of 70/2048 V per count is an assumption. Use the direct
window 15.00–18.70 µs inclusive and shift the 3.71 µs half-open
window for each echo by the historical 31.817797 µs round trip.
The three echoes are outside the proposed instrument estimation window.
Their evaluation is conditional on the historical timing and windows,
so these results do not establish independent validation of velocity
or packet placement.

At fixed `reference_Q80`, the historical observation gain 44.51887 is
external to the physical voltage. On the direct, waveform relative L2
is 101.06% raw and 168.87% scaled, peak ratio is 0.0210 and 0.9339,
and wrapped phase RMS is 97.55° on 17 supported bins. The simulated peak
is 0.27 µs later. Scaled echo peak ratios are 1.393, 1.816 and 2.189.
Relative repeat RMS is 0.83%, 3.57%, 8.56% and 17.63% by packet.
The screening bounds were 20% each for waveform and complex-spectrum
relative L2 and peak-ratio error, and 30° for phase RMS. Denominators
are the measured mean norm, measured in-band spectral norm, measured
absolute peak and number of phase-supported bins, respectively.
The spectrum uses mean subtraction, Tukey 0.1 and natural rFFT bins
with phase support at 10% of the measured in-band peak. The comparison
reproduces the unfiltered reference voltage on its axis at relative L2
`3.68e-16`. These results leave trigger, ADC, mount, phase and finite
geometry effects unresolved. The 39 passing tests concern software.

The source and protocol of this withdrawn comparison can be consulted
in the archive identified above. The archived reports and arrays matched
the corresponding run with plotting disabled.

### Historical S wavelet replay and echo models

The historical S replay at 12 MHz reproduces the HDF5 packet after
float32 conversion. Its 6 MHz preparation and exploratory bar/aperture
models have their own domains. The free-bar direct fit was 2.86%, while
later echoes were overpredicted. The combined historical aperture/boundary
model still missed the two held-out packets by about 69.5% and 87.0%.
Keep this evidence distinct from coupled-PZT fitting. See the
[S replay](docs/validation/s_calibration_replay.rst) and
[PZT methods](docs/validation/pzt_instrumentation.rst) guides.

## 3. DDS preparation and preselection

**Mechanical input contract (interventions 4 and 6).** Synchronization
and thickness are required. The supplied thickness is the mean for ONE
layer. Set `h1 = h2 = h_measured` after converting mm to cm by dividing
by ten. Never halve the input. Preserve the selected column, correction
convention, measured value and units in prepared data, results and
restart identity. Select displacement and record identifiers independently.

Since `2270e66`, `lt_ec_mm` is the configurable default (elastic
deformation of apparatus and blocks). Preserve explicit `rgt_lt_mm`
(additional geometrical thinning) for the historical v0 study.
For record 10938 in `lab_uw/examples/dds_s/mechanical/window.tsv`,
`lt_ec_mm` gives 0.840429 mm per layer and `rgt_lt_mm` gives 0.790647 mm
per layer.

**Dataset ownership (6).** Distribute experimental fields from
`assembly_dict` by meaning. UW channels retain processed waveforms,
time axes and processing metadata. Mechanical observations retain every
available channel, native timestamps, units, missing values and the
measured thicknesses. Preserve synchronization, pairing offsets and
identifiers. The block catalog owns mounting metadata and DDS owns
physical geometry per acquisition. Preserve the raw inputs by reference.
Reuse existing preselection criteria, masks, thresholds, decisions and
diagnostics for every acquisition considered. Preserve provenance of the
original inputs, processed waveforms, time axes and all available
mechanical and temporal data. Do not duplicate processed waveforms for
discarded acquisitions. Choose the invertible subset from the selected
acquisitions and record that choice separately. Changing inversion settings, discretization or
worker count cannot invalidate selection. Changing preparation inputs
or selection criteria requires a new dataset revision.

**Inspection dependencies.** Move the three `workflows.dds` reader dependencies into the preparation
path and the `acquisition_differences` figure request into the selection
script. Split `adaptive_results.record_gate` persistence from the request
for `plot_adaptive_gate` together with preselection and both local runners.
Keep the same PNG/JSON pairing, skip rules and CSV append behavior.

- **User objective.** Synchronize ultrasonic and mechanical records,
  assign layer thicknesses, and select variability distinguishable
  from noise before inversion.
- **Existing / partial / to develop.** Shared pairing, selection, comparison
  windows, reproducible preselection and sequential/independent runner
  contracts exist. A stable standalone script with external configuration
  and a common prepared-data product is partial.
- **Inputs and products.** Raw traces, synchronization information,
  layer thicknesses or the measurements needed to derive them, block
  metadata, channel, windows and noise policy → prepared arrays, mapping
  by record identity, provenance, thicknesses, preselection plan and
  decision diagnostics. The currently required mechanical information for
  preparation and inversion is synchronization and thickness. Stress and
  other mechanical observations are optional annotations for final analysis.
  The current DDS assembly adapter still reads stress fields directly.
  During migration, accept datasets without them and preserve the absence
  of observations through preparation and inversion.
- **Migration.** Extract the user entry from the current DDS driver while
  migrating the corresponding readers and preselection operations.
  Reuse prepared data in memory and via the checked export. Retire duplicate preparation after caller migration. Preserve
  the identity of considered inputs including paired samples later
  rejected, association metadata for unmatched records, and the separate
  artifact checksum. Older schema 1 exports require regeneration.
- **Demonstration and acceptance.** DDS S run-in 002 associated 9,179 waves
  and exported 527 on the original demonstration, then 513 after a
  declared geometry/window change. The real-data demonstration ended
  before inversion. Verify match identities, thicknesses, selections,
  noise thresholds, and equivalence in memory versus archive, including
  incompatible inputs and nonfinite samples required by any window.
  Keep the initial plan separate from later adaptive decisions. Verify
  equivalent preparation and inversion with and without stress annotations
  when thicknesses and synchronization are identical.

## 4. Global search

Intervention 7 must keep candidate parameter sampling independent of the
forward grid in 4B.1. Carry the basis and mapping into the accepted seed.

**Inspection dependencies.** Move gain-scan spectral figure requests from `_plot_gain_scan_best_fits`
to the global script. Modeler output ownership is covered in 4D.

- **User objective.** Select and publish starting models for local inversion.
  Choose the search algorithm independently of homogeneous or heterogeneous
  parameterization. Preserve the ability to refine either choice explicitly.
- **Existing / partial / to develop.** Grids, refinement, physical material
  modes and joint geometry searches exist. Driver integration and the
  independent configuration of algorithm and parameterization are partial.
- **Inputs and products.** Prepared DDS dataset, geometry, material domain,
  selected forward, search strategy, window and scale → ranked candidates,
  objective components, maps and reconstructible initial models.
  Keep the equal-layer convention above in the current user interface.
  Preserve existing candidate calculations for regression. Defer unequal
  partitioning to a future uncertainty study without adding a split control.
  Then vary total thickness and its split at fixed total separately and
  propagate score and seed spread into local inversion and analysis.
- **First operational path (7–8).** Use one frequency band. Search only
  the first acquisition in the chosen order. Save the parameter space,
  units, bounds, basis, candidate IDs and values, score components,
  failures, ranking and selected absolute minimum. Preserve geometry,
  physical properties, instrument references, objective and grid settings
  sufficient to reproduce predictions and reconstruct initial models.
  Verify the winning physical model independently of its sampled arrays.
- **Migration.** Keep generation and scoring in inversion and prediction
  in modeling. Move the scientific sequence from the combined driver
  and `workflows.dds` into the global script. Preserve existing gain scans
  and multimodal interface searches as separate capabilities.
- **Demonstration and acceptance.** Use a small DDS synthetic and a recorded
  run-in search. Verify candidate ordering, reproducibility of scores,
  minimum, axes and reconstructed seed. Check the handoff on a different
  local grid at fixed physical geometry. Preserve P/S
  and three material families including KV fixed density, elastic with zero damping, KV active density.
  The S10938 gain scan exposes joint sensitivity to gain, density,
  thickness and damping. Interior minima and the P2 optimum at the
  density bound do not establish unique properties.

## 5. Local inversion

**Campaign contract (8).** Read the physical winner from 7 and rebuild
the first local model from its parameters, units and DDS geometry. Allow
different spatial and temporal steps between global and local stages.
Recompute the local grid, clock, active regions, bounds, Tx/Rx operators
and sampled source from the physical inputs. Check stability, resolution,
observation alignment and calibration validity. Evaluate and save the
initial prediction and misfit on the local discretization before taking
a step. Do not import global optimizer memory or reuse its score.

Within a campaign freeze the band, processing, calibration, gain, source,
window rule, objective, parameterization, constraints, numerical sampling
and solver policy. Allow only prescribed geometry adaptation and extra
iterations under the same policy. Changing these contracts creates a
distinct campaign. The earlier adaptive policy migration described in
4B.2b.4 remains evidence for existing checkpoints, not permission to
change controls during a new homogeneous campaign.

For each selected acquisition persist the actual initial model, its
parent product and candidate or accepted record ID, transfer operation,
realized grid and objective before optimization. Advance only from the
previous accepted solution. A skipped acquisition may update geometry
and hysteresis but cannot become an inverted predecessor. Record the
donor and last published partition separately. Exact restart requires
the same problem, accepted fields, grid phase, operators, optimizer state
and history. Test uninterrupted versus resumed runs and verify that
changing CPU availability leaves the scientific dependencies unchanged.
Workers execute only independent work. CPU count never chooses a seed.

**Later strategies (7–9).** Let experimental evidence motivate configurable
perturbations around the winner, sampling broad valleys or distinct minima,
parallel campaigns with different seeds, comparisons with per-record
global starts and sensitivity to predecessor choice. Defer advance planning
of dependencies over the selected acquisitions to that work. Introduce
neither speculative implementations nor inactive settings now.


**4B.2b migration after instrumental cleanup.**

1. **4B.2b.1, optimizer controls against 8c96ad3.** Separate recovery from
   stopping, select active coordinates independently and distinguish terminal
   reasons (see experiment control). Keep simultaneous projected L-BFGS,
   projection, curvature, safeguards, candidate order and caching. Compared
   all 265 default trials across F0/F1/H0/HC0 and their gradients against
   the base. Checked five stopping policies per case against archived
   trajectories and six synthetic checkpoint continuations. Preserve the
   historical adaptive readiness flag until its consumers migrate.
   The fixed-density comparisons do not validate coupled constraints.
   Both 8c96ad3 and the first candidate falsely reported stationarity at
   either speed limit for a one-node modulus objective. Correct this with
   Euclidean projection in scaled coordinates (see experiment control).
   Require the coupled projection revision for exact continuation. Keep
   separable problems unchanged. The permanent one-node regressions in
   `tests/test_optimizer_controls.py` cover both speed limits, stationary
   extremes and projected quasi-Newton ascent. A separate check (NumPy
   seed 180, ten scale pairs, 10,000 points) reached all four corners,
   zero idempotence error and at most 1.78e-15 positive variational
   residual. The largest coordinate discrepancy over 500 independent
   SLSQP solutions was 7.22e-14. Four legacy separable restarts reproduced
   the uninterrupted searches. Two old coupled states were rejected and
   their new counterparts resumed exactly. These are mathematical checks,
   not experimental validation. Committed in `0064205`.

   **Optimizer composition against ae277fa.** One MaterialOptimizer owns
   projected L-BFGS, curvature, acceptance, stopping and continuation.
   MaterialCoordinates owns all field transformations, scales, masks and
   feasible sets. Density has a separately selected subset of the material
   nodes. Keep numerical controls and policy identity in parameters.py.
   The existing flat checkpoint layout requires disjoint keys for common
   state and coordinate data, including search diagnostics. Four algebraic
   trajectories matched all 113 trial evaluations, accepted fields, curvature
   and continuation records, including recovery and restart from the base.
   The physical-mode integration test now checks elastic trials at the
   receiver evaluation and the inactive dissipation flag in the checkpoint.
   The integration run passed 732 tests. The final collision guard for
   per-search diagnostics was checked separately with targeted tests.
   No gate allowance increased. The archived benchmark remains unchanged.

   **Acceptance contract.** Search may update curvature and trial diagnostics.
   Only a positive full-forward decision in observe() commits the proposed
   coordinates. A rejected or interrupted trial must leave accepted density
   and the scaled checkpoint point unchanged. Pending trials are transient.
   The one-node targets 0.30 and 0.2450001 exposed premature publication,
   including a gain below the absolute consistency tolerance. After rejection
   both replayed identically with and without restoration. The correction
   passed 37 targeted tests and the gate. The full suite above predates it.

   **Subsequent numerical review.** Evaluate uniform configurable search
   controls regardless of density activation and a common metric projected
   gradient criterion separately. For equivalence keep the historical scale
   floors, initial steps, contraction, expansion, direction floors and
   recovery order. With fixed density use the bound-tolerant tangent
   direction for stationarity. With active density use x − P(x − g), even
   for separable bounds. Both use metric projection for actual trial points.
   Their residual norms and finite-tolerance stopping decisions can differ.
2. **4B.2b.2, modeler operations.** The prepared modeler owns
   `forward` and `material_gradient` using the existing kernels. Saved
   continuation uses the full forward and local differentiation delegates
   the pullback. The inverse problem owns observation scale, objective and
   material-field provenance. A heterogeneous directional check of half
   the objective at fixed gain and separate receiver and interpolation
   transpose tests pass. See experiment_control for indexing and limits.
   The historical fitted gain can use inconsistent tapers. Its frozen
   derivative does not generally differentiate the refitted loss.
   The historical stack retains reverse interpolation, which is
   generally not the transpose. Review it separately with explicit PZT
   propagation. In 4C/4D revisit the density derivative if prescribed
   acceleration (`body_force`) becomes physical force per volume divided
   by density, including any load dependence.
3. **4B.2b.3, MaterialInversion and callers.** Implementation under review.
   A selected UltrasonicDataHandler and immutable MaterialInversionConfig
   bind one observation, time axis, local interval and material policy.
   MaterialInversion evaluates the objective, couples the full solution
   to its generating trial, confirms descent and records history.
   UltrasonicModeler retains its identity and the accepted nodal fields,
   wavefield and prediction. Its operators remain fixed throughout a batch.
   MaterialOptimizer.search receives all gradients together. MaterialCoordinates
   transforms them before masking inactive parameters. Density activity
   follows the selected coordinates. The only implemented local search
   is projected L-BFGS on nodal profiles. The 862-line routine, instrumental
   arguments, separate density setter, obsolete finish arguments and standalone
   joint, alternating and cross_talk searches are retired. Preserve their
   archived evidence on e3606e2 and study parameter interactions externally.
   Alternating L-BFGS blocks remain a future study. Global integration
   belongs to intervention 7.

   **Prescribed observation gain (approved scientific change).** Source
   amplitude changes global minima and can compensate for attenuation.
   Preserve `source_gain_scan` as a separate user diagnostic of material
   minima at prescribed gains. The user selects one finite positive scalar
   per instrument setup and excitation. Record its origin, units, validity
   and setup identity. Changing excitation voltage or instrumentation
   requires new identification or compatible calibration. A gain already
   embedded in a steel-reference wavelet and an absolutely calibrated Tx/Rx
   chain both require unity, with distinct applicability claims.

   Apply the same scalar once across global, local and continued searches
   and all acquisitions in scope. Never refit by material, iteration or
   acquisition. Explain amplitude changes through evolving materials,
   impedance, dissipation, layer geometry and toothed transitions. Preserve
   all internal objective normalizations. With prediction a s(m), pull
   back the derivative of half the loss using a times the prediction
   gradient. No gain derivative enters. Fixed amplitude retains information
   but cannot guarantee viscosity resolution. Study uncertainty in the
   common gain separately.

   **Implementation and checks.** The shipped profiles prescribe unity
   on top of existing source amplitudes. This is a migration assumption,
   without a claim of absolute calibration. Global grids, local profiles
   and continuation use the same gain. Older results remain readable.
   Exact restart requires a compatible policy, gain identity, bounds,
   runtime and optimizer history. Geometry still follows the historical
   contraction path between records.

   **Configuration dependency constraint.** Moving MaterialInversionConfig
   into configuration now adds four responsibility-cycle edges from
   execution.local, execution.reuse, workflows.dds and workflows.continuation.
   Configuration still calls execution.selection.validate and
   workflows.dds.material_search_contract. Keep the immutable class and
   experimental gain validation together in inversion.local_setup until
   these dependencies retire. Numerical controls stay in inversion.parameters.
   Move the class to configuration with its validation after breaking the
   cycles. No gate allowance or settings factory in runtime dictionaries.

   An explicit first association binds a fresh model only. Prepared DDS,
   reused and restored models require recorded identity. The algebraic
   interruption after a completed step formerly left two history rows but
   zero optimizer acceptances. The rollback boundary now spans optimizer
   exit and partial publication. Both failures retain the initial decision.

   Publication uses prepared material arrays and references to the last
   complete step. A rejected trial leaves the accepted material and
   predictions intact. Exceptions during observation or publication restore
   the previous optimizer state. Numerical failure and scientific stopping
   precede budget exhaustion. Evaluation alone still finalizes results.
   The proportional-trace and algebraic state regressions pass. A fixed
   gain of 1.7 reproduced one heterogeneous step exactly, including the
   receiver search, profiles, trace and field. Historical candidate-fitted
   trajectories are intentionally outside this equivalence claim.
   The ordinary run identified two simulated restarts missing gain identity.
   The corrected fixtures passed the focused restart and record checks.
   No archived validation campaign was rerun.
4. **4B.2b.4, state transitions — closed after independent review against `494c3ed`.**
   Set `forward.thickness_column` to `lt_ec_mm` (default) or `rgt_lt_mm`.
   Both observations describe one layer. Require a positive finite reading,
   record its column and set both physical gaps to the reading divided by
   ten in cm. Preserve separately fitted global thicknesses at initialization.
   The selector plot uses the same column.

   From `local_optimization_FWI_velocity_1D.py`, ordinary and adaptive
   callers use `local_refine_waveform` → `UltrasonicModeler.with_medium`
   → `Grid1D.adapt` → `MaterialModel1D.transfer_to` before the local
   solve or skip. This replaces `prepare_record_geometry`, manual deletion
   and slicing saved bounds. The sequential runner retains the inverted
   donor and last published grid separately. A skipped record changes
   only the latter. The grid holds generation tokens, never a parent grid.
   Each gap retains its phase and independent 0.51 dx deadband. For a
   change of n1 and n2 intervals, translations of left, central and right
   blocks are 0, n1 dx and (n1+n2) dx in cm. Each toothed transition and
   the end operators follow its own block. The forward grid stays uniform.

   Affine initialization samples donor c (cm/µs), ν (cm²/µs) and ρ
   (g/cm³) at normalized gap coordinates, with endpoint extension.
   It implies no integral conservation. The optional central boundary
   restriction is contraction only. Recompute active nodes and bounds,
   keeping density updates inside pure gouge. Keep the global kinematic
   reference and prescribed instrument gain. A skip evaluates no forward,
   objective or kinematic calibration. Its misfit is NaN, its synthetic
   absent and convergence false. Inherit arrival diagnostics only at the
   donor partition. Record both layer deltas and the origin acquisition.

   Fresh solves clear optimizer memory. Exact continuation on the prepared
   mesh requires the explicit active selection and a matching digest of
   data, window, objective, clock, operators, fields, bounds and optimizer
   state. Reject incompatible optimizer checkpoints without changing access
   to scientific results. Existing step rejection and stopping rules apply.
   Interrupted steps roll back to the last complete update. Only a completed
   publication advances the sequential grid. Worker handoff rebinds the
   existing mesh when its phase is compatible. General persistent
   reconstruction belongs to 7–8.

   Transfer uses the FD1D conservative bound including face densities,
   with the solver tolerance of 1e-12. Preserve the clock and spatial
   resolution. A uniform viscosity above the nominal clock input can
   pass (S = 0.15), while a 1:16 density jump can fail (S = 1.19).
   The sequential runner reads the stream. Adaptive checkpoint functions
   validate its prefix and pending record and locate the last inverted
   donor. Only a verified pending adaptive search may migrate compatible
   controls. Preserve the original checkpoint and log the change.
   File continuation still requires the same canonical policy.

   **Integrated checks.** With the synthetic P-wave sequence from
   `dds_fixtures.configure_sequence`, disable preselection, use three
   calibration records and repeat trace 1 at indices 1, 3, 5 and 6.
   For single-layer readings 0.50, 0.38, 0.62 and 0.50 mm, only record
   41 was inverted. After skips 47 and 51, replay reproduced record 52
   exactly in all three profiles, partition, provenance and gate decision.
   Marking the actual first-step checkpoint as pending in a temporary
   fixture reproduced the second update with memory 8 and 9, including
   curvature pairs, accepted count and receiver calls. Profiles matched
   the continuous two-step solve. This checks software behavior only.
   The fixture does not simulate a process crash or establish physical
   accuracy, resolution or experimental validity.

   **Closure checks against `494c3ed`.** Ordinary resume now derives
   integer offsets from the restored anchor grid. At record 52 the
   physical 0.062 cm gap occupies 0.06124260355 cm on the saved grid
   (dx = 0.01124260355 cm). A fresh worker mesh used a different phase.
   One and two workers reproduce the saved axes, layer starts and Tx/Rx
   operators without profile interpolation. The existing clock-only
   `max_alpha` conversion works with empty grid data. No schema change.

   The historical `configs/synthetic_validation/v0_s10938.json` selects
   `rgt_lt_mm` explicitly (0.7906467018815102 mm, 1918 nominal nodes).
   The general `lt_ec_mm` default reads 0.8404289423196366 mm for this
   record. The benchmark records the column in its provenance.
   Architectural tests check diagnostic AST identities separately from
   dependency violations and growth of each structural metric.

   Across the 214 Python sources measured by `tools/check.py`, 64 functions
   exceed 80 lines, 49 exceed C901 complexity 10 and 34 exceed control
   depth 3. Their union by path and qualified name contains 90 functions.
   These are repository totals including historical allowances.
   The final Poetry checks against `494c3ed` found no new or increased
   violations. All 739 tests passed with two PCA plotting warnings.
   The standalone map was checked offline. Independent review approved
   the complete patch. No new physical validation or legacy support was added.

**Synthetic evidence.** Use the P-wave DDS in `test_calibrated_gain.gain_case`,
unnormalized traces, interpolation radius 4, velocity limits 0.18 and
0.65 cm/µs, maximum viscosity 0.0006 cm²/µs and a rectangular 2–6 µs
window. Start both layers at (c, nu, rho) = (0.36, 0.0002, 2.2) in
cm/µs, cm²/µs and g/cm³. Target active entries (0.348, 0.00033, 2.36),
zero viscosity for elasticity. In heterogeneous interiors add
`(-1)**i * linspace(-1, 1, n)` times (0.012, 0.00008, 0.08) for layers
i = 1, 2. Fit c and nu through all ramps where active, density only in
interiors within [1.8, 3.2]. Use noise-free predictions with the test
_STF at gain 1.4 or the 0.5 µs calibrated fixture at unit gain.
Use DDS optimizer defaults, legacy steps 0.0072 and 0.00001, reduction
factor 2, 1% step thresholds and gap threshold 1e-8.

Count full, receiver-only and adjoint solves equally through completed
iterations. For homogeneous fixed-density Kelvin–Voigt with ordinary
source and gamma zero, J starts at 0.145698. Within 69 calls alternating
reaches 4.45e-5 (68 calls) versus 1.76e-4 for L-BFGS at its gain stop.
At 400 alternating iterations J reaches 4.95e-6 but relative viscosity
error is 27.66% versus 11.39% for L-BFGS. Misfit alone cannot settle
retirement. These synthetic runs establish neither experimental accuracy
nor convergence at an iteration cap.

**Gain stopping study at e3606e2.** On the same fixed-density physical
coordinates, F0 and H0 use ordinary homogeneous and heterogeneous targets
at gamma zero. F1 and HC0 use calibrated heterogeneous targets at gamma
one and zero respectively. Compare 40 projected steps to 220 alternating
iterations at separate common CPU and propagation ceilings, through the
last complete iteration. Count full, receiver-only and adjoint calls,
including initial consistency checks. Exclude the extra terminal gradient
diagnostic. These single-run CPU measurements are indicative.

The historical maximum of 0.001 and 1e-5 times current J triggered both
recovery and weak-cycle counting. Dividing both gains by 10, 100 or 1000
changes the search itself. With the original recovery threshold and 41
weak cycles allowed, the baseline prefix is reproduced exactly. For F0
the final J falls from 1.76e-4 to 3.97e-7, but H0 viscosity error rises
from 17.63% to 25.87%. All four original stops have projected gradient
infinity norms above 0.002. The two independent thresholds
retain these defaults. A gain stop alone does not establish
stationarity or material resolution.

Carry calibration, thickness and seed uncertainty through recovery.
Separate sensitivity to initialization from parameter resolution and
report profile covariance or ensemble spread where justified.

For intervention 8, a linear parameter map `m_fd = P @ m_inv` requires
`gradient_inv = P.T @ gradient_fd` under the discrete Euclidean product.
Use the corresponding Jacobian transpose for nonlinear constitutive
maps, including dependent transitions. Preserve the objective and gradient
scaling. This parameterization is outside intervention 4B.

**Inspection dependencies.** Migrate STF annotations in `execution.local`, `workflows.continuation` and
`workflows.ordinary_resume` with the local input contract. Move adaptive
figure decisions out of persistence with the sequential and independent
callers, preserving restart and parent-only publication behavior.

- **User objective.** Refine the chosen global model, resume work and
  publish profiles, diagnostics and images. Configure optimizer and
  homogeneous/heterogeneous parameterization independently.
- **Existing / partial / to develop.** Local material inversion, exact
  restart on covered paths, ordinary and adaptive runners, publication
  and plotting are available. A dedicated stable script and the transferred
  calibrated operator with consistent derivative remain to develop.
- **Inputs and products.** The same prepared and selected dataset used by
  the global stage, and the prescribed global seed, previous accepted model
  or checkpoint with operator, scale and objective contract → accepted
  traces, profiles
  with physical coordinates, thicknesses, diagnostics, images and
  resumable checkpoints. Preserve evaluated/unevaluated and estimated/reused
  distinctions. Keep the standard `save_only` behavior explicit.
- **Migration.** Reuse `inversion/medium_properties.py`, the optimizer,
  and existing checkpoint readers. Move the remaining runner decisions
  and continuation sequence into the local script. Keep
  one implementation for the objective, evaluation, restart and plotting.
  Save only the required fields, preserving runtime, provenance and
  optimizer state where prescribed by the mode.
- **Demonstration and acceptance.** Continue a small DDS case and compare
  acceptance, proposals, reused gradients, exact runtime and published
  products with an uninterrupted run. Reject incompatible seeds before
  writes or solver entry. Preserve prefix and idempotence; test both
  saved and discarded wavefields. The covered material and rendering
  cases are synthetic. A legacy single-block local case still stops
  at the inherited DDS gouge-index check. Multimodal teeth remain global
  until their adjoint is available.

## 6. Final analysis

Intervention 9 joins results by dataset, acquisition and campaign IDs.
Keep measured, inverted and reused values distinguishable. Use the
cross-cutting uncertainty contract above to separate calibration and
measurement uncertainty, grid error, resolution and sensitivity to
initialization. Report assumptions and limits with the derived products.

Propagate profile and mechanical uncertainties into derived diagnostics
and PCA, including sensitivity of scores and modes to deformation maps.

- **User objective.** Combine inversion outcomes and mechanical data to
  formulate and test predictive hypotheses about gouge evolution.
  Distinguish reconstructed properties and their uncertainty, physical
  assumptions and mechanisms introduced for interpretation, and predictions
  derived from those assumptions.
- **Existing / partial / to develop.** `python -m lab_uw.analysis` exposes
  `export`, `waveforms`, `profiles`, `pca` and `mechanics`. Unified
  script configuration, laboratory examples and interpretation checks are
  partial.
- **Inputs and products.** Saved traces, model profiles and physical axes,
  thicknesses, record times, mechanical observations and quality flags
  → figures, tables, comparisons, PCA and mechanical diagnostics.
  Compact analysis exports omit the runtime needed to resume.
- **Migration.** Reuse the shared result reader and renderers. The five
  superseded scripts were already retired. Move only remaining duplicated
  products after checking consumers. Make observation reconstruction
  explicit. Preserve timestamp policy: PCA retains distinct ultrasonic
  records, stress panels resolve duplicate times by last saved value,
  and mechanical derivatives require increasing times.
- **Demonstration and acceptance.** Regenerate the saved 130-record
  synthetic example, including repeated timestamps. Compare profiles,
  PCA and rendered pixels. Preserve the current integral and ODE
  definitions, including the `v²` modulus proxy after unit conversion.
  Extending interpretation to variable density needs an explicit choice.
  Add a laboratory demonstration before generalizing conclusions. State
  each hypothesis and its measurable prediction, declare the comparison
  criterion and test it on observations or loading intervals held out
  from formulation. Record failed predictions alongside successful ones.

## 7. Numerical validation

**Inversion convergence experiment 01.** The
[stopping study](docs/validation/inversion_convergence/stopping_criteria.rst) preserves the
original comparison at `e3606e2` under
`results/validation/inversion_convergence/stopping_criteria.tar.gz`.
The replay matches 1,419 non-timing rows and 64 propagation-matched
endpoints. Preserve recorded CPU comparisons separately. In H0, updates
15–17 reduce J while relative viscosity error increases from 17.23% to
25.93%. The reorganization reproduces the tables from saved campaign
outputs and the figures from archived tables without further inversions.
This same-grid synthetic recovery test establishes neither propagation
accuracy nor experimental validity.

**Open questions for validation.**

- How does resolvable spatial structure compare with the nodal parameter count?
- How does uncertainty in a common prescribed gain affect dissipation
  recovery relative to the historical profiled-gain benchmark?
  Propagate one common scale uncertainty across acquisitions. Under the
  simplified law A(t) = a q(t) exp(−k ν(t)), a known positive q(t),
  constant positive k and a linear, stable instrument chain, a multiplicative
  gain error b adds log(b)/k to every recovered viscosity. This cancels
  in differences. Test whether changes are more robust than absolute values
  in DDS, allowing evolving thickness, impedance, transition properties,
  frequency sensitivity and parameter trade-offs. Cancellation is a
  hypothesis for DDS, not an established result.
- How does recovery change with independently calibrated, fixed source amplitude?
- Can effective transition properties be distinguished from gouge interiors?
- How sensitive are recovered properties to stopping and recovery criteria?
- What changes when propagation and inversion use independent discretizations?

Separate grid and transfer errors from experimental uncertainty. Compare
linearized and ensemble propagation where feasible. Test uniform and
localized compaction or dilation, multiple bands and bands of nearly fixed
physical width. Quantify effects on recovered profiles and subsequent PCA.

Intervention 10 must check the intervention 8 mapping with dot products
and directional finite differences, including nonlinear chain rules.
Vary profile sampling, propagation resolution and inversion resolution
independently. Establish forward convergence before interpreting recovery.

- **User objective.** Quantify forward accuracy, inverse recovery and
  resolution for declared operators and conditions.
- **Existing / partial / to develop.** Synthetic preflight and independent
  stratified, ramp and Kelvin–Voigt comparisons exist. The numerical
  adequacy threshold for the selected DDS forward and recovery/resolution
  with transferred calibration remain open.
- **Inputs and products.** Prescribed truth, independent forward references,
  source/receiver operators, spatial and temporal grids, inverse
  parameterization, noise and seed ensembles → error budgets, traces,
  recovered profiles, maps of resolution and reproducible reports.
- **Migration.** Reuse `validation/synthetic`, the reference solvers,
  DDS optimizer and shared renderers. Keep archived experiments and
  reproducible mappings separate from active campaigns. Use descriptive
  names for current cases.
- **Demonstration and acceptance.** Start with same-physics 1D forward
  convergence, then verify the transferred operator and
  the directional derivative of `0.5*J_gamma`, including load feedback.
  Run recovery in order: common uniform material, two independent
  uniform layers, false heterogeneity control, internal band recovery,
  sub-grid/off-grid resolution, robustness to noise, seed, bandwidth,
  material and instrument uncertainty. Keep an
  equal-transit-time homogeneous versus stratified control. Prefix
  thresholds and use independent fine truth, noise and initializations.
  Distinguish detection, localization, resolution and non-identifiability.
- **Evidence and limits.** The force-prescribed references remain usable in
  parallel. In the archived ramp study, the finest comparisons gave
  5.37% (P) and 2.69% (S) elastic at 144 PPW and 4.67% S-KV at 72 PPW,
  relative to the stated reference. S10938 showed 80.22% relative error
  at the operating 4 PPW control and 4.14% at 16 PPW under the stated
  benchmark conditions. Neither ramp resampling nor face-coefficient
  diagnostics qualify a grid. The 64 PPW campaign reached 0.609% against
  the reference at halved dt, but the paired temporal difference was
  0.2271% versus the 0.1% gate and the same-dt finer spatial control is
  missing. No grid qualifies. Preserve archive checksums and explicit
  path mappings. Use the [method](docs/validation/s10938_method.rst)
  and [reproduction guide](docs/validation/s10938_reproduction.rst).
- **Open investigations.** Keep S10938 thickness alternatives
  from DDS preparation, gain/window sensitivity,
  equivalent-delay internal bands, and cavity versus central density
  as separate controlled studies. The teeth 2D→1D benchmark is planned.
  Audit the 2D generator, check P–SV versus SH conventions and convergence,
  start with ideal operators, and separate angular redistribution, mode
  conversion and dissipation. Use flat interfaces only as idealized numerical
  controls. Progress from zero damping to KV and internal bands. Matrix banks
  alone leave generator verification open.

## 8. Installation and distribution checks

- **User objective.** Install a release in a clean environment and
  reproduce small examples from the same external collection.
- **Existing / partial / to develop.** Poetry quality checks, ordinary
  tests, Sphinx and prior wheel smoke checks exist. Shared external
  collection and full installed smoke coverage of the future script
  suite are to develop.
- **Inputs and products.** Wheel, declared dependencies, clean working
  directory, external manifest and small cases → install and entry
  checks, reproducible outputs, user documentation and failure messages
  for missing or incompatible data.
- **Migration.** Keep `poetry run python tools/check.py` as the entry to
  existing quality checks and reuse existing wheel and documentation
  commands. Move relevant fixture/example consumers to the single data
  collection before retiring duplicate data. Retain permanent tests for
  current behavior. Remove review-only scaffolding after its unique
  regression coverage has moved to an enduring test where needed.
- **Demonstration and acceptance.** Build and install the wheel outside the
  checkout, exercise import, help and small workflows, check package
  resources and external data resolution, and build English Sphinx docs
  with warnings as errors. Earlier local evidence includes 453 ordinary
  tests, a full Sphinx build and console/module wheel parity. Counts
  describe that snapshot and selections must not be added across
  overlapping runs. Remote CI and laboratory campaigns are separate.

## Review and open decisions

A review records the base, scope, changed contracts, migrations, removals,
checks and limitations. Keep one current entry per intervention. For a
numerically neutral change, compare affected traces, objectives, gradients,
restart artifacts and figures as applicable. For scientific changes,
declare operators, units, assumptions, thresholds and reference solutions
before running. Preserve current behavior until replacement consumers pass
the declared checks. See [AGENTS.md](AGENTS.md) for executable quality rules.

Open decisions include script names and CLI/configuration schemas, the
viewer interface and backend, the external collection location, distribution
and licensing, the identifiable calibration family and correction domain,
and the detailed HDF5 schema for the source, paired responses and loads.
The DDS coupling is contingent on calibration applicability and the
consistent forward/adjoint. Qualifying a grid and setting numeric
recovery thresholds depend on the declared mechanism and observables.

Historical detail is preserved in the retired local versions of
`refactoring_plan.md` and `validation_development_plan.md`, backed up
before this replacement. The verified archive is
`../lab_UW_history/retired-local-plans-f5c90a6.tar.gz` relative to the
checkout root (SHA-256
`9f66e91fe21e8010d86c4f4ebf04d0e103ad9110a433bb6a123b152aa6412a7b`).
The versioned history remains retrievable from Git. The local validation snapshot also contains the uncommitted
reorganization and S 100 ns results. No result or program is changed
by adopting this plan.
