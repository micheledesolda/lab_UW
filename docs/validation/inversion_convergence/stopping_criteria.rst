Inversion convergence 01 — stopping criteria
=============================================

Does a smaller waveform objective imply better material recovery?
The H0 example below shows a counterexample for viscosity. This reference
uses the synthetic DDS implementation at
``e3606e2d5563c9f68a71df27f75d693e351c5530``. Download the
:download:`reference archive <../../../results/validation/inversion_convergence/stopping_criteria.tar.gz>`.
Data paths refer to the extracted archive. Each publication figure in
``figures/`` has a 300 dpi PNG and a vector PDF. Ordinary builds read the
archive as a download without regenerating or unpacking it.

Experiment and observables
--------------------------

The fixed-density P-wave Kelvin–Voigt experiment uses the effective
surfaces, free boundaries, body force, velocity receiver and four-cell
interpolation radius from the archived script and the pinned
``tests/test_calibrated_gain.py::gain_case`` fixture. The two gaps are
0.12 cm each. The 183-node grid covers 2.04 cm with 182 intervals.
The simulation has 1,396 samples at 0.005 µs. Observations contain 280
samples from 0 to 6.975 µs at 0.025 µs. See ``experiment.json`` for the
assembly, numerical settings, environment and optimizer parameters.

F0 has homogeneous gouge. H0, F1 and HC0 have heterogeneous gouge.
F0 and H0 use the ordinary source from ``test_effective_surface_modeler._STF``,
a decaying sinusoid sin(4πt) exp(−3t) sampled every 0.01 µs on [0, 1.5).
Multiply its predicted trace by 1.4 to make the data. F1 and HC0 instead
use the fixture's synthetic steel calibration with a 0.5 µs source crop
and unit observation multiplier. The calibration uses a synthetic trace
scaled by 1.6. No experimental calibration or noise enters this test.

Use c in cm/µs, kinematic viscosity ν in cm²/µs and density in g/cm³.
Both interiors start at (0.36, 0.0002, 2.2). Generate truth at
(0.348, 0.00033, 2.2), including ramps in squared velocity and ν.
After ramp assignment, add (0.012, 0.00008) times
``(-1)**i * linspace(-1, 1, 11)`` to interior c and ν for heterogeneous
layer i = 1, 2. Do not regenerate ramps from those perturbed endpoints.
Density retains its initial field. The lower c bound is 0.09. Upper
bounds are 0.56 for SB1 and gap 1, 0.57 for CB1 and CB2, and 0.55
for gap 2 and SB2. Viscosity is nonnegative without a finite optimizer
upper bound. The clock design value 0.0006 is distinct from a fit bound.

Both errors use the **same 38 nodes**, including effective transition
properties. The following ranges are zero-based and inclusive.

=======================  ========  =====
Region                   Nodes     Count
=======================  ========  =====
SB1 (groove_sb1)         41–44         4
Gouge 1                  45–55        11
CB1 (groove_cb1)         56–59         4
CB2 (groove_cb2)         123–126       4
Gouge 2                  127–137      11
SB2 (groove_sb2)         138–141       4
=======================  ========  =====

For either field q the reported percentage is
:math:`100\|q_I-q_I^*\|_2/\|q_I^*\|_2` on this concatenated index set I.
Each node counts once with equal weight. Solid cores are excluded.
This is neither an interior-only metric nor an average of local percentages.

Evaluate on [2, 6] µs inclusive, without taper or trace normalization.
For interpolated raw prediction s and data d, fit
:math:`p=s\max(0,d^T s/(s^Ts+10^{-12}))` on this window. Apply the same
scale to the whole trace. With a unitary FFT on the window, use

.. math::

   J_\gamma=\frac{\|d-p\|_2^2}{\|d\|_2^2}
   +\gamma\left(1-\frac{|Fd|^T|Fp|}{\|d\|_2\|p\|_2}\right).

Only F1 uses γ = 1. The other cases use γ = 0. Column ``pg`` is the
infinity norm of the feasible projection of the negative gradient of
half J in the initial block-mean scaled coordinates. It is measured at
the reported state, including a separate terminal diagnostic if needed.

Stopping and cost
-----------------

The default gain threshold is max(0.001, 0.00001 J). A weaker first
step triggers joint and single-field gradient searches. Two consecutive
weak gains after checking recovery stop the run. The three divisors
reduce both coefficients, affecting recovery too. The ``off`` run sets
the weak-cycle limit to 41 for 40 iterations, preserving recovery,
projection, curvature, Armijo and the projected gradient test.
The ``stop_only_*`` comparisons retrospectively apply smaller thresholds
only to stopping along that trajectory. The historical alternating
baseline permits 220 iterations, starting with c. Initial c and ν
step limits are 0.0072 and 0.00001, halved after rejection with
thresholds at 1% of their initial values.

**Waveform objective and relative field errors versus process time** (``figures/convergence.pdf``).
Symbols distinguish gain stops from iteration caps. Neither establishes
stationarity. Lines connect complete iterations.

F, R and A count full forwards, receiver-only evaluations and adjoints.
Include the initial consistency check when enabled. Exclude data creation
and the additional terminal gradient. Discarded trials count unselected
evaluations, including expansions, excluding the initial consistency check.
Rejected iterations count cycles with no accepted update. Process CPU
seconds include diagnostic overhead through each completed iteration.
For each pair take the last complete state below or at the smaller final
budget, separately for CPU and F + R + A. Equal solve weights do not
imply equal costs. Single-run CPU values and CPU-selected iterations
are machine dependent.

H0 — accepted states with gain stopping disabled
------------------------------------------------

.. csv-table::
   :header: "Step", "Selected direction", "J", "c error %", "ν error %", "F/R/A"

   15, L-BFGS, 1.9620e-5, 1.52409, 17.2266, 16/264/15
   16, Viscosity gradient, 1.4793e-5, 1.52409, 23.3593, 17/288/16
   17, L-BFGS, 1.3172e-5, 1.52341, 25.9303, 18/308/17

**True and fitted c and nu for both gouge layers and transitions** (``figures/h0-profiles.pdf``).
Shading spans transition nodes to half-step boundaries. SB and CB
denote lateral and central block teeth. Coordinates are global.
Overlapping velocity profiles are expected, especially at 15 and 16.

At step 16 the viscosity-only rescue leaves c unchanged. Summing
the change in squared ν error over the 16 transition nodes accounts
for 55.23% of the total increase from 15 to 16 and 54.78% from 15
to 17. The remaining increase occurs inside the two gouge layers.
At node 41 the true ramp endpoint is zero while recovered ν rises
from about 0.000070 to 0.000117. An individual relative error there
would be undefined.

**Observed and fitted traces, full residuals and in-window detail** (``figures/h0-waveforms.pdf``).
Shaded times are excluded from J. Residuals are observed minus
scaled prediction in arbitrary amplitude units. The lower panel
enlarges the arrival within the fitted window.

The data and predictions use the same numerical model and grid.
This comparison cannot isolate nonuniqueness, scale compensation,
spatial resolution or the effect of independent transition updates.
It does not identify a universally preferable stopping rule.

Synthetic material recovery compares estimated fields with a chosen
truth. Numerical accuracy requires independent propagation references
or grid convergence. Experimental validity requires measured data and
independent checks of the physical assumptions. This study addresses
only the first question.

Extraction and verification
---------------------------

From the repository root in Bash, extract into a fresh temporary directory.
Keep the extracted data separate from the new campaign. The procedure
manifest identifies the reviewed script versions accompanying this archive.

.. code-block:: bash

   set -euo pipefail
   V="$PWD/validation/inversion_convergence/stopping_criteria"
   A="$PWD/results/validation/inversion_convergence/stopping_criteria.tar.gz"
   T="$(mktemp -d)"
   R="$T/reference"
   mkdir "$R"
   tar -xzf "$A" -C "$R"
   (cd "$R" && sha256sum -c SHA256SUMS)
   (cd "$V" && sha256sum -c "$R/provenance/procedures.sha256")

The archive contains the original 1,419 history rows, 128 matched rows,
historical PNG, prior reference input, H0 tables, English figures,
configuration and provenance. The source of the prior objective prefixes
in ``original/reference/results`` is c5be7e0. No solver code is vendored.

Replay after optimizer retirement
---------------------------------

Use a detached worktree at the **scientific** revision below. Keep V
pointing to the reviewed procedures in the main checkout. Use Python
3.12.3 and the reference worktree's Poetry lock file. Check versions
against ``experiment.json``. Keep assertions enabled. Both study and
H0 capture require the reference checkout. The instrumentation observes
the historical inversion in memory in a dedicated process. All scientific
calculations use the pinned library, including the retired optimizers.

.. code-block:: bash

   git worktree add --detach "$T/source" e3606e2d5563c9f68a71df27f75d693e351c5530
   export B="$T/campaign"
   mkdir "$B"
   (
       cd "$T/source"
       poetry install
       python_bin="$(poetry env info --executable)"
       export PYTHONPATH="$PWD:$PWD/tests" OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
       export NUMBA_CACHE_DIR="$T/cache" MPLCONFIGDIR="$T/mpl"
       "$python_bin" "$V/figures.py" "$R" "$T/publication"
       diff -qr "$R/figures" "$T/publication"
       jobs_to_wait=()
       for case in F0 F1 H0 HC0; do
           "$python_bin" "$V/study.py" "$case" &
           jobs_to_wait+=("$!")
       done
       for pid in "${jobs_to_wait[@]}"; do wait "$pid"; done
       "$python_bin" "$V/compare.py" "$R" "$B" "$T/tables"
       "$python_bin" "$V/verify.py" "$R" "$T/tables"
       "$python_bin" "$V/replay_h0.py" "$R" "$T/h0"
       diff -qr "$R/h0" "$T/h0"
   )
   git worktree remove "$T/source"

For an existing campaign, run only the comparison and verification
commands against its saved case folders. The 1,419 non-timing rows
and 64 solve-matched endpoints agree exactly in the recorded environment.
The other 64 CPU-selected endpoints remain historical measurements.
H0 capture checks 41 states before export, both field errors exactly
and J from the three residuals to relative tolerance 1e-13. The H0
tables contain 38 fitted nodes and 280 observation times. Rendering uses
the original CPU measurements and the shared PlotStyle font and palette.
Exact image bytes can depend on the rendering environment.

Provenance and packaging
------------------------

The original campaign script combined timing comparisons with a historical
plot. Only ``compare.py`` produces tables and only ``figures.py`` produces
publication figures. Two non-executable reverse diffs preserve the exact
historical generation and plotting sources without a nested archive
or a second runnable implementation. To audit those sources separately,
restore copies in scratch space using the matching reviewed procedures.

.. code-block:: bash

   mkdir "$T/historical"
   patch -s -o "$T/historical/study.py" "$V/study.py" < "$R/provenance/study.diff"
   patch -s -o "$T/historical/present.py" "$V/compare.py" < "$R/provenance/present.diff"
   (cd "$T/historical" && sha256sum -c "$R/provenance/campaign.sha256")

The historical scripts expect a copy of ``original/reference`` inside B.
They are retained solely for provenance. Use the reviewed procedures for
replay. Scratch space, logs, wavefields and caches can be discarded after
review.

Only for a manual reproducibility audit, repack the verified extraction
into a new file using GNU tar and gzip. Use regular non-executable data
files, directories and the paths in the manifest. No test or CI step
writes the committed archive.

.. code-block:: bash

   (
       cd "$R"
       export LC_ALL=C
       find . -type f ! -path ./SHA256SUMS -print0 | sort -z |
           xargs -0 sha256sum > SHA256SUMS
       tar --format=ustar --sort=name --mtime=@0 --owner=0 --group=0 \
           --numeric-owner --mode='u=rwX,go=rX' -cf - . |
           gzip -n -9 > "$T/repacked.tar.gz"
   )
   cmp "$A" "$T/repacked.tar.gz"
