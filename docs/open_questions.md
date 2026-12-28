# Open scientific questions

[Plan](../development_plan.md) · [Procedures](procedures.md)

Keep unresolved hypotheses here. The plan owns delivery order. Each entry
states a working choice and evidence that could change it. Record the data,
configuration and decision when resolving an entry. Escalate only if an
unresolved choice changes the scientific meaning of the current output.

## Observations and geometry

| ID | Working choice | Discriminating check |
|---|---|---|
| Q01 | Transfer fields from the last accepted inversion. Retain the existing 0.51 dx hysteresis per layer pending review. | Compare geometry updated on every measured shot versus selected shots only, including reversal and equal total node count. Report differences in interfaces and predictions. |
| Q02 | P and S can belong to one cycle yet have separate emission times. | Determine multiplexer offsets from timestamps or a timing experiment. Compare mechanical change over the offset with resolution during slip. |
| Q03 | Preserve measured clocks and synchronization evidence. Do not invent timing. | Compare nearest-sample pairing and interpolation, estimate offset and drift from sync events, test gaps and coverage boundaries. |

## Instrument and calibration

| ID | Working choice | Discriminating check |
|---|---|---|
| Q04 | Correct one excitation at a time with the chosen receiver fixed. Separate Tx/Rx identification remains uncertain. | Fit several measured drives jointly and predict a withheld drive. Test whether alternate port responses fit equally well. A failed common fit with nominal settings cannot establish nonlinearity. |
| Q05 | No automatic 83 ns shift. Treat steel as elastic and estimate its velocity. | Direct S phase fits over 3.5–5.2 MHz gave about 83 ns with zero intercept and 110 ns with a free intercept. Test measured thickness, echo spacing, reflection phase and timing origin before attributing delay. |
| Q06 | Keep residual scale at pair level unless independently constrained. | Check ADC conversion, gain settings and input voltage independently. Fix a normalization for source shape before estimating gain. Do not infer absolute impedance from unverified conversion. |
| Q07 | Compare plane waves and finite aperture. State area, polarization and surface conventions. | Check phase and amplitude versus echo order. Define how to isolate progressive particle velocity from the total interface field before claiming it as the identified excitation. |
| Q08 | Transfer calibration to DDS assuming comparable bonding, contacts and drive. | Perturb bond thickness, removable contact load, cable and circuit parameters over defensible ranges. Test correction support and λ against repeatability and withheld traces. Quantify effects on recovered profiles. |

## Inversion and interpretation

| ID | Working choice | Discriminating check |
|---|---|---|
| Q09 | Prescribe calibrated gain. Retain amplitude information in J₀. | Map sampled low-score regions in c, ρ and ν. Test whether density can be distinguished from attenuation and residual scale uncertainty. |
| Q10 | Start local campaigns with shared mirror profiles. Free profiles are a separate option. | Generate asymmetric truth and compare symmetric and free recovery. Test layer exchange and common travel time. |
| Q11 | Prescribe equal layer thickness from one declared mechanical column. | Vary total thickness error and unequal partition at fixed total. Compare induced changes in velocity, apparent localization and travel time. |
| Q12 | Use the previous accepted result as the initial profile. | Invert the same record from different earlier records. Quantify differences before choosing a parallel schedule. |
| Q13 | Use the lowest sampled global score initially. | Start from nearby points, broad valleys and distinct minima. Compare final fields, residuals and seed dependence. |
| Q14 | Record improvement, projected gradient and stop reason. Use noise for shot selection. | Repeat H0 after global initialization with fixed scale. Compare J₀, its square root, and field errors by iteration. Determine a defensible stopping rule. |
| Q15 | Interpret profiles at scales supported by the observations. | Vary zone width, contrast and position on a finer independent grid. Include uniform controls and equal-time alternatives. Later perturb recovered experimental profiles for publication. |
| Q16 | Start with one band and a fixed direct window per comparable series. | Check window coverage across the interval, frequency continuation, filter adjoint, spectral weighting and consistency between P and S observations. |

## H0 evidence to preserve

The archived noise-free case used assigned homogeneous initial values and refit
amplitude. It did not start at a sampled global minimum. Between steps 15 and
17 the relative waveform norm fell from 0.443% to 0.363% while relative ν error
rose from 17.23% to 25.93% over the 38 active nodes. Excluding numerical tooth
transitions, it rose from 16.63% to 22.21%. Preserve the distinction between
squared objective, waveform residual norm and parameter error. Use the archived
study and its original inputs for reproduction. Test the renewed workflow
separately before interpreting this as a property of the new inversions.

### DDS timing follow-up

- **Q02.** Test the assumed +1 ms multiplexer offset by comparing P and S amplitude-map changes during slip events.
- **Q03.** How should nonconsecutive trigger edges be selected and documented manually? Determine the origin of the systematic 0.52–0.60% difference between nominal and mechanical durations in four acquisitions. Quantify timing uncertainty during rapid variations, including deviations from uniform cadence.

### Interactive inspection (03)

- Which per-channel cutoff and conversion, if any, should be used for a
  calibrated SNR series in dB? The available peak ratio requires a cutoff.
- Which validated noise window and reference should drive the prototype's
  change/noise panel outside inversion? Adjacent differences are available
  separately. No adaptive inversion gate is inferred from them.
- Which direct windows should be used for R0102 calibration geometries
  missing from the example presets?
