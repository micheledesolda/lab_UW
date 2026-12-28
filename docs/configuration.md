# Configuration guide

[Plan](../development_plan.md) · [Procedures](procedures.md) · [Questions](open_questions.md)

## Reading this guide

This is the initial design reference. The existing inspection example below
uses actual keys. The remaining tables describe decisions and ownership for
the target implementation. They are not yet runnable schema definitions.
Publish the exact field reference in the same commit as each implemented option.
Do not invent defaults for missing measurements.

Use standard JSON, without comments, duplicate keys, NaN or Infinity. Use
JSON null only for explicitly optional settings. Report an invalid option
with its full key path, supplied value and expected units or allowed range.
A numerical zero can be meaningful. Preserve the difference between zero,
an omitted field and an unknown physical quantity.

## Entry points

| Script | Target configuration | Directory | Scientific inputs |
|---|---|---|---|
| inspect_waveforms.py | InspectionConfig | configs/inspection/ | Mistras recording, optional mechanical data |
| calibration.py | CalibrationConfig | configs/calibration/ | Reference observations, hardware catalogs and drive |
| global_inversion.py | GlobalInversionConfig | configs/global_inversion/ | Selected interval and compatible calibration |
| local_inversion.py | LocalInversionConfig | configs/local_inversion/ | Selection, calibration and corresponding global result |

Each configuration supports from_file(path), from_dict(settings) and to_dict().
Validate the same options for the browser and scripts. Store resolved values
with the product, including defaults and input identities. Preserve the
meaning of relative paths when reopening a project elsewhere. Distinguish
user-supplied values from values resolved from catalogs and products.

## Inspection

Example excerpt from configs/inspection/default.json. It requires the other
sections of the complete file. It describes one acquisition setup.

```json
{
  "selection": {
    "channels": null,
    "number_of_example_waveforms": 30,
    "example_indices": null,
    "windows_us": {"ch1": [15.0, 18.7]}
  }
}
```

| Key | Type and units | Meaning in the example |
|---|---|---|
| selection.channels | array of channel names or null | Null leaves all channels available. |
| selection.number_of_example_waveforms | positive integer | Request 30 examples for inspection. This does not select 30 records for inversion. |
| selection.example_indices | array of record indices or null | No explicit examples supplied. |
| selection.windows_us | channel to increasing pair, µs | Direct packet limits relative to the waveform origin. Check coverage per channel. |
| processing.freq_min, processing.freq_max | optional cutoffs, MHz | The example uses null and 5. Require positive supplied cutoffs below Nyquist, lower below upper when both are given. |
| processing.filter_order | positive integer | Example 4. Filter full traces before windowing. |

Keep display examples, eligibility and records selected for inversion separate.
Document time in seconds for experiment intervals. For adaptive selection
state the SNR definition, noise window, change statistic and comparison
record. A zero change threshold admits all otherwise eligible records.
Keep original time and amplitude samples in the selected dataset.

## Calibration

| Setting | Meaning and constraints |
|---|---|
| Reference block, installed ports and channel | Match the observation and selected wave type. A catalog entry does not assign a permanent Tx/Rx role. |
| Drive | Signed voltage in V, time in s for VoltageProfile. State command, Thévenin or terminal reference. A nominal −70 V, 100 ns plateau corresponds to −70 and 1e−7 in SI. |
| Physical quantities | Use the units declared by each interface. Convert between catalog, SI and solver units once. Unknown bond thickness remains unknown until an assumption is supplied. |
| Steel | Elastic, ν = 0. Record measured path length and velocity estimate. Do not impose a latency inferred from one direct phase fit. |
| Propagation | Plane wave or finite aperture. State contact area, orientation, load and sign hypotheses. |
| Correction | One excitation at a time. Record causal support, reference waveform, regularization operator, nonnegative λ, held-out records, scale and validity band. |

Hardware data remain in configs/modeling/materials.json, blocks.json and
instruments.json. Preserve resolved identifiers and the physical values used.

## Global inversion

| Setting | Meaning and constraints |
|---|---|
| Channel and interval | Start at the first selected record. A separate interval requires a separate search. |
| thickness_column | Default lt_ec_mm. Alternative rgt_lt_mm requires explicit choice. Require a positive finite value. A reading of 0.8 mm gives 0.08 cm per layer. |
| Search axes | Prescribe values or sample finite ranges of positive c (cm/µs), positive ρ (g/cm³) and nonnegative ν (cm²/µs). Initial layers share each property. |
| Filter and window | Select the comparison band within calibration validity. Window in µs relative to emission, fixed across candidates. |
| Objective | Default spectral weight zero gives squared relative waveform residual. No independent normalization of each trace. |
| Grid and clock | Resolve spatial and temporal steps with stability and resolution checks. Store actual steps, geometry and sampling. |

## Local inversion

| Setting | Meaning and constraints |
|---|---|
| Physical seed | Reconstruct the global winner on the local grid and reevaluate the score before the first update. |
| Discretization | May differ from global. Freeze the local numerical problem for exact restart. |
| Active parameters | Set c, ρ and ν independently. Preserve inactive fields and enforce bounds in declared units. |
| Profile symmetry | Shared profiles measured from each outer block toward the center by default. Free profiles require a separate campaign. |
| Iteration budget | May be extended on the same pending problem. Report actual accepted updates and stop reason. |
| Restart | Verify product ancestry, observation, scientific parameters, operators and stored numerical state. A changed scientific choice starts a new product. |

## Documentation checks

For every implemented field document its exact dotted path, type, unit,
default or required status, admissible values, dependencies, effect on
the calculation, applicable equation and a valid example. Use the same
field anchors for browser help. Check documented keys against the public
schema in both directions. Validate examples and round-trip resolved
settings through JSON. Verify that products cannot silently override
measured values, acquisition identity or prescribed calibration gain.

## Settings visible to the scientist

These tables constrain the controls to expose. Exact new JSON spellings
are deferred to each schema. Preserve case, index origin and units in the
documentation. Do not copy one procedure's full settings into another as
editable defaults. Record inherited values as provenance.

| Inspection control | Effect and ownership |
|---|---|
| Input files or project folder | Choose bench or DDS data. Resolve available channels and show acquisition provenance. |
| Time alignment | Source clocks, measured anchors, channel offsets, pairing rule and coverage. Make missing evidence visible. |
| Mechanical intervals | Define separate datasets and independent starting shots. Browse outside them without changing selection. |
| Signal and noise bounds | Per-channel windows in µs. Display pre-event samples and the actual samples used. |
| SNR and change | Document the statistic, units, threshold and reference. Changing the variation threshold to zero accepts all eligible shots. |
| Selection mode | All, uniform count, adaptive or explicit IDs. Preserve exclusion reasons, channel policy and achieved count. |
| Output | Selected dataset and figures independently selectable. Display limits never decimate the saved waveform. |

| Calibration control | Effect and ownership |
|---|---|
| Repeat allocation | Training, parameter selection and held-out verification IDs within a matching drive group |
| Electrical drive | Generator, connection and cable IDs when known, waveform, reference, polarity and timing uncertainty |
| Echo analysis | Direct window, nominal spacing from measured thickness and speed, independent lag range, usable orders and phase band |
| Physical exploration | Analytical hypothesis, plate, adhesive and circuit choices, uncertainty, active bounded parameters and case to keep |
| Numerical transfer | Steel grid, clock, force or acceleration convention, observation operator, temporal support and matching band |
| Correction | Whether needed, prior, λ candidates, timing and residual gain conventions, acceptance evidence and selected case |
| Product | One HDF5 with distinct excitation conditions and independently readable analytical and corrected responses |

| Global and local control | Permitted change |
|---|---|
| Parent products | Select IDs explicitly. Reject inconsistent channel, interval, observation or drive. Bind actual DDS mounts once. |
| Sampling and filter | Choose one band for a run. Refilter original observations and predictions consistently. Record complete filter parameters. |
| Direct window | Choose before candidate evaluation. Preserve one fixed range across a comparison series. State inclusive endpoints and taper. |
| Forward | Grid, clock, embedding, spatial weights and measured quantity. Reevaluate the physical seed after any allowed cross-stage change. |
| Parameter family | Active c, ρ, ν and fixed values, model, bounds and units. Global axes are explicit. Local symmetry is a campaign choice. |
| Search and diagnostics | Retain invalid candidates with reason. Distinguish the sampled minimum from a continuous optimum. |
| Local optimizer | Bounds, memory, iteration budget and verified stop criteria. Extend the budget without silently changing the scientific problem. |
| Restart | Resume the verified pending state or start an independent optimization. Record which operation occurred. |
| Figures | Named product and record IDs, axis coordinates, limits, overlays, hidden dimensions, units and export profile |

## Remaining keys in the supplied inspection example

These are observed example values. The user can change paths and display
options independently of the scientific settings. Preserve the supported
operational semantics when migrating inspection.

| Key | Example | Meaning |
|---|---|---|
| input.data_root | ../../.. | Root for resolving acquisition locations |
| input.files | List of relative TSV paths | Explicit files selected for inspection |
| input.experiment | null | No named experiment used in this example |
| output.output_directory | Relative directory | Destination of exported figures |
| output.image_types | Array of identifiers | Visible outputs, listed in [inspection](procedures.md#selection-decisions) |
| processing.spectrum_max_mhz | 8.0 | Spectral output limit in MHz, distinct from the filter cutoff |
| processing.spectral_remove_mean | true | Remove mean for spectral estimation |
| processing.spectral_taper_fraction | 0.1 | Fraction used by spectral taper |
| processing.spectral_zero_padding_factor | 4 | Increase frequency sampling without adding physical resolution |
| processing.processing_memory_mb | 32 | Working memory setting in MB |
| processing.processing_block_rows | 128 | Number of rows requested per processing block |
| processing.cache_directory | null | No explicit cache directory |
| processing.acquisition_time_unit | s | Experimental clock unit, distinct from waveform time |
| plots.number_of_overlay_waveforms | 12 | Displayed overlays |
| plots.show_phase_spectrum | true | Include spectral phase |
| plots.show_filter_response | false | Hide the filter response overlay |
| plots.map_max_columns | 1600 | Display column limit |
| plots.map_max_rows | 1024 | Display row limit |
| plots.format | .png | Primary graphic file extension |
| plots.dpi | 300 | Raster output resolution in dots per inch |
| plots.additional_formats | [] | No secondary exports requested |
| plots.pdf_raster_dpi | 150 | Resolution of rasterized components in PDF |
