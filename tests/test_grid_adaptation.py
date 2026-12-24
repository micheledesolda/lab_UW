"""Fixed-step DDS adaptation and independent numerical initialization."""

import gc
import weakref
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from lab_uw.data_io.adaptive_results import enrich_local_checkpoint
from lab_uw.data_io.block_metadata import BlockMetadataHandler
from lab_uw.data_io.ultrasonic import UltrasonicDataHandler
from lab_uw.modeling.dds import DDS
from lab_uw.modeling.geometry import solid_assembly
from lab_uw.modeling.grid import Grid1D
from lab_uw.modeling.materials import MaterialModel1D
from lab_uw.modeling.medium import GougeLayer, HomogeneousMedium
from lab_uw.modeling.modeler import UltrasonicModeler

DX = 1 / 64
BLOCKS = ("MDS_side1", "central_block_titanium", "MDS_side2")


def catalog():
    return BlockMetadataHandler.open(
        Path(__file__).parents[1] / "configs/modeling/blocks.json"
    )


def specimen():
    blocks = catalog()
    left, center, right = [HomogeneousMedium.from_metadata(blocks[k]) for k in BLOCKS]
    gap = GougeLayer(8 * DX, rho=1.9, c_s=0.14, nu=0.0002)
    return DDS(
        replace(left, bonding_to_tips_cm=1.0, tooth_height_cm=4 * DX),
        gap,
        replace(center, tooth_height_cm=4 * DX),
        gap,
        replace(right, bonding_to_tips_cm=0.75, tooth_height_cm=4 * DX),
    )


def fields(grid):
    x = grid.spatial_axis
    return MaterialModel1D(
        grid, velocity=0.12 + x * 0.02, density=1.8 + x * 0.1, nu=x * 0.0001
    )


def prepared(*, frequency=2.0, max_velocity=0.32):
    blocks = catalog()
    assembly = solid_assembly(
        [blocks[k] for k in BLOCKS],
        [blocks.mounted_sensor(k, "S") for k in BLOCKS[::2]],
        "_s",
        "effective_surface",
    )
    assembly.update(
        sample_dimensions=[1.615, 0.125, 3.0, 0.125, 1.615], density_model_enabled=True
    )
    for i in [1, 2]:
        assembly[f"gouge_thickness_{i}"] = 0.125
        assembly[f"gouge_velocity_{i}"] = 0.14
        assembly[f"gouge_damping_{i}"] = 0.0002
        assembly[f"gouge_density_{i}"] = 1.9
    t = np.arange(0.0, 2.0, 0.025)
    model = UltrasonicModeler()
    model.forward_simulation(
        geometry_type="dds",
        observed_time=t,
        observed_waveform=np.sin(t),
        stf_handler=UltrasonicDataHandler(
            waveform_data=np.sin(10 * t), metadata={"time_ax_waveform": t}
        ),
        frequency_cutoff=frequency,
        minimum_velocity=0.1,
        maximum_velocity=max_velocity,
        maximum_damping=0.0005,
        assembly_dict=assembly,
        misfit_interval=np.arange(t.size),
        embedding_mode="effective_surface",
        points_per_wavelength=4,
        normalize_waveform=False,
    )
    return model


@pytest.mark.parametrize(
    "a,b", [(8, 8), (6, 6), (5, 7), (9, 9), (11, 10), (10, 6), (6, 10)]
)
@pytest.mark.parametrize("embedding", ["effective_surface", "legacy_stack"])
def test_affine_keeps_blocks_and_interpolates_both_layers(a, b, embedding):
    dds = specimen()
    old = Grid1D.from_medium(dds, dx=DX, embedding=embedding)
    model = fields(old)
    new = old.adapt(dds.with_gouge_thicknesses(a * DX, b * DX))
    trial = model.transfer_to(new)
    assert new.dx == DX and new.interval_count == old.interval_count + a + b - 16
    for name, shift in [
        ("side_block_1", 0),
        ("central_block", a - 8),
        ("side_block_2", a + b - 16),
    ]:
        np.testing.assert_array_equal(
            new.region_coordinates(name), old.region_coordinates(name) + shift * DX
        )
    for key in ("velocity_array", "damping_array", "density_array"):
        before, after = getattr(model, key), getattr(trial, key)
        assert not np.shares_memory(before, after)
        for name in old.region_names:
            expected = before[old.region_indices(name)]
            if name.startswith("gouge_"):
                expected = np.interp(
                    new.normalized_position(name),
                    old.normalized_position(name),
                    expected,
                )
            np.testing.assert_array_equal(after[new.region_indices(name)], expected)


def test_hysteresis_and_repeated_subcell_changes():
    dds = specimen()
    old = Grid1D.from_medium(dds, dx=DX)
    low = old.adapt(dds.with_gouge_thicknesses(6 * DX, 7 * DX))
    for h in (6.1, 6.3, 6.5, 6.51):
        low = low.adapt(dds.with_gouge_thicknesses(h * DX, (13 - h) * DX))
        assert low.medium.gouge1.length_cm == h * DX
        assert low.region_thickness_cm("gouge_1") == 6 * DX
        assert low.region_thickness_cm("gouge_2") == 7 * DX
    assert (
        low.adapt(dds.with_gouge_thicknesses(6.52 * DX, 6.48 * DX)).interval_count
        == low.interval_count
    )


def test_restriction_matches_historical_deletion():
    dds = specimen()
    grid = Grid1D.from_medium(dds, dx=DX)
    model = fields(grid)
    target = dds.with_gouge_thicknesses(6 * DX, 4 * DX)
    new = grid.adapt(target)
    trial = model.transfer_to(new, "central_boundary")
    removed = np.r_[grid.idx_dict["gouge_1"][-2:], grid.idx_dict["gouge_2"][:4]]
    for key in ("velocity_array", "damping_array", "density_array"):
        np.testing.assert_array_equal(
            np.delete(getattr(model, key), removed), getattr(trial, key)
        )
    np.testing.assert_array_equal(
        new.spatial_axis, np.arange(grid.total_grid_points - 6) * DX
    )
    with pytest.raises(ValueError, match="insertion"):
        trial.transfer_to(new.adapt(dds), "central_boundary")


def test_same_shape_is_insufficient_and_unchanged_samples_are_exact():
    dds = specimen()
    grid = Grid1D.from_medium(dds, dx=DX)
    next_grid = grid.adapt(dds.with_gouge_thicknesses(8.2 * DX, 7.8 * DX))
    unrelated = Grid1D.from_medium(dds.with_gouge_thicknesses(7 * DX, 9 * DX), dx=DX)
    with pytest.raises(ValueError, match="origin"):
        fields(unrelated).transfer_to(next_grid)
    with patch("numpy.interp", side_effect=AssertionError):
        np.testing.assert_array_equal(
            fields(grid).transfer_to(next_grid).velocity_array,
            fields(grid).velocity_array,
        )
    next_grid.idx_dict["gouge_1"][0] += 1
    with pytest.raises(ValueError, match="origin"):
        fields(grid).transfer_to(next_grid)


def test_singleton_constant_extension_and_missing_samples():
    dds = specimen()
    grid = Grid1D.from_medium(dds.with_gouge_thicknesses(DX, DX), dx=DX)
    new = grid.adapt(dds)
    result = fields(grid).transfer_to(new)
    for name in ("gouge_1", "gouge_2"):
        np.testing.assert_array_equal(
            result.velocity_array[new.idx_dict[name]],
            fields(grid).velocity_array[grid.idx_dict[name][0]],
        )
    tiny = dds.with_gouge_thicknesses(0.2 * DX, 0.2 * DX)
    coarse = Grid1D.from_medium(tiny, intervals=11)
    with pytest.raises(ValueError, match="samples"):
        fields(coarse).transfer_to(coarse.adapt(tiny))


def test_modeler_replacement_is_atomic_and_releases_old_grid():
    model = prepared()
    ref = weakref.ref(model.grid_handler)
    accepted = model.wavefield_forward.copy()
    state = enrich_local_checkpoint({}, model)["restart_runtime"]["grid"]
    assert "medium" not in state and not any(k.startswith("_") for k in state)
    for h in (0.09, 0.15, 0.125):
        target = model.medium.with_gouge_thicknesses(h, h)
        candidate = model.with_medium(target)
        assert candidate.wavefield_forward is candidate.synthetic_waveform is None
        np.testing.assert_array_equal(
            candidate.source_handler.time_function, model.source_handler.time_function
        )
        assert candidate.receiver_handler.position == pytest.approx(
            candidate.grid_handler.length_cm
        )
        assert candidate.source_handler.position == model.source_handler.position
        for key in ("source_handler", "receiver_handler"):
            old = getattr(model, key).spatial_function
            new = getattr(candidate, key).spatial_function
            np.testing.assert_array_equal(old[old != 0], new[new != 0])
    model.receiver_handler.spatial_function[0] = 1.0
    with pytest.raises(ValueError, match="support"):
        model.with_medium(target)
    np.testing.assert_array_equal(model.wavefield_forward, accepted)
    del model
    gc.collect()
    assert ref() is None


def test_half_steps_round_to_even_outside_deadband():
    dds = specimen()
    grid = Grid1D.from_medium(dds, dx=DX)
    seven = grid.adapt(dds.with_gouge_thicknesses(7 * DX, 7 * DX))
    mixed = seven.adapt(dds.with_gouge_thicknesses(5.5 * DX, 8.5 * DX))
    assert mixed.region_thickness_cm("gouge_1") == 6 * DX
    assert mixed.region_thickness_cm("gouge_2") == 8 * DX


def test_repeated_transfer_preserves_constants_and_rejects_stale_grid():
    dds = specimen()
    grid = Grid1D.from_medium(dds, dx=DX)
    model = MaterialModel1D.from_medium(dds, grid, wave_type="S")
    for n in (11, 4, 8) * 10:
        grid = grid.adapt(dds.with_gouge_thicknesses(n * DX, (16 - n) * DX))
        model = model.transfer_to(grid)
        for name in ("gouge_1", "gouge_2"):
            np.testing.assert_array_equal(
                model.velocity_array[grid.idx_dict[name]], 0.14
            )
    grid.spatial_axis[1] += DX / 3
    with pytest.raises(ValueError, match="Modified grid"):
        grid.adapt(dds)


def test_failed_stability_check_preserves_prepared_model():
    model = prepared()
    model.sim_time_handler.dt *= 10
    before = model.velocity_model_handler.velocity_array.copy()
    with pytest.raises(ValueError, match="stability"):
        model.with_medium(model.medium.with_gouge_thicknesses(0.2, 0.2))
    np.testing.assert_array_equal(model.velocity_model_handler.velocity_array, before)
    assert model.medium.gouge1.length_cm == 0.125


@pytest.mark.parametrize("embedding", ["effective_surface", "legacy_stack"])
@pytest.mark.parametrize(
    "pair,count",
    [
        ((0.06, 0.06), 508),
        ((0.09, 0.09), 514),
        ((0.06, 0.09812934), 512),
        ((0.0791, 0.0791), 512),
    ],
)
def test_record_10938_reconstructs_on_realized_partition(pair, count, embedding):
    blocks = catalog()
    a, b, c = [HomogeneousMedium.from_metadata(blocks[k]) for k in BLOCKS]
    gap = GougeLayer(0.7906467018815103 / 10, rho=1.9, c_s=0.14, nu=0.0002)
    medium = DDS(a, gap, b, gap, c)
    grid = Grid1D.from_medium(medium, intervals=512, embedding=embedding)
    model = MaterialModel1D.from_medium(medium, grid, wave_type="S")
    target = medium.with_gouge_thicknesses(*pair)
    adapted = grid.adapt(target)
    assert adapted.interval_count == count
    transferred = model.transfer_to(adapted)
    rebuilt = MaterialModel1D.from_medium(target, adapted, wave_type="S")
    assert rebuilt.grid is adapted
    for key in ("velocity_array", "density_array", "damping_array"):
        np.testing.assert_array_equal(getattr(transferred, key), getattr(rebuilt, key))
    wrong = target.with_gouge_thicknesses(np.nextafter(pair[0], np.inf), pair[1])
    with pytest.raises(ValueError, match="regions"):
        MaterialModel1D.from_medium(wrong, adapted, wave_type="S")


@pytest.mark.parametrize("component", ["axis", "partition", "offset", "origin"])
def test_reconstruction_rejects_modified_adaptation(component):
    dds = specimen()
    grid = Grid1D.from_medium(dds, dx=DX).adapt(dds)
    if component == "axis":
        grid.spatial_axis[1] = np.nextafter(DX, np.inf)
    elif component == "partition":
        grid.idx_dict["groove_cb1"][0] += 1
    elif component == "offset":
        grid._offsets[3] += 1
    else:
        grid._origin = None
    with pytest.raises(ValueError, match="partition"):
        MaterialModel1D.from_medium(dds, grid, wave_type="S")


@pytest.mark.parametrize(
    "change",
    [
        dict(c_s=0.20),
        dict(c_p=0.25),
        dict(rho=2.3),
        dict(nu=0.0003),
        dict(normalized_position=[0, 1], c_s=[0.14, 0.20]),
    ],
)
def test_geometry_transfer_rejects_new_prescriptions_in_either_layer(change):
    dds = specimen()
    grid = Grid1D.from_medium(dds, dx=DX)
    changed = dds.gouge1.with_properties(**change)
    with pytest.raises(ValueError, match="gouge1"):
        grid.adapt(dds.with_gouges(changed, dds.gouge2))
    with pytest.raises(ValueError, match="gouge2"):
        grid.adapt(replace(dds, gouge2=replace(changed, thickness_cm=6 * DX)))


def test_modeler_rejects_replacement_but_keeps_independent_estimates():
    accepted = prepared()
    dds = accepted.medium
    old = accepted.velocity_model_handler
    velocity = old.velocity_array.copy()
    velocity[old.idx_dict["gouge_1"]] = 0.17
    velocity[old.idx_dict["groove_cb1"]] = 0.19
    accepted.velocity_model_handler = old.with_properties(velocity=velocity)
    changed = dds.with_gouges(dds.gouge1.with_properties(c_s=0.20), dds.gouge2)
    with pytest.raises(ValueError, match="from_medium"):
        accepted.with_medium(changed)
    assert accepted.medium is dds
    np.testing.assert_array_equal(
        accepted.velocity_model_handler.velocity_array, velocity
    )
    candidate = accepted.with_medium(dds.with_gouge_thicknesses(0.09, 0.15))
    fields = candidate.velocity_model_handler
    np.testing.assert_array_equal(
        fields.velocity_array[fields.idx_dict["gouge_1"]], 0.17
    )
    np.testing.assert_array_equal(
        fields.velocity_array[fields.idx_dict["groove_cb1"]], 0.19
    )
    target = candidate.medium.with_gouges(
        replace(changed.gouge1, thickness_cm=0.09), candidate.medium.gouge2
    )
    rebuilt = MaterialModel1D.from_medium(target, fields.grid, wave_type="S")
    assert fields.grid.medium.gouge1.c_s == 0.14
    assert rebuilt.grid.medium is target
    np.testing.assert_array_equal(
        rebuilt.velocity_array[rebuilt.idx_dict["gouge_1"]], 0.20
    )
    next_grid = rebuilt.grid.adapt(target.with_gouge_thicknesses(0.08, 0.14))
    rebuilt.transfer_to(next_grid)
    with pytest.raises(ValueError, match="origin"):
        fields.transfer_to(next_grid)


def test_direct_transfer_uses_published_hysteresis_without_smoothing():
    """A narrow peak survives a skipped contraction and return to the donor grid."""
    medium = specimen()
    donor = Grid1D.from_medium(medium, dx=DX)
    model = fields(donor)
    peak = donor.idx_dict["gouge_1"][3]
    model.velocity_array[peak] += 0.1
    short = donor.adapt(medium.with_gouge_thicknesses(6 * DX, 10 * DX))
    assert short.interval_count == donor.interval_count
    current = donor.adapt(
        medium.with_gouge_thicknesses(6.51 * DX, 9.49 * DX), hysteresis_grid=short
    )
    np.testing.assert_array_equal(current.layer_starts, short.layer_starts)
    trial = model.transfer_to(current)
    for name in donor.transition_regions:
        np.testing.assert_array_equal(
            trial.velocity_array[current.idx_dict[name]],
            model.velocity_array[donor.idx_dict[name]],
        )
    final = donor.adapt(medium, hysteresis_grid=current)
    np.testing.assert_array_equal(
        model.transfer_to(final).velocity_array, model.velocity_array
    )
    chained = trial.transfer_to(current.adapt(medium))
    assert chained.velocity_array[peak] < model.velocity_array[peak]
    other = Grid1D.from_medium(medium, dx=DX)
    with pytest.raises(ValueError, match="origin"):
        donor.adapt(medium, hysteresis_grid=other)
