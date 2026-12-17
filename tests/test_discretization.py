"""Numerical sampling and material ownership independently of an optimizer."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lab_uw.data_io.block_metadata import BlockMetadataHandler
from lab_uw.modeling.dds import DDS
from lab_uw.modeling.grid import Grid1D, SimulationTime
from lab_uw.modeling.materials import MaterialModel1D
from lab_uw.modeling.medium import GougeLayer, HomogeneousMedium


@pytest.fixture
def catalog():
    path = Path(__file__).resolve().parents[1] / "configs/modeling/blocks.json"
    return BlockMetadataHandler.open(path)


@pytest.fixture
def steel(catalog):
    return HomogeneousMedium.from_metadata(catalog["steel_reference_Q80"])


@pytest.fixture
def medium(catalog):
    a, b, c = (
        HomogeneousMedium.from_metadata(catalog[key])
        for key in ("MDS_side1", "central_block_titanium", "MDS_side2")
    )
    layer = GougeLayer(0.7906467018815103 / 10, rho=1.9, c_s=0.14, nu=0.0002)
    return DDS(a, layer, b, layer, c)


def test_closed_homogeneous_grid_and_equivalent_resolutions(steel):
    automatic = Grid1D.from_medium(
        steel, minimum_velocity=0.3, maximum_frequency=2.0, points_per_wavelength=10
    )
    requested = Grid1D.from_medium(steel, dx=0.015)
    count = Grid1D.from_medium(steel, intervals=334)
    for grid in automatic, requested, count:
        assert grid.length_cm == steel.length_cm == 5.0
        assert grid.interval_count == 334
        assert grid.total_grid_points == 335
        assert grid.dx == 5.0 / 334
        np.testing.assert_array_equal(grid.spatial_axis, count.spatial_axis)
        model = MaterialModel1D.from_medium(steel, grid, wave_type="S")
        np.testing.assert_array_equal(model.velocity_array, steel.c_s)
        np.testing.assert_array_equal(model.density_array, steel.rho)
        np.testing.assert_array_equal(model.damping_array, 0.0)
    assert automatic.requested_dx == requested.requested_dx == 0.015
    assert requested.dx < requested.requested_dx
    assert count.requested_dx is None


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"dx": 0.0},
        {"dx": np.inf},
        {"intervals": True},
        {"intervals": 1},
        {"intervals": 3.5},
        {"intervals": 10, "dx": 0.1},
        {"minimum_velocity": 1.0},
        {"minimum_velocity": 0.2, "maximum_frequency": 2, "points_per_wavelength": 1},
        {"intervals": 20, "pzt_thickness_cm": 0.05},
    ],
)
def test_resolution_must_be_unique_and_physical(steel, options):
    with pytest.raises(ValueError):
        Grid1D.from_medium(steel, **options)


@pytest.mark.parametrize("nu", [0.0, 0.0002, 0.01])
def test_clock_closes_on_observation_samples(nu):
    t = 2.0 + np.arange(81) * 0.025
    auto = SimulationTime(t, 0.01, 0.32, maximum_nu=nu)
    fixed = SimulationTime(t, 0.01, 0.32, maximum_nu=nu, dt=auto.dt)
    assert fixed.maximum_nu == nu
    assert fixed.dt <= fixed.maximum_dt
    assert (0.32 * fixed.dt) ** 2 + 2 * nu * fixed.dt <= (
        fixed.dx * fixed.cfl_factor
    ) ** 2
    np.testing.assert_array_equal(fixed.simulation_time, auto.simulation_time)
    indices = np.rint((t - t[0]) / auto.dt).astype(int)
    np.testing.assert_allclose(
        fixed.simulation_time[indices], t - t[0], rtol=0, atol=1.0e-12
    )


def test_clock_rejects_instability_and_incompatible_observation_times():
    t = np.array([0.0, 0.025, 0.05])
    with pytest.raises(ValueError, match="stability"):
        SimulationTime(t, 0.01, 0.32, maximum_nu=0.01, dt=0.005)
    with pytest.raises(ValueError, match="align"):
        SimulationTime(t, 0.01, 0.32, dt=0.004)
    for time in ([0.0, np.inf], [1.0, 1.0], [2.0, 1.0], [[0.0, 1.0]]):
        with pytest.raises(ValueError):
            SimulationTime(time, 0.01, 0.32)
    for options in (dict(maximum_nu=-1.0), dict(dt=0.0), dict(cfl_factor=1.1)):
        with pytest.raises(ValueError):
            SimulationTime(t, 0.01, 0.32, **options)


def test_record_10938_region_memberships_and_intrinsic_coordinates(medium):
    grid = Grid1D.from_medium(
        medium, minimum_velocity=0.1, maximum_frequency=2.0, points_per_wavelength=4
    )
    assert grid.interval_count == 512
    assert len(grid.region_names) == 9 and len(grid.transition_regions) == 4
    np.testing.assert_array_equal(
        grid.layer_starts[:-1], medium.region_boundaries_cm[:-1]
    )
    indices = np.concatenate([grid.region_indices(k) for k in grid.region_names])
    np.testing.assert_array_equal(indices, np.arange(513))
    np.testing.assert_array_equal(grid.region_indices("gouge_1"), np.arange(130, 136))
    xi = grid.normalized_position("gouge_1")
    assert 0 < xi[0] < xi[-1] < 1
    assert medium.gouge1.thickness_cm / grid.dx == pytest.approx(6.336927288)
    assert grid.region_indices("pzt_1").size == 0


def test_profiles_are_sampled_in_physical_space_and_trials_do_not_mutate(medium):
    layer = medium.gouge1.with_properties(
        normalized_position=[0, 0.25, 1],
        c_s=[0.12, 0.16, 0.135],
        rho=[1.8, 2.0, 2.2],
        nu=[0.0001, 0.0004, 0.0002],
    )
    updated = medium.with_gouges(layer, medium.gouge2)
    grid = Grid1D.from_medium(medium, intervals=512)
    model = MaterialModel1D.from_medium(updated, grid, wave_type="S")
    indices = grid.region_indices("gouge_1")
    xi = (grid.spatial_axis[indices] - 1.615) / layer.thickness_cm
    for field, values in (
        (model.velocity_array, layer.c_s),
        (model.density_array, layer.rho),
        (model.damping_array, layer.nu),
    ):
        expected = np.interp(xi, layer.normalized_position, values)
        np.testing.assert_allclose(field[indices], expected, rtol=1.0e-13)
    ramp = grid.region_indices("groove_sb1")
    velocity = model.velocity_array.copy()
    velocity[ramp] = 0.2
    trial = model.with_properties(velocity=velocity)
    velocity[:] = 1.0
    np.testing.assert_array_equal(trial.velocity_array[ramp], 0.2)
    assert not np.shares_memory(trial.density_array, model.density_array)
    assert not np.shares_memory(trial.damping_array, model.damping_array)
    assert model.velocity_array[ramp[0]] == medium.side1.c_s
    assert model.velocity_array[ramp[-1]] == model.velocity_array[indices[0]]
    assert trial.grid is model.grid
    with pytest.raises(ValueError):
        model.with_properties(nu=np.ones(3))


def test_grid_reuse_requires_the_same_physical_partition(medium):
    grid = Grid1D.from_medium(medium, intervals=512)
    new = medium.with_gouge_thicknesses(0.07, medium.total_gouge_thickness_cm - 0.07)
    with pytest.raises(ValueError, match="regions"):
        MaterialModel1D.from_medium(new, grid, wave_type="S")
    layer = medium.gouge1.with_properties(
        normalized_position=[0.3, 0.7], c_s=[0.14, 0.16]
    )
    with pytest.raises(ValueError, match="cover"):
        MaterialModel1D.from_medium(
            medium.with_gouges(layer, medium.gouge2), grid, wave_type="S"
        )
    with pytest.raises(ValueError, match="ramp"):
        MaterialModel1D.from_medium(
            medium, grid, wave_type="S", transition="transfer_matrix"
        )


def test_asymmetric_singleton_ramps_preserve_field_specific_rules(medium):
    left = replace(medium.side1, bonding_to_tips_cm=1.0, tooth_height_cm=0.125)
    right = replace(medium.side2, bonding_to_tips_cm=0.75, tooth_height_cm=0.125)
    central = replace(medium.central, tooth_height_cm=0.125)
    gap = GougeLayer(0.25, rho=2.0, nu=0.001, c_s=0.14)
    dds = DDS(left, gap, central, gap, right)
    grid = Grid1D.from_medium(dds, dx=0.125)
    model = MaterialModel1D.from_medium(dds, grid, wave_type="S")
    for name, rho in zip(
        grid.transition_regions, [left.rho, 2.0, central.rho, 2.0], strict=True
    ):
        idx = grid.region_indices(name)
        assert idx.size == 1
        assert model.velocity_array[idx[0]] == gap.c_s
        assert model.damping_array[idx[0]] == gap.nu
        assert model.density_array[idx[0]] == rho


def test_explicit_stack_uses_mounted_pair_and_keeps_both_endpoints(medium, catalog):
    layer = medium.gouge1.with_properties(c_p=0.25)
    medium = medium.with_gouges(layer, layer)
    grid = Grid1D.from_medium(
        medium, dx=0.02, embedding="legacy_stack", pzt_thickness_cm=0.05
    )
    pair = {
        "tx": catalog.mounted_sensor("MDS_side1", "P"),
        "rx": catalog.mounted_sensor("MDS_side2", "P"),
    }
    model = MaterialModel1D.from_medium(
        medium, grid, wave_type="P", transducers=pair, density_model_enabled=False
    )
    np.testing.assert_array_equal(model.velocity_array[[0, -1]], 0.425)
    np.testing.assert_array_equal(model.density_array, 1.0)
    with pytest.raises(ValueError, match="rho"):
        MaterialModel1D.from_medium(medium, grid, wave_type="P", transducers=pair)


def test_prior_checkpoint_restores_viscosity_bound_without_a_public_alias():
    from types import SimpleNamespace

    from lab_uw.data_io.adaptive_results import apply_checkpoint_runtime

    time = np.arange(5) * 0.02
    clock = SimulationTime(time, 0.1, 0.3)
    state = {
        "grid": {},
        "simulation_time": {"max_alpha": 0.0003},
        "simulation": {},
        "source_time_function": np.ones(2),
    }
    simulation = SimpleNamespace(
        sim_time_handler=clock, source_handler=SimpleNamespace()
    )
    apply_checkpoint_runtime(simulation, state)
    assert clock.maximum_nu == 0.0003
    assert not hasattr(clock, "max_alpha")


@pytest.mark.parametrize("dx", [0.125, 0.0625, 0.03125])
def test_ramps_use_facing_sample_of_heterogeneous_gouge(medium, dx):
    left = replace(medium.side1, bonding_to_tips_cm=1.0, tooth_height_cm=0.125)
    right = replace(medium.side2, bonding_to_tips_cm=0.75, tooth_height_cm=0.125)
    central = replace(medium.central, tooth_height_cm=0.125)
    gap = GougeLayer(
        0.25,
        rho=[2.0, 2.4],
        c_s=[0.10, 0.18],
        nu=[0.0, 0.0004],
        normalized_position=[0.0, 1.0],
    )
    dds = DDS(left, gap, central, gap, right)
    grid = Grid1D.from_medium(dds, dx=dx)
    model = MaterialModel1D.from_medium(dds, grid, wave_type="S")
    # The last sampled node lies one step before the physical tip.
    end = 1.0 - dx / gap.thickness_cm
    for name, block, entering in (
        ("groove_sb1", left, True),
        ("groove_cb1", central, False),
        ("groove_cb2", central, True),
        ("groove_sb2", right, False),
    ):
        idx = grid.region_indices(name)
        assert idx.size == int(0.125 / dx)
        xi = 0.0 if entering else end
        c, rho, nu = 0.10 + 0.08 * xi, 2.0 + 0.4 * xi, 0.0004 * xi
        f = np.linspace(0.0, 1.0, idx.size)
        if not entering:
            f = 1.0 - f
        np.testing.assert_allclose(
            model.density_array[idx], (1 - f) * block.rho + f * rho
        )
        if idx.size == 1:
            f[:] = 1.0
        np.testing.assert_allclose(
            model.velocity_array[idx] ** 2, (1 - f) * block.c_s**2 + f * c**2
        )
        np.testing.assert_allclose(model.damping_array[idx], f * nu)


def test_irregular_observations_require_aligned_ticks():
    time = [0.0, 0.01, 0.021]
    for dt in (None, 0.01):
        with pytest.raises(ValueError, match="align"):
            SimulationTime(time, 0.01, 0.32, dt=dt)
    clock = SimulationTime(time, 0.01, 0.32, dt=0.001)
    np.testing.assert_array_equal(clock.simulation_time[[0, 10, 21]], time)


@pytest.mark.parametrize("origin", [-2.0, 0.0, 3.0])
@pytest.mark.parametrize("direction", [-np.inf, np.inf])
def test_clock_retains_last_tick_despite_roundoff(origin, direction):
    time = origin + np.arange(11) * 0.01
    time[-1] = np.nextafter(time[-1], direction)
    for dt in (None, 0.005):
        clock = SimulationTime(time, 0.01, 0.32, dt=dt)
        legacy = np.arange(0.0, time[-1] - origin + 0.5 * clock.dt, clock.dt)
        np.testing.assert_array_equal(clock.simulation_time, legacy)
        assert clock.num_t == (11 if dt is None else 21)
        assert abs(clock.simulation_time[-1] - (time[-1] - origin)) < 1e-8 * clock.dt


@pytest.mark.parametrize("origin", [0.0, -5.0, 18.0, 100.0])
def test_long_uniform_clock_preserves_compatible_steps_and_recovers_span(origin):
    time = origin + np.arange(12000) * 0.01
    clock = SimulationTime(time, 0.003, 0.32, maximum_nu=0.0005)
    elapsed = time - origin
    assert clock.dt <= clock.maximum_dt
    assert clock.num_t == 8 * (time.size - 1) + 1
    np.testing.assert_allclose(
        clock.simulation_time[::8], elapsed, rtol=0, atol=clock.dt * 1e-8
    )
    if origin in (0.0, -5.0):
        dt = elapsed[1] / 8
        assert clock.dt == dt
        np.testing.assert_array_equal(
            clock.simulation_time, np.arange(0.0, elapsed[-1] + 0.5 * dt, dt)
        )
    else:
        assert clock.dt == elapsed[-1] / (time.size - 1) / 8
        with pytest.raises(ValueError, match="align"):
            SimulationTime(time, 0.003, 0.32, 0.0005, dt=elapsed[1] / 8)


@pytest.mark.parametrize("offset", [0.0001, 0.00125])
def test_full_span_rejects_irregular_samples_even_on_alternate_ticks(offset):
    time = 100.0 + np.arange(12000) * 0.01
    time[6000] += offset
    with pytest.raises(ValueError, match="align"):
        SimulationTime(time, 0.003, 0.32, maximum_nu=0.0005)
