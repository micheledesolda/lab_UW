import unittest

import numpy as np

from lab_uw.modeling.fd1d import finite_difference_1d_receiver_trace
from lab_uw.modeling.geometry import build_material_model
from lab_uw.modeling.grid import Grid1D
from lab_uw.modeling.operators import Receiver1D, Source1D


class DDSEffectiveSurfaceTests(unittest.TestCase):
    def _model_and_trace(self, pzt_width):
        dimensions = (1.0, 0.10, 2.0, 0.10, 1.0)
        total_length = float(sum(dimensions))
        grid = Grid1D(cmin=0.30, fmax=1.0, grid_len=total_length, ppt=10)
        assembly = dict(
            sample_dimensions=dimensions,
            side1_params=dict(h_grooves=0.05, velocity_s=0.57),
            central_params=dict(h_grooves=0.05, velocity_s=0.56),
            side2_params=dict(h_grooves=0.05, velocity_s=0.55),
            gouge_velocity_1=0.35,
            gouge_velocity_2=0.37,
            gouge_damping_1=0.001,
            gouge_damping_2=0.002,
        )
        model = build_material_model(
            grid,
            assembly,
            geometry_type="dds",
            embedding_mode="effective_surface",
            wave_type="_s",
            pzt_layer_width=pzt_width,
        )

        nt, dt = 1000, 0.01
        time = np.arange(nt) * dt
        source = Source1D(
            stf_time=time,
            stf_waveform=np.sin(2.0 * np.pi * 2.0 * time) * np.exp(-4.0 * time),
            position=0.0,
            pzt_layer_width=pzt_width,
            radius=4,
            extension=0.0,
            normalization="integral",
            boundary_mode="truncate",
        )
        source.interpolate_time_function(dt, time)
        source.create_spatial_function(grid.spatial_axis, grid.dx)
        receiver = Receiver1D(
            position=total_length,
            pzt_layer_width=pzt_width,
            radius=4,
            extension=0.0,
            normalization="sum",
            boundary_mode="truncate",
        )
        receiver.create_spatial_function(grid.spatial_axis, grid.dx)
        trace = finite_difference_1d_receiver_trace(
            num_x=grid.total_grid_points,
            delta_x=grid.dx,
            num_t=nt,
            delta_t=dt,
            source_spatial_function=source.spatial_function,
            source_time_function=source.time_function,
            receiver_spatial_function=receiver.spatial_function,
            receiver_quantity="velocity",
            velocity_model=model.velocity_array,
            damping_model=model.damping_array,
            boundary_condition="free",
            source_injection="body_force",
        )
        return model, trace

    def test_dds_forward_uses_both_lateral_groove_heights(self):
        dimensions = (1.0, 0.10, 2.0, 0.10, 1.0)
        side2 = {"h_grooves": 0.08, "velocity_s": 0.55, "density_g_cm3": 7.85}
        assembly = {
            "side1_params": {
                "h_grooves": 0.05,
                "velocity_s": 0.57,
                "density_g_cm3": 7.85,
            },
            "central_params": {
                "h_grooves": 0.05,
                "velocity_s": 0.56,
                "density_g_cm3": 4.5,
            },
            "density_model_enabled": True,
            "gouge_density_1": 2.2,
            "gouge_density_2": 2.2,
            "central_density": 99.0,
            "side2_params": side2,
            "gouge_velocity_1": 0.35,
            "gouge_velocity_2": 0.37,
            "gouge_damping_1": 0.001,
            "gouge_damping_2": 0.002,
        }
        grid = Grid1D(grid_len=sum(dimensions), intervals=420)
        assembly["sample_dimensions"] = dimensions
        model = build_material_model(
            grid,
            assembly,
            geometry_type="dds",
            embedding_mode="effective_surface",
            wave_type="_s",
            pzt_layer_width=0.0,
        )

        np.testing.assert_allclose(
            model.grid.layer_starts,
            [0, 0.95, 1.0, 1.1, 1.15, 3.05, 3.1, 3.2, 3.28, 4.2],
        )
        np.testing.assert_array_equal(
            model.density_array[model.idx_dict["central_block"]],
            4.5,
        )

    def test_effective_surface_is_independent_of_pzt_dimensions(self):
        model_a, trace_a = self._model_and_trace(0.01)
        model_b, trace_b = self._model_and_trace(0.80)
        np.testing.assert_array_equal(model_a.velocity_array, model_b.velocity_array)
        np.testing.assert_array_equal(model_a.damping_array, model_b.damping_array)
        np.testing.assert_array_equal(trace_a, trace_b)
        self.assertEqual(model_a.idx_dict["pzt_1"].size, 0)


if __name__ == "__main__":
    unittest.main()
