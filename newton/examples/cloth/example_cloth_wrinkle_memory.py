# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare elastic recovery and permanent plastic folds on two cloth tubes.

Left: blue elastic. Right: green plastic with hardening. Yellow markers show
clamped top rims; they disappear on release. Gray rings mark the initial top
height. Gravity and internal friction are disabled to isolate layered shell plasticity.
Both tubes start at rest (0-1 s), compress (1-3 s), hold (3-4 s), then release.
Watch the free recovery after 4 s, comparing height and residual folds.

Success criteria:
- Both tubes remain finite through compression and free recovery.
- Only the green tube accumulates plastic history.
- Bottom rims stay fixed and top rims are free after 4 s.
- After 7 s, the elastic tube's mean rim height exceeds the plastic tube's by 10 mm.

Runs:
- `python -m newton.examples cloth_wrinkle_memory`
- `python -m newton.examples cloth_wrinkle_memory --test --viewer null --num-frames 420`
"""

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.solvers import SolverStyle3D, style3d

# Geometry
SEGMENTS, ROWS = 24, 14
RADIUS, HEIGHT = 0.04, 0.10
BASE_HEIGHT, TUBE_SPACING = 0.02, 0.14
IMPERFECTION = 0.0005

# Material
YOUNG_MODULUS = 1.0e5
POISSON_RATIO = 0.46
THICKNESS = 0.001095
YIELD_STRAIN = 0.01
HARDENING_RATIO = 0.415
DENSITY = 0.25
MEMBRANE_STIFFNESS = YOUNG_MODULUS * THICKNESS / (1.0 - POISSON_RATIO**2)
SHEAR_STIFFNESS = YOUNG_MODULUS * THICKNESS / (2.0 * (1.0 + POISSON_RATIO))
BENDING_STIFFNESS = YOUNG_MODULUS * THICKNESS**3 / (12.0 * (1.0 - POISSON_RATIO**2))

# Loading and solver
FPS = 60
SUBSTEPS = 4
COMPRESS_START = 1.0
COMPRESS_END = 3.0
RELEASE_TIME = 4.0
END_TIME = 7.0
COMPRESSION = 0.055
NONLINEAR_ITERATIONS = 8
LINEAR_ITERATIONS = 16

# Display and collision
PARTICLE_RADIUS, COLLISION_RADIUS = 0.0005, 0.0007
TUBE_COLORS = ((0.12, 0.48, 0.85), (0.18, 0.68, 0.40))
COUNT = SEGMENTS * (ROWS + 1)


def _make_tube_mesh():
    vertices, triangles, panels, panel_triangles = [], [], [], []
    panel_width = 2.0 * RADIUS * np.sin(np.pi / SEGMENTS)
    for row in range(ROWS + 1):
        t = row / ROWS
        for column in range(SEGMENTS):
            angle = 2.0 * np.pi * column / SEGMENTS
            radius = RADIUS + IMPERFECTION * np.sin(np.pi * t) * np.cos(3.0 * angle + 4.0 * t)
            vertices.append((radius * np.cos(angle), radius * np.sin(angle), HEIGHT * t + BASE_HEIGHT))
            if row < ROWS:
                a = row * SEGMENTS + column
                b = row * SEGMENTS + (column + 1) % SEGMENTS
                triangles.extend(((a, b, b + SEGMENTS), (a, b + SEGMENTS, a + SEGMENTS)))
        for column in range(SEGMENTS + 1):
            panels.append((panel_width * column, HEIGHT * t))
            if row < ROWS and column < SEGMENTS:
                a = row * (SEGMENTS + 1) + column
                b = a + 1
                panel_triangles.extend(((a, b, b + SEGMENTS + 1), (a, b + SEGMENTS + 1, a + SEGMENTS + 1)))
    return vertices, triangles, panels, panel_triangles


def _add_tube(builder, mesh, index, plastic):
    vertices, triangles, panels, panel_triangles = mesh
    edge_start = builder.edge_count
    tri_start = builder.tri_count
    style3d.add_cloth_mesh(
        builder,
        pos=((index - 0.5) * TUBE_SPACING, 0.0, 0.0),
        rot=wp.quat_identity(),
        vel=(0.0, 0.0, 0.0),
        vertices=vertices,
        indices=np.ravel(triangles),
        panel_verts=panels,
        panel_indices=np.ravel(panel_triangles),
        density=DENSITY,
        particle_radius=PARTICLE_RADIUS,
        tri_aniso_ke=wp.vec3(MEMBRANE_STIFFNESS, MEMBRANE_STIFFNESS, SHEAR_STIFFNESS),
        thickness=THICKNESS,
        plasticity=plastic,
        yield_strain=YIELD_STRAIN,
        hardening_ratio=HARDENING_RATIO,
    )
    builder.tri_color[tri_start:] = [TUBE_COLORS[index]] * len(triangles)
    return edge_start, builder.edge_count


@wp.kernel
def _drive_rims(
    clock: wp.array[float],
    rest: wp.array[wp.vec3],
    flags: wp.array[wp.int32],
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
):
    i = wp.tid()
    row = (i % COUNT) // SEGMENTS
    time = clock[0]
    if row == 0:
        positions[i] = rest[i]
        velocities[i] = wp.vec3(0.0)
        flags[i] = flags[i] & ~newton.ParticleFlags.ACTIVE
    elif row == ROWS:
        if time < RELEASE_TIME:
            progress = wp.clamp((time - COMPRESS_START) / (COMPRESS_END - COMPRESS_START), 0.0, 1.0)
            progress = progress * progress * (3.0 - 2.0 * progress)
            positions[i] = rest[i] - wp.vec3(0.0, 0.0, COMPRESSION * progress)
            velocities[i] = wp.vec3(0.0)
            flags[i] = flags[i] & ~newton.ParticleFlags.ACTIVE
        else:
            # Release the constraint; the solver now determines the rim position.
            flags[i] = flags[i] | newton.ParticleFlags.ACTIVE


@wp.kernel
def _advance_clock(clock: wp.array[float], dt: float):
    clock[0] += dt


class Example:
    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument(
            "--elastic-control", action="store_true", help="Disable plasticity on both tubes."
        )
        return parser

    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame_dt = 1.0 / FPS
        self.sim_dt = self.frame_dt / SUBSTEPS
        self.sim_time = 0.0
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.default_edge_ke = BENDING_STIFFNESS
        SolverStyle3D.register_custom_attributes(builder)
        self.elastic_control = getattr(args, "elastic_control", False)
        mesh = _make_tube_mesh()
        plastic_tubes = (False, not self.elastic_control)
        self.edge_ranges = [_add_tube(builder, mesh, i, plastic) for i, plastic in enumerate(plastic_tubes)]
        self.model = builder.finalize()
        self.state, self.next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        config = SolverStyle3D.Config(iterations=NONLINEAR_ITERATIONS, linear_iterations=LINEAR_ITERATIONS)
        self.solver = SolverStyle3D(self.model, config=config)
        self.solver.collision.radius = COLLISION_RADIUS
        self.clock = wp.zeros(1, dtype=float, device=self.model.device)
        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.0, -0.36, 0.22), -23.0, 90.0)
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.look_at(wp.vec3(0.0, 0.0, 0.07))
        self.bottom_indices = np.concatenate([np.arange(SEGMENTS) + i * COUNT for i in range(2)])
        self.top_indices = self.bottom_indices + ROWS * SEGMENTS
        rest = self.model.particle_q.numpy()
        self.reference_rims = wp.array(rest[self.top_indices], dtype=wp.vec3, device=self.model.device)
        self.reference_ends = wp.array(
            np.roll(rest[self.top_indices].reshape(2, SEGMENTS, 3), -1, axis=1).reshape(-1, 3),
            dtype=wp.vec3,
            device=self.model.device,
        )
        self.bottom_markers = wp.array(rest[self.bottom_indices], dtype=wp.vec3, device=self.model.device)
        self.top_markers = wp.empty(2 * SEGMENTS, dtype=wp.vec3, device=self.model.device)
        self.bottom_colors = wp.array(
            np.tile((0.9, 0.9, 0.9), (2 * SEGMENTS, 1)), dtype=wp.vec3, device=self.model.device
        )
        self.top_colors = wp.array(np.tile((1.0, 0.8, 0.1), (2 * SEGMENTS, 1)), dtype=wp.vec3, device=self.model.device)
        self.heights = np.full(2, HEIGHT)
        if hasattr(self.viewer, "register_ui_callback"):
            self.viewer.register_ui_callback(self.render_ui, position="free")
        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture(device=self.model.device) as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for _ in range(SUBSTEPS):
            self.state.clear_forces()
            self.viewer.apply_forces(self.state)
            wp.launch(
                _drive_rims,
                dim=self.model.particle_count,
                inputs=[
                    self.clock,
                    self.model.particle_q,
                    self.model.particle_flags,
                    self.state.particle_q,
                    self.state.particle_qd,
                ],
                device=self.model.device,
            )
            self.solver.step(self.state, self.next_state, self.control, None, self.sim_dt)
            self.state, self.next_state = self.next_state, self.state
            wp.launch(_advance_clock, dim=1, inputs=[self.clock, self.sim_dt], device=self.model.device)

    def step(self):
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        self.sim_time += self.frame_dt

    def test_post_step(self):
        frame = round(self.sim_time / self.frame_dt)
        if frame in (60, 180, 240, 300, 360, 420):
            z = self.state.particle_q.numpy()[self.top_indices, 2].reshape(2, SEGMENTS)
            print(f"{self.sim_time:.0f} s rim heights (mm):", (z.mean(axis=1) - BASE_HEIGHT) * 1000)

    def test_final(self):
        """Check bounded motion, plastic history, and released boundary conditions."""
        positions = self.state.particle_q.numpy()
        if not np.all(np.isfinite(positions)) or np.max(np.abs(positions)) > 1.0:
            raise AssertionError("Cloth escaped the comparison scene")
        np.testing.assert_allclose(
            positions[self.bottom_indices], self.model.particle_q.numpy()[self.bottom_indices], atol=1.0e-6
        )
        if self.elastic_control:
            assert not hasattr(getattr(self.state, "style3d", None), "tri_metal_accumulated_strain")
        else:
            plastic = self.state.style3d.tri_metal_accumulated_strain.numpy().reshape(2, -1, 3)
            np.testing.assert_array_equal(plastic[0], 0.0)
        if self.sim_time >= RELEASE_TIME + self.frame_dt:
            flags = self.model.particle_flags.numpy()
            assert np.all(flags[self.top_indices] & newton.ParticleFlags.ACTIVE)
            if not self.elastic_control:
                assert np.all(plastic[1].max(axis=0) > 0.0)
        if self.sim_time + self.frame_dt >= END_TIME:
            heights = positions[self.top_indices].reshape(2, SEGMENTS, 3)[:, :, 2].mean(axis=1) - BASE_HEIGHT
            print("Released rim heights (mm):", heights * 1000)
            if not self.elastic_control:
                print("Peak accumulated strain by tube and layer:", plastic.max(axis=1))
            edges = self.model.edge_indices.numpy()
            rest = self.model.particle_q.numpy()
            for start, end in self.edge_ranges:
                valid = edges[start:end]
                i, j, k, l = valid[(valid[:, :2] >= 0).all(axis=1)].T
                def angles(x):
                    axis = x[l] - x[k]
                    axis /= np.linalg.norm(axis, axis=1)[:, None]
                    n = np.cross(axis, x[i] - x[k])
                    m = np.cross(x[j] - x[k], axis)
                    return np.arctan2((np.cross(n, m) * axis).sum(axis=1), (n * m).sum(axis=1))
                delta = angles(positions) - angles(rest)
                delta = np.degrees(np.arctan2(np.sin(delta), np.cos(delta)))
                print("Fold angle change (degrees), signed median and absolute P95:",
                      np.median(delta), np.percentile(abs(delta), 95))
            if self.elastic_control:
                np.testing.assert_allclose(heights[0], heights[1], atol=0.001)
            elif heights[0] - heights[1] < 0.01:
                raise AssertionError("Elastic and plastic recovery differ by less than 10 mm")

    def render_ui(self, imgui):
        # Keep the experiment instructions visible without scrolling the viewer sidebar.
        imgui.set_next_window_pos(imgui.ImVec2(320, 10), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(540, 210), imgui.Cond_.first_use_ever)
        imgui.begin("Cloth wrinkle memory")
        imgui.text("Both tubes: elastic control" if self.elastic_control else "Blue: elastic    |    Green: plastic + hardening")
        if self.sim_time < COMPRESS_START:
            phase = "1 / 4 - Initial shape"
        elif self.sim_time < COMPRESS_END:
            phase = "2 / 4 - Compressing top rims"
        elif self.sim_time < RELEASE_TIME:
            phase = "3 / 4 - Holding compression"
        else:
            phase = "4 / 4 - Released: compare recovery"
        imgui.text(f"{phase}    ({self.sim_time:.1f} s)")
        imgui.separator()
        imgui.text("Yellow dots: top clamps; removed on release at 4 s")
        imgui.text("Gray rings: original height; white dots: fixed bottom rims")
        imgui.text(f"Mean height: blue {self.heights[0] * 1000:.1f} mm / green {self.heights[1] * 1000:.1f} mm")
        imgui.text("Initial: 100 mm; compressed: 45 mm. Gravity off.")
        imgui.text("After release, compare recovery and remaining folds.")
        imgui.end()

    def render(self):
        positions = self.state.particle_q.numpy()
        tops = positions[self.top_indices]
        self.heights = tops.reshape(2, SEGMENTS, 3)[:, :, 2].mean(axis=1) - BASE_HEIGHT
        self.top_markers.assign(tops)
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        self.viewer.log_lines("initial_top_height", self.reference_rims, self.reference_ends, (0.55, 0.55, 0.55))
        self.viewer.log_points("bottom_clamps", self.bottom_markers, radii=0.0015, colors=self.bottom_colors)
        self.viewer.log_points(
            "top_clamps",
            self.top_markers,
            radii=0.002,
            colors=self.top_colors,
            hidden=self.sim_time >= RELEASE_TIME,
        )
        self.viewer.end_frame()


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)



