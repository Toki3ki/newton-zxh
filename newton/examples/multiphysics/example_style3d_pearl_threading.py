# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fill a knotted cable with a stream of rigid pearls.

One VIPER cable runs from a held tail, through a flexible double-overhand knot,
to a held upper end. Sixteen rigid pearls are released in order above the upper
end. Each pearl uses a drilled mesh for cable contact and a hidden sphere for
pearl-pearl contact. Once released, the pearls move under gravity and contact.

Success criteria:
- Released pearls enter the cable through their bores and slide toward the knot.
- The stopper knot keeps the nearly full strand together.
- Pearls collide with one another and form a non-interpenetrating stack.
- Cable and rigid-body states remain finite and contact buffers do not overflow.

Runs:
- `python -m newton.examples style3d_pearl_threading`
  - Enable Show Contacts to inspect pearl-cable and pearl-pearl contacts.
- `python -m newton.examples style3d_pearl_threading --test --viewer null --num-frames 900`
  - Verify threading and the filled strand without a graphical viewer.
"""

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.solvers import SolverStyle3D

FPS = 60
SIM_SUBSTEPS = 6
SOLVER_ITERATIONS = 15
LINEAR_ITERATIONS = 15
RUN_FRAMES = 900

PEARL_COUNT = 16
PEARL_RADIUS = 0.024
BORE_RADIUS = 0.005
PEARL_MASS = 0.0003
PEARL_RELEASE_START = 0.35
PEARL_RELEASE_INTERVAL = 0.80
PEARL_CAPTURE_GRACE = 0.65  # [s] Allow time for free fall before checking the bore.
RIGID_CONTACT_CAPACITY = 4096

# Two touching cable sections are wider than the bore, while one has room to move.
CABLE_RADIUS = 0.0027
CABLE_SPACING = 0.006
CABLE_LINEAR_DENSITY = 0.00028
CABLE_TIP_HEIGHT = 0.75
KNOT_CENTER_HEIGHT = 0.17
KNOT_RADIUS = 0.012
KNOT_TAIL_LENGTH = 0.22
KNOT_EXIT_LENGTH = 0.12


@wp.kernel
def _release_pearls(
    frame: wp.array[int],
    pearl_bodies: wp.array[int],
    release_frames: wp.array[int],
    body_flags: wp.array[int],
):
    """Switch the pearl from the stationary feeder to dynamic simulation."""
    pearl = wp.tid()
    if frame[0] == release_frames[pearl]:
        body_flags[pearl_bodies[pearl]] = int(newton.BodyFlags.DYNAMIC)


@wp.kernel
def _advance_frame(frame: wp.array[int]):
    """Advance the release schedule by one frame."""
    frame[0] += 1


def _drilled_pearl(radius: float) -> newton.Mesh:
    """Create an outward-oriented sphere with a cylindrical Z-axis bore."""
    segments, rings = 32, 19
    theta = np.linspace(np.arcsin(BORE_RADIUS / radius), np.pi - np.arcsin(BORE_RADIUS / radius), rings)
    phi = np.arange(segments) * (2.0 * np.pi / segments)
    vertices = np.stack(
        (
            radius * np.sin(theta[:, None]) * np.cos(phi),
            radius * np.sin(theta[:, None]) * np.sin(phi),
            np.broadcast_to(radius * np.cos(theta[:, None]), (rings, segments)),
        ),
        axis=-1,
    ).reshape(-1, 3)
    indices = []
    for ring in range(rings):
        for segment in range(segments):
            a = ring * segments + segment
            b = ((ring + 1) % rings) * segments + segment
            c = ((ring + 1) % rings) * segments + (segment + 1) % segments
            d = ring * segments + (segment + 1) % segments
            indices.extend((a, b, c, a, c, d))
    return newton.Mesh(vertices, indices, roughness=0.18, metallic=0.08)


def _cable_points() -> np.ndarray:
    """Create one continuous cable with a double-overhand stopper knot."""
    # A cut (2, 5) torus knot gives the centerline of a compact double-overhand
    # stopper. Continue both cut ends into the held tail and vertical feed end.
    parameter = np.linspace(0.0, 2.0 * np.pi - 0.16, 320)
    radial = KNOT_RADIUS * (2.0 + 0.72 * np.cos(5.0 * parameter))
    knot = np.column_stack(
        (
            radial * np.cos(2.0 * parameter),
            radial * np.sin(2.0 * parameter),
            KNOT_CENTER_HEIGHT + 0.72 * KNOT_RADIUS * np.sin(5.0 * parameter),
        )
    )
    start_tangent = knot[1] - knot[0]
    start_tangent /= np.linalg.norm(start_tangent)
    tail = knot[0] - np.linspace(KNOT_TAIL_LENGTH, 0.0, 150)[:, None] * start_tangent
    exit_height = KNOT_CENTER_HEIGHT + KNOT_EXIT_LENGTH
    exit_end = np.array((0.0, 0.0, exit_height))
    end_tangent = knot[-1] - knot[-2]
    end_tangent /= np.linalg.norm(end_tangent)
    u = np.linspace(0.0, 1.0, 100)
    h00 = 2.0 * u**3 - 3.0 * u**2 + 1.0
    h10 = u**3 - 2.0 * u**2 + u
    h01 = -2.0 * u**3 + 3.0 * u**2
    h11 = u**3 - u**2
    exit_curve = (
        h00[:, None] * knot[-1]
        + h10[:, None] * (0.075 * end_tangent)
        + h01[:, None] * exit_end
        + h11[:, None] * np.array((0.0, 0.0, 0.075))
    )[1:]
    feed = np.column_stack(
        (
            np.zeros(400),
            np.zeros(400),
            np.linspace(exit_height, CABLE_TIP_HEIGHT, 400),
        )
    )[1:]
    dense = np.concatenate((tail[:-1], knot, exit_curve, feed))
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    arc = np.linspace(0.0, distance[-1], int(np.ceil(distance[-1] / CABLE_SPACING)) + 1)
    return np.column_stack([np.interp(arc, distance, dense[:, axis]) for axis in range(3)])


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame_dt = 1.0 / FPS
        self.sim_substeps = SIM_SUBSTEPS
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.frame = 0

        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.002
        builder.inertia_absolute_tolerance = 1.0e-16
        builder.inertia_correction = 0.0
        SolverStyle3D.register_custom_attributes(builder)

        points = _cable_points()
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        self.rest_arc = np.r_[0.0, np.cumsum(segment_lengths)]
        rod = newton.Rod(points, radius=CABLE_RADIUS)
        rod.compute_frames(twist_total=0.0)
        cable_bodies, _ = builder.add_rod(
            rod=rod,
            total_mass=CABLE_LINEAR_DENSITY * segment_lengths.sum(),
            cfg=newton.ModelBuilder.ShapeConfig(ke=2.0e3, kd=0.8, kf=0.002, mu=0.05),
            label="threading_cable",
            color=(0.72, 0.37, 0.12),
        )
        for label, segment, endpoint in (
            ("knot_tail_guide", cable_bodies[0], points[0]),
            ("feed_end_guide", cable_bodies[-1], points[-1]),
        ):
            guide = builder.add_link(xform=wp.transform(endpoint, wp.quat_identity()), is_kinematic=True, label=label)
            local_segment = wp.transform_point(wp.transform_inverse(builder.body_q[segment]), wp.vec3(endpoint))
            builder.add_joint_ball(
                guide, segment, child_xform=wp.transform(local_segment, wp.quat_identity()), label=label
            )

        pearl_mesh = _drilled_pearl(PEARL_RADIUS)
        pearl_inertia = wp.mat33(np.asarray(pearl_mesh.inertia) * (PEARL_MASS / pearl_mesh.mass))
        # Group 1 is the cable. Negative group -1 ignores itself and sees both positive groups.
        pearl_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            has_particle_collision=False,
            collision_group=-1,
            ke=2.0e3,
            kd=0.8,
            kf=0.01,
            mu=0.05,
        )
        proxy_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            is_visible=False,
            collision_group=2,
            ke=2.0e3,
            kd=1.0,
            kf=0.05,
            mu=0.12,
        )
        pearl_bodies = []
        pearl_mesh_shapes = []
        pearl_proxy_shapes = []
        for pearl in range(PEARL_COUNT):
            position = wp.vec3(0.0, 0.0, CABLE_TIP_HEIGHT + 0.060 + 0.058 * pearl)
            body = builder.add_link(
                xform=wp.transform(position, wp.quat_identity()),
                mass=PEARL_MASS,
                inertia=pearl_inertia,
                is_kinematic=True,
                label=f"pearl_{pearl}",
            )
            pearl_bodies.append(body)
            pearl_mesh_shapes.append(
                builder.add_shape_mesh(body, mesh=pearl_mesh, cfg=pearl_cfg, color=(0.96, 0.88, 0.70))
            )
            pearl_proxy_shapes.append(builder.add_shape_sphere(body, radius=PEARL_RADIUS, cfg=proxy_cfg))

        # Exclude the remaining mesh/proxy pairs. Only meshes contact the cable,
        # and only proxies contact other pearls.
        for mesh_shape in pearl_mesh_shapes:
            for proxy_shape in pearl_proxy_shapes:
                builder.add_shape_collision_filter_pair(mesh_shape, proxy_shape)

        self.model = builder.finalize()
        self.solver = SolverStyle3D(
            self.model,
            dynamics=SolverStyle3D.Dynamics.AFFINE_BODY | SolverStyle3D.Dynamics.CABLE,
            config=SolverStyle3D.Config(
                iterations=SOLVER_ITERATIONS,
                linear_iterations=LINEAR_ITERATIONS,
                cable_stretch_stiffness=60.0,
                cable_bend_stiffness=2.0e-6,
                cable_twist_stiffness=1.0e-6,
            ),
        )
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model, rigid_contact_max=RIGID_CONTACT_CAPACITY)
        self.contacts = self.pipeline.contacts()
        self.pearl_bodies = np.asarray(pearl_bodies, dtype=np.int32)
        self.pearl_body_array = wp.array(self.pearl_bodies, dtype=int, device=self.model.device)
        release_times = PEARL_RELEASE_START + PEARL_RELEASE_INTERVAL * np.arange(PEARL_COUNT)
        release_frames = np.rint(release_times * FPS).astype(np.int32)
        self.capture_deadlines = release_frames + round(PEARL_CAPTURE_GRACE * FPS)
        self.release_frame_array = wp.array(release_frames, dtype=int, device=self.model.device)
        self.device_frame = wp.zeros(1, dtype=int, device=self.model.device)

        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.72, -2.75, 1.22), -5.0, 105.0)
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.look_at(wp.vec3(0.0, 0.0, 0.82))
            self.viewer.camera.fov = 46.0

        self.solver.reset(self.state_0)
        self.graph = None
        if self.model.device.is_cuda and self.sim_substeps % 2 == 0:
            # A captured frame must end with the same buffer roles it started with.
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        wp.launch(
            _release_pearls,
            dim=PEARL_COUNT,
            inputs=[self.device_frame, self.pearl_body_array, self.release_frame_array],
            outputs=[self.model.body_flags],
            device=self.model.device,
        )
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
        wp.launch(_advance_frame, dim=1, inputs=[self.device_frame], device=self.model.device)

    def step(self):
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        self.frame += 1

    def _check_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return pearl centers and their bore crossings in rest arc length [m]."""
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        assert np.isfinite(body_q).all() and np.isfinite(body_qd).all(), "A rigid body became non-finite"
        # VIPER nodes are the solved centerline, ordered from tail to feed end
        # for the single chain created by add_rod().
        centerline = self.solver._cable._node_position.numpy()
        assert np.isfinite(centerline).all(), "The cable became non-finite"
        assert self.contacts.rigid_contact_count.numpy()[0] <= self.contacts.rigid_contact_max, (
            "Rigid contact buffer overflow"
        )

        poses = body_q[self.pearl_bodies]
        arc_positions = []
        for pearl in np.flatnonzero(self.frame >= self.capture_deadlines):
            pose = poses[pearl]
            axis = np.asarray(wp.quat_rotate(wp.quat(*pose[3:]), wp.vec3(0.0, 0.0, 1.0)))
            offsets = centerline - pose[:3]
            axial = offsets @ axis
            delta = np.diff(axial)
            segments = np.flatnonzero((axial[:-1] * axial[1:] <= 0.0) & (np.abs(delta) > 1.0e-9))
            assert segments.size, f"Pearl {pearl} has no bore crossing at frame {self.frame}"
            t = -axial[segments] / delta[segments]
            crossings = offsets[segments] + t[:, None] * (offsets[segments + 1] - offsets[segments])
            radial = np.linalg.norm(crossings, axis=1)
            nearest = int(np.argmin(radial))
            assert radial[nearest] < BORE_RADIUS, (
                f"Pearl {pearl} left the cable at frame {self.frame} (bore offset {radial[nearest]:.6f} m)"
            )
            segment = segments[nearest]
            arc = self.rest_arc[segment] + t[nearest] * (self.rest_arc[segment + 1] - self.rest_arc[segment])
            assert arc >= KNOT_TAIL_LENGTH, (
                f"Pearl {pearl} crossed onto the tail at frame {self.frame} (arc {arc:.3f} m)"
            )
            arc_positions.append(arc)
        return poses[:, :3], np.asarray(arc_positions)

    def test_post_step(self):
        """Keep released pearls threaded and on the feed side of the tail."""
        self._check_state()

    def test_final(self):
        """Keep the filled strand threaded, separated, and stopped by the knot."""
        positions, arc_positions = self._check_state()
        if len(arc_positions) < PEARL_COUNT:
            return

        i, j = np.triu_indices(PEARL_COUNT, k=1)
        pair_distances = np.linalg.norm(positions[i] - positions[j], axis=1)
        assert pair_distances.min() > 1.65 * PEARL_RADIUS, "Pearl proxies interpenetrated"
        assert np.all(np.diff(arc_positions) > 0), "Pearls changed order on the cable"
        expected_span = 2.0 * PEARL_RADIUS * (PEARL_COUNT - 1)
        assert np.ptp(arc_positions) > expected_span - 0.04, "Pearl stack is shorter than expected"
        empty_feed_length = self.rest_arc[-1] - arc_positions[-1]
        assert empty_feed_length < 0.18, f"Pearls left {empty_feed_length:.3f} m of cable empty near the feed end"

    def render(self):
        self.viewer.begin_frame(self.frame * self.frame_dt)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_1)
        self.viewer.end_frame()


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.set_defaults(num_frames=RUN_FRAMES)
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
