# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Crush a shell can through platen contact, then observe unloading and permanent folds.

The base is fixed; all other can particles are dynamic. A guided platen loads
and unloads twice, with an open dwell to inspect springback. The can uses
a three-point metal shell with plane-stress J2 plasticity and optional isotropic
hardening. Parameters are illustrative and
are not calibrated aluminum properties.

Success criteria:
- The platen completes two down-and-return cycles through contact.
- The shell remains bounded, the base stays fixed, and other particles stay dynamic.
- Plastic folds remain after the platen separates; positive hardening accumulates plastic strain.
- Hold platen and Retract now change the tool motion without prescribing can positions.

Runs:
- `python -m newton.examples style3d_can_crush`
- `python -m newton.examples style3d_can_crush --hardening-ratio 0`
- `python -m newton.examples style3d_can_crush --test --viewer null --num-frames 540`
"""

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.solvers import SolverStyle3D, style3d

# Can geometry and material
CAN_HEIGHT, CAN_RADIUS = 0.12, 0.033
CAN_SEGMENTS, CAN_ROWS = 24, 12
CAN_SHOULDER = 0.003
CAN_IMPERFECTION = 0.00045
CAN_THICKNESS = 0.00033
CAN_DENSITY = 0.8
CAN_YOUNG_MODULUS = 3e6
CAN_POISSON_RATIO = 0.46
CAN_YIELD_STRAIN = 0.25
CAN_HARDENING_RATIO = 0.10
CAN_MEMBRANE_STIFFNESS = CAN_YOUNG_MODULUS * CAN_THICKNESS / (1.0 - CAN_POISSON_RATIO**2)
CAN_SHEAR_STIFFNESS = CAN_YOUNG_MODULUS * CAN_THICKNESS / (2.0 * (1.0 + CAN_POISSON_RATIO))
CAN_BENDING_STIFFNESS = CAN_YOUNG_MODULUS * CAN_THICKNESS**3 / (12.0 * (1.0 - CAN_POISSON_RATIO**2))

# Press geometry
BASE_HEIGHT = 0.012
PLATEN_OPEN_Z = BASE_HEIGHT + CAN_HEIGHT + 0.014
PLATEN_THICKNESS = 0.010
PLATEN_HALF_DEPTH = 0.065
PLATEN_BOTTOM_CLEARANCE = 0.002
GUIDE_FOOT_SIZE = 0.024
CAN_COMPRESSED_HEIGHT = 0.25 * CAN_HEIGHT
PLATEN_STOP_Z = BASE_HEIGHT + GUIDE_FOOT_SIZE
STROKE = (
    PLATEN_OPEN_Z
    - max(BASE_HEIGHT + CAN_COMPRESSED_HEIGHT, PLATEN_STOP_Z + PLATEN_BOTTOM_CLEARANCE)
    - 0.5 * PLATEN_THICKNESS
)

# Press cycle and solver
PRESS_DOWN_TIME = 1.4
PRESS_HOLD_TIME = 0.4
PRESS_UP_TIME = 1.2
PRESS_REST_TIME = 1.5
PRESS_PERIOD = PRESS_DOWN_TIME + PRESS_HOLD_TIME + PRESS_UP_TIME + PRESS_REST_TIME
FPS = 60
SUBSTEPS = 4
NONLINEAR_ITERATIONS = 10
LINEAR_ITERATIONS = 10
PARTICLE_RADIUS = 0.0003
COLLISION_RADIUS = 0.0003
CONTACT_GAP = 0.003
CONTACT_STIFFNESS = 3.0e4
CONTACT_DAMPING = 2.0

# Lever linkage
LEVER_PIVOT_Y = 0.120
LEVER_PIVOT_Z = BASE_HEIGHT + 0.006
LEVER_ARM_LENGTH = 0.280
LEVER_LINK_RADIUS = 0.160
SLIDER_EAR_Y = 0.020
LEVER_LINK_Y_OPEN = SLIDER_EAR_Y - LEVER_PIVOT_Y
LEVER_LINK_Z_OPEN = LEVER_PIVOT_Z + LEVER_LINK_RADIUS - PLATEN_OPEN_Z
LEVER_LINK_LENGTH = float(np.hypot(LEVER_LINK_Y_OPEN, LEVER_LINK_Z_OPEN))


def _angle_for_platen_height(target_z):
    """Invert the linkage so manual controls start at the actual tool position."""
    low, high = 0.0, 1.0
    for _ in range(40):
        angle = 0.5 * (low + high)
        link_y = LEVER_PIVOT_Y - LEVER_LINK_RADIUS * np.sin(angle)
        link_z = LEVER_PIVOT_Z + LEVER_LINK_RADIUS * np.cos(angle)
        delta_y = SLIDER_EAR_Y - link_y
        slider_z = link_z - np.sqrt(LEVER_LINK_LENGTH**2 - delta_y**2)
        if slider_z > target_z:
            low = angle
        else:
            high = angle
    return 0.5 * (low + high)


# Derived from STROKE and the lever/connecting-link geometry above.
LEVER_MAX_ANGLE = _angle_for_platen_height(PLATEN_OPEN_Z - STROKE)


@wp.func
def _lever_angle(time: float):
    """Return the periodic operating-lever angle."""
    phase = time - wp.floor(time / PRESS_PERIOD) * PRESS_PERIOD
    if phase < PRESS_DOWN_TIME:
        down = phase / PRESS_DOWN_TIME
        down = down * down * (3.0 - 2.0 * down)
        return LEVER_MAX_ANGLE * down
    if phase < PRESS_DOWN_TIME + PRESS_HOLD_TIME:
        return LEVER_MAX_ANGLE
    up_phase = phase - PRESS_DOWN_TIME - PRESS_HOLD_TIME
    if up_phase < PRESS_UP_TIME:
        up = up_phase / PRESS_UP_TIME
        up = up * up * (3.0 - 2.0 * up)
        return LEVER_MAX_ANGLE * (1.0 - up)
    return 0.0


@wp.func
def _slider_z(angle: float):
    """Compute platen height from the rigid lever-to-platen link geometry."""
    link_y = LEVER_PIVOT_Y - LEVER_LINK_RADIUS * wp.sin(angle)
    link_z = LEVER_PIVOT_Z + LEVER_LINK_RADIUS * wp.cos(angle)
    delta_y = SLIDER_EAR_Y - link_y
    vertical_gap = wp.sqrt(wp.max(0.0, LEVER_LINK_LENGTH * LEVER_LINK_LENGTH - delta_y * delta_y))
    return link_z - vertical_gap


@wp.kernel
def _drive(
    clock: wp.array[float],
    dt: float,
    mode: wp.array[int],
    current_angle: wp.array[float],
    platen_body: int,
    lever_left_body: int,
    lever_right_body: int,
    grip_body: int,
    link_left_body: int,
    link_right_body: int,
    pose: wp.array[wp.transform],
    velocity: wp.array[wp.spatial_vector],
):
    angle = current_angle[0]
    next_angle = angle
    if mode[0] == 0:
        angle = _lever_angle(clock[0])
        next_angle = _lever_angle(clock[0] + dt)
    elif mode[0] == 2:
        next_angle = wp.max(0.0, angle - LEVER_MAX_ANGLE * dt / PRESS_UP_TIME)
    angle_velocity = (next_angle - angle) / dt
    z = _slider_z(angle)
    next_z = _slider_z(next_angle)
    pose[platen_body] = wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity())
    velocity[platen_body] = wp.spatial_vector(0.0, 0.0, (next_z - z) / dt, 0.0, 0.0, 0.0)

    lever_rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), angle)
    left_pivot = wp.vec3(-0.052, LEVER_PIVOT_Y, LEVER_PIVOT_Z)
    right_pivot = wp.vec3(0.052, LEVER_PIVOT_Y, LEVER_PIVOT_Z)
    pose[lever_left_body] = wp.transform(left_pivot, lever_rotation)
    pose[lever_right_body] = wp.transform(right_pivot, lever_rotation)
    lever_qd = wp.spatial_vector(0.0, 0.0, 0.0, angle_velocity, 0.0, 0.0)
    velocity[lever_left_body] = lever_qd
    velocity[lever_right_body] = lever_qd

    grip_y = LEVER_PIVOT_Y - LEVER_ARM_LENGTH * wp.sin(angle)
    grip_z = LEVER_PIVOT_Z + LEVER_ARM_LENGTH * wp.cos(angle)
    next_grip_y = LEVER_PIVOT_Y - LEVER_ARM_LENGTH * wp.sin(next_angle)
    next_grip_z = LEVER_PIVOT_Z + LEVER_ARM_LENGTH * wp.cos(next_angle)
    pose[grip_body] = wp.transform(wp.vec3(0.0, grip_y, grip_z), wp.quat_identity())
    velocity[grip_body] = wp.spatial_vector(
        0.0,
        (next_grip_y - grip_y) / dt,
        (next_grip_z - grip_z) / dt,
        0.0,
        0.0,
        0.0,
    )

    link_y = LEVER_PIVOT_Y - LEVER_LINK_RADIUS * wp.sin(angle)
    link_z = LEVER_PIVOT_Z + LEVER_LINK_RADIUS * wp.cos(angle)
    next_link_y = LEVER_PIVOT_Y - LEVER_LINK_RADIUS * wp.sin(next_angle)
    next_link_z = LEVER_PIVOT_Z + LEVER_LINK_RADIUS * wp.cos(next_angle)
    link_dy = SLIDER_EAR_Y - link_y
    next_link_dy = SLIDER_EAR_Y - next_link_y
    link_dz = z - link_z
    next_link_dz = next_z - next_link_z
    link_angle = wp.atan2(-link_dy, link_dz)
    next_link_angle = wp.atan2(-next_link_dy, next_link_dz)
    link_rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), link_angle)
    left_link_pos = wp.vec3(-0.052, 0.5 * (link_y + SLIDER_EAR_Y), 0.5 * (link_z + z))
    right_link_pos = wp.vec3(0.052, 0.5 * (link_y + SLIDER_EAR_Y), 0.5 * (link_z + z))
    next_left_link_pos = wp.vec3(-0.052, 0.5 * (next_link_y + SLIDER_EAR_Y), 0.5 * (next_link_z + next_z))
    pose[link_left_body] = wp.transform(left_link_pos, link_rotation)
    pose[link_right_body] = wp.transform(right_link_pos, link_rotation)
    link_qd = wp.spatial_vector(
        0.0,
        (next_left_link_pos[1] - left_link_pos[1]) / dt,
        (next_left_link_pos[2] - left_link_pos[2]) / dt,
        (next_link_angle - link_angle) / dt,
        0.0,
        0.0,
    )
    velocity[link_left_body] = link_qd
    velocity[link_right_body] = link_qd
    current_angle[0] = next_angle
    if mode[0] == 0:
        clock[0] += dt


def _add_can(builder, *, yield_strain, hardening_ratio):
    segments, rows = CAN_SEGMENTS, CAN_ROWS
    vertices = []
    faces = []
    for j in range(rows + 1):
        t = j / rows
        for i in range(segments):
            a = 2 * np.pi * i / segments
            # A shallow shoulder and a small geometric imperfection seed shell buckling.
            radius = CAN_RADIUS - (CAN_SHOULDER if j in (0, rows) else 0.0)
            radius += CAN_IMPERFECTION * np.sin(np.pi * t) * np.cos(3 * a + 5 * t)
            vertices.append((radius * np.cos(a), radius * np.sin(a), CAN_HEIGHT * t))
            if j < rows:
                k = j * segments + i
                m = j * segments + (i + 1) % segments
                faces.extend(((k, m, m + segments), (k, m + segments, k + segments)))
    for j in (0, rows):
        center = len(vertices)
        vertices.append((0.0, 0.0, CAN_HEIGHT * j / rows))
        for i in range(segments):
            k, m = j * segments + i, j * segments + (i + 1) % segments
            faces.append((center, k, m) if j else (center, m, k))
    # Unfold each face isometrically while retaining welded 3D vertices at panel seams.
    p, q, r = np.asarray(vertices)[faces].transpose(1, 0, 2)
    axis = q - p
    lengths = np.linalg.norm(axis, axis=1)
    axis /= lengths[:, None]
    panels = np.zeros((len(faces), 3, 2))
    panels[:, 1, 0] = lengths
    panels[:, 2, 0] = np.sum(axis * (r - p), axis=1)
    panels[:, 2, 1] = np.linalg.norm(np.cross(axis, r - p), axis=1)
    style3d.add_cloth_mesh(
        builder,
        pos=(0, 0, BASE_HEIGHT),
        rot=wp.quat_identity(),
        vel=(0, 0, 0),
        vertices=vertices,
        indices=np.ravel(faces),
        panel_verts=panels.reshape(-1, 2),
        panel_indices=np.arange(3 * len(faces)),
        density=CAN_DENSITY,
        particle_radius=PARTICLE_RADIUS,
        tri_aniso_ke=wp.vec3(CAN_MEMBRANE_STIFFNESS, CAN_MEMBRANE_STIFFNESS, CAN_SHEAR_STIFFNESS),
        thickness=CAN_THICKNESS,
        plasticity=True,
        yield_strain=yield_strain,
        hardening_ratio=hardening_ratio,
    )
    for i in (*range(segments), len(vertices) - 2):
        builder.particle_flags[i] &= ~newton.ParticleFlags.ACTIVE
    colors = np.tile((0.68, 0.05, 0.025), (len(faces), 1))
    colors[: 2 * segments] = colors[-4 * segments :] = (0.67, 0.72, 0.74)
    return colors


def _add_box(builder, body, center, half_extents, color):
    builder.add_shape_box(
        body,
        xform=wp.transform(center, wp.quat_identity()),
        hx=half_extents[0],
        hy=half_extents[1],
        hz=half_extents[2],
        color=color,
    )


def _add_capsule(builder, body, start, end, radius, color):
    delta = wp.vec3(end) - wp.vec3(start)
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), wp.atan2(delta[0], delta[2]))
    builder.add_shape_capsule(
        body,
        xform=wp.transform(0.5 * (wp.vec3(start) + wp.vec3(end)), rotation),
        radius=radius,
        half_height=0.5 * wp.length(delta),
        color=color,
    )


def _add_press(builder):
    steel = wp.vec3(0.25, 0.29, 0.32)
    bright_steel = wp.vec3(0.68, 0.72, 0.73)
    grip_color = wp.vec3(0.08, 0.09, 0.10)

    _add_box(builder, -1, (0.0, 0.0, BASE_HEIGHT / 2), (0.061, 0.052, BASE_HEIGHT / 2), steel)
    _add_box(builder, -1, (0.0, -0.004, BASE_HEIGHT + 0.0015), (0.043, 0.038, 0.0015), bright_steel)
    _add_box(builder, -1, (0.0, 0.055, BASE_HEIGHT / 2), (0.061, 0.075, BASE_HEIGHT / 2), steel)
    _add_box(builder, -1, (0.0, 0.055, BASE_HEIGHT + 0.0015), (0.045, 0.068, 0.0015), bright_steel)

    for x in (-0.046, 0.046):
        _add_capsule(builder, -1, (x, 0.012, 0.018), (x, 0.012, 0.222), 0.0038, bright_steel)
        _add_box(
            builder,
            -1,
            (x, 0.012, BASE_HEIGHT + 0.5 * GUIDE_FOOT_SIZE),
            (0.5 * GUIDE_FOOT_SIZE,) * 3,
            steel,
        )
    _add_box(builder, -1, (0.0, 0.012, 0.222), (0.055, 0.014, 0.008), steel)

    platen = builder.add_link(is_kinematic=True, xform=wp.transform((0, 0, PLATEN_OPEN_Z), wp.quat_identity()))
    _add_box(builder, platen, (0.0, 0.0, 0.0), (0.043, PLATEN_HALF_DEPTH, 0.5 * PLATEN_THICKNESS), bright_steel)
    for x in (-0.052, 0.052):
        builder.add_shape_sphere(
            platen,
            xform=wp.transform((x, SLIDER_EAR_Y, 0.0), wp.quat_identity()),
            radius=0.0055,
            color=bright_steel,
        )

    levers = tuple(
        builder.add_link(
            is_kinematic=True,
            xform=wp.transform((x, LEVER_PIVOT_Y, LEVER_PIVOT_Z), wp.quat_identity()),
        )
        for x in (-0.052, 0.052)
    )
    for lever in levers:
        _add_capsule(builder, lever, (0.0, 0.0, 0.0), (0.0, 0.0, LEVER_ARM_LENGTH), 0.0045, grip_color)
        builder.add_shape_sphere(
            lever,
            xform=wp.transform((0.0, 0.0, LEVER_LINK_RADIUS), wp.quat_identity()),
            radius=0.0055,
            color=bright_steel,
        )
    for x in (-0.052, 0.052):
        builder.add_shape_sphere(
            -1,
            xform=wp.transform((x, LEVER_PIVOT_Y, LEVER_PIVOT_Z), wp.quat_identity()),
            radius=0.007,
            color=steel,
        )

    grip = builder.add_link(
        is_kinematic=True,
        xform=wp.transform((0.0, LEVER_PIVOT_Y, LEVER_PIVOT_Z + LEVER_ARM_LENGTH), wp.quat_identity()),
    )
    _add_capsule(builder, grip, (-0.066, 0.0, 0.0), (0.066, 0.0, 0.0), 0.006, grip_color)
    for x in (-0.066, 0.066):
        builder.add_shape_sphere(
            grip,
            xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
            radius=0.0035,
            color=bright_steel,
        )

    link_z = LEVER_PIVOT_Z + LEVER_LINK_RADIUS
    link_angle = float(np.arctan2(LEVER_PIVOT_Y - SLIDER_EAR_Y, PLATEN_OPEN_Z - link_z))
    link_rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), link_angle)
    link_center = (0.5 * (LEVER_PIVOT_Y + SLIDER_EAR_Y), 0.5 * (link_z + PLATEN_OPEN_Z))
    links = tuple(
        builder.add_link(
            is_kinematic=True,
            xform=wp.transform(wp.vec3(x, link_center[0], link_center[1]), link_rotation),
        )
        for x in (-0.052, 0.052)
    )
    for link in links:
        _add_capsule(
            builder,
            link,
            (0.0, 0.0, -0.5 * LEVER_LINK_LENGTH),
            (0.0, 0.0, 0.5 * LEVER_LINK_LENGTH),
            0.0035,
            grip_color,
        )
    return platen, *levers, grip, *links


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame_dt = 1.0 / FPS
        self.sim_time = 0.0
        builder = newton.ModelBuilder()
        builder.default_edge_ke = CAN_BENDING_STIFFNESS
        SolverStyle3D.register_custom_attributes(builder)
        self.yield_strain = getattr(args, "yield_strain", CAN_YIELD_STRAIN)
        self.yield_stress = self.yield_strain * CAN_YOUNG_MODULUS
        self.hardening_ratio = getattr(args, "hardening_ratio", CAN_HARDENING_RATIO)
        if not np.isfinite(self.yield_strain) or self.yield_strain <= 0.0:
            raise ValueError("yield-strain must be finite and positive.")
        if not np.isfinite(self.hardening_ratio) or self.hardening_ratio < 0.0:
            raise ValueError("hardening-ratio must be finite and nonnegative.")
        colors = _add_can(builder, yield_strain=self.yield_strain, hardening_ratio=self.hardening_ratio)
        (
            self.platen_body,
            self.lever_left_body,
            self.lever_right_body,
            self.grip_body,
            self.link_left_body,
            self.link_right_body,
        ) = _add_press(builder)
        self.model = builder.finalize()
        self.model.tri_color = wp.array(colors, dtype=wp.vec3, device=self.model.device)
        self.model.soft_contact_ke = CONTACT_STIFFNESS
        self.model.soft_contact_kd = CONTACT_DAMPING
        self.solver = SolverStyle3D(
            self.model,
            dynamics=SolverStyle3D.Dynamics.ALL,
            config=SolverStyle3D.Config(
                iterations=NONLINEAR_ITERATIONS,
                linear_iterations=LINEAR_ITERATIONS,
            ),
        )
        self.solver.collision.radius = COLLISION_RADIUS
        self.solver.rebuild_bvh(self.model.state())
        self.pipeline = newton.CollisionPipeline(self.model, soft_contact_gap=CONTACT_GAP)
        self.contacts = self.pipeline.contacts()
        self.state, self.next_state = self.model.state(), self.model.state()
        self.can_rest_positions = self.model.particle_q.numpy().copy()
        self.min_platen_z = PLATEN_OPEN_Z
        self.clock = wp.zeros(1, device=self.model.device)
        self.press_mode = wp.zeros(1, dtype=int, device=self.model.device)
        self.lever_angle = wp.zeros(1, device=self.model.device)
        self.manual = False
        self.mode = 0
        self.fixed_mask = (self.model.particle_flags.numpy() & newton.ParticleFlags.ACTIVE) == 0
        self.can_height = CAN_HEIGHT
        self.minimum_height = CAN_HEIGHT
        self.gap = PLATEN_OPEN_Z - PLATEN_THICKNESS / 2 - BASE_HEIGHT - CAN_HEIGHT
        self.plastic_points = 0
        self.max_yield = self.yield_stress
        reference_z = BASE_HEIGHT + CAN_HEIGHT
        self.reference_start = wp.array([(-0.038, -0.04, reference_z)], dtype=wp.vec3, device=self.model.device)
        self.reference_end = wp.array([(0.038, -0.04, reference_z)], dtype=wp.vec3, device=self.model.device)
        if hasattr(viewer, "register_ui_callback"):
            viewer.register_ui_callback(self.render_ui, position="free")
        self.control = self.model.control()
        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.23, -0.35, 0.23), -17.0, 123.0)
        if hasattr(self.viewer, "camera"):
            self.viewer.camera.look_at(wp.vec3(0.0, 0.0, 0.13))
        self.graph = None
        if self.model.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        dt = self.frame_dt / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.state.clear_forces()
            self.viewer.apply_forces(self.state)
            wp.launch(
                _drive,
                dim=1,
                inputs=[
                    self.clock,
                    dt,
                    self.press_mode,
                    self.lever_angle,
                    self.platen_body,
                    self.lever_left_body,
                    self.lever_right_body,
                    self.grip_body,
                    self.link_left_body,
                    self.link_right_body,
                ],
                outputs=[self.state.body_q, self.state.body_qd],
                device=self.model.device,
            )
            self.pipeline.collide(self.state, self.contacts)
            self.solver.step(self.state, self.next_state, self.control, self.contacts, dt)
            self.state, self.next_state = self.next_state, self.state

    def step(self):
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        self.sim_time += self.frame_dt
        self._measure()

    def _measure(self):
        positions = self.state.particle_q.numpy()
        self.can_height = float(positions[:, 2].max() - BASE_HEIGHT)
        self.minimum_height = min(self.minimum_height, self.can_height)
        platen_z = float(self.state.body_q.numpy()[self.platen_body, 2])
        self.min_platen_z = min(self.min_platen_z, platen_z)
        self.gap = platen_z - PLATEN_THICKNESS / 2 - positions[:, 2].max()
        accumulated = self.state.style3d.tri_metal_accumulated_strain.numpy()
        self.plastic_points = int(np.count_nonzero(accumulated > 0.0))
        self.max_yield = self.yield_stress + self.hardening_ratio * CAN_YOUNG_MODULUS * float(accumulated.max())

    def set_press_mode(self, mode):
        """Hold or retract the tool; the can remains dynamic in both modes."""
        platen_z = float(self.state.body_q.numpy()[self.platen_body, 2])
        self.lever_angle.fill_(_angle_for_platen_height(platen_z))
        self.manual = True
        self.mode = mode
        self.press_mode.fill_(mode)

    def render_ui(self, imgui):
        imgui.set_next_window_pos(imgui.ImVec2(320, 10), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(570, 335), imgui.Cond_.first_use_ever)
        imgui.begin("Can crush - plasticity and hardening")
        phase_time = self.sim_time % PRESS_PERIOD
        if self.manual:
            phase = "Hold platen (can stays dynamic)" if self.mode == 1 else "Retract / keep open"
        elif phase_time < PRESS_DOWN_TIME:
            phase = "Loading: platen moving down"
        elif phase_time < PRESS_DOWN_TIME + PRESS_HOLD_TIME:
            phase = "Holding compression"
        elif phase_time < PRESS_DOWN_TIME + PRESS_HOLD_TIME + PRESS_UP_TIME:
            phase = "Unloading: platen retracting"
        else:
            phase = "Open dwell: inspect residual shape"
        imgui.text(phase)
        if imgui.button("Hold platen"):
            self.set_press_mode(1)
        imgui.same_line()
        if imgui.button("Retract now"):
            self.set_press_mode(2)
        imgui.text("Use viewer Reset to restart the automatic cycles.")
        imgui.separator()
        imgui.text(f"Can height: {self.can_height * 1000:.1f} mm (initial 120 mm)")
        imgui.text(f"Minimum height: {self.minimum_height * 1000:.1f} mm | Platen gap: {self.gap * 1000:.1f} mm")
        if self.gap > 0.004:
            imgui.text(f"Separated: height recovery {1000 * (self.can_height - self.minimum_height):.1f} mm")
            imgui.text(f"Remaining height loss: {1000 * (CAN_HEIGHT - self.can_height):.1f} mm")
        imgui.text(f"Yielded thickness samples: {self.plastic_points}")
        imgui.text(
            f"Yield strain: {100 * self.yield_strain:.2f}% | "
            f"Yield stress: {self.yield_stress / 1000:.1f} kPa | Hardening ratio: {self.hardening_ratio:.3f}"
        )
        imgui.text(f"Maximum current yield stress: {self.max_yield / 1000:.1f} kPa")
        imgui.end()

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        self.viewer.log_lines("initial_can_height", self.reference_start, self.reference_end, (0.3, 0.75, 0.9))
        self.viewer.end_frame()

    def test_post_step(self):
        """Keep the can finite throughout repeated press cycles."""
        positions = self.state.particle_q.numpy()
        assert np.isfinite(positions).all() and np.max(np.abs(positions)) < 0.5
        np.testing.assert_allclose(positions[self.fixed_mask], self.can_rest_positions[self.fixed_mask], atol=1e-6)
        np.testing.assert_array_equal(
            (self.model.particle_flags.numpy() & newton.ParticleFlags.ACTIVE) == 0, self.fixed_mask
        )

    def test_final(self):
        """Check the platen has cycled repeatedly and the can retains folds."""
        q = self.state.particle_q.numpy()
        assert np.isfinite(q).all()
        self.test_post_step()
        if self.manual:
            return
        assert self.sim_time + self.frame_dt >= 2.0 * PRESS_PERIOD
        assert self.state.body_q.numpy()[self.platen_body, 2] > PLATEN_OPEN_Z - 0.001
        assert self.gap > 0.004
        if self.hardening_ratio > 0.0:
            assert self.max_yield > self.yield_stress
        target_min_z = PLATEN_OPEN_Z - STROKE
        assert self.min_platen_z <= target_min_z + 0.001
        assert self.plastic_points > 0
        residual = np.linalg.norm(q - self.can_rest_positions, axis=1)
        assert np.max(residual) > 0.01


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.add_argument("--yield-strain", type=float, default=CAN_YIELD_STRAIN, help="Initial yield stress divided by E.")
    parser.add_argument(
        "--hardening-ratio",
        type=float,
        default=CAN_HARDENING_RATIO,
        help="Hardening modulus divided by Young's modulus; 0 selects perfect plasticity.",
    )
    parser.set_defaults(num_frames=540)
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
