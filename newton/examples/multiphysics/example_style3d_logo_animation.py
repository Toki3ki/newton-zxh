# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stamp an animated USD logo into a tetrahedral plastic workpiece with Style3D.

The side panel controls playback and placement of the press, pad, and platform
independently. A procedural rounded pad uses the dimensions and animation of Mesh_019.
The pad travels with its animated support frame. Its underside is bonded to
that frame. Four walls on the platform limit lateral motion during braking.

Success criteria:
- The pad and platform enter together and the individual logo dies descend in sequence.
- The pad recoils as its carriage brakes and retains an impression after the dies lift.

Runs:
- `python -m newton.examples style3d_logo_animation`
"""

from pathlib import Path

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

import newton
import newton.examples
import newton.usd
from newton.solvers import SolverStyle3D

ASSET = Path(__file__).with_name("Car_MA_jisha1.usdc")
PAD = "/root/Car/pCube2/Mesh_019"
PLATFORM = "/root/Car/pCube1/Mesh_020"
PRESS = "/root/MA"
GROUPS = ("Logo press", "Soft body", "Platform")
FPS = 60
SUBSTEPS = 2
DT = 1.0 / (FPS * SUBSTEPS)
SCENE_SCALE = 0.25
# The two-piece symbol spans 0.23494733 m in the original animation.
# The same symbol in plasticity_press_LOGO spans 0.45 m times its 10x scene scale.
LOGO_MATCH_SCALE = 4.5 / 0.23494733
GLYPH_THICKNESS_USD = 0.10  # Extruded glyph thickness in the source asset, excluding its stem.
GLYPH_THICKNESS_SCALE = 2.0  # Shared by all logo and letter dies.
PRESS_DEPTH_PERCENT = 50 - 12.5*0.75  # 0 touches the pad. 100 embeds the full die thickness.
PRESS_SPEED = 0.5  # Multiplier relative to the scene animation rate.
CARRIAGE_SPEED = 0.4  # Independent of the die timing.
# Center the camera on the stamping station and put the base above the viewer floor.
USD_ORIGIN = np.array((2.3, 0.15, -1.92))
PAD_WIDTH_SCALE = 1.25  # Across the short side of the cake and tray.
PAD_PARTICLE_RADIUS = 0.002  # Particle-to-shape contact radius, in world meters.
PAD_YOUNGS_MODULUS = 5.0e3  # Pa
PAD_DENSITY = 0.125  # kg/m^3
PAD_POISSON_RATIO = 0.48
FRAME_CLEARANCE = 0.002
FRAME_THICKNESS = 0.018


def _add_platform_walls(builder, platform, center, size, scene_scale):
    """Fit an open-top frame around the pad in the platform's local coordinates."""
    half = 0.5 * size
    opening = half[:2] + FRAME_CLEARANCE * scene_scale + PAD_PARTICLE_RADIUS
    half_wall = 0.5 * FRAME_THICKNESS * scene_scale
    for axis in range(2):
        # End walls span the corners. Side walls meet their inner faces.
        extents = [opening[0], opening[1] + 2.0 * half_wall, half[2]]
        extents[axis] = half_wall
        for side in (-1, 1):
            wall_center = center.copy()
            wall_center[axis] += side * (opening[axis] + half_wall)
            builder.add_shape_box(
                platform,
                xform=wp.transform(wall_center, wp.quat_identity()),
                hx=extents[0],
                hy=extents[1],
                hz=extents[2],
                color=(0.66, 0.85, 0.92),
                opacity=0.18,
                label=f"pad_frame_{'xy'[axis]}_{side}",
            )


def _rounded_pad_mesh(bounds, levels):
    """Mesh a rounded box with a coarse base and progressively finer layers beneath the stamping face."""
    lo, hi = bounds
    size = hi - lo
    half = size * 0.5
    radius = 0.24 * size[2]
    counts = np.ceil(size / 0.018).astype(int)
    refined_depth = size[2] / 3 if levels else 0.0
    counts[2] = int(np.ceil((size[2] - refined_depth) / 0.018))
    axes = [np.linspace(-h, h, n + 1) for h, n in zip(half, counts, strict=True)]
    axes[2] = np.linspace(-half[2], half[2] - refined_depth, counts[2] + 1)
    core_points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    vertices = [core_points]
    offset = len(core_points)
    core_grid = np.arange(offset, dtype=np.int32).reshape(counts + 1)
    # Split each core hexahedron along the same body diagonal.
    corners = np.stack(
        [core_grid[x : x + counts[0], y : y + counts[1], z : z + counts[2]] for x, y, z in np.ndindex(2, 2, 2)],
        axis=-1,
    ).reshape(-1, 8)
    split = ((0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7))
    cells = [corners[:, split].reshape(-1, 4)]
    inner = core_grid[:, :, -1]
    inner_points, inner_start = core_points, 0
    for level in range(1, levels + 1):
        nx, ny = counts[:2] * 2**level + 1
        x, y = np.meshgrid(np.linspace(-half[0], half[0], nx), np.linspace(-half[1], half[1], ny), indexing="ij")
        depth = refined_depth * (2 ** (levels - level) - 1) / (2**levels - 1)
        outer_points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, half[2] - depth)))
        outer_start = offset
        outer = np.arange(offset, offset + x.size, dtype=np.int32).reshape(nx, ny)
        vertices.append(outer_points)
        offset += x.size
        # One inner quad faces four outer quads. Cone the boundary
        # triangles to the frustum center. The symmetric side split
        # gives both neighboring frustums the same shared triangles.
        a, b, c, d = (arr.ravel() for arr in (inner[:-1, :-1], inner[1:, :-1], inner[1:, 1:], inner[:-1, 1:]))
        rows, cols = np.array(outer.shape) - 2
        e, h, k, f, m, j, g, i, l = (
            outer[u : u + rows : 2, v : v + cols : 2].ravel() for u, v in np.ndindex(3, 3)
        )
        inner_xyz = inner_points[a - inner_start] + inner_points[c - inner_start]
        outer_xyz = outer_points[e - outer_start] + outer_points[l - outer_start]
        vertices.append(0.25 * (inner_xyz + outer_xyz))
        center = np.arange(len(a), dtype=np.int32) + offset
        offset += len(a)
        triangles = [
            (a, b, c),
            (a, c, d),
            (e, f, m),
            (e, m, h),
            (f, g, i),
            (f, i, m),
            (h, m, j),
            (h, j, k),
            (m, i, l),
            (m, l, j),
        ]
        for u, v, p, q, r in ((a, b, e, f, g), (b, c, g, i, l), (c, d, l, j, k), (d, a, k, h, e)):
            triangles.extend(((u, p, q), (u, q, v), (v, q, r)))
        cells.extend(np.column_stack((center, *tri)) for tri in triangles)
        inner, inner_points, inner_start = outer, outer_points, outer_start

    points = np.vstack(vertices)
    tets = np.vstack(cells)
    a, b, c, d = points[tets].transpose(1, 0, 2)
    flipped = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) < 0.0
    tets[flipped, :2] = tets[flipped, 1::-1]
    # Map each square corner cross section to a circular one, including the
    # interior layers. The flat stamping face and platform contact keep their heights.
    core = np.clip(points, -half + radius, half - radius)
    delta = points - core
    norm = np.linalg.norm(delta, axis=1)
    factor = np.divide(np.max(np.abs(delta), axis=1), norm, out=np.ones_like(norm), where=norm > 0)
    # Blend the corner displacement so that the thin transition cells retain volume.
    points += 0.5 * delta * (factor[:, None] - 1.0)
    points += (lo + hi) * 0.5
    a, b, c, d = points[tets].transpose(1, 0, 2)
    det = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))
    if np.any(det <= 1e-12):
        raise ValueError("Rounding the pad inverted or collapsed a tetrahedron.")
    return points, tets.ravel()


def _read_scene(builder, subdivisions, speed, press_translation, scene_scale):
    stage = Usd.Stage.Open(str(ASSET))
    # The exporter wraps the hinge angles at +/-180 degrees. Interpolating
    # those Euler samples directly sweeps a die through the pad a stroke early.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(PRESS)):
            rotation = prim.GetAttribute("xformOp:rotateXYZ")
            if not rotation or rotation.GetNumTimeSamples() < 2:
                continue
            times = rotation.GetTimeSamples()
            angles = np.array([rotation.Get(t) for t in times])
            if np.any(np.abs(np.diff(angles, axis=0)) > 180.0):
                for t, xyz in zip(times, np.unwrap(angles, axis=0, period=360.0), strict=True):
                    rotation.Set(tuple(map(float, xyz)), t)
    press = [p for p in Usd.PrimRange(stage.GetPrimAtPath(PRESS)) if p.IsA(UsdGeom.Mesh)]
    prims = [*press, stage.GetPrimAtPath(PLATFORM), stage.GetPrimAtPath(PAD)]
    groups = [0] * len(press) + [2, 1]
    first, last = stage.GetStartTimeCode(), stage.GetEndTimeCode()
    cache = UsdGeom.XformCache(first)
    centers, rest_matrices = [], []
    die_vertices = []
    for prim in prims:
        matrix = np.array(cache.GetLocalToWorldTransform(prim))
        surface = newton.usd.get_mesh(prim, compute_inertia=False, load_visual_materials=False)
        center = (surface.vertices.min(axis=0) + surface.vertices.max(axis=0)) * 0.5
        centers.append(center)
        rest_matrices.append(matrix[:3, :3])
        origin = (center @ matrix[:3, :3] + matrix[3, :3] - USD_ORIGIN) * (SCENE_SCALE * scene_scale)
        if prim.GetPath() == PAD:
            source = (surface.vertices - center) @ matrix[:3, :3] * SCENE_SCALE
            source[:, 1] *= PAD_WIDTH_SCALE
            points, indices = _rounded_pad_mesh((source.min(axis=0), source.max(axis=0)), subdivisions)
            mu = PAD_YOUNGS_MODULUS / (2.0 * (1.0 + PAD_POISSON_RATIO))
            lam = PAD_YOUNGS_MODULUS * PAD_POISSON_RATIO / ((1.0 + PAD_POISSON_RATIO) * (1.0 - 2.0 * PAD_POISSON_RATIO))
            builder.add_soft_mesh(
                pos=origin,
                rot=wp.quat_identity(),
                scale=scene_scale,
                vel=wp.vec3(),
                vertices=points,
                indices=indices,
                density=PAD_DENSITY,
                k_mu=mu,
                k_lambda=lam,
                k_damp=0.0,
                particle_radius=PAD_PARTICLE_RADIUS,
                color=(0.65, 0.27, 0.09),
                label="Mesh_019",
                custom_attributes={"style3d:volume_yield_strain": 0.06},
            )
            pad_top = points[:, 2].max() * scene_scale
            bottom = points[:, 2] < points[:, 2].min() + 0.002
            for node in np.flatnonzero(bottom):
                builder.particle_flags[node] &= ~newton.ParticleFlags.ACTIVE
        else:
            points = (surface.vertices - center) @ matrix[:3, :3] * (SCENE_SCALE * scene_scale)
            is_die = False
            is_platform = prim.GetPath() == PLATFORM
            if is_platform:
                points[:, 1] *= PAD_WIDTH_SCALE
            if not is_platform:
                slide = prim.GetParent().GetAttribute("xformOp:translate")
                keys = slide.GetTimeSamples() if slide else []
                if keys and slide.Get(keys[0])[1] - min(slide.Get(t)[1] for t in keys) > 1.0:
                    is_die = True
                    peak_time = min(keys, key=lambda t: slide.Get(t)[1])
                    peak_matrix = np.array(UsdGeom.XformCache(peak_time).GetLocalToWorldTransform(prim))
                    # Express stamping-pose vertical in the baked mesh coordinates.
                    axis = np.linalg.solve(matrix[:3, :3], peak_matrix[:3, 2])
                    axis /= np.linalg.norm(axis)
                    heights = points @ axis
                    thickness = GLYPH_THICKNESS_USD * SCENE_SCALE * scene_scale
                    # The glyph and stem share a mesh. Keep the striking face and stem tip fixed.
                    face_band = heights <= heights.min() + thickness * 1.01
                    points[face_band] += np.outer(
                        (heights[face_band] - heights.min()) * (GLYPH_THICKNESS_SCALE - 1.0), axis
                    )
                die_vertices.append(points)
                origin += press_translation
            body = builder.add_link(
                xform=wp.transform(origin, wp.quat_identity()), is_kinematic=True, label=str(prim.GetPath())
            )
            mesh = newton.Mesh(points, surface.indices, compute_inertia=False)
            cfg = builder.default_shape_cfg.copy()
            cfg.has_particle_collision = is_platform or is_die
            if not is_platform:
                cfg.mu = 0.05
            builder.add_shape_mesh(
                body, mesh=mesh, cfg=cfg, color=(0.12, 0.16, 0.20) if is_platform else (0.60, 0.71, 0.78)
            )

    # Bake the composed USD transforms at the actual physics times. Initial scale
    # and shear are already in each mesh. Only the subsequent rigid motion belongs in a pose.
    rate = stage.GetTimeCodesPerSecond() * speed
    times = np.minimum(first + np.arange(int(np.ceil((last - first) / (DT * rate))) + 1) * DT * rate, last)
    tracks = np.empty((len(times), len(prims), 7), dtype=np.float32)
    inv_rest = np.linalg.inv(rest_matrices)
    for i, time in enumerate(times):
        cache.SetTime(Usd.TimeCode(time))
        matrices = np.array([np.array(cache.GetLocalToWorldTransform(p)) for p in prims])
        tracks[i, :, :3] = (np.einsum("ni,nij->nj", centers, matrices[:, :3, :3]) + matrices[:, 3, :3] - USD_ORIGIN) * (
            SCENE_SCALE * scene_scale
        )
        # USD matrices act on rows. Warp quaternions rotate column vectors.
        tracks[i, :, 3:] = Rotation.from_matrix((inv_rest @ matrices[:, :3, :3]).transpose(0, 2, 1)).as_quat()
    # Each die swings on its parent hinge, then stamps along its local Y
    # axis. Extend only the downward slide, after the hinge has settled.
    for i, prim in enumerate(press):
        slide = prim.GetParent().GetAttribute("xformOp:translate")
        if not slide or slide.GetNumTimeSamples() < 2:
            continue
        keys = slide.GetTimeSamples()
        heights = np.array([slide.Get(t)[1] for t in keys])
        travel = heights[0] - heights.min()
        if travel > 1.0:
            stroke = np.clip((heights[0] - np.interp(times, keys, heights)) / travel, 0.0, 1.0)
            peak = int(np.argmax(stroke))
            die_z = Rotation.from_quat(tracks[peak, i, 3:]).apply(die_vertices[i])[:, 2]
            face_z = tracks[peak, i, 2] + press_translation[2] + die_z.min()
            glyph_thickness = GLYPH_THICKNESS_USD * GLYPH_THICKNESS_SCALE * SCENE_SCALE * scene_scale
            target_z = tracks[peak, -1, 2] + pad_top - glyph_thickness * PRESS_DEPTH_PERCENT / 100.0
            tracks[:, i, 2] += (target_z - face_z) * stroke / stroke[peak]
    # Body and track ordering match: press parts first, then the platform.
    # All initial mesh rotations are baked, so its local axes start world-aligned.
    platform_body = len(press)
    rest_points = np.asarray(builder.particle_q)
    center = 0.5 * (rest_points.min(axis=0) + rest_points.max(axis=0))
    _add_platform_walls(
        builder,
        platform_body,
        center - tracks[0, platform_body, :3],
        np.ptp(rest_points, axis=0),
        scene_scale,
    )
    shaft = next(i for i, prim in enumerate(press) if prim.GetParent().GetName() == "Gan")
    return tracks, groups, [shaft, len(prims) - 1, len(press)]


@wp.func
def _sample_pose(tracks: wp.array2d[wp.transform], tick: float, i: int):
    k = int(tick)
    a = tracks[k, i]
    b = tracks[wp.min(k + 1, tracks.shape[0] - 1), i]
    fraction = tick - float(k)
    return wp.transform(
        wp.lerp(wp.transform_get_translation(a), wp.transform_get_translation(b), fraction),
        wp.quat_slerp(wp.transform_get_rotation(a), wp.transform_get_rotation(b), fraction),
    )


@wp.func
def _pose(key: wp.transform, pivot: wp.transform, offset: wp.transform):
    center = wp.transform_get_translation(pivot)
    p = wp.transform_point(offset, wp.transform_get_translation(key) - center) + center
    return wp.transform(p, wp.transform_get_rotation(offset) * wp.transform_get_rotation(key))


@wp.kernel
def _drive(
    tracks: wp.array2d[wp.transform],
    groups: wp.array[int],
    pivots: wp.array[int],
    ticks: wp.array[float],
    rates: wp.array[float],
    previous: wp.array[wp.transform],
    offsets: wp.array[wp.transform],
    poses: wp.array[wp.transform],
    targets: wp.array[wp.transform],
    pad_delta: wp.array[wp.transform],
    carriage_velocity: wp.array[wp.vec3],
    inertial_delta_v: wp.array[wp.vec3],
):
    i = wp.tid()
    g = groups[i]
    t = ticks[g]
    u = wp.min(t + rates[g], float(tracks.shape[0] - 1))
    key = _sample_pose(tracks, t, i)
    next_key = _sample_pose(tracks, u, i)
    old = _pose(key, _sample_pose(tracks, t, pivots[g]), previous[g])
    new = _pose(next_key, _sample_pose(tracks, u, pivots[g]), offsets[g])
    if i == poses.shape[0]:
        # Free nodes keep world momentum when the carriage accelerates.
        v = (wp.transform_get_translation(next_key) - wp.transform_get_translation(key)) / DT
        inertial_delta_v[0] = wp.quat_rotate(wp.transform_get_rotation(offsets[g]), carriage_velocity[0] - v)
        carriage_velocity[0] = v
        pad_delta[0] = wp.transform_multiply(new, wp.transform_inverse(old))
    else:
        poses[i] = old
        targets[i] = new


@wp.kernel
def _drive_bodies(
    delta: wp.array[wp.transform],
    targets: wp.array[wp.transform],
    poses: wp.array[wp.transform],
    velocities: wp.array[wp.spatial_vector],
):
    # Work in the transported pad frame. Shared carriage motion then produces
    # no relative impact velocity between the pad and its platform.
    i = wp.tid()
    old = wp.transform_multiply(delta[0], poses[i])
    new = targets[i]
    dq = wp.transform_get_rotation(new) * wp.quat_inverse(wp.transform_get_rotation(old))
    if dq[3] < 0.0:
        dq = -dq
    axis, angle = wp.quat_to_axis_angle(dq)
    v = (wp.transform_get_translation(new) - wp.transform_get_translation(old)) / DT
    poses[i] = old
    velocities[i] = wp.spatial_vector(v, axis * (angle / DT))


@wp.kernel
def _carry_pad(
    delta: wp.array[wp.transform],
    inertial_delta_v: wp.array[wp.vec3],
    flags: wp.array[int],
    positions: wp.array[wp.vec3],
    velocities: wp.array[wp.vec3],
):
    i = wp.tid()
    positions[i] = wp.transform_point(delta[0], positions[i])
    if flags[i] & newton.ParticleFlags.ACTIVE:
        velocities[i] = wp.transform_vector(delta[0], velocities[i]) + inertial_delta_v[0]


@wp.kernel
def _pin_pad_base(
    particles: wp.array[int],
    local_positions: wp.array[wp.vec3],
    platform_pose: wp.array[wp.transform],
    positions: wp.array[wp.vec3],
):
    i = wp.tid()
    positions[particles[i]] = wp.transform_point(platform_pose[0], local_positions[i])


@wp.kernel
def _advance(ticks: wp.array[float], rates: wp.array[float], last: int):
    g = wp.tid()
    ticks[g] = wp.min(ticks[g] + rates[g], float(last))


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame_dt = 1.0 / FPS
        self.sim_time = 0.0
        self.scene_scale = LOGO_MATCH_SCALE
        if not np.isfinite(GLYPH_THICKNESS_SCALE) or GLYPH_THICKNESS_SCALE <= 0:
            raise ValueError("GLYPH_THICKNESS_SCALE must be finite and positive.")
        if not 0 <= PRESS_DEPTH_PERCENT <= 100:
            raise ValueError("PRESS_DEPTH_PERCENT must be between 0 and 100.")
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.has_shape_collision = False
        builder.default_shape_cfg.density = 0.0
        SolverStyle3D.register_custom_attributes(builder)
        self.subdivisions = 2
        self.animation_speed = 0.5
        self.translation = np.zeros((3, 3))
        # Raise the swing path for clearance before stamping.
        self.translation[0, 2] = 0.030 * self.scene_scale
        tracks, groups, pivots = _read_scene(
            builder,
            self.subdivisions,
            self.animation_speed,
            self.translation[0],
            self.scene_scale,
        )
        self.model = builder.finalize()
        pad_bottom = np.flatnonzero(
            self.model.particle_q.numpy()[:, 2] < self.model.particle_q.numpy()[:, 2].min() + 0.002 * self.scene_scale
        )
        platform_index = len(groups) - 2
        initial_platform_pose = self.model.body_q.numpy()[platform_index]
        platform_rotation = Rotation.from_quat(initial_platform_pose[3:])
        bottom_local = platform_rotation.inv().apply(
            self.model.particle_q.numpy()[pad_bottom] - initial_platform_pose[:3]
        ).astype(np.float32)
        self.press_shape_count = len(groups) - 2  # One mesh per USD press body, followed by the platform and walls.
        self.show_press = True
        device = self.model.device
        self.tracks = wp.array(tracks, dtype=wp.transform, device=device)
        self.groups = wp.array(groups, dtype=int, device=device)
        self.pivots = wp.array(pivots, dtype=int, device=device)
        self.ticks = wp.zeros(3, dtype=float, device=device)

        self.press_speed = PRESS_SPEED
        self.play = [True] * 3
        self.selected_group = 0
        self.rates = wp.array([self.press_speed, CARRIAGE_SPEED, CARRIAGE_SPEED], dtype=float, device=device)
        self.rotation = np.zeros((3, 3))
        self.offsets = wp.array(self._offset_values(), dtype=wp.transform, device=device)
        self.previous = wp.clone(self.offsets)
        self.targets = wp.empty_like(self.model.body_q)
        self.platform_index = platform_index
        self.pad_bottom = wp.array(pad_bottom, dtype=int, device=device)
        self.pad_bottom_local = wp.array(bottom_local, dtype=wp.vec3, device=device)
        self.pad_delta = wp.empty(1, dtype=wp.transform, device=device)
        # The first USD frame is already moving. Start with its prescribed speed.
        initial_velocity = (tracks[1, -1, :3] - tracks[0, -1, :3]) * (CARRIAGE_SPEED / DT)
        self.carriage_velocity = wp.array([initial_velocity], dtype=wp.vec3, device=device)
        self.inertial_delta_v = wp.zeros_like(self.carriage_velocity)
        self.model.soft_contact_ke = 2e3
        self.model.soft_contact_kd = 0.0
        self.solver = SolverStyle3D(
            self.model,
            dynamics=SolverStyle3D.Dynamics.ALL,
            config=SolverStyle3D.Config(iterations=15, linear_iterations=15),
        )
        self.solver.collision.stiff_vf = self.solver.collision.stiff_ee = self.solver.collision.stiff_ef = 0.0
        self.solver.collision.enable_contact_off_diagonal = True
        #self.solver.collision.radius = 5e-3 
           
        self.state, self.next_state = self.model.state(), self.model.state()
        self.pipeline = newton.CollisionPipeline(
            self.model,
            soft_contact_gap=0.06,
            rigid_contact_max=0,
            enable_rigid_soft_full_surface_contact=True,
        )
        self.contacts = self.pipeline.contacts()
        self.saw_die_contact = False
        self.control = self.model.control()
        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.45, -1.85, 1.10) * self.scene_scale, -22.0, 103.0)
        self.graph = None
        if device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture(device=device) as capture:
                self.simulate()
            self.graph = capture.graph

    def _offset_values(self):
        quats = Rotation.from_euler("xyz", self.rotation, degrees=True).as_quat()
        return np.column_stack((self.translation, quats)).astype(np.float32)

    def gui(self, ui):
        changed, self.show_press = ui.checkbox("Show press", self.show_press)
        if changed:
            opacity = self.model.shape_opacity.numpy()
            opacity[: self.press_shape_count] = float(self.show_press)
            self.model.shape_opacity.assign(opacity)
        for g, label in enumerate(GROUPS):
            if ui.radio_button(label, self.selected_group == g):
                self.selected_group = g
        g = self.selected_group
        ui.separator()
        toggled, self.play[g] = ui.checkbox("Play USD animation", self.play[g])
        speed_changed = False
        if g == 0:
            speed_changed, self.press_speed = ui.slider_float("Press speed (x)", self.press_speed, 0.1, 1.0)
        if toggled or speed_changed:
            self.rates.assign(
                np.asarray(self.play, dtype=np.float32) * [self.press_speed, CARRIAGE_SPEED, CARRIAGE_SPEED]
            )
        changed = False
        for values, label, increment in (
            (self.translation, "Translation (m)", 0.005 * self.scene_scale),
            (self.rotation, "Rotation (deg)", 1.0),
        ):
            for axis, name in enumerate("XYZ"):
                edited, values[g, axis] = ui.input_float(f"{label} {name}", float(values[g, axis]), increment)
                changed |= edited
        if changed:
            self.offsets.assign(self._offset_values())

    def simulate(self):
        device = self.model.device
        for _ in range(SUBSTEPS):
            self.state.clear_forces()
            self.viewer.apply_forces(self.state)
            wp.launch(
                _drive,
                dim=self.model.body_count + 1,
                inputs=[
                    self.tracks,
                    self.groups,
                    self.pivots,
                    self.ticks,
                    self.rates,
                    self.previous,
                    self.offsets,
                    self.state.body_q,
                    self.targets,
                    self.pad_delta,
                    self.carriage_velocity,
                    self.inertial_delta_v,
                ],
                device=device,
            )
            wp.launch(
                _carry_pad,
                dim=self.model.particle_count,
                inputs=[
                    self.pad_delta,
                    self.inertial_delta_v,
                    self.model.particle_flags,
                    self.state.particle_q,
                    self.state.particle_qd,
                ],
                device=device,
            )
            wp.launch(
                _drive_bodies,
                dim=self.model.body_count,
                inputs=[self.pad_delta, self.targets, self.state.body_q, self.state.body_qd],
                device=device,
            )
            wp.launch(
                _pin_pad_base,
                dim=len(self.pad_bottom),
                inputs=[
                    self.pad_bottom,
                    self.pad_bottom_local,
                    self.targets[self.platform_index : self.platform_index + 1],
                    self.state.particle_q,
                ],
                device=device,
            )
            self.pipeline.collide(self.state, self.contacts)
            self.solver.step(self.state, self.next_state, self.control, self.contacts, DT)
            wp.copy(self.next_state.body_q, self.targets)
            wp.copy(self.previous, self.offsets)
            wp.launch(_advance, dim=3, inputs=[self.ticks, self.rates, self.tracks.shape[0] - 1], device=device)
            self.state, self.next_state = self.next_state, self.state

    def step(self):
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        self.viewer.end_frame()

    def test_post_step(self):
        """Keep the pad stable throughout the stroke and record die contact candidates."""
        positions = self.state.particle_q.numpy()
        assert np.isfinite(positions).all()
        assert np.isfinite(self.state.body_q.numpy()).all()
        assert np.ptp(positions[:, 2]) < 0.19 * self.scene_scale, "The pad developed a spike."
        if not self.saw_die_contact:
            count = int(self.contacts.soft_contact_count.numpy()[0])
            shapes = self.contacts.soft_contact_shape.numpy()[:count]
            self.saw_die_contact = bool(np.any((shapes >= 0) & (shapes < self.press_shape_count)))

    def test_final(self):
        """Check that the first die leaves a recessed stroke after release."""
        stretch = self.state.style3d.tet_plastic_rest_stretch.numpy()
        assert np.isfinite(stretch).all()
        assert self.saw_die_contact, "No die reached the pad's contact detection band."
        rest = self.model.particle_q.numpy()
        top = np.isclose(rest[:, 2], rest[:, 2].max())
        center = (rest[:, :2].max(axis=0) + rest[:, :2].min(axis=0)) * 0.5
        # A patch inside the broad stroke of Mesh_037, measured from the pad center at scale 1.
        local_xy = (rest[top, :2] - center) / self.scene_scale
        stroke = np.linalg.norm(local_xy - (-0.353, 0.063), axis=1) < 0.012
        heights = self.state.particle_q.numpy()[top, 2]
        assert np.median(heights) - np.median(heights[stroke]) > 0.001 * self.scene_scale, "The imprint disappeared."
        tracks = self.tracks.numpy()
        # Quaternion sign is arbitrary. A wrapped hinge takes nearly a full turn
        # in one USD frame rather than following the small authored rotation.
        dot = np.abs(np.sum(tracks[1:, :, 3:] * tracks[:-1, :, 3:], axis=2))
        assert dot.min() > np.cos(np.deg2rad(10.0 * self.animation_speed)), "Unexpected substep rotation."
        expected = tracks[-1, :-1, :3] + self.translation[self.groups.numpy()[:-1]]
        np.testing.assert_allclose(self.state.body_q.numpy()[:, :3], expected, atol=1.0e-5)

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=22 * FPS)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
