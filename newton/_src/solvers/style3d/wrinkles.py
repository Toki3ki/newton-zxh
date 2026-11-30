# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Three-layer plastic corrections for persistent wrinkles in Style3D."""

import numpy as np
import warp as wp



@wp.func
def _hinge_geometry(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3):
    edge = x3 - x2
    length = wp.length(edge)
    n0 = wp.cross(x2 - x0, x3 - x0)
    n1 = wp.cross(x3 - x1, x2 - x1)
    valid = length > 0.0 and wp.min(wp.length(n0), wp.length(n1)) > 1.0e-6 * length * length
    angle = float(0.0)
    if valid:
        n0 = wp.normalize(n0)
        n1 = wp.normalize(n1)
        angle = wp.atan2(wp.dot(wp.cross(n0, n1), edge / length), wp.dot(n0, n1))
    return valid, angle, n0


@wp.func
def _elastic_hinge_angle(angle: float, rest: float, plastic: float):
    delta = angle - rest - plastic
    return wp.atan2(wp.sin(delta), wp.cos(delta))


@wp.func
def _plane_stress_trial(strain: wp.vec3, nu: float, multiplier: float):
    """Return stress divided by Young's modulus for a plane-stress J2 trial state."""
    plus = (strain[0] + strain[1]) / (1.0 - nu + 0.5 * multiplier)
    minus = (strain[0] - strain[1]) / (1.0 + nu + 1.5 * multiplier)
    shear = strain[2] / (2.0 * (1.0 + nu) + 3.0 * multiplier)
    return wp.vec3(0.5 * (plus + minus), 0.5 * (plus - minus), shear)


@wp.func
def _von_mises(stress: wp.vec3):
    return wp.sqrt(
        wp.max(stress[0] * stress[0] - stress[0] * stress[1] + stress[1] * stress[1] + 3.0 * stress[2] * stress[2], 0.0)
    )


@wp.func
def _plane_stress_return(
    strain: wp.vec3,
    plastic: wp.vec3,
    accumulated: float,
    nu: float,
    yield_strain: float,
    hardening_ratio: float,
):
    """Apply a backward-Euler J2 return with zero through-thickness stress.

    With ``lambda = E * delta_gamma / sigma_eq``, solve
    ``q(lambda) * (1 - H/E * lambda) = sigma_y/E + H/E * p``.
    The associated in-plane plastic increment is
    ``lambda * (sx - sy/2, sy - sx/2, 3*txy)``.
    """
    elastic = strain - plastic
    stress = _plane_stress_trial(elastic, nu, 0.0)
    threshold = yield_strain + hardening_ratio * accumulated
    next_plastic = plastic
    next_accumulated = accumulated
    if _von_mises(stress) > threshold:
        lower = float(0.0)
        upper = float(1.0)
        for _ in range(32):
            candidate = _plane_stress_trial(elastic, nu, upper)
            if _von_mises(candidate) * (1.0 - hardening_ratio * upper) <= threshold:
                break
            upper *= 2.0
        for _ in range(28):
            mid = 0.5 * (lower + upper)
            candidate = _plane_stress_trial(elastic, nu, mid)
            if _von_mises(candidate) * (1.0 - hardening_ratio * mid) > threshold:
                lower = mid
            else:
                upper = mid
        multiplier = 0.5 * (lower + upper)
        stress = _plane_stress_trial(elastic, nu, multiplier)
        next_plastic += multiplier * wp.vec3(
            stress[0] - 0.5 * stress[1],
            stress[1] - 0.5 * stress[0],
            3.0 * stress[2],
        )
        next_accumulated += multiplier * _von_mises(stress)
    return next_plastic, next_accumulated


@wp.kernel
def compute_bend_target_kernel(
    pos: wp.array[wp.vec3],
    edges: wp.array2d[int],
    edge_faces: wp.array2d[int],
    edge_slots: wp.array2d[int],
    curvature_to_angle: wp.array2d[wp.vec3],
    curvature: wp.array[wp.vec3],
    rest_angles: wp.array[float],
    rest_lengths: wp.array[float],
    target: wp.array[wp.vec3],
):
    eid = wp.tid()
    if edge_faces[eid, 0] < 0:
        return
    edge = edges[eid]
    x0, x1, x2, x3 = pos[edge[0]], pos[edge[1]], pos[edge[2]], pos[edge[3]]
    valid, angle, normal = _hinge_geometry(x0, x1, x2, x3)
    target[eid] = wp.vec3(0.0)
    if valid:
        preferred = rest_angles[eid]
        for side in range(2):
            fid = edge_faces[eid, side]
            preferred += 0.5 * wp.dot(curvature_to_angle[fid, edge_slots[eid, side]], curvature[fid])
        # A folded isometric hinge has |sum(w_i x_i)| = 2 L |sin(theta/2)|.
        nearest = angle - _elastic_hinge_angle(angle, preferred, 0.0)
        bisector = wp.quat_rotate(wp.quat_from_axis_angle(wp.normalize(x3 - x2), 0.5 * angle), normal)
        target[eid] = bisector * (2.0 * rest_lengths[eid] * wp.sin(0.5 * nearest))


class Wrinkles:
    """Solver-owned rest topology and scratch arrays; histories belong to State."""

    def __init__(self, model):
        values = np.column_stack(
            [
                getattr(model.style3d, f"tri_metal_{name}").numpy()
                for name in ("thickness", "yield_strain", "hardening_ratio")
            ]
        )
        active = values[:, 0] > 0.0
        plastic = values[:, 1] > 0.0
        self.has_plasticity = bool(np.any(plastic))
        # Isotropic plane stress gives ks / ku = (1 - nu) / 2.
        ku, kv, ks = model.style3d.tri_aniso_ke.numpy()[plastic].T
        if not np.isfinite([ku, kv, ks]).all() or np.any(ku <= 0) or not np.allclose(ku, kv, atol=0):
            raise ValueError("Layered J2 plasticity requires isotropic membrane stiffness (ku = kv > 0).")
        nu = np.zeros(model.tri_count, dtype=np.float32)
        nu[plastic] = 1.0 - 2.0 * ks / ku
        if np.any((nu[plastic] <= -1.0) | (nu[plastic] >= 0.5)):
            raise ValueError("Layered J2 plasticity requires -1 < 1 - 2 * ks / ku < 0.5.")
        self.materials = wp.array(np.column_stack((nu, values)), dtype=float, device=model.device)
        faces, edges = model.tri_indices.numpy(), model.edge_indices.numpy()
        poses, areas = model.tri_poses.numpy(), model.tri_areas.numpy()
        face_edges = np.full((model.tri_count, 3), -1, dtype=np.int32)
        coefficients = np.zeros((model.tri_count, 3, 3), dtype=np.float32)
        edge_faces = np.full((model.edge_count, 2), -1, dtype=np.int32)
        slots = np.zeros((model.edge_count, 2), dtype=np.int32)
        lookup = {}
        for fid, face in enumerate(faces):
            for j in range(3):
                key = tuple(sorted((face[j], face[(j + 1) % 3])))
                lookup.setdefault(key, []).append((fid, j))
        for eid, edge in enumerate(edges):
            if min(edge[:2]) < 0:
                continue
            neighbors = lookup[tuple(sorted(edge[2:]))]
            if not any(active[fid] for fid, _ in neighbors):
                continue
            if not all(active[fid] for fid, _ in neighbors):
                raise ValueError("Metal and cloth triangles must not share an interior edge.")
            for side, (fid, j) in enumerate(neighbors):
                uv = np.vstack((np.zeros(2), np.linalg.inv(poses[fid]).T))
                direction = uv[(j + 1) % 3] - uv[j]
                length = np.linalg.norm(direction)
                mx, my = -direction[1] / length, direction[0] / length
                face_edges[fid, j] = eid
                coefficients[fid, j] = length / (2.0 * areas[fid]) * np.array((mx * mx, my * my, 2.0 * mx * my))
                edge_faces[eid, side], slots[eid, side] = fid, j
        self.face_edges = wp.array(face_edges, dtype=int, device=model.device)
        self.coefficients = wp.array(coefficients, dtype=wp.vec3, device=model.device)
        self.edge_faces = wp.array(edge_faces, dtype=int, device=model.device)
        self.edge_slots = wp.array(slots, dtype=int, device=model.device)
        # Invert curvature = coefficients.T @ hinge_angles in the material frame.
        inverse = np.linalg.pinv(coefficients.transpose(0, 2, 1).astype(np.float64))
        self.curvature_to_angle = wp.array(inverse, dtype=wp.vec3, device=model.device)
        self.stretch_target = wp.full(model.tri_count, wp.vec3(1.0, 1.0, 0.0), dtype=wp.vec3, device=model.device)
        self.rest_curvature = wp.zeros_like(self.stretch_target)
        self.bend_target = wp.zeros(model.edge_count, dtype=wp.vec3, device=model.device)
        if self.has_plasticity:
            self.plastic = wp.zeros(model.tri_count, dtype=wp.mat33, device=model.device)
            self.accumulated = wp.zeros_like(self.stretch_target)

    def evaluate(self, model, pos, state_in, state_out=None):
        """Evaluate trial targets and optionally commit the converged plastic history."""
        from .kernels import eval_wrinkles_kernel  # noqa: PLC0415

        if self.has_plasticity:
            plastic = self.plastic if state_out is None else state_out.style3d.tri_metal_plastic_strain
            accumulated = self.accumulated if state_out is None else state_out.style3d.tri_metal_accumulated_strain
            wp.launch(
                eval_wrinkles_kernel,
                dim=model.tri_count,
                inputs=[
                    pos,
                    model.tri_indices,
                    model.tri_poses,
                    self.materials,
                    model.edge_indices,
                    self.face_edges,
                    self.coefficients,
                    model.edge_rest_angle,
                    state_in.style3d.tri_metal_plastic_strain,
                    state_in.style3d.tri_metal_accumulated_strain,
                ],
                outputs=[self.stretch_target, self.rest_curvature, plastic, accumulated],
                device=model.device,
            )
        if state_out is None:
            wp.launch(
                compute_bend_target_kernel,
                dim=model.edge_count,
                inputs=[
                    pos,
                    model.edge_indices,
                    self.edge_faces,
                    self.edge_slots,
                    self.curvature_to_angle,
                    self.rest_curvature,
                    model.edge_rest_angle,
                    model.edge_rest_length,
                ],
                outputs=[self.bend_target],
                device=model.device,
            )
