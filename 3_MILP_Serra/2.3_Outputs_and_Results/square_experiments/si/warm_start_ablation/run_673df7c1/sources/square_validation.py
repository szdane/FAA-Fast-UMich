"""Active-face/corner validation for piecewise affine relative trajectories.

For an axis-aligned square with vertical clearance, the forbidden relative
positions form a box. Along one time interval, its six signed, normalized
face distances are affine. The minimum of their upper envelope occurs at
an endpoint or a face intersection (the active-corner events). Enumerating
these events checks the entire interval without time sampling. This is a
numeric specialization, not a PVS certificate from ACM-core.
"""
import itertools
import time

import numpy as np
from gurobipy import GRB


def active_corner_minimum(near, far, horizontal, vertical):
    scale = np.array([horizontal, horizontal, vertical])
    start = np.asarray(near, dtype=float) / scale
    change = (np.asarray(far, dtype=float) - near) / scale
    offsets = np.r_[start, -start]
    slopes = np.r_[change, -change]
    events = [0.0, 1.0]
    for a, b in itertools.combinations(range(6), 2):
        denominator = slopes[a] - slopes[b]
        if abs(denominator) > 1e-14:
            alpha = (offsets[b] - offsets[a]) / denominator
            if 0 < alpha < 1:
                events.append(float(alpha))
    values = [(float(np.max(offsets + alpha * slopes)), alpha) for alpha in events]
    return min(values)


def validate(xyz, ends, entries, horizontal, vertical, tolerance=1e-5):
    conflicts = []
    minimum = None
    checked = 0
    for i, j in itertools.combinations(range(len(xyz)), 2):
        first = max(entries[i], entries[j])
        for k in range(first, xyz.shape[1]):
            # Match the model's waypoint removal rule; an arrival interval
            # remains checked right up to its terminal point.
            if k == first:
                if ends[i, k] > .5 or ends[j, k] > .5:
                    continue
                near = far = xyz[j, k] - xyz[i, k]
            else:
                if ends[i, k-1] > .5 or ends[j, k-1] > .5:
                    continue
                near = xyz[j, k-1] - xyz[i, k-1]
                far = xyz[j, k] - xyz[i, k]
            margin, alpha = active_corner_minimum(near, far, horizontal, vertical)
            checked += 1
            minimum = margin if minimum is None else min(minimum, margin)
            if margin < 1 - tolerance:
                conflicts.append(dict(i=i, j=j, k=k, alpha=alpha, normalized_clearance=margin,
                                      point_only=k == first))
    return dict(checked_intervals=checked, minimum_normalized_clearance=minimum,
                conflicts=conflicts, passed=not conflicts, tolerance=tolerance)


def add_square_sample(model, axes, ends, i, j, k, alpha, horizontal, vertical,
                      tag, point_only=False, buffer=0.0):
    """Six linear indicator faces at a fixed interpolated time."""
    faces = model.addVars(6, vtype=GRB.BINARY, name=f"square_{tag}")
    previous = k if point_only else k - 1
    model.addConstr(faces.sum() + ends[i][previous] + ends[j][previous] >= 1)
    for axis_index, (axis, clearance) in enumerate(zip(axes, (horizontal, horizontal, vertical))):
        delta = ((1-alpha) * (axis[j][previous] - axis[i][previous])
                 + alpha * (axis[j][k] - axis[i][k]))
        model.addConstr((faces[2*axis_index] == 1) >> (delta >= clearance*(1+buffer)))
        model.addConstr((faces[2*axis_index+1] == 1) >> (-delta >= clearance*(1+buffer)))


def solve_and_validate(model, axes, ends, entries, horizontal, vertical,
                       mode, budget, max_rounds=100):
    started = time.perf_counter()
    history = []
    cuts = 0
    for iteration in range(max_rounds):
        remaining = budget - (time.perf_counter() - started)
        if remaining <= 0:
            break
        model.Params.TimeLimit = remaining
        model.optimize()
        if not model.SolCount:
            break
        xyz = np.array([[[axis[i][k].X for axis in axes] for k in range(len(ends[i]))]
                        for i in range(len(ends))])
        end_values = np.array([[flight[k].X for k in range(len(flight))] for flight in ends])
        validation = validate(xyz, end_values, entries, horizontal, vertical)
        history.append(dict(iteration=iteration, runtime=model.Runtime,
                            objective=model.ObjVal, gap=model.MIPGap,
                            conflicts=len(validation['conflicts']),
                            minimum_normalized_clearance=validation['minimum_normalized_clearance']))
        print(f"VALIDATION round={iteration} conflicts={len(validation['conflicts'])}", flush=True)
        if validation['passed'] or mode == 'capsule':
            break
        if iteration == max_rounds-1 or time.perf_counter() - started >= budget:
            break
        # Retain the previous incumbent as a start for the refined model.
        for var in model.getVars():
            var.Start = var.X
        for conflict in validation['conflicts']:
            add_square_sample(model, axes, ends, conflict['i'], conflict['j'], conflict['k'],
                              conflict['alpha'], horizontal, vertical, f"cut_{cuts}",
                              conflict['point_only'], buffer=1e-4)
            cuts += 1
        model.update()
    return dict(solve_wall_seconds=time.perf_counter()-started, cuts=cuts, rounds=history,
                validation=validation if history and model.SolCount else None)
