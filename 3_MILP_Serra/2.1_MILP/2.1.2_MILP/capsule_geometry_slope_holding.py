"""
Active-corner capsule separation geometry - scalar-slope formulation.

An explicit segment slope m = dy/dx and perpendicular
slope m' = -dx/dy, used directly in "y {>=,<=} m*x + b"-style line tests,
rather than the vector dot/cross-product forms in capsule_geometry.py.

Two consequences of using m and m' directly (rather than cross-multiplying
by dx/dy the way capsule_geometry.py does):

  - m is undefined for a vertical segment (dx=0); m' is undefined for a
    horizontal one (dy=0). Each gets an explicit fallback to a vertical-
    line test in that one case.

  - (1) and (6) pass exactly through the far/near waypoint (no offset), so
    their sense only has to encode "which side is the direction of
    travel" - but because m' is used directly (not cross-multiplied),
    picking that sense genuinely depends on the segment's direction
    (specifically sign(dy), tie-broken by sign(dx) when dy==0), unlike
    capsule_geometry.py's dot-product form, which is already direction-
    consistent for any (dx,dy). So this version does need a small
    direction lookup for (1)/(6). (3)/(4) need no such lookup: each is a
    direction-invariant "clear of the strip on this fixed side" test,
    expressed as the line through the near waypoint offset by
    delta_sep*sqrt(1+m^2) - the correct perpendicular-to-a-slope-m-line
    offset - computed via Gurobi's power general constraint.

HOLDING ADDITIONS (only in this copy; everything above the "Holding-pattern
separation" section is unchanged from capsule_geometry_slope.py):

  - racetrack_dimensions(): size of the oval ("racetrack") a holding
    aircraft flies in one time step.
  - holding_cube_half_extents(): size of the no-go box around a hold. The box
    fits the racetrack whichever way it points, plus the normal separation.
    It is wide but only 200 ft tall, so holds can stack.
  - add_holding_cube_clearance(): keeps a point, or a whole straight leg,
    outside that box while a hold is active.
"""
from gurobipy import GRB
import math


def build_seg_geom_slope(m, diffx1, diffy1, tag, eps=1e-3, big_m=1e5, slope_bound=1e4):
    """Segment geometry for the scalar-slope formulation: segment length,
    direction-sign indicators, and the (conditionally-defined) slope and
    perpendicular slope, returning the geom dict consumed by
    add_capsule_direction_slope.

    eps must be safely larger than Gurobi's default FeasibilityTol (1e-6) -
    see capsule_geometry.build_seg_geom for why.

    slope_bound caps how large m_slope/m_perp (and the terms derived from
    them) are allowed to be. Unlike the vector formulation in
    capsule_geometry.py, an explicit slope is fundamentally unbounded near
    a vertical/horizontal segment (m_slope = dy/dx blows up as dx -> eps),
    and Gurobi's nonconvex solver needs finite variable bounds to build a
    useful relaxation for the bilinear terms that use it - leaving it
    unbounded produces the "variables with very large bounds participating
    in nonlinear terms" warning and a much slower solve. The true worst
    case within the "regular" (non-fallback) branch is bounded by
    (max plausible |dx| or |dy| over one step) / eps, so pass a
    slope_bound comfortably above that for your problem's actual position
    and velocity scale; the default (1e4) is a generic, permissive cap.
    """
    seglen = m.addVar(name=f"seglenS_{tag}")
    m.addConstr(seglen * seglen == diffx1 * diffx1 + diffy1 * diffy1, name=f"seglenS_def_{tag}")

    moves = m.addVar(vtype=GRB.BINARY, name=f"movesS_{tag}")
    m.addGenConstrIndicator(moves, 1, seglen, GRB.GREATER_EQUAL, eps, name=f"movesS_on_{tag}")
    m.addGenConstrIndicator(moves, 0, seglen, GRB.LESS_EQUAL, eps, name=f"movesS_off_{tag}")

    dxpos = m.addVar(vtype=GRB.BINARY, name=f"dxposS_{tag}")
    m.addGenConstrIndicator(dxpos, 1, diffx1, GRB.GREATER_EQUAL, eps, name=f"dxposS_on_{tag}")
    m.addGenConstrIndicator(dxpos, 0, diffx1, GRB.LESS_EQUAL, eps, name=f"dxposS_off_{tag}")

    dxneg = m.addVar(vtype=GRB.BINARY, name=f"dxnegS_{tag}")
    m.addGenConstrIndicator(dxneg, 1, diffx1, GRB.LESS_EQUAL, -eps, name=f"dxnegS_on_{tag}")
    m.addGenConstrIndicator(dxneg, 0, diffx1, GRB.GREATER_EQUAL, -eps, name=f"dxnegS_off_{tag}")

    dypos = m.addVar(vtype=GRB.BINARY, name=f"dyposS_{tag}")
    m.addGenConstrIndicator(dypos, 1, diffy1, GRB.GREATER_EQUAL, eps, name=f"dyposS_on_{tag}")
    m.addGenConstrIndicator(dypos, 0, diffy1, GRB.LESS_EQUAL, eps, name=f"dyposS_off_{tag}")

    dyneg = m.addVar(vtype=GRB.BINARY, name=f"dynegS_{tag}")
    m.addGenConstrIndicator(dyneg, 1, diffy1, GRB.LESS_EQUAL, -eps, name=f"dynegS_on_{tag}")
    m.addGenConstrIndicator(dyneg, 0, diffy1, GRB.GREATER_EQUAL, -eps, name=f"dynegS_off_{tag}")

    # m_slope = dy/dx, pinned down (m_slope*dx == dy) only while dx != 0;
    # left free (and unused) on the vertical-segment fallback branch.
    # Bounded (see slope_bound above) so Gurobi can build a useful
    # relaxation for the bilinear terms it appears in.
    m_slope = m.addVar(lb=-slope_bound, ub=slope_bound, name=f"mslope_{tag}")
    m.addConstr(m_slope * diffx1 - diffy1 <= big_m * (1 - dxpos - dxneg), name=f"mslope_hi_{tag}")
    m.addConstr(m_slope * diffx1 - diffy1 >= -big_m * (1 - dxpos - dxneg), name=f"mslope_lo_{tag}")

    # m_perp = -dx/dy, pinned down only while dy != 0.
    m_perp = m.addVar(lb=-slope_bound, ub=slope_bound, name=f"mperp_{tag}")
    m.addConstr(m_perp * diffy1 + diffx1 <= big_m * (1 - dypos - dyneg), name=f"mperp_hi_{tag}")
    m.addConstr(m_perp * diffy1 + diffx1 >= -big_m * (1 - dypos - dyneg), name=f"mperp_lo_{tag}")

    return dict(dx=diffx1, dy=diffy1, L=seglen, moves=moves,
                dxpos=dxpos, dxneg=dxneg, dypos=dypos, dyneg=dyneg,
                m_slope=m_slope, m_perp=m_perp, slope_bound=slope_bound)


def add_capsule_direction_slope(m, geom, x_far, y_far, x_near, y_near, x_o, y_o,
                                 bin_var, relax_common, delta_sep, tag, big_m,
                                 endcap="circle"):
    """Scalar-slope counterpart to capsule_geometry.add_capsule_direction:
    same 4-way disjunction ((3) or (4) or (1 AND 2) or (5 AND 6)), same
    external contract, different internal algebra.

    endcap="circle" uses the Euclidean disk of radius delta_sep around each
    waypoint for (2)/(5); endcap="square" replaces it with the axis-aligned
    square of half-width delta_sep (|dx| >= delta OR |dy| >= delta), which
    is linear and contains the disk. The strip lines (3)/(4) are unchanged."""
    dxpos, dxneg = geom['dxpos'], geom['dxneg']
    dypos, dyneg = geom['dypos'], geom['dyneg']
    m_slope, m_perp = geom['m_slope'], geom['m_perp']
    moves = geom['moves']

    branch_relax = big_m * (1 - bin_var) + relax_common

    case_vars = m.addVars(4, vtype=GRB.BINARY, name=f"capcaseS_{tag}")
    case_A, case_B, case_C, case_D = case_vars[0], case_vars[1], case_vars[2], case_vars[3]
    m.addConstr(case_A + case_B + case_C + case_D >= 1, name=f"capcaseS_or_{tag}")
    m.addConstr(case_A + case_B <= moves, name=f"capcaseS_moves_{tag}")

    not_vertical = big_m * (1 - dxpos - dxneg)  # relax the regular (3)/(4) form away when dx==0
    is_vertical = big_m * (dxpos + dxneg)       # relax the vertical fallback away when dx!=0

    # --- (3),(4): strip sides, via the segment's own slope ------------------
    # Direction-invariant: case_A is always the "+offset" side, case_B the
    # "-offset" side, regardless of which way the segment points - no
    # direction lookup needed. The perpendicular offset for a line of slope
    # m is delta_sep*sqrt(1+m^2).
    # Explicit finite bounds (derived from m_slope's own bound) so presolve
    # doesn't have to re-derive them through the quadratic/power constraints.
    m_slope_ub = geom['slope_bound']  # m_slope.UB is unreadable before m.update()
    msq_ub = m_slope_ub * m_slope_ub
    msq = m.addVar(lb=0, ub=msq_ub, name=f"mslopesq_{tag}")
    m.addConstr(msq == m_slope * m_slope, name=f"mslopesq_def_{tag}")
    one_plus_msq = m.addVar(lb=1, ub=1 + msq_ub, name=f"one_plus_mslopesq_{tag}")
    m.addConstr(one_plus_msq == 1 + msq, name=f"one_plus_mslopesq_def_{tag}")
    slope_off = m.addVar(lb=0, ub=(1 + msq_ub) ** 0.5, name=f"slope_off_{tag}")
    m.addGenConstrPow(one_plus_msq, slope_off, 0.5, name=f"slope_off_sqrt_{tag}")

    # regular (dx != 0): y_o >= m*(x_o - x_near) + y_near + delta*sqrt(1+m^2)
    m.addConstr(
        y_o - m_slope * (x_o - x_near) - y_near >=
        delta_sep * slope_off - branch_relax - big_m * (1 - case_A) - not_vertical,
        name=f"cap3_reg_{tag}")
    m.addConstr(
        y_o - m_slope * (x_o - x_near) - y_near <=
        -delta_sep * slope_off + branch_relax + big_m * (1 - case_B) + not_vertical,
        name=f"cap4_reg_{tag}")

    # vertical fallback (dx == 0): the segment (and its offset lines) is
    # vertical, so the lines parallel to it, offset by delta_sep, are
    # vertical too: x_o >= x_near + delta_sep  /  x_o <= x_near - delta_sep
    m.addConstr(
        x_o - x_near >= delta_sep - branch_relax - big_m * (1 - case_A) - is_vertical,
        name=f"cap3_vert_{tag}")
    m.addConstr(
        x_o - x_near <= -delta_sep + branch_relax + big_m * (1 - case_B) + is_vertical,
        name=f"cap4_vert_{tag}")

    # --- (1),(2): far end-cap -------------------------------------------
    # (1) passes exactly through the far waypoint, using the perpendicular
    # slope m' directly, so (unlike (3)/(4)) its sense genuinely depends on
    # direction: sign(dy), tie-broken by sign(dx) when dy==0. m' itself is
    # undefined when dy==0 (horizontal segment), which gets its own
    # vertical-line fallback (perpendicular to horizontal is vertical).
    c1_relax = branch_relax + big_m * (1 - case_C)

    m.addConstr(  # dy > 0
        y_o - m_perp * (x_o - x_far) - y_far >= 0 - c1_relax - big_m * (1 - dypos),
        name=f"cap1_dypos_{tag}")
    m.addConstr(  # dy < 0
        y_o - m_perp * (x_o - x_far) - y_far <= 0 + c1_relax + big_m * (1 - dyneg),
        name=f"cap1_dyneg_{tag}")
    m.addConstr(  # dy == 0, dx > 0
        x_o - x_far >= 0 - c1_relax - big_m * dypos - big_m * dyneg - big_m * (1 - dxpos),
        name=f"cap1_horiz_pos_{tag}")
    m.addConstr(  # dy == 0, dx < 0
        x_o - x_far <= 0 + c1_relax + big_m * dypos + big_m * dyneg + big_m * (1 - dxneg),
        name=f"cap1_horiz_neg_{tag}")

    add_waypoint_clearance(m, x_far, y_far, x_o, y_o, delta_sep, c1_relax,
                           f"cap2_{tag}", big_m, endcap)

    # --- (5),(6): near end-cap - mirror of (1),(2), senses reversed --------
    c6_relax = branch_relax + big_m * (1 - case_D)

    m.addConstr(  # dy > 0
        y_o - m_perp * (x_o - x_near) - y_near <= 0 + c6_relax + big_m * (1 - dypos),
        name=f"cap6_dypos_{tag}")
    m.addConstr(  # dy < 0
        y_o - m_perp * (x_o - x_near) - y_near >= 0 - c6_relax - big_m * (1 - dyneg),
        name=f"cap6_dyneg_{tag}")
    m.addConstr(  # dy == 0, dx > 0
        x_o - x_near <= 0 + c6_relax + big_m * dypos + big_m * dyneg + big_m * (1 - dxpos),
        name=f"cap6_horiz_pos_{tag}")
    m.addConstr(  # dy == 0, dx < 0
        x_o - x_near >= 0 - c6_relax - big_m * dypos - big_m * dyneg - big_m * (1 - dxneg),
        name=f"cap6_horiz_neg_{tag}")

    add_waypoint_clearance(m, x_near, y_near, x_o, y_o, delta_sep, c6_relax,
                           f"cap5_{tag}", big_m, endcap)


def add_waypoint_clearance(m, x_w, y_w, x_o, y_o, delta_sep, relax, name, big_m,
                           endcap):
    """Point (x_o,y_o) is at least delta_sep from waypoint (x_w,y_w), unless
    relaxed. "circle": Euclidean distance. "square": outside the axis-aligned
    square of half-width delta_sep, i.e. one of the four half-planes holds.
    "octagon": outside the regular octagon circumscribing the circle, i.e.
    one of the four axis or four diagonal half-planes holds."""
    if endcap == "circle":
        m.addConstr(
            (x_w - x_o) * (x_w - x_o) + (y_w - y_o) * (y_w - y_o) >=
            delta_sep * delta_sep - relax,
            name=name)
    elif endcap == "square":
        sq = m.addVars(4, vtype=GRB.BINARY, name=f"{name}_sq")
        m.addConstr(sq.sum() >= 1, name=f"{name}_sq_or")
        m.addConstr(x_o - x_w >= delta_sep - relax - big_m * (1 - sq[0]), name=f"{name}_sq_xpos")
        m.addConstr(x_w - x_o >= delta_sep - relax - big_m * (1 - sq[1]), name=f"{name}_sq_xneg")
        m.addConstr(y_o - y_w >= delta_sep - relax - big_m * (1 - sq[2]), name=f"{name}_sq_ypos")
        m.addConstr(y_w - y_o >= delta_sep - relax - big_m * (1 - sq[3]), name=f"{name}_sq_yneg")
    elif endcap == "octagon":
        sq = m.addVars(8, vtype=GRB.BINARY, name=f"{name}_sq")
        m.addConstr(sq.sum() >= 1, name=f"{name}_sq_or")
        m.addConstr(x_o - x_w >= delta_sep - relax - big_m * (1 - sq[0]), name=f"{name}_sq_xpos")
        m.addConstr(x_w - x_o >= delta_sep - relax - big_m * (1 - sq[1]), name=f"{name}_sq_xneg")
        m.addConstr(y_o - y_w >= delta_sep - relax - big_m * (1 - sq[2]), name=f"{name}_sq_ypos")
        m.addConstr(y_w - y_o >= delta_sep - relax - big_m * (1 - sq[3]), name=f"{name}_sq_yneg")
        # Diagonal faces of the octagon circumscribing the delta_sep circle:
        # |(x_o-x_w) +/- (y_o-y_w)| >= delta_sep*sqrt(2).
        d2 = delta_sep * math.sqrt(2)
        ddx, ddy = x_o - x_w, y_o - y_w
        m.addConstr( ddx + ddy >= d2 - relax - big_m * (1 - sq[4]), name=f"{name}_oct_pp")
        m.addConstr(-ddx - ddy >= d2 - relax - big_m * (1 - sq[5]), name=f"{name}_oct_nn")
        m.addConstr( ddx - ddy >= d2 - relax - big_m * (1 - sq[6]), name=f"{name}_oct_pn")
        m.addConstr(-ddx + ddy >= d2 - relax - big_m * (1 - sq[7]), name=f"{name}_oct_np")
    else:
        raise ValueError(f"unknown endcap shape: {endcap}")


# =============================================================================
# Holding-pattern separation
# =============================================================================
#
# What a hold looks like:
#   While aircraft i holds during step (k-1 -> k), it flies one lap of an oval
#   "racetrack" and ends up back where it started: its "anchor" (waypoint k-1).
#   The model doesn't track the lap itself, only the anchor. So we put a box
#   around the anchor that is big enough to contain the whole lap, and keep
#   other aircraft out of that box.
#
#        <------------------ L = leg + 2r ------------------>
#          ____________________________________________
#        /                                              \      ^
#       |  r                                          r  |     | W = 2r
#        \____________________________________________/       v
#        ^
#        anchor (can be anywhere on the oval; the oval can point any direction)
#
# How wide the box is:
#   The farthest apart two points on the oval can be is its length L (tip to
#   tip). So during the lap the aircraft is never more than L from its anchor,
#   and the box reaches L from the anchor in x and in y. It can't be smaller:
#   with the anchor on one tip and the oval pointing east, the other tip is
#   exactly L east. We then add the normal 500 ft separation on every side.
#
# How tall the box is:
#   The lap is flown level, at the anchor's altitude. So the box only needs the
#   normal 100 ft separation above and below:
#
#        side view          ____________________________   anchor + 100 ft
#                          |==========racetrack=========|  anchor altitude
#                          |____________________________|  anchor - 100 ft
#                          <------ 2 x (L + 500 ft) ---->
#
#   So another aircraft (or another hold) may sit directly above or below a
#   hold if it is at least 100 ft away. Holds can stack.
#
# Two aircraft holding at the same time:
#   Each flies its own lap, and each lap can reach L from its anchor. Worst
#   case, the two ovals point straight at each other:
#
#     anchor_i ======== tip_i  <500 ft>  tip_j ======== anchor_j
#     |<------ L ------>|                |<------ L ------>|
#
#   So the two anchors must be at least 2L + 500 ft apart horizontally (or
#   100 ft apart vertically). We call that bigger box the "double cube".
#
# Checking legs, not just waypoints:
#   A non-holding aircraft j flies a straight line from waypoint k-1 to
#   waypoint k. Both ends can be outside the box while the line goes right
#   through it:
#
#        j[k-1] x---------------+-----------------+---------------x j[k]
#                               |   box around i  |
#                               +-----------------+
#
#   Fix: both ends must be past the SAME side of the box (both east, both
#   north, both above, ...). Then the whole straight line between them is
#   past that side too, so it can't touch the box.
#
#   Downside: a leg that cuts diagonally past a corner (one end east of the
#   box, the other north of it) is rejected even if it misses the box. We
#   accept that to keep the constraints linear.


def racetrack_dimensions(speed_mps, lap_duration_s):
    """Return (length, width, leg, turn_radius), all in metres, of a racetrack
    lap flown at speed_mps that takes lap_duration_s.

    The lap distance (speed x time) is split into 4 equal parts: two straight
    legs and two half-circle turns. Same shape as v18.1's racetrack_bounds.
    Example, 210 kt and 400 s: leg 10,803 m, turn radius 3,439 m,
    length 17,681 m, width 6,878 m.
    """
    perimeter_m = speed_mps * lap_duration_s
    leg_m = perimeter_m / 4
    turn_radius_m = leg_m / math.pi
    return leg_m + 2 * turn_radius_m, 2 * turn_radius_m, leg_m, turn_radius_m


def holding_cube_half_extents(racetrack_length_m, sep_hor_m, sep_vert_m, num_holding_aircraft=1):
    """Return (half_xy, half_z) in metres: how far the no-go box reaches from
    its center, horizontally and vertically.

    num_holding_aircraft = how many of the two aircraft being compared hold:
      1 - Only the center aircraft holds; the other is just at a waypoint.
          The box covers one lap: half_xy = L + 500 ft
          (17,833 m at 210 kt / 400 s).
      2 - Both hold. Each lap can reach L toward the other, so their anchors
          must be 2L + 500 ft apart: half_xy = 2L + 500 ft.

    The 500 ft is added once, not per lap: it's the gap needed between the
    two closest things.

    half_z is always just 100 ft, because laps are flown level. That is what
    lets holds stack 100 ft apart.
    """
    if num_holding_aircraft not in (1, 2):
        raise ValueError(f"num_holding_aircraft must be 1 or 2, got {num_holding_aircraft}")
    horizontal_reach_m = num_holding_aircraft * racetrack_length_m
    vertical_reach_m = 0.0  # laps are flown level
    return horizontal_reach_m + sep_hor_m, vertical_reach_m + sep_vert_m


def add_holding_cube_clearance(m, center, points, half_xy, half_z, active, name, big_m):
    """Keep another aircraft out of the no-go box around a hold.

    active: acts like an on/off switch. When it is 1 (e.g. the aircraft is
    holding), every point in `points` must be outside the box. When it is 0,
    nothing is enforced.

    To make sure the whole leg of another aircraft misses the holding box, we check that waypoints at k-1 and k are on the same side of the box.

    center  : (x, y, z) of the box center, i.e. a hold's anchor.
    points  : list of (x, y, z).
              - 2 points [start, end] of a straight leg -> the whole leg stays out.
              - 1 point -> just that point stays out.
    half_xy, half_z : box size, from holding_cube_half_extents().
    active  : expression that is 1 when the rule applies and 0 or less when
              it doesn't, e.g. hold_i - arrived_j, or hold_i + hold_j - 1.
    big_m   : must be larger than any distance between a point and the
              center plus half_xy, so an unpicked side never binds.

    How it works: one yes/no variable per side of the box (east, west, north,
    south, above, below). Picking a side forces every point to be past it.
    When active is 1, at least one side must be picked. An unpicked side is
    switched off by subtracting big_m.
    """
    if not points:
        raise ValueError(f"{name}: need at least one point to keep outside the box")
    x_c, y_c, z_c = center
    face = m.addVars(6, vtype=GRB.BINARY, name=f"{name}_face")
    m.addConstr(face.sum() >= active, name=f"{name}_face_or")
    for p, (x_o, y_o, z_o) in enumerate(points):
        tag = f"{name}_p{p}"
        m.addConstr(x_o - x_c >= half_xy - big_m * (1 - face[0]), name=f"{tag}_xpos")  # east of box
        m.addConstr(x_c - x_o >= half_xy - big_m * (1 - face[1]), name=f"{tag}_xneg")  # west of box
        m.addConstr(y_o - y_c >= half_xy - big_m * (1 - face[2]), name=f"{tag}_ypos")  # north of box
        m.addConstr(y_c - y_o >= half_xy - big_m * (1 - face[3]), name=f"{tag}_yneg")  # south of box
        m.addConstr(z_o - z_c >= half_z  - big_m * (1 - face[4]), name=f"{tag}_zpos")  # above box
        m.addConstr(z_c - z_o >= half_z  - big_m * (1 - face[5]), name=f"{tag}_zneg")  # below box
    return face
