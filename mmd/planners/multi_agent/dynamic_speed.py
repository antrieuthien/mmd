"""
Dynamic speed / delayed start as a CBS branch resolver.

Idea
----
CBS turns a conflict into one constraint per agent: "agent A must stay out of the sphere (q, radius) during the global
time window [t1, t2]". The usual low-level solver regenerates A's path with diffusion, which makes A swerve.

Here we first try something much cheaper: keep A's spatial path and change WHEN A travels along it, so that A reaches
the sphere only after the window is over. The diffusion model is trained with a fixed dt (64 steps over 5 s), so we do
this outside the model, with a TimeProfile (see mmd/common/time_profile.py).

Three candidate fixes (all arrive at the sphere at the same time, they differ in where A loses the time):
    'delay'    : start later                          (parks at its start state)
    'slowdown' : travel slower from the start up to the sphere  (never stops)
    'wait'     : stop just before the sphere until the window is over (parks next to the sphere)

A candidate is accepted only if
    (1) the new constraint is satisfied by the retimed path, and
    (2) every older constraint of this agent that the current path/profile satisfied is still satisfied
        (otherwise two retimes could undo each other forever).
If no candidate works we return None and the caller falls back to the normal diffusion replan.

Limits (by design): timing cannot fix a head-on swap on the same line, and cannot help when the other agent is parked
for good inside the sphere (e.g. sitting at its goal). Those cases fall through to diffusion.
"""
import math
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from mmd.common.constraints import MultiPointConstraint
from mmd.common.time_profile import TimeProfile


def _entries(constraint) -> Optional[List[Tuple[torch.Tensor, int, int, float]]]:
    """(q, t_from, t_to, radius) for each sphere in a MultiPointConstraint (global time). None for other types."""
    if not isinstance(constraint, MultiPointConstraint):
        return None
    return [(q, int(t_range[0]), int(t_range[1]), float(r))
            for q, t_range, r in zip(constraint.get_q_l(), constraint.get_t_range_l(), constraint.get_radius_l())]


def _first_violation(pos_g: torch.Tensor, entry) -> Optional[int]:
    """First global step in [t_from, t_to] at which the agent is inside the sphere. None if it never is."""
    q, t0, t1, r = entry
    t0 = max(0, t0)
    t1 = min(t1, pos_g.shape[0] - 1)
    if t1 < t0:
        return None
    d = torch.norm(pos_g[t0:t1 + 1] - q.to(pos_g.device, pos_g.dtype), dim=-1)
    inside = torch.nonzero(d <= r)
    if inside.numel() == 0:
        return None
    return t0 + int(inside[0].item())


def _horizon_needed(profile: TimeProfile, path_len: int, entries_all) -> int:
    t_max = max([e[2] for e in entries_all] + [0]) + 1
    return max(profile.num_global_steps(path_len), t_max)


def find_retiming(path: torch.Tensor,
                  profile: TimeProfile,
                  new_constraint,
                  old_constraints: Sequence,
                  position_fn: Callable[[torch.Tensor], torch.Tensor],
                  mode: str = 'dynamic',
                  candidates: Sequence[str] = ('slowdown', 'wait', 'delay'),
                  max_extra_steps: int = 64,
                  smooth_width: int = 3,
                  n_extra_tries: int = 6) -> Optional[TimeProfile]:
    """
    Find a new TimeProfile for one agent such that its (unchanged) path satisfies `new_constraint`.

    :param path: (L, D) the agent's local path (the diffusion output).
    :param profile: the agent's current TimeProfile.
    :param new_constraint: MultiPointConstraint in GLOBAL time (the one created by the conflict being resolved).
    :param old_constraints: the agent's earlier constraints, also in global time.
    :param position_fn: maps a (L, D) path to (L, 2) positions, e.g. reference_robot.get_position.
    :param mode: 'delay' (only delayed start) or 'dynamic' (try `candidates`).
    :return: the new profile, or None if timing cannot resolve this constraint.
    """
    new_entries = _entries(new_constraint)
    if new_entries is None:
        return None
    old_entries = []
    for c in old_constraints:
        e = _entries(c)
        if e is not None:
            old_entries.extend(e)

    pos_loc = position_fn(path)[:, :2]  # (L, 2)
    L = pos_loc.shape[0]
    entries_all = new_entries + old_entries

    # Where is the agent now (global time) and which entries does it satisfy?
    T0 = _horizon_needed(profile, L, entries_all)
    pos_now = profile.render(pos_loc, T0)
    violated_new = [e for e in new_entries if _first_violation(pos_now, e) is not None]
    if len(violated_new) == 0:
        return profile  # Nothing to fix.
    if len(violated_new) != 1:
        return None  # Only the single-sphere constraints made by PointConflict are supported.
    old_must_keep = [e for e in old_entries if _first_violation(pos_now, e) is None]

    entry = violated_new[0]
    q, t0, t1, r = entry
    q = q.to(pos_loc.device, pos_loc.dtype)

    # Local index ka at which the path first enters the sphere (scan back from the violating moment).
    t_v = _first_violation(pos_now, entry)
    k = int(math.floor(profile.local_progress(t_v) + 1e-6))
    k = max(0, min(k, L - 1))
    ka = min(k + 1, L - 1)
    if torch.norm(pos_loc[ka] - q) > r:
        ka = k
    if torch.norm(pos_loc[ka] - q) > r:
        return None
    while ka > 0 and torch.norm(pos_loc[ka - 1] - q) <= r:
        ka -= 1
    if ka == 0:
        return None  # The agent starts inside the sphere. Waiting cannot help.

    # We need to enter the sphere only after the window: arrival time at ka must be >= t1 + 1.
    t_enter = profile.time_to_reach(ka)
    shift0 = max(1, t1 + 1 - t_enter)

    if mode == 'delay':
        families = ['delay']
    elif mode == 'dynamic':
        families = list(candidates)
    else:
        return None

    for fam in families:
        for e in range(n_extra_tries + 1):
            a = shift0 + e  # Extra steps of time lost before reaching the sphere.
            if a > max_extra_steps:
                break
            if fam == 'delay':
                cand = profile.with_extra_delay(a)
            elif fam == 'wait':
                cand = profile.with_wait(profile.time_to_reach(ka - 1), a)
            elif fam == 'slowdown':
                t_start = profile.delay_steps
                t_arr = t_enter + a
                if t_arr - t_start <= 0:
                    continue
                v = ka / float(t_arr - t_start)
                if v >= 1.0:
                    continue
                cand = profile.with_speed(t_start, t_arr, v)
            else:
                raise ValueError(f'Unknown timing candidate: {fam}')
            if smooth_width > 1:
                cand = cand.smoothed(smooth_width)

            T = _horizon_needed(cand, L, entries_all)
            pos_c = cand.render(pos_loc, T)
            if _first_violation(pos_c, entry) is not None:
                continue
            if any(_first_violation(pos_c, oe) is not None for oe in old_must_keep):
                continue
            return cand
    return None
