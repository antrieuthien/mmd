"""
TimeProfile: a per-agent map between the agent's LOCAL time (the index of a waypoint in the 64-step diffusion path)
and GLOBAL time (the step of the multi-agent plan).

The diffusion model always produces H waypoints at a fixed dt, so it cannot change speed by itself. Instead of
touching the path we change WHEN each waypoint is reached.

Representation
--------------
speeds[t] = how many local waypoint steps the agent advances between global step t and t + 1.
    * 1.0 -> nominal speed (what the diffusion model produced)
    * 0.0 -> the agent waits
    * 0 < v < 1 -> the agent slows down
Beyond len(speeds) the speed is 1.0. A pure start delay of d steps is therefore speeds = (0,) * d, which is exactly
what `start_time_l` meant before.

local progress s(t) = sum(speeds[:t]) (+1 per step beyond the explicit list). It is a float; s(t) = 3.5 means the
agent is halfway between waypoint 3 and waypoint 4.

All modifier methods return a NEW TimeProfile (profiles are immutable, so CT nodes can share them safely).
"""
import math
from typing import List, Optional, Sequence, Tuple

_EPS = 1e-6


class TimeProfile:
    def __init__(self, speeds: Optional[Sequence[float]] = None):
        self.speeds: Tuple[float, ...] = tuple(float(v) for v in (speeds if speeds is not None else ()))

    # ------------------------------------------------------------------ constructors / predicates
    @classmethod
    def from_delay(cls, delay: int) -> "TimeProfile":
        return cls((0.0,) * int(delay))

    @property
    def is_delay_only(self) -> bool:
        """True if the profile is nominal speed after a (possibly zero) start delay. Same as the old start_time_l."""
        return all(v == 0.0 for v in self.speeds)

    @property
    def delay_steps(self) -> int:
        """Number of leading steps with zero speed (the start delay)."""
        n = 0
        for v in self.speeds:
            if v == 0.0:
                n += 1
            else:
                break
        return n

    def __repr__(self):
        return f"TimeProfile(delay={self.delay_steps}, speeds={list(self.speeds)})"

    # ------------------------------------------------------------------ progress / time queries (pure python)
    def progress_list(self, T: int) -> List[float]:
        """s(t) for t = 0 .. T - 1 (unclipped)."""
        out = [0.0] * T
        s = 0.0
        n = len(self.speeds)
        for t in range(T):
            out[t] = s
            s += self.speeds[t] if t < n else 1.0
        return out

    def local_progress(self, t: int) -> float:
        """s(t), unclipped. Zero for t <= 0."""
        t = int(t)
        if t <= 0:
            return 0.0
        n = len(self.speeds)
        return float(sum(self.speeds[:t])) + float(max(0, t - n))

    def time_to_reach(self, k: float) -> int:
        """Smallest integer global step t with s(t) >= k."""
        s = 0.0
        for t, v in enumerate(self.speeds):
            if s >= k - _EPS:
                return t
            s += v
        n = len(self.speeds)
        if s >= k - _EPS:
            return n
        return n + int(math.ceil(k - s - _EPS))

    def end_time(self, path_len: int) -> int:
        """Global step at which the agent reaches its last waypoint."""
        return self.time_to_reach(path_len - 1)

    def num_global_steps(self, path_len: int) -> int:
        return self.end_time(path_len) + 1

    def global_to_local_range(self, t_from: int, t_to: int, path_len: int) -> Tuple[int, int]:
        """
        Convert a global time range to the local (waypoint index) range used by the diffusion constraints.
        For a pure delay this equals the old `t - start_time` followed by clamping to [0, path_len - 1].
        """
        lo = int(math.floor(self.local_progress(t_from) + _EPS))
        hi = int(math.ceil(self.local_progress(t_to) - _EPS))
        lo = max(0, min(lo, path_len - 1))
        hi = min(path_len - 1, hi)
        return lo, hi

    # ------------------------------------------------------------------ modifiers (return new profiles)
    def with_extra_delay(self, d: int) -> "TimeProfile":
        """Start d steps later. Everything else shifts with it."""
        return TimeProfile((0.0,) * int(d) + self.speeds)

    def with_wait(self, t0: int, w: int) -> "TimeProfile":
        """Insert w steps of standing still at global step t0. Everything after t0 shifts by w."""
        sp = list(self.speeds)
        if len(sp) < t0:
            sp += [1.0] * (t0 - len(sp))
        sp = sp[:t0] + [0.0] * int(w) + sp[t0:]
        return TimeProfile(sp)

    def with_speed(self, t0: int, t1: int, v: float) -> "TimeProfile":
        """Use speed v on the global steps [t0, t1)."""
        sp = list(self.speeds)
        if len(sp) < t1:
            sp += [1.0] * (t1 - len(sp))
        sp[t0:t1] = [float(v)] * (t1 - t0)
        return TimeProfile(sp)

    def smoothed(self, width: int) -> "TimeProfile":
        """
        Moving average over the speeds so that stops and starts become short ramps (smaller acceleration spikes).
        `width` should be odd. width <= 1 returns self.
        """
        if width <= 1 or len(self.speeds) == 0:
            return self
        v = list(self.speeds) + [1.0] * width  # the implicit speed 1 after the list
        half = width // 2
        vp = [v[0]] * half + v + [v[-1]] * half
        out = [sum(vp[i:i + width]) / width for i in range(len(v))]
        return TimeProfile(out)

    # ------------------------------------------------------------------ rendering (needs torch)
    def render(self, path, T: Optional[int] = None):
        """
        Sample a local path (L, D) at global steps 0 .. T-1 and return a (T, D) tensor.
          * before the start the agent sits at path[0]; after the end it sits at path[-1];
          * positions are linearly interpolated between waypoints;
          * if D > 2 the columns 2: (velocities) are scaled by the local speed, so a wait gives zero velocity.
        T defaults to the number of steps this agent needs.
        """
        import torch  # local import so the pure-python part of this module works without torch
        L = path.shape[0]
        if T is None:
            T = self.num_global_steps(L)
        s_all = torch.tensor(self.progress_list(T + 1), dtype=path.dtype, device=path.device)
        s_all = s_all.clamp(0.0, float(L - 1))
        s = s_all[:T]
        speed_factor = s_all[1:T + 1] - s_all[:T]  # local steps advanced during t -> t + 1
        k0 = torch.floor(s + _EPS).long().clamp(0, L - 1)
        k1 = (k0 + 1).clamp(max=L - 1)
        frac = (s - k0.to(s.dtype)).clamp(0.0, 1.0).unsqueeze(-1)
        out = path[k0] * (1.0 - frac) + path[k1] * frac
        if path.shape[-1] > 2:
            out = out.clone()
            out[:, 2:] = out[:, 2:] * speed_factor.unsqueeze(-1)
        return out
