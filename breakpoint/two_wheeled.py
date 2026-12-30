"""A two-wheeled self-balancing body: an inverted pendulum on a wheel axle.

The biped steps to catch its capture point; the wheeled base and the wheel-legged hybrid stand on a
statically stable footprint and drive. A two-wheeled balancer (the layout of self-balancing delivery and
mobile-manipulation robots) has neither: its support front-to-back is the wheels' contact patches, a few
centimetres long, so it is never statically stable in that direction. It balances only by driving the axle
under the capture point. Side to side it stands on its track width and cannot drive sideways at all.

Model, in the same linear-inverted-pendulum terms as breakpoint/humanoid.py:

* the centre of pressure sits at the axle (within the contact patch) front-to-back, and anywhere across the
  track side to side (wheel-load shifting, like an ankle strategy); the friction cone limits it as elsewhere;
* the controller sees the capture point relative to the axle one reaction delay late and drives the axle
  toward it, ``axle speed = k w (capture point - axle)`` with k = 1.3 (tuned), so the offset decays at rate
  (k - 1) w; axle
  acceleration is limited by the motors and by traction, speed by the motors;
* it falls when it leans past ``max_lean`` (the pendulum is beyond what the drive can catch), tips sideways
  when the centre of mass passes a wheel, and is blocked by a floor step taller than ``max_step_up``.

A held payload adds mass and raises the centre of mass; a balancer leans to put the combined centre of mass
over the axle, so the payload's reach does not offset it (unlike a footed body).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .humanoid import DIRECTIONS, DT, JOBS, Conditions, G, Recovery, _bisect, _ticks, job_rng


@dataclass(frozen=True)
class TwoWheeled:
    """Generic numbers for a mid-size two-wheeled balancer with a torso, not a model of any product."""

    mass_kg: float = 45.0
    com_height: float = 0.90
    track_half_width: float = 0.25  # wheel centre to body centre (m)
    contact_half_length: float = 0.02  # tyre contact patch, front-to-back (m)
    max_accel: float = 4.0  # m/s^2 the motors can command (scaled by strength and traction)
    max_speed: float = 3.0  # m/s
    reaction_s: float = 0.03  # drive reaction time on top of control latency
    max_lean: float = 0.35  # rad: leaning further than this, the drive can no longer catch the body
    max_step_up: float = 0.05  # m: rolls over a threshold, not a curb or a stair
    # axle speed per unit of capture-point offset, in units of w; must exceed 1 to balance at all. 1.3 is tuned:
    # the largest front-shove limit both with no latency and at 100 ms (a gain of 2 saturates the motors early).
    gain: float = 1.3


TWO_WHEELED = TwoWheeled()


def recover_two_wheeled(impulse: float, direction_deg: float, body: TwoWheeled = TWO_WHEELED,
                        cond: Conditions = Conditions(), record: bool = False, horizon_s: float = 5.0) -> Recovery:
    """Simulate a CoM impulse (N·s) on the balancer; returns the same Recovery record as the other bodies."""
    if cond.floor_step_m > body.max_step_up:
        return Recovery(False, 0, f"blocked: a {cond.floor_step_m * 100:.0f} cm step is taller than it can climb", 0.0)
    m = body.mass_kg + cond.payload_kg
    z = (body.mass_kg * body.com_height + cond.payload_kg * cond.payload_height) / m
    w = math.sqrt(G / z)
    slope_acc = G * math.sin(math.radians(cond.floor_slope_deg))
    # traction-limited, less what holding the robot on the slope already takes from the motors
    accel = max(0.0, body.max_accel * max(cond.actuator_strength, 0.05) * min(1.0, 2 * cond.friction) - abs(slope_acc))
    # x'' = w^2 (x - p) + slope: at rest the centre of mass leans uphill of the axle by slope / w^2, and the
    # capture point (where the pressure centre must be to come to rest) is x + v / w + slope / w^2
    bias = np.array([slope_acc / (w * w), 0.0])
    ang = math.radians(direction_deg)
    x = -bias.copy()  # balanced over the axle at 0
    v = (impulse / m) * np.array([math.cos(ang), math.sin(ang)])
    b, bv = 0.0, 0.0  # axle position and speed, front-to-back only (it cannot drive sideways)
    half = np.array([body.contact_half_length, body.track_half_width])
    delay = _ticks(cond.latency_s + body.reaction_s)
    lean_limit = z * math.tan(body.max_lean)
    history: list[float] = []
    rec = Recovery(False, 0, "", 0.0)
    t = 0.0
    while t < horizon_s:
        axle = np.array([b, 0.0])
        xi = x + v / w + bias
        history.append(float(xi[0] - b))
        seen = history[-1 - delay] if len(history) > delay else 0.0
        p = np.clip(xi, axle - half, axle + half)  # centre of pressure: contact patch x track width
        if float(np.linalg.norm(x - p)) > cond.friction * z:
            rec.reason = f"slipped: needed friction {float(np.linalg.norm(x - p)) / z:.2f} > {cond.friction:.2f}"
            break
        desired = float(np.clip(body.gain * w * seen, -body.max_speed, body.max_speed))
        bv += float(np.clip(desired - bv, -accel * DT, accel * DT))
        b += bv * DT
        a = w * w * (x - p) + np.array([slope_acc, 0.0])
        v = v + a * DT
        x = x + v * DT
        t += DT
        if record and round(t / DT) % 10 == 0:
            rec.com.append((round(t, 3), round(float(x[0]), 4), round(float(x[1]), 4)))
            rec.capture.append((round(t, 3), round(float(xi[0]), 4), round(float(xi[1]), 4)))
            rec.footsteps.append((round(t, 3), round(b, 4), 0.0, 2))
        if abs(float(x[1])) > body.track_half_width:
            rec.reason = "tipped over sideways: the centre of mass passed a wheel"
            break
        if abs(float(x[0]) - b) > lean_limit:
            rec.reason = "fell: leaned further than the drive could catch"
            break
        e = x + v / w + bias - np.array([b, 0.0])
        if t > 0.3 and float(np.linalg.norm(v)) < 0.02 and abs(bv) < 0.02 and np.all(np.abs(e) <= half + 0.005):
            rec.recovered, rec.reason = True, "came to rest"
            break
    else:
        rec.reason = "still moving at the end of the horizon"
    rec.time_s = t
    return rec


def breaking_point_two_wheeled(direction_deg: float, body: TwoWheeled = TWO_WHEELED, cond: Conditions = Conditions(),
                               max_impulse: float = 200.0, iters: int = 12) -> float:
    return _bisect(lambda j: recover_two_wheeled(j, direction_deg, body, cond).recovered, max_impulse, iters)


def envelope_two_wheeled(body: TwoWheeled = TWO_WHEELED, cond: Conditions = Conditions()) -> dict[str, float]:
    return {name: breaking_point_two_wheeled(deg, body, cond) for name, deg in DIRECTIONS.items()}


def first_fall_two_wheeled(direction_deg: float, body: TwoWheeled = TWO_WHEELED, cond: Conditions = Conditions(),
                           step: float = 0.5, hi: float = 200.0) -> float:
    """Smallest shove on a fine grid that is not recovered: checks the bisected limit has no holes below it."""
    for j in np.arange(step, hi + step, step):
        if not recover_two_wheeled(float(j), direction_deg, body, cond).recovered:
            return float(j)
    return float(hi + step)


def job_risk_two_wheeled(job: str, body: TwoWheeled = TWO_WHEELED, trials: int = 200, seed: int = 0) -> dict:
    """Failure odds on the same sampled shifts the other bodies see (same job stream)."""
    from .evaluate import failure_upper_bound

    rng = job_rng(job, seed)
    fails, causes = 0, {}
    for _ in range(trials):
        cond, imp, ang = JOBS[job].sample(rng)
        r = recover_two_wheeled(imp, ang, body, cond)
        if not r.recovered:
            fails += 1
            key = r.reason.split(":")[0]
            causes[key] = causes.get(key, 0) + 1
    return {"job": job, "trials": trials, "failures": fails, "failure_rate": fails / trials,
            "failure_rate_upper_95": round(failure_upper_bound(trials, fails), 4), "causes": causes}
