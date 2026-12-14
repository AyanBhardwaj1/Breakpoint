"""Two-wheeled self-balancing body: balance at rest, the analytic side limit, latency, steps, no holes."""

import math

from breakpoint.humanoid import BODIES, Conditions, G
from breakpoint.two_wheeled import (
    TWO_WHEELED,
    breaking_point_two_wheeled,
    first_fall_two_wheeled,
    recover_two_wheeled,
)


def test_balances_at_rest_on_a_slope_and_with_a_load():
    for cond in (Conditions(), Conditions(floor_slope_deg=4.0), Conditions(payload_kg=20.0), Conditions(latency_s=0.1)):
        assert recover_two_wheeled(0.0, 0.0, cond=cond).recovered


def test_side_limit_is_where_the_capture_point_reaches_a_wheel():
    # it cannot drive sideways, so a side shove is caught only if the capture point stays inside the track:
    # impulse = m * w * track_half_width
    w = math.sqrt(G / TWO_WHEELED.com_height)
    expected = TWO_WHEELED.mass_kg * w * TWO_WHEELED.track_half_width
    assert abs(breaking_point_two_wheeled(-90.0) - expected) < 1.5


def test_latency_costs_front_to_back_balance_but_not_side():
    lag = Conditions(latency_s=0.1)
    assert breaking_point_two_wheeled(180.0, cond=lag) < breaking_point_two_wheeled(180.0) - 5
    assert abs(breaking_point_two_wheeled(-90.0, cond=lag) - breaking_point_two_wheeled(-90.0)) < 1.0


def test_a_slope_takes_traction_from_the_drive():
    assert breaking_point_two_wheeled(180.0, cond=Conditions(floor_slope_deg=5.0)) < breaking_point_two_wheeled(180.0)


def test_blocked_by_a_curb_it_cannot_roll_over():
    r = recover_two_wheeled(10.0, 180.0, cond=Conditions(floor_step_m=0.10))
    assert not r.recovered and r.reason.startswith("blocked")


def test_no_holes_below_the_bisected_limit():
    for deg in (180.0, -90.0):
        assert 0 <= first_fall_two_wheeled(deg, step=1.0) - breaking_point_two_wheeled(deg) <= 1.0


def test_the_shared_body_list_is_unchanged():
    assert list(BODIES) == ["biped", "wheeled", "wheel-legged"]
