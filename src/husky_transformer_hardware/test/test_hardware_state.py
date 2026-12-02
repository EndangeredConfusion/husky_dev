import math
from types import SimpleNamespace
import pytest
from husky_transformer_hardware.hardware_state import HardwareState


def state():
    frame = SimpleNamespace(to_local=lambda lat, lon: (10., 20.))
    tracker = SimpleNamespace(update=lambda x, y: SimpleNamespace(cell=(4, 3), off_walkway=False))
    return HardwareState(SimpleNamespace(frame=frame), tracker, antenna=(1., 0.))


def fix(s, **changes):
    values = dict(latitude=42., longitude=-73., status=2,
                  covariance=[.01, 0, 0, 0, .01, 0, 0, 0, .01],
                  covariance_type=2, stamp=100., now=100., monotonic=10.)
    values.update(changes)
    return s.set_fix(**values)


def test_common_robot_reference_and_timeout():
    s = state()
    # Compass north means ENU +pi/2: antenna one metre ahead is north of base.
    s.set_heading([0., 0., 0., 1.], 100., 100., 10.)
    out = fix(s)
    assert out['position_m'] == pytest.approx([10., 19.])
    assert out['yaw'] == pytest.approx(math.pi/2)
    assert out['reference'] == 'base_link'
    assert not s.snapshot(101.1, 11.1)['valid']


@pytest.mark.parametrize('quaternion,stamp', [([0, 0, 0, 0], 100.),
    ([0, 0, 0, float('nan')], 100.), ([0, 0, 0, 1], 98.), ([0, 0, 0, 1], 101.)])
def test_invalid_or_delayed_heading_never_becomes_fresh(quaternion, stamp):
    s = state()
    with pytest.raises(ValueError):
        s.set_heading(quaternion, stamp, 100., 10.)
    assert not s.snapshot(100., 10.)['valid']


@pytest.mark.parametrize('changes', [dict(status=-1), dict(status=0),
    dict(covariance_type=0), dict(covariance=[4.]*9), dict(latitude=float('nan')),
    dict(stamp=98.), dict(stamp=101.), dict(stamp=99.5)])
def test_bad_fix_quality_or_stamp_invalidates_state(changes):
    s = state()
    s.set_heading([0, 0, 0, 1], 100., 100., 10.)
    fix(s)
    with pytest.raises(ValueError):
        fix(s, **changes)
    assert not s.snapshot(100., 10.)['valid']


def test_heading_and_position_must_be_time_aligned():
    s = state()
    s.set_heading([0, 0, 0, 1], 99.5, 100., 10.)
    with pytest.raises(ValueError, match='mismatch'):
        fix(s)


def test_repeated_old_heading_invalidates_pose():
    s = state()
    s.set_heading([0, 0, 0, 1], 100., 100., 10.)
    fix(s)
    with pytest.raises(ValueError, match='non-advancing'):
        s.set_heading([0, 0, 0, 1], 100., 100.1, 10.1)
    assert not s.snapshot(100.1, 10.1)['valid']
