from pathlib import Path

import numpy as np
import pytest

from PySeismoSoil import helper_site_response as sr
from PySeismoSoil.class_ground_motion import Ground_Motion
from PySeismoSoil.class_site_effect_adjustment import Site_Effect_Adjustment

f_dir = Path(__file__).resolve().parent / 'files'


def test_init() -> None:
    gm = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    vs30 = 250
    z1 = 150
    Site_Effect_Adjustment(gm, vs30, z1)


@pytest.mark.parametrize('lenient', [False, True])
@pytest.mark.parametrize('Vs30', [945.85, 946, 950])
def test_init__estimated_z1_below_the_smallest_valid_z1(
        Vs30: float, *, lenient: bool
) -> None:
    assert sr.calc_z1_from_Vs30(Vs30) < 8  # smallest z1 with site factors

    gm_in = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    # This used to raise a `ValueError` (without `lenient`)
    sea = Site_Effect_Adjustment(gm_in, Vs30, lenient=lenient)
    assert sea.z1 == 8
    assert isinstance(sea.z1, float)

    motion_out = sea.run()[0]
    motion_out_z1_given = Site_Effect_Adjustment(gm_in, Vs30, 8).run()[0]
    assert np.allclose(motion_out.accel, motion_out_z1_given.accel)


def test_init__estimated_z1_within_the_valid_range() -> None:
    gm_in = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    sea = Site_Effect_Adjustment(gm_in, 945)
    assert sea.z1 == sr.calc_z1_from_Vs30(945)
    assert sea.z1 > 8


def test_init__given_z1_below_the_smallest_valid_z1() -> None:
    # Only an estimated z1 is raised to 8 m, not a z1 that the user gives
    gm_in = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    with pytest.raises(ValueError, match='z1_in_m should be between'):
        Site_Effect_Adjustment(gm_in, 950, 7.9)


def test_run__normal_case() -> None:
    gm_in = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    vs30 = 207
    z1 = 892
    sea = Site_Effect_Adjustment(gm_in, vs30, z1)
    gm_out = sea.run(show_fig=True, dpi=150)[0]
    assert isinstance(gm_out, Ground_Motion)


def test_run__dpi() -> None:
    gm_in = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    sea = Site_Effect_Adjustment(gm_in, 207, 892)
    fig = sea.run(show_fig=True, return_fig_obj=True, dpi=150)[1]
    # On a HiDPI screen, matplotlib multiplies `fig.dpi` by the pixel ratio
    assert fig.dpi / fig.canvas.device_pixel_ratio == 150


@pytest.mark.parametrize(
    'kwargs',
    [
        # Plotting options (`run()` does not accept them)
        pytest.param({'color': 'red'}, id='color'),
        pytest.param({'lw': 2}, id='lw'),
        # Options of `amplify_motion()` that `run()` used to pass on
        pytest.param({'taper': True}, id='taper'),
        pytest.param({'deconv': True}, id='deconv'),
    ],
)
def test_run__unexpected_keyword_argument(
        kwargs: dict[str, str | float | bool],
) -> None:
    gm_in = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    sea = Site_Effect_Adjustment(gm_in, 207, 892)
    with pytest.raises(TypeError, match=r'run\(\) got an unexpected keyword'):
        sea.run(show_fig=True, **kwargs)


@pytest.mark.parametrize(
    ('out_of_bound_values', 'values_at_the_bound'),
    [
        pytest.param((170, 75), (175, 75), id='out_of_bound_Vs30'),
        pytest.param((360, 927), (360, 900), id='out_of_bound_z1'),
    ],
)
def test_run__lenient_case(
        out_of_bound_values: tuple[float, float],
        values_at_the_bound: tuple[float, float],
) -> None:
    gm_in = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    sea1 = Site_Effect_Adjustment(gm_in, *out_of_bound_values, lenient=True)
    sea2 = Site_Effect_Adjustment(gm_in, *values_at_the_bound)
    motion_out1 = sea1.run()[0]
    motion_out2 = sea2.run()[0]
    assert np.allclose(motion_out1.accel, motion_out2.accel)


@pytest.mark.parametrize('lenient', [False, True])
@pytest.mark.parametrize(
    ('Vs30', 'z1', 'match'),
    [
        pytest.param(np.nan, 100, 'Vs30 must not be NaN', id='Vs30'),
        # Without z1, it is estimated from Vs30, so it is NaN too
        pytest.param(np.nan, None, 'Vs30 must not be NaN', id='Vs30_no_z1'),
        pytest.param(300, np.nan, 'z1_in_m must not be NaN', id='z1'),
    ],
)
def test_init__nan_input(
        Vs30: float, z1: float | None, match: str, *, lenient: bool
) -> None:
    gm_in = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    with pytest.raises(ValueError, match=match):
        Site_Effect_Adjustment(gm_in, Vs30, z1, lenient=lenient)
