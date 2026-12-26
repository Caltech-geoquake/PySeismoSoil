import multiprocessing.pool
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.stats

import PySeismoSoil.helper_generic as hlp
import PySeismoSoil.helper_hh_model as hh
import PySeismoSoil.helper_mkz_model as mkz
import PySeismoSoil.helper_site_response as sr

f_dir = Path(__file__).resolve().parent / 'files'


def test_num_int() -> None:
    accel, _ = hlp.read_two_column_stuff(
        str(f_dir / 'two_column_data_example.txt'),
    )
    v, u = sr.num_int(accel)

    v_bench = np.array(
        [
            [0.1000, 0.1000],
            [0.2000, 0.3000],
            [0.3000, 0.6000],
            [0.4000, 1.0000],
            [0.5000, 1.5000],
            [0.6000, 1.7000],
            [0.7000, 2.0000],
            [0.8000, 2.4000],
            [0.9000, 2.9000],
            [1.0000, 3.5000],
            [1.1000, 3.8000],
            [1.2000, 4.2000],
            [1.3000, 4.7000],
            [1.4000, 5.3000],
            [1.5000, 6.0000],
        ],
    )
    u_bench = np.array(
        [
            [0.1000, 0.0100],
            [0.2000, 0.0400],
            [0.3000, 0.1000],
            [0.4000, 0.2000],
            [0.5000, 0.3500],
            [0.6000, 0.5200],
            [0.7000, 0.7200],
            [0.8000, 0.9600],
            [0.9000, 1.2500],
            [1.0000, 1.6000],
            [1.1000, 1.9800],
            [1.2000, 2.4000],
            [1.3000, 2.8700],
            [1.4000, 3.4000],
            [1.5000, 4.0000],
        ],
    )

    assert np.allclose(v, v_bench)
    assert np.allclose(u, u_bench)


def test_num_diff() -> None:
    v_bench = np.array(
        [
            [0.1000, 0.1000],
            [0.2000, 0.3000],
            [0.3000, 0.6000],
            [0.4000, 1.0000],
            [0.5000, 1.5000],
            [0.6000, 1.7000],
            [0.7000, 2.0000],
            [0.8000, 2.4000],
            [0.9000, 2.9000],
            [1.0000, 3.5000],
        ],
    )

    # because the "initial offset" info is lost in num_diff
    v_bench[0, 1] = 0
    displac = np.array(
        [
            [0.1000, 0.0100],
            [0.2000, 0.0400],
            [0.3000, 0.1000],
            [0.4000, 0.2000],
            [0.5000, 0.3500],
            [0.6000, 0.5200],
            [0.7000, 0.7200],
            [0.8000, 0.9600],
            [0.9000, 1.2500],
            [1.0000, 1.6000],
        ],
    )
    veloc = sr.num_diff(displac)
    assert np.allclose(veloc, v_bench)


def test_stratify() -> None:
    prof1 = np.array(
        [[3, 4, 5, 6, 0], [225, 225 * 2, 225 * 3, 225 * 2.4, 225 * 5]],
    ).T
    prof1_ = sr.stratify(prof1)

    prof1_benchmark = np.array(
        [
            [1, 1, 1, 2, 2, 2.5, 2.5, 2, 2, 2, 0],
            [225, 225, 225, 450, 450, 675, 675, 540, 540, 540, 1125],
        ],
    ).T

    assert np.allclose(prof1_, prof1_benchmark)


def test_response_spectra() -> None:
    accel, _ = hlp.read_two_column_stuff(
        str(f_dir / 'two_column_data_example.txt'),
    )

    T_min = 0.01
    T_max = 10
    n_pts = 50
    Tn, SA = sr.response_spectra(
        accel,
        T_min=T_min,
        T_max=T_max,
        n_pts=n_pts,
        parallel=False,
    )[:2]

    Tn_bench = np.logspace(np.log10(T_min), np.log10(T_max), n_pts)
    SA_bench = np.array(
        [
            7.0000,
            7.0000,
            7.0000,
            7.0000,
            7.0001,
            7.0002,
            6.9995,
            7.0007,
            7.0024,
            6.9941,
            7.0176,
            6.9908,
            6.9930,
            6.9615,
            7.0031,
            7.1326,
            6.9622,
            7.0992,
            6.5499,
            7.3710,
            7.3458,
            6.8662,
            8.3708,
            8.5229,
            7.9719,
            7.5457,
            8.9573,
            10.6608,
            10.5915,
            9.4506,
            8.1594,
            6.9023,
            7.1242,
            6.5462,
            6.3940,
            6.3472,
            6.7302,
            7.0554,
            7.2901,
            7.6946,
            7.6408,
            7.1073,
            6.3034,
            5.3997,
            4.5102,
            3.6991,
            2.9946,
            2.4023,
            1.9156,
            1.5218,
        ],
    )

    assert np.allclose(Tn, Tn_bench)
    assert np.allclose(SA, SA_bench, rtol=0.0001, atol=0.0)


@pytest.mark.parametrize(
    't',
    [
        pytest.param(
            [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.09], id='steps_grow'
        ),
        pytest.param(
            [0.0, 0.01, 0.02, 0.03, 0.035, 0.04, 0.045], id='steps_shrink'
        ),
    ],
)
def test_response_spectra__time_steps_not_even(t: list[float]) -> None:
    accel = np.column_stack((t, np.ones(len(t))))
    with pytest.raises(ValueError, match='must be evenly spaced'):
        sr.response_spectra(accel, T_min=0.01, T_max=1, n_pts=5)


def test_response_spectra__parallel_closes_pool(
        created_pools: list[multiprocessing.pool.Pool],
) -> None:
    accel = np.genfromtxt(f_dir / 'sample_accel.txt')
    result = sr.response_spectra(accel, n_pts=4, parallel=True, n_cores=2)

    assert len(created_pools) == 1
    created_pools[0].join()  # raises `ValueError` if the pool is still running

    # Same results as without parallel computing
    result_serial = sr.response_spectra(accel, n_pts=4)
    for array, array_serial in zip(result, result_serial, strict=True):
        assert np.allclose(array, array_serial)


def test_find_f0() -> None:
    data, _ = hlp.read_two_column_stuff(
        str(f_dir / 'two_column_data_example.txt')
    )
    f0 = sr.find_f0(data)
    f0_benchmark = 0.5
    assert f0 == pytest.approx(f0_benchmark, abs=1e-7)

    f0_incr = sr.find_f0(np.array([[0.1, 0.2, 0.3], [1, 2, 3]]).T)
    f0_decr = sr.find_f0(np.array([[0.1, 0.2, 0.3], [3, 2, 1]]).T)

    assert f0_incr == pytest.approx(0.3, abs=1e-7)  # monotonically increasing
    assert f0_decr == pytest.approx(0.1, abs=1e-7)  # monotonically decreasing


@pytest.mark.parametrize(
    ('freq', 'ampl', 'f0_benchmark'),
    [
        pytest.param(
            [0.1, 0.2, 0.3],
            [1, 3, 2],
            0.2,
            id='peak_at_the_second_of_3_points',
        ),
        pytest.param(
            [1, 2, 3, 4],
            [0.5, 1, 2, 1],
            3,
            id='peak_at_the_second_to_last_point',
        ),
        pytest.param(
            [1, 2, 3, 4], [1, 0.9, 2, 1], 3, id='small_dip_at_the_start'
        ),
        pytest.param([1, 2, 3, 4], [1, 1, 2, 1], 3, id='flat_at_the_start'),
        pytest.param([1, 2, 3, 4], [1, 2, 2, 1], 2, id='flat_peak'),
        pytest.param([1], [2], 1, id='one_point'),
    ],
)
def test_find_f0__initial_peak(
        freq: list[float], ampl: list[float], f0_benchmark: float
) -> None:
    f0 = sr.find_f0(np.array([freq, ampl], dtype=float).T)
    assert f0 == pytest.approx(f0_benchmark, abs=1e-7)


@pytest.mark.parametrize(
    ('fmax', 'freq_resolution', 'n_freq', 'last_freq'),
    [
        pytest.param(30, 0.05, 600, 30, id='defaults'),
        pytest.param(30, 0.1, 300, 30, id='30_Hz_in_steps_of_0.1'),
        pytest.param(10, 0.1, 100, 10, id='10_Hz_in_steps_of_0.1'),
        pytest.param(20, 0.2, 100, 20, id='20_Hz_in_steps_of_0.2'),
        pytest.param(15, 0.5, 30, 15, id='15_Hz_in_steps_of_0.5'),
        # 0.3 / 0.1 is 2.9999999999999996
        pytest.param(0.3, 0.1, 3, 0.3, id='quotient_just_below_3'),
        pytest.param(10.07, 0.1, 100, 10, id='fmax_not_a_multiple'),
    ],
)
def test_linear_tf__frequency_array_up_to_fmax(
        fmax: float, freq_resolution: float, n_freq: int, last_freq: float
) -> None:
    vs_profile = np.array([[10.0, 0.0], [200.0, 1000.0]]).T
    freq = sr.linear_tf(
        vs_profile, show_fig=False, fmax=fmax, freq_resolution=freq_resolution
    )[0]

    # `freq_resolution`, 2 * `freq_resolution`, ..., up to `fmax`
    assert len(freq) == n_freq
    assert np.allclose(freq, np.linspace(freq_resolution, last_freq, n_freq))


@pytest.mark.parametrize(
    ('fmax', 'freq_resolution'),
    [
        pytest.param(0.03, 0.05, id='fmax_below_freq_resolution'),
        pytest.param(30, 31, id='freq_resolution_above_fmax'),
    ],
)
def test_linear_tf__empty_frequency_array_raises_error(
        fmax: float, freq_resolution: float
) -> None:
    vs_profile = np.array([[10.0, 0.0], [200.0, 1000.0]]).T
    expected_message = (
        f'`fmax` ({fmax}) must not be smaller than `freq_resolution` '
        f'({freq_resolution}).'
    )
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        sr.linear_tf(
            vs_profile,
            show_fig=False,
            fmax=fmax,
            freq_resolution=freq_resolution,
        )


def test_get_xi_rho() -> None:
    vs = np.array([100, 300, 500, 700, 900])
    xi, rho = sr.get_xi_rho(vs, formula_type=1)
    assert np.allclose(xi, [0.05, 0.02, 0.02, 0.02, 0.01])
    assert np.allclose(rho, [1600, 1800, 1800, 1800, 2000])

    assert np.allclose(
        sr.get_xi_rho(vs, formula_type=2)[0],
        [0.0484, 0.0295, 0.0167, 0.0108, 0.0077],
        atol=0.01,
        rtol=0.0,
    )
    assert np.allclose(
        sr.get_xi_rho(vs, formula_type=3)[0],
        [0.0833, 0.0278, 0.0167, 0.0119, 0.0093],
        atol=0.01,
        rtol=0.0,
    )


def test_calc_Vs30_and_VsZ() -> None:
    vs_profile = np.array([[10, 10, 10, 10], [200, 300, 400, 500]]).T
    vs30 = sr.calc_Vs30(vs_profile)
    vs40 = sr.calc_VsZ(vs_profile, 40)
    vs30_benchmark = scipy.stats.hmean(vs_profile[:, 1][:3])
    vs40_benchmark = scipy.stats.hmean(vs_profile[:, 1])
    assert vs30 == pytest.approx(vs30_benchmark, abs=1e-7)
    assert vs40 == pytest.approx(vs40_benchmark, abs=1e-7)

    vs_profile = np.array([[10, 10], [200, 300]]).T
    vs30 = sr.calc_Vs30(vs_profile, option_for_profile_shallower_than_30m=1)
    vs30_benchmark = scipy.stats.hmean([200, 300, 300])
    assert vs30 == pytest.approx(vs30_benchmark, abs=1e-7)

    vs_profile = np.array([[10, 10], [200, 300]]).T
    vs30 = sr.calc_Vs30(vs_profile, option_for_profile_shallower_than_30m=2)
    vs30_benchmark = scipy.stats.hmean(vs_profile[:, 1])
    assert vs30 == pytest.approx(vs30_benchmark, abs=1e-7)


# The profiles are transposed in the test.
@pytest.mark.parametrize(
    ('vs_profile', 'z1_benchmark'),
    [
        pytest.param(
            [[5, 4, 3, 2, 1], [200, 500, 700, 1000, 1200]],
            12,
            id='normal_case__Vs_reaches_1000_meters_per_sec',
        ),
        # Abnormal case: Vs does not reach 1000 m/s ---> use total depth
        pytest.param(
            [[5, 4, 3, 2, 1], [200, 500, 700, 800, 900]],
            15,
            id='abnormal_case__Vs_doesnt_reach_1000_meters_per_sec',
        ),
    ],
)
def test_calc_z1(vs_profile: list[list[float]], z1_benchmark: float) -> None:
    z1 = sr.calc_z1(np.array(vs_profile).T)
    assert z1 == pytest.approx(z1_benchmark, abs=1e-7)


def test_thk2dep_and_dep2thk() -> None:
    thk = np.array([6, 5, 4, 3, 2, 0])
    dep_mid = np.array([3, 8.5, 13, 16.5, 19])
    dep_top = np.array([0, 6, 11, 15, 18, 20])

    assert np.allclose(sr.dep2thk(dep_top), thk)
    assert np.allclose(sr.dep2thk(dep_top, include_halfspace=False), thk[:-1])
    assert np.allclose(sr.thk2dep(thk, midpoint=True), dep_mid)
    assert np.allclose(sr.thk2dep(thk), dep_top)


@pytest.mark.parametrize('midpoint', [False, True])
def test_thk2dep__empty_array(*, midpoint: bool) -> None:
    with pytest.raises(ValueError, match='`thk` should have at least one'):
        sr.thk2dep(np.array([]), midpoint=midpoint)


def test_amplify_motion() -> None:
    time = np.linspace(0, np.pi * 4, num=1000)
    accel = np.sin(time) + np.cos(2 * time + 1) + np.sin(4 * time + 2)
    input_motion = np.column_stack((time, accel))

    # make a simple artificial transfer function
    freq = np.logspace(-4, 2, num=1000)
    a = 2
    b = 3
    amp = a * np.ones_like(freq)  # all frequencies are amplified a times
    phase = -b * np.ones_like(freq)  # all frequencies are delayed by b rad

    motion_out = sr.amplify_motion(
        input_motion,
        (freq, (amp, phase)),
        show_fig=True,
        taper=False,
    )[0]

    # you can calculate the response by hand:
    accel_out_bench = (
        a * np.sin(time - b)
        + a * np.cos(2 * time + 1 - b)
        + a * np.sin(4 * time + 2 - b)
    )
    motion_out_bench = np.column_stack((time, accel_out_bench))

    assert np.all(np.isreal(motion_out))
    assert np.allclose(motion_out, motion_out_bench, atol=0.02, rtol=0.0)


@pytest.mark.parametrize(
    'n',
    [
        pytest.param(1000, id='even_length'),
        pytest.param(1001, id='odd_length'),
    ],
)
@pytest.mark.parametrize(
    'deconv',
    [
        pytest.param(False, id='amplify'),
        pytest.param(True, id='deconvolve'),
    ],
)
def test_amplify_motion__cosine_at_an_FFT_bin(n: int, *, deconv: bool) -> None:
    # A cosine whose frequency is exactly that of an FFT bin, so the result
    # only depends on the transfer function at this frequency
    dt = 0.01
    f0 = 10 / (n * dt)  # frequency of FFT bin 10 (about 1 Hz)
    time = np.arange(n) * dt
    accel = np.cos(2 * np.pi * f0 * time)

    # A transfer function whose amplitude changes with frequency (zero phase)
    freq = np.linspace(0, 60, num=6001)
    amp = 1.0 + freq
    phase = np.zeros_like(freq)

    motion_out = sr.amplify_motion(
        np.column_stack((time, accel)),
        (freq, (amp, phase)),
        deconv=deconv,
    )[0]

    tf_at_f0 = 1.0 + f0
    accel_out_bench = accel / tf_at_f0 if deconv else accel * tf_at_f0
    assert np.allclose(motion_out[:, 0], time)
    assert np.allclose(motion_out[:, 1], accel_out_bench, atol=1e-9, rtol=0)


@pytest.mark.parametrize(
    'n',
    [
        pytest.param(1000, id='even_length'),
        pytest.param(1001, id='odd_length'),
        # Here, the frequency of the last FFT bin is 50.00000000000001 Hz
        # because of rounding errors
        pytest.param(1248, id='even_length_with_rounding_error'),
    ],
)
def test_amplify_motion__tf_up_to_the_Nyquist_frequency(n: int) -> None:
    # Without `extrap_tf`, a transfer function from 0 Hz to the Nyquist
    # frequency (50 Hz) is enough, so `input_motion` is not downsampled
    dt = 0.01
    f0 = 10 / (n * dt)  # frequency of FFT bin 10 (about 1 Hz)
    time = np.arange(n) * dt
    accel = np.cos(2 * np.pi * f0 * time)

    freq = np.linspace(0, 0.5 / dt, num=5001)
    amp = 1.0 + freq
    phase = np.zeros_like(freq)

    motion_out = sr.amplify_motion(
        np.column_stack((time, accel)),
        (freq, (amp, phase)),
        extrap_tf=False,
    )[0]

    assert motion_out.shape == (n, 2)
    assert np.allclose(motion_out[:, 0], time)
    assert np.allclose(motion_out[:, 1], accel * (1.0 + f0), atol=1e-9, rtol=0)


def test_amplify_motion__tf_extrapolated_to_0_Hz() -> None:
    # A transfer function that delays the motion by 0.1 sec, but does not
    # cover the two lowest FFT bins (0 Hz and `df`). It is extrapolated to
    # 0 Hz with no phase shift there, so the phase at `df` is right, too.
    dt = 0.01
    n = 1000
    df = 1 / (n * dt)
    delay = 0.1
    time = np.arange(n) * dt

    freq = np.linspace(2 * df, 60, num=6001)
    amp = np.ones_like(freq)
    phase = -2 * np.pi * freq * delay

    motion_out = sr.amplify_motion(
        np.column_stack((time, np.cos(2 * np.pi * df * time))),
        (freq, (amp, phase)),
        extrap_tf=True,
    )[0]

    accel_out_bench = np.cos(2 * np.pi * df * (time - delay))
    assert np.allclose(motion_out[:, 1], accel_out_bench, atol=1e-9, rtol=0)


@pytest.mark.parametrize(
    'n',
    [
        pytest.param(1000, id='even_length'),
        pytest.param(1001, id='odd_length'),
    ],
)
def test_get_freq_interval(n: int) -> None:
    dt = 0.01
    time = np.arange(n) * dt
    input_motion = np.column_stack((time, np.ones(n)))

    df, fmax, n_, half_n, f_array = sr._get_freq_interval(input_motion)

    # `f_array` holds the frequencies of the FFT bins 0, 1, 2, ..., starting
    # at 0 Hz, and `fmax` is the last one
    f_bins = np.fft.rfftfreq(n, d=dt)
    assert n_ == n
    assert half_n == len(f_bins)
    assert df == pytest.approx(f_bins[1])
    assert np.allclose(f_array, f_bins, atol=1e-9, rtol=0)
    assert fmax == pytest.approx(f_bins[-1])


def test_gen_profile_plot_array() -> None:
    thk = np.array([1, 2, 3, 4])
    vs = np.array([5, 6, 7, 8])
    zmax = 15

    x, y = sr._gen_profile_plot_array(thk, vs, zmax)

    x_benchmark = [5, 5, 6, 6, 7, 7, 8, 8]
    y_benchmark = [0, 1, 1, 3, 3, 6, 6, zmax]

    assert np.allclose(x, x_benchmark)
    assert np.allclose(y, y_benchmark)


@pytest.mark.parametrize(
    ('stress', 'GGmax_benchmark'),
    [
        # Test linear stress strain: G/Gmax should be all 1's
        pytest.param(
            np.array([2, 4, 6]), [1, 1, 1], id='linear_case_GGmax_is_1'
        ),
        pytest.param(
            np.array([4, 6, 7]),
            [1.0, 3.0 / 4, 7.0 / 3.0 / 4],
            id='a_hand_calculated_case',
        ),
    ],
)
def test_calc_GGmax_from_stress_strain_curve(
        stress: np.ndarray, GGmax_benchmark: list[float]
) -> None:
    strain = np.array([0.1, 0.2, 0.3])
    GGmax = sr.calc_GGmax_from_stress_strain(strain, stress)
    assert np.allclose(GGmax, GGmax_benchmark)


@pytest.mark.parametrize(
    'func',
    [
        pytest.param(sr.calc_GGmax_from_stress_strain, id='GGmax'),
        pytest.param(sr.calc_damping_from_stress_strain, id='damping'),
    ],
)
@pytest.mark.parametrize(
    ('n_strain', 'n_stress'),
    [
        pytest.param(3, 1, id='one_stress'),
        pytest.param(1, 3, id='one_strain'),
        pytest.param(3, 2, id='lengths_3_and_2'),
    ],
)
def test_stress_strain_functions__different_lengths(
        func: Callable[..., np.ndarray], n_strain: int, n_stress: int
) -> None:
    strain = np.array([0.1, 0.2, 0.3])[:n_strain]
    stress = np.array([4.0, 6.0, 7.0])[:n_stress]
    msg = '`strain_in_unit_1` and `stress` should have the same length'
    with pytest.raises(ValueError, match=msg):
        func(strain, stress, Gmax=40.0)


@pytest.mark.parametrize(
    ('strain', 'stress', 'damping_benchmark'),
    [
        # Linear stress strain: damping should be 0
        pytest.param(
            np.array([0.1, 0.2, 0.3]),
            np.array([2, 4, 6]),
            [0, 0, 0],
            id='linear',
        ),
        # Elasto-perfectly-plastic: damping can be hand-calculated
        #
        #                 ^ stress
        #                _|___________
        #               / |    /     /
        #              /  |   /     /
        #             /   |  /     /
        #            /    | /     /
        #           /     |/     /
        #   -------/------+-----/-----------> strain
        #         /      O|    /
        #        /        |   /
        #       /         |  /
        #      /          | /
        #     /___________|/
        #                 |
        #
        pytest.param(
            np.array([0.1, 0.2, 0.3, 0.4]),
            np.array([1, 2, 2, 2]),
            [0, 0, 2.0 / 3.0 / np.pi, 1.0 / np.pi],
            id='elasto_perfectly_plastic',
        ),
    ],
)
def test_calc_damping_from_stress_strain(
        strain: np.ndarray,
        stress: np.ndarray,
        damping_benchmark: list[float],
) -> None:
    Gmax = stress[0] / strain[0]
    damping = sr.calc_damping_from_stress_strain(strain, stress, Gmax)
    assert np.allclose(damping, damping_benchmark)


def test_calc_damping_from_stress_strain__initial_damping_almost_0() -> None:
    # An edge case: the initial damping is, in theory, almost 0
    strain_in_1 = np.array(
        [0.0001, 0.00011514, 0.000132571, 0.000152642, 0.000175751],
    )
    stress = np.array([274768, 304917, 336106, 369023, 403429])
    Gmax = 3102980000.0
    damping = sr.calc_damping_from_stress_strain(strain_in_1, stress, Gmax)
    assert damping[0] == pytest.approx(0.0, abs=1e-12)


def test_calc_damping_from_stress_strain__negative_damping_set_to_0() -> None:
    # G/Gmax increases with strain here (1, 1.5, 2), so the damping formula
    # gives negative values (about 0, -0.106, -0.141), which are set to 0
    strain_in_1 = np.array([0.1, 0.2, 0.3])
    stress = np.array([1.0, 3.0, 6.0])
    damping = sr.calc_damping_from_stress_strain(strain_in_1, stress, 10.0)
    assert np.allclose(damping, [0, 0, 0], rtol=0.0, atol=1e-12)


def test_fit_all_damping_curves__success() -> None:
    data = np.genfromtxt(f_dir / 'curve_FKSH14.txt')
    curve = data[:, 2:4]
    res = sr.fit_all_damping_curves(
        [curve],
        hh.fit_HH_x_single_layer,
        hh.tau_HH,
        pop_size=1,
        n_gen=1,
    )
    assert isinstance(res, list)
    assert isinstance(res[0], dict)
    assert len(res[0]) == 9  # HH model: 9 parameters


def _fit_single_layer__must_not_run(
        *_args: Any, **_kwargs: Any
) -> dict[str, float]:
    # For errors that should be raised before any fitting runs
    pytest.fail('The fitting ran before the error was raised.')


@pytest.mark.parametrize(
    ('kwargs', 'func_fit_single_layer', 'exception', 'match'),
    [
        pytest.param(
            {'save_txt': True, 'func_serialize': None},
            _fit_single_layer__must_not_run,
            ValueError,
            'provide a function to serialize',
            id='no_func_serialize',
        ),
        pytest.param(
            {'save_txt': True, 'func_serialize': hh.serialize_params_to_array},
            _fit_single_layer__must_not_run,
            ValueError,
            'provide `txt_filename`',
            id='no_txt_filename',
        ),
        pytest.param(
            {'save_fig': True},
            _fit_single_layer__must_not_run,
            ValueError,
            'provide `fig_filename`',
            id='no_fig_filename',
        ),
        pytest.param(
            {
                'save_txt': True,
                'txt_filename': '1.txt',
                'func_serialize': mkz.serialize_params_to_array,
            },
            hh.fit_HH_x_single_layer,
            ValueError,
            'MKZ parameters must have 4 values',
            id='incorrect_func_serialize',
        ),
    ],
)
def test_fit_all_damping_curves__exception(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        kwargs: dict[str, Any],
        func_fit_single_layer: Callable[..., dict[str, float]],
        exception: type[Exception],
        match: str,
) -> None:
    monkeypatch.chdir(tmp_path)  # so that `txt_filename` is in `tmp_path`
    data = np.genfromtxt(f_dir / 'curve_FKSH14.txt')
    curve = data[:, 2:4]
    with pytest.raises(exception, match=match):
        sr.fit_all_damping_curves(
            [curve],
            func_fit_single_layer,
            hh.tau_HH,
            pop_size=1,
            n_gen=1,
            **kwargs,
        )

    assert list(tmp_path.iterdir()) == []  # nothing was saved


@pytest.mark.parametrize(
    'show_fig',
    [
        pytest.param(False, id='save_only'),
        pytest.param(True, id='show_and_save'),
    ],
)
def test_fit_all_damping_curves__save_fig(
        tmp_path: Path,
        *,
        show_fig: bool,
) -> None:
    curve = np.genfromtxt(f_dir / 'curve_FKSH14.txt')[:, 2:4]
    fig_filename = tmp_path / 'fit.png'
    n_open_figs = len(plt.get_fignums())
    sr.fit_all_damping_curves(
        [curve],
        hh.fit_HH_x_single_layer,
        hh.tau_HH,
        pop_size=1,
        n_gen=1,
        show_fig=show_fig,
        save_fig=True,
        fig_filename=str(fig_filename),
    )
    assert fig_filename.is_file()

    # The figure stays open only if it is to be shown
    n_new_figs = 1 if show_fig else 0
    assert len(plt.get_fignums()) == n_open_figs + n_new_figs


def test_fit_all_damping_curves__params_saved_if_fig_cannot_be_saved(
        tmp_path: Path,
) -> None:
    curve = np.genfromtxt(f_dir / 'curve_FKSH14.txt')[:, 2:4]
    txt_filename = tmp_path / 'HH_x.txt'
    with pytest.raises(FileNotFoundError):
        sr.fit_all_damping_curves(
            [curve],
            hh.fit_HH_x_single_layer,
            hh.tau_HH,
            pop_size=1,
            n_gen=1,
            save_fig=True,
            fig_filename=str(tmp_path / 'no_such_folder' / 'fit.png'),
            save_txt=True,
            txt_filename=str(txt_filename),
            func_serialize=hh.serialize_params_to_array,
        )

    assert np.genfromtxt(txt_filename).shape == (9,)  # HH: 9 parameters


def test_fit_all_damping_curves__parallel_closes_pool(
        created_pools: list[multiprocessing.pool.Pool],
) -> None:
    curve = np.genfromtxt(f_dir / 'curve_FKSH14.txt')[:, 2:4]
    params = sr.fit_all_damping_curves(
        [curve.copy(), curve.copy()],
        hh.fit_HH_x_single_layer,
        hh.tau_HH,
        pop_size=1,
        n_gen=1,
        parallel=True,
        n_cores=2,
    )

    assert len(created_pools) == 1
    created_pools[0].join()  # raises `ValueError` if the pool is still running

    # Same results as without parallel computing
    params_serial = sr.fit_all_damping_curves(
        [curve.copy(), curve.copy()],
        hh.fit_HH_x_single_layer,
        hh.tau_HH,
        pop_size=1,
        n_gen=1,
    )
    assert len(params) == 2
    for param, param_serial in zip(params, params_serial, strict=True):
        assert param == pytest.approx(param_serial)


def test_plot_site_amp() -> None:
    # Test that `_plot_site_amp()` can plot figures without transfer
    # functions
    time = np.linspace(0, np.pi * 4, num=1000)
    accel_in = np.sin(time) + np.cos(2 * time + 1) + np.sin(4 * time + 2)
    accel_out = np.cos(time) + np.sin(2 * time + 1) + np.cos(4 * time + 2)
    input_motion = np.column_stack((time, accel_in))
    output_motion = np.column_stack((time, accel_out))
    sr._plot_site_amp(input_motion, output_motion, None, None)


def test_compare_two_accel__time_histories_are_the_records() -> None:
    # The record starts at t = 0, and the plotted time histories keep its
    # first sample (#96)
    accel = np.genfromtxt(f_dir / 'sample_accel.txt')
    _, ax = sr.compare_two_accel(accel, accel)
    lines = ax[0].get_lines()
    assert len(lines) == 2  # the input and the output
    for line in lines:
        assert line.get_xdata().shape == accel[:, 0].shape
        assert np.allclose(line.get_xdata(), accel[:, 0])
        assert np.allclose(line.get_ydata(), accel[:, 1])


T1 = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
T2 = np.array([0.0, 0.02, 0.04])


@pytest.mark.parametrize(
    ('t1', 't2', 'benchmark'),
    [
        pytest.param(
            T1,
            np.array([0.1, 0.2, 0.3]),
            np.linspace(0.01, 0.3, num=int(0.3 / 0.01)),
            id='not_identical_arrays',
        ),
        pytest.param(T1, T1, T1, id='identical_arrays'),
        pytest.param(  # the last element is 0.30000000000000004 (#96)
            np.arange(1, 4) * 0.1,
            np.arange(1, 4) * 0.1,
            np.array([0.1, 0.2, 0.3]),
            id='identical_arrays_with_rounding_error',
        ),
        pytest.param(
            np.array([0.0, 0.01, 0.02, 0.03]),
            np.array([0.0, 0.01, 0.02, 0.03]),
            np.array([0.0, 0.01, 0.02, 0.03]),
            id='identical_arrays_starting_at_0',
        ),
        pytest.param(
            np.array([5.0, 5.5, 6.0, 6.5]),
            np.array([5.0, 5.5, 6.0, 6.5]),
            np.array([5.0, 5.5, 6.0, 6.5]),
            id='identical_arrays_starting_at_5',
        ),
        pytest.param(  # the first time step is 0.004999999997380655
            43200 + np.arange(3001) * 0.005,
            43200 + np.arange(3001) * 0.005,
            np.linspace(43200, 43215, num=3001),
            id='identical_arrays_with_large_times',
        ),
        pytest.param(  # the first time step is 0.003333, not 1/300
            np.round(np.arange(9001) / 300, 6),
            np.round(np.arange(9001) / 300, 6),
            np.linspace(0, 30, num=9001),
            id='identical_arrays_with_6_decimals',
        ),
        pytest.param(  # t1 is 30000.0000048 time steps of t2 long
            43200 + np.arange(3001) * 0.01,
            43204 + np.arange(21) * 0.001,
            np.linspace(43200, 43230, num=30001),
            id='different_time_steps_with_large_times',
        ),
        pytest.param(
            T1,
            T2,
            np.linspace(0.0, 0.05, num=6),
            id='different_start_times',
        ),
        pytest.param(
            T2,
            np.array([0.005, 0.015, 0.025, 0.035, 0.045]),
            np.linspace(0.0, 0.05, num=6),
            id='end_time_not_on_the_time_grid',
        ),
    ],
)
def test_align_two_time_arrays__normal_case(
        t1: np.ndarray, t2: np.ndarray, benchmark: np.ndarray
) -> None:
    t_ = sr._align_two_time_arrays(t1.copy(), t2.copy())
    assert t_.shape == benchmark.shape
    assert np.allclose(t_, benchmark, rtol=0, atol=1e-6)


def test_align_two_time_arrays__failure__length_less_than_2() -> None:
    t1 = np.array([3])
    t2 = np.array([1, 2, 3])
    with pytest.raises(ValueError, match='Both time arrays need to have'):
        sr._align_two_time_arrays(t1, t2)
