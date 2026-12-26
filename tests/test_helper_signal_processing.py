from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import PySeismoSoil.helper_generic as hlp
import PySeismoSoil.helper_gof_scores as gof
import PySeismoSoil.helper_signal_processing as sig
from PySeismoSoil.class_ground_motion import Ground_Motion

f_dir = Path(__file__).resolve().parent / 'files'

FILTERS = [
    pytest.param(sig.lowpass, 2.0, id='lowpass'),
    pytest.param(sig.highpass, 0.5, id='highpass'),
    pytest.param(sig.bandpass, (0.5, 5.0), id='bandpass'),
    pytest.param(sig.bandstop, (0.5, 5.0), id='bandstop'),
]


def test_fourier_transform() -> None:
    accel, _ = hlp.read_two_column_stuff(
        str(f_dir / 'two_column_data_example.txt'),
    )
    freq, FS = sig.fourier_transform(accel, real_val=False).T

    freq_bench = [
        0.6667,
        1.3333,
        2.0000,
        2.6667,
        3.3333,
        4.0000,
        4.6667,
        5.3333,
    ]
    FS_bench = [
        60.0000 + 0.0000j,
        -1.5000 + 7.0569j,
        -1.5000 + 3.3691j,
        -7.5000 + 10.3229j,
        -1.5000 + 1.3506j,
        -1.5000 + 0.8660j,
        -7.5000 + 2.4369j,
        -1.5000 + 0.1577j,
    ]

    assert np.allclose(freq, freq_bench, atol=0.0001, rtol=0.0)
    assert np.allclose(FS, FS_bench, atol=0.0001, rtol=0.0)


@pytest.mark.parametrize(('filter_signal', 'cutoff_freq'), FILTERS)
def test_filter__zero_phase(
        filter_signal: Callable[..., np.ndarray],
        cutoff_freq: float | tuple[float, float],
) -> None:
    # A zero-phase filter does not delay the signal, so the peak of a
    # symmetric pulse stays at the same time after filtering
    t = np.arange(2001) * 0.01
    pulse = np.exp(-(((t - 10.0) / 0.2) ** 2))  # peak at t = 10 s
    filtered = filter_signal(np.column_stack((t, pulse)), cutoff_freq)

    assert np.allclose(filtered[:, 0], t)
    assert t[np.argmax(np.abs(filtered[:, 1]))] == pytest.approx(10.0)


@pytest.mark.parametrize(('filter_signal', 'cutoff_freq'), FILTERS)
def test_filter__padlen(
        filter_signal: Callable[..., np.ndarray],
        cutoff_freq: float | tuple[float, float],
) -> None:
    # The pad length changes how the ends of the signal are extended before
    # filtering, so it changes the result (here, the signal is not zero at
    # its ends)
    t = np.arange(2001) * 0.01
    signal = np.column_stack((t, np.cos(2 * np.pi * 0.3 * t)))
    filtered_10 = filter_signal(signal, cutoff_freq, padlen=10)
    filtered_1000 = filter_signal(signal, cutoff_freq, padlen=1000)

    assert not np.allclose(filtered_10[:, 1], filtered_1000[:, 1])


def test_calc_transfer_function() -> None:
    input_accel = np.genfromtxt(f_dir / 'sample_accel.txt')
    output_accel = input_accel.copy()
    output_accel[:, 1] *= 2.3
    transfer_func = sig.calc_transfer_function(input_accel, output_accel)
    assert np.allclose(transfer_func[:, 1], 2.3)


@pytest.mark.parametrize(
    ('width', 'n_tapered'),
    [
        pytest.param(0.05, 13, id='default_width'),
        pytest.param(0.2, 50, id='width_0.2'),
    ],
)
def test_taper_Tukey__1D(width: float, n_tapered: int) -> None:
    # A constant signal of 1001 points (1000 time steps). Each tapered end
    # spans `width / 4` of the signal (12.5 or 50 time steps), so the first
    # and the last `n_tapered` points are below the constant value.
    signal = np.full(1001, 3.0)
    tapered = sig.taper_Tukey(signal, width=width)

    assert tapered.shape == signal.shape
    assert tapered[0] == pytest.approx(0.0)
    assert tapered[-1] == pytest.approx(0.0)
    assert np.all(np.diff(tapered[:n_tapered]) > 0)
    assert np.all(tapered[:n_tapered] < 3.0)
    assert np.all(tapered[-n_tapered:] < 3.0)
    assert np.allclose(tapered[n_tapered:-n_tapered], 3.0)
    assert np.allclose(tapered, tapered[::-1])


def test_taper_Tukey__2D() -> None:
    # Only the 2nd column is tapered; the time column stays the same
    time = np.arange(1001) * 0.01
    accel = np.cos(2 * np.pi * time)
    tapered = sig.taper_Tukey(np.column_stack((time, accel)))

    assert tapered.shape == (1001, 2)
    assert np.array_equal(tapered[:, 0], time)
    assert np.allclose(tapered[:, 1], sig.taper_Tukey(accel))
    assert tapered[0, 1] == pytest.approx(0.0)
    assert tapered[-1, 1] == pytest.approx(0.0)


def test_lin_smooth() -> None:
    raw_signal = sig.fourier_transform(
        np.genfromtxt(f_dir / 'sample_accel.txt'),
    )
    freq = raw_signal[:, 0]
    log_smoothed = sig.log_smooth(raw_signal[:, 1], lin_space=False)
    lin_smoothed = sig.lin_smooth(raw_signal[:, 1])

    alpha = 0.75
    plt.figure()
    plt.semilogx(freq, raw_signal[:, 1], alpha=alpha, label='raw')
    plt.semilogx(freq, lin_smoothed, alpha=alpha, label='lin smoothed')
    plt.semilogx(freq, log_smoothed, alpha=alpha, label='log smoothed')
    plt.grid(ls=':')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Signal value')
    plt.legend(loc='best')


def test_sine_smooth__constant_spectrum() -> None:
    freq = np.linspace(0.1, 50, 2000)
    spectrum = np.column_stack((freq, np.full_like(freq, 2.0)))
    smoothed = sig.sine_smooth(spectrum)

    assert smoothed.shape == freq.shape

    # A constant spectrum stays constant everywhere, including at both
    # ends (where the smoothing window is folded back in by mirroring)
    assert np.allclose(smoothed, smoothed[0])

    assert np.allclose(smoothed, 2.0, rtol=0.01)


@pytest.mark.parametrize(
    'df',
    [
        pytest.param(0.2, id='window_spans_1_bin_each_side'),
        pytest.param(1.0, id='window_spans_0_bins_each_side'),
    ],
)
def test_sine_smooth__long_coarse_spectrum(df: float) -> None:
    # With a frequency spacing this coarse (relative to the default window
    # span of 0.3 Hz), a spectrum of more than about 4490 bins used to raise
    # IndexError
    freq = df * np.arange(1, 5001)
    spectrum = np.column_stack((freq, np.full_like(freq, 2.0)))
    smoothed = sig.sine_smooth(spectrum)

    assert smoothed.shape == freq.shape
    assert np.all(np.isfinite(smoothed))
    assert np.allclose(smoothed, smoothed[0])


def test_sine_smooth__sample_accel() -> None:
    # Values from the implementation before #44 (which used loops instead of a
    # convolution). The window spans 14 bins on each side here, so the parts
    # beyond the first and the last bins are folded back in to bins 1-14 and
    # 2192-2205. The values are checked at the ends of these ranges, at the
    # bins next to them, and in the middle.
    accel = np.genfromtxt(f_dir / 'sample_accel.txt')
    smoothed = sig.sine_smooth(sig.fourier_transform(accel))
    expected = {
        0: 3091.3729624401317,
        1: 3213.388694077549,
        14: 8961.687053541178,
        15: 8949.681863763217,
        1000: 356.9908478511785,
        2191: 17.082260661834315,
        2192: 16.739084914173507,
        2205: 13.245827994033528,
        2206: 13.210226204992246,
    }

    assert smoothed.shape == (2207,)
    assert np.allclose(
        smoothed[list(expected)],
        list(expected.values()),
        rtol=1e-10,
        atol=0.0,
    )


def test_sine_smooth__window_wider_than_spectrum() -> None:
    # The window spans 6 bins on each side, more than the 5 bins of the
    # spectrum, so the parts of the window that are folded back in at one end
    # reach beyond the other end (and are dropped). Values from the
    # implementation before #44.
    freq = 0.05 * np.arange(1, 6)
    spectrum = np.column_stack((freq, [1.0, 2.0, 3.0, 4.0, 5.0]))
    smoothed = sig.sine_smooth(spectrum)
    expected = [
        2.5008400082948876,
        2.7300851645515656,
        3.2311812398099264,
        3.669964679436411,
        3.8393909391275804,
    ]

    assert np.allclose(smoothed, expected, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize(
    'filter_signal',
    [
        pytest.param(sig.bandpass, id='bandpass'),
        pytest.param(sig.bandstop, id='bandstop'),
    ],
)
@pytest.mark.parametrize(
    ('cutoff_freq', 'error', 'match'),
    [
        pytest.param(
            5.0,
            TypeError,
            '`cutoff_freq` must be a list, tuple, or numpy array.',
            id='scalar',
        ),
        pytest.param(
            (1.0, 2.0, 3.0),
            ValueError,
            '`cutoff_freq` must have length 2.',
            id='length_3',
        ),
        pytest.param(
            [1.0],
            ValueError,
            '`cutoff_freq` must have length 2.',
            id='length_1',
        ),
        pytest.param(
            np.array([2.0, 1.0]),
            ValueError,
            '`cutoff_freq` must be two values from smaller to larger.',
            id='descending',
        ),
    ],
)
def test_band_filters__invalid_cutoff_freq(
        filter_signal: Callable[..., np.ndarray],
        cutoff_freq: float | tuple[float, ...] | list[float] | np.ndarray,
        error: type[Exception],
        match: str,
) -> None:
    t = np.linspace(0, 10, 1001)
    signal = np.column_stack((t, np.sin(t)))
    with pytest.raises(error, match=match):
        filter_signal(signal, cutoff_freq)


def _random_record(seed: int, n: int, dt: float) -> np.ndarray:
    accel = np.random.default_rng(seed).normal(scale=2.0, size=n)
    return np.column_stack((np.arange(n) * dt, accel))


@pytest.mark.parametrize(
    'record',
    [
        pytest.param(np.genfromtxt(f_dir / 'sample_accel.txt'), id='sample'),
        pytest.param(_random_record(0, 5000, 0.01), id='random_dt_0.01'),
        pytest.param(_random_record(1, 2047, 0.005), id='random_dt_0.005'),
        pytest.param(_random_record(2, 300, 1 / 30), id='random_dt_1_over_30'),
        pytest.param(_random_record(3, 3, 0.02), id='3_time_steps'),
        pytest.param(_random_record(4, 2, 0.02), id='2_time_steps'),
    ],
)
def test_cumulative_Arias_intensity__same_as_loop(record: np.ndarray) -> None:
    # The step-by-step definition of the Arias intensity
    t, a = record.T
    dt = t[1] - t[0]
    a_sq = a**2.0
    Ia = np.zeros(len(a))
    for i in range(1, len(a)):
        Ia[i] = Ia[i - 1] + np.pi / (2 * 9.81) * a_sq[i - 1] * dt

    expected = np.column_stack((t, Ia))

    # The results must be identical, not only close
    assert np.array_equal(sig.cumulative_Arias_intensity(record), expected)

    Ia_gof, Ia_peak_gof = gof.calc_AriasIntensity(record)
    assert np.array_equal(Ia_gof, expected)
    assert Ia_peak_gof == Ia[-1]

    gm = Ground_Motion(record, unit='m')
    assert np.array_equal(gm.Arias_Intensity, expected)
    assert np.array_equal(gm.Arias_Intensity_normalized[:, 1], Ia / Ia[-1])
    assert gm.peak_Arias_Intensity == Ia[-1]


def test_cumulative_Arias_intensity__one_time_step() -> None:
    # The time interval is unknown
    record = np.array([[0.0, 1.0]])
    with pytest.raises(IndexError):
        sig.cumulative_Arias_intensity(record)

    with pytest.raises(IndexError):
        gof.calc_AriasIntensity(record)
