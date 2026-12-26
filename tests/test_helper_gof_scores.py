from pathlib import Path

import numpy as np
import pytest
from scipy.special import erf

import PySeismoSoil.helper_gof_scores as gof

f_dir = Path(__file__).resolve().parent / 'files'


def test_S___does_not_modify_inputs() -> None:
    meas = np.array([0.0, 1.0, 2.0])
    simu = np.array([0.0, 1.5, 1.0])
    score = gof.S_(meas, simu)

    # The values below machine epsilon are clipped in copies of the arrays
    assert np.array_equal(meas, [0.0, 1.0, 2.0])
    assert np.array_equal(simu, [0.0, 1.5, 1.0])
    assert np.allclose(score, [0.0, 10 * erf(0.5), 10 * erf(-0.5)])


def test_calc_AriasIntensity__constant_accel() -> None:
    # Ia(t) = pi / (2g) * integral of a^2 dt, so for a = 1 m/s/s lasting
    # 1 second, the peak Arias intensity is pi / (2g)
    t = np.linspace(0, 1, 101)
    accel = np.column_stack((t, np.ones_like(t)))
    Ia, Ia_peak = gof.calc_AriasIntensity(accel)

    assert isinstance(Ia_peak, float)
    assert Ia_peak == pytest.approx(np.pi / (2 * 9.81), abs=1e-7)
    assert Ia.shape == (101, 2)
    assert np.allclose(Ia[:, 0], t)
    assert Ia[-1, 1] == pytest.approx(Ia_peak, abs=1e-7)


def test_d_89__default_fmin_and_fmax() -> None:
    meas = np.genfromtxt(f_dir / 'sample_accel.txt')
    d8, d9 = gof.d_89(meas, meas.copy())  # fmin and fmax are None
    assert d8 == pytest.approx(0.0, abs=1e-7)
    assert d9 == pytest.approx(0.0, abs=1e-7)


def test_d_10__default_fmin_and_fmax() -> None:
    meas = np.genfromtxt(f_dir / 'sample_accel.txt')
    d10 = gof.d_10(meas, meas.copy())  # fmin and fmax are None
    assert d10 == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize(
    ('phase_in_degree', 'expected_d10'),
    [
        # The correlation of two sine waves is the cosine of the phase shift
        pytest.param(0, 0.0, id='same_signal'),
        pytest.param(60, 5.0, id='correlation_is_0.5'),
        pytest.param(90, 10.0, id='not_correlated'),
        pytest.param(120, 10.0, id='negatively_correlated'),
        pytest.param(180, 10.0, id='opposite_sign'),
    ],
)
def test_d_10__phase_shift(
        phase_in_degree: float, expected_d10: float
) -> None:
    t = np.arange(4000) * 0.01
    taper = np.hanning(len(t))  # avoids filter transients at both ends
    phase = np.deg2rad(phase_in_degree)
    meas = np.column_stack((t, taper * np.sin(2 * np.pi * t)))
    simu = np.column_stack((t, 3 * taper * np.sin(2 * np.pi * t + phase)))
    d10 = gof.d_10(meas, simu, baseline=False)
    assert d10 == pytest.approx(expected_d10, abs=1e-3)


def test_d_10__worse_match_gives_higher_score() -> None:
    meas = np.genfromtxt(f_dir / 'sample_accel.txt')
    noise = np.random.default_rng(0).normal(
        scale=np.std(meas[:, 1]), size=len(meas)
    )
    scores = []
    for noise_level in [0, 0.5, 1, 2, 4]:
        simu = meas.copy()
        simu[:, 1] += noise_level * noise
        scores.append(gof.d_10(meas, simu))

    assert np.all(np.diff(scores) > 0.5)
    assert max(scores) <= 10


@pytest.mark.parametrize(
    ('fmin', 'fmax', 'expected_d10'),
    [
        pytest.param(0.1, 5, 0.0, id='without_the_difference'),
        pytest.param(15, 25, 10.0, id='only_the_difference'),
        pytest.param(0.1, 40, 5.0, id='both'),
    ],
)
def test_d_10__uses_fmin_and_fmax(
        fmin: float, fmax: float, expected_d10: float
) -> None:
    # The two signals are identical at 1 Hz, and not correlated at 20 Hz
    t = np.arange(4000) * 0.01
    taper = np.hanning(len(t))  # avoids filter transients at both ends
    signal_1Hz = taper * np.sin(2 * np.pi * t)
    meas_20Hz = taper * np.sin(2 * np.pi * 20 * t)
    simu_20Hz = taper * np.cos(2 * np.pi * 20 * t)
    meas = np.column_stack((t, signal_1Hz + meas_20Hz))
    simu = np.column_stack((t, signal_1Hz + simu_20Hz))
    d10 = gof.d_10(meas, simu, fmin, fmax, baseline=False)
    assert d10 == pytest.approx(expected_d10, abs=1e-3)
