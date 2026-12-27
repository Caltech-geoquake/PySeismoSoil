import multiprocessing.pool
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erf

from PySeismoSoil.class_gof_scores import Batch_GOF_Scores, GOF_Scores

f_dir = Path(__file__).resolve().parent / 'files'

ALL_SCORES = {
    'score_arias': True,
    'score_rms': True,
    'score_spectra': True,
    'score_cross_correlation': True,
}


@pytest.fixture
def meas() -> np.ndarray:
    return np.genfromtxt(f_dir / 'sample_accel.txt')


@pytest.mark.parametrize(
    'options',
    [
        pytest.param(None, id='before_calc_scores'),
        pytest.param(
            {'score_arias': False, 'score_rms': False, 'score_spectra': False},
            id='no_score_groups',
        ),
    ],
)
def test_str__no_scores_calculated(
        meas: np.ndarray,
        options: dict[str, bool] | None,
) -> None:
    gof_scores = GOF_Scores(meas, meas.copy())
    if options is not None:
        gof_scores.calc_scores(**options)

    text = str(gof_scores)  # used to raise ZeroDivisionError

    assert '(S' not in text  # no score is listed
    assert text.endswith('Average Score: nan\n')


def test_str__after_calc_scores(meas: np.ndarray) -> None:
    gof_scores = GOF_Scores(meas, meas.copy())
    scores = gof_scores.calc_scores(**ALL_SCORES)
    text = str(gof_scores)

    assert text.count('(S') == 10  # every score is listed
    assert 'Fourier Spectra (S9)' in text
    assert 'Cross Correlation (S10)' in text
    assert f'Average Score: {np.mean(scores[:9]):.3f}\n' in text


@pytest.mark.parametrize(
    ('options', 'expected_ending'),
    [
        pytest.param({}, 'Average Score: -3.002\n', id='S1_to_S9'),
        pytest.param(
            ALL_SCORES,
            'Average Score: -3.002\n'
            '        Cross Correlation (S10):  10.000 (not in average)\n',
            id='S1_to_S10',
        ),
        pytest.param(
            {
                'score_arias': False,
                'score_rms': False,
                'score_spectra': False,
                'score_cross_correlation': True,
            },
            'Average Score: nan\n'
            '        Cross Correlation (S10):  10.000 (not in average)\n',
            id='only_S10',
        ),
    ],
)
@pytest.mark.filterwarnings('error::RuntimeWarning')  # mean of empty array
def test_average_score__without_cross_correlation(
        meas: np.ndarray,
        capsys: pytest.CaptureFixture[str],
        options: dict[str, bool],
        expected_ending: str,
) -> None:
    # The opposite sign must not improve the average (a negative number) by
    # adding 10 to it
    simu = np.column_stack((meas[:, 0], -0.7 * meas[:, 1]))
    gof_scores = GOF_Scores(meas, simu)
    gof_scores.calc_scores(**options, verbose=True)
    printed = capsys.readouterr().out

    assert printed.endswith(expected_ending)
    assert str(gof_scores) == '\n' + printed


def test_calc_scores__identical_signals(meas: np.ndarray) -> None:
    gof_scores = GOF_Scores(meas, meas.copy())
    scores = gof_scores.calc_scores(**ALL_SCORES, verbose=False)

    assert len(scores) == 10
    assert np.allclose(scores, 0.0)  # no difference at all
    assert np.allclose(gof_scores.get_scores(), scores)


def test_calc_scores__scaled_simulation(meas: np.ndarray) -> None:
    # Scaling the simulation by 0.8 scales the amplitude-based metrics by
    # 0.8 (and the Arias intensity / energy integral by 0.8^2), but does
    # not change the normalized time histories or the correlation.
    simu = np.column_stack((meas[:, 0], 0.8 * meas[:, 1]))
    gof_scores = GOF_Scores(meas, simu)
    scores = gof_scores.calc_scores(**ALL_SCORES, verbose=False)

    score_for_ratio_0p8 = 10 * erf(0.8 - 1)
    score_for_ratio_0p64 = 10 * erf(0.8**2 - 1)

    assert np.allclose(scores[0:2], 0.0, atol=1e-6)  # d1, d2
    assert np.allclose(scores[2:4], score_for_ratio_0p64, atol=1e-3)  # d3, d4
    assert np.allclose(scores[4:9], score_for_ratio_0p8, atol=1e-2)  # d5 to d9
    assert scores[9] == pytest.approx(0.0, abs=1e-7)  # d10


def test_calc_scores__cross_correlation_uses_fmin_and_fmax() -> None:
    # The two signals are identical at 1 Hz, and not correlated at 20 Hz
    t = np.arange(4000) * 0.01
    taper = np.hanning(len(t))
    signal_1Hz = taper * np.sin(2 * np.pi * t)
    meas = signal_1Hz + taper * np.sin(2 * np.pi * 20 * t)
    simu = signal_1Hz + taper * np.cos(2 * np.pi * 20 * t)
    gof_scores = GOF_Scores(
        np.column_stack((t, meas)), np.column_stack((t, simu))
    )
    for fmin, fmax, expected_d10 in [(0.1, 5, 0), (15, 25, 10)]:
        scores = gof_scores.calc_scores(fmin, fmax, **ALL_SCORES)
        assert scores[9] == pytest.approx(expected_d10, abs=1e-3)


def test_calc_scores__only_keeps_scores_of_last_call(meas: np.ndarray) -> None:
    simu = np.column_stack((meas[:, 0], 0.8 * meas[:, 1]))
    gof_scores = GOF_Scores(meas, simu)
    gof_scores.calc_scores(0.5, 2, **ALL_SCORES)
    first_scores = gof_scores.get_scores()
    assert not np.any(np.isnan(first_scores))

    new_scores = gof_scores.calc_scores(
        5, 25, score_rms=False, score_spectra=False
    )

    # S5 to S10 used to keep their values from the first call
    scores = gof_scores.get_scores()
    assert np.allclose(scores[:4], new_scores)
    assert np.all(np.isnan(scores[4:]))

    text = str(gof_scores)
    assert text.count('(S') == 4
    assert f'Average Score: {np.mean(new_scores):.3f}\n' in text

    # The array that `get_scores()` returned earlier has not changed
    assert not np.any(np.isnan(first_scores))


def test_calc_scores__failed_call_leaves_no_earlier_scores(
        meas: np.ndarray,
) -> None:
    gof_scores = GOF_Scores(meas, meas.copy())
    gof_scores.calc_scores()
    with pytest.raises(ValueError, match='fmax must be larger than fmin'):
        gof_scores.calc_scores(fmin=5, fmax=1)

    assert np.all(np.isnan(gof_scores.get_scores()))


def test_batch_gof_scores__parallel_closes_pool(
        meas: np.ndarray,
        created_pools: list[multiprocessing.pool.Pool],
) -> None:
    simu = np.column_stack((meas[:, 0], 0.8 * meas[:, 1]))
    batch = Batch_GOF_Scores([
        GOF_Scores(meas, meas.copy()),
        GOF_Scores(meas, simu),
    ])
    results = batch.run(parallel=True, n_cores=2, options=ALL_SCORES)

    assert len(created_pools) == 1
    created_pools[0].join()  # raises `ValueError` if the pool is still running

    # Same scores as without parallel computing
    results_serial = batch.run(options=ALL_SCORES)
    assert len(results) == 2
    for result, result_serial in zip(results, results_serial, strict=True):
        assert np.allclose(result.get_scores(), result_serial.get_scores())
