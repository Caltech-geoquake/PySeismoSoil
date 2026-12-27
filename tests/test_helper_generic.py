import re
from pathlib import Path

import numpy as np
import pytest

import PySeismoSoil.helper_generic as hlp
from PySeismoSoil.class_Vs_profile import Vs_Profile

f_dir = Path(__file__).resolve().parent / 'files'


def test_is_int() -> None:
    assert hlp.is_int(3)
    assert hlp.is_int(np.array([3])[0])
    assert hlp.is_int(3.0)
    assert hlp.is_int(np.array([3.0])[0])
    assert not hlp.is_int(3.1)
    assert not hlp.is_int(np.array([3.1])[0])
    assert not hlp.is_int(None)
    assert not hlp.is_int(np.array([]))
    assert not hlp.is_int(np.array([3]))


def test_read_two_column_stuff() -> None:
    # Load from file
    data, dt = hlp.read_two_column_stuff(
        str(f_dir / 'two_column_data_example.txt'),
    )

    # fmt: off
    benchmark = np.array([
        [.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
        [1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7],
    ]).T
    # fmt: on

    assert np.allclose(data, benchmark)
    assert dt == pytest.approx(benchmark[1, 0] - benchmark[0, 0], abs=1e-7)

    # Load from 1D numpy array
    data_1col = np.array([1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7])
    dt = 0.1
    data_, dt_ = hlp.read_two_column_stuff(data, dt)
    assert np.allclose(data_1col, data_[:, 1])
    assert dt == pytest.approx(dt_, abs=1e-7)

    # Load from 2D numpy array
    data__, dt__ = hlp.read_two_column_stuff(
        benchmark,
        benchmark[1, 0] - benchmark[0, 0],
    )
    assert np.allclose(data__, benchmark)
    assert dt__ == pytest.approx(benchmark[1, 0] - benchmark[0, 0], abs=1e-7)


def test_check_two_column_format() -> None:
    with pytest.raises(
        TypeError, match=re.escape('1.5 should be a numpy array.')
    ):
        hlp.check_two_column_format(1.5, '1.5')

    with pytest.raises(
        TypeError, match=re.escape('_a_ should be a 2D numpy array.')
    ):
        hlp.check_two_column_format(np.array([1, 2, 3]), '_a_')

    with pytest.raises(
        TypeError, match=re.escape('_b_ should have two columns.')
    ):
        hlp.check_two_column_format(np.ones((2, 3)), '_b_')

    for value in (np.nan, np.inf):
        with pytest.raises(
            ValueError,
            match=re.escape('_c_ should contain no NaN or infinite values.'),
        ):
            hlp.check_two_column_format(np.array([[1, value]]), '_c_')


def test_find_closest_index() -> None:
    array = [1, 2, 3]
    value = 3
    with pytest.raises(
        TypeError, match=re.escape('must be a 1D numpy array.')
    ):
        hlp.find_closest_index(array, value)

    array = np.array([1])
    value = 5
    assert np.allclose(hlp.find_closest_index(array, value), [0, 1])

    array = np.array([4, 3, 2, 1, 5, 7, 9])
    value = 2.2
    assert np.allclose(hlp.find_closest_index(array, value), [2, 2])

    value = -100
    assert np.allclose(hlp.find_closest_index(array, value), [3, 1])

    value = 100
    assert np.allclose(hlp.find_closest_index(array, value), [6, 9])


def test_mean_absolute_error() -> None:
    y_true = np.array([1, 2, 3, 4, 5])
    y_pred = np.array([1.32, 2.12, 2.87, 3.95, 5.74])
    assert hlp.mean_absolute_error(y_true, y_pred) == pytest.approx(
        0.272, abs=1e-7
    )


def test_check_numbers_valid() -> None:
    assert hlp.check_numbers_valid(np.array([1, 2, 3])) == 0
    assert hlp.check_numbers_valid(np.array(['a', 'b'])) == -1
    assert hlp.check_numbers_valid(np.array([1, 2, np.nan])) == -2
    assert hlp.check_numbers_valid(np.array([1, 2, -1])) == -3


@pytest.mark.parametrize(
    ('vs_profile', 'n_soil_layers'),
    [
        pytest.param(
            [[10.0, 200.0], [5.0, 300.0], [0.0, 760.0]],
            2,
            id='two_layers_and_half_space',
        ),
        pytest.param(
            [[10.0, 200.0], [0.0, 760.0]], 1, id='one_layer_and_half_space'
        ),
        pytest.param(
            [[10.0, 200.0], [5.0, 760.0]],
            2,
            id='two_layers_without_half_space',
        ),
        pytest.param(
            [
                [10.0, 200.0, 0.02, 1800.0, 1.0],
                [5.0, 300.0, 0.02, 1900.0, 2.0],
                [15.0, 760.0, 0.01, 2000.0, 3.0],
            ],
            3,
            id='three_layers_without_half_space__five_columns',
        ),
        pytest.param([[10.0, 200.0]], 1, id='one_layer_without_half_space'),
        pytest.param(
            [[10.0, 200.0, 0.02, 1800.0, 1.0]],
            1,
            id='one_layer_without_half_space__five_columns',
        ),
    ],
)
def test_extract_soil_layers(
        vs_profile: list[list[float]], n_soil_layers: int
) -> None:
    soil_layers = hlp.extract_soil_layers(np.array(vs_profile))
    assert np.array_equal(soil_layers, vs_profile[:n_soil_layers])
    assert len(soil_layers) == Vs_Profile(np.array(vs_profile)).n_layer


def test_extract_soil_layers__only_a_half_space() -> None:
    with pytest.raises(ValueError, match='is only a half space'):
        hlp.extract_soil_layers(np.array([[0.0, 760.0]]))


def test_assert_1D_numpy_array() -> None:
    with pytest.raises(
        TypeError, match=re.escape('must be a 1D numpy array.')
    ):
        hlp.assert_1D_numpy_array([1, 2, 3, 4])

    with pytest.raises(
        TypeError, match=re.escape('must be a 1D numpy array.')
    ):
        hlp.assert_1D_numpy_array(np.array([[1, 2, 3, 4]]))

    with pytest.raises(
        TypeError, match=re.escape('must be a 1D numpy array.')
    ):
        hlp.assert_1D_numpy_array(np.array([[1, 2], [3, 4]]))


def test_assert_array_length() -> None:
    # Case #1: not an array
    thing = None
    with pytest.raises(TypeError, match='must be a 1D numpy array'):
        hlp.assert_array_length(thing, name='`thing`', length=None)

    # Case #2: 1D numpy array, length check successful
    thing = np.array([1, 2, 3])
    hlp.assert_array_length(thing, length=3)  # running without exception

    # Case #3: 1D numpy array, length check failed
    thing = np.array([1, 2, 3])
    with pytest.raises(ValueError, match='have length 4, but not 3'):
        hlp.assert_array_length(thing, length=4)


def test_extend_scalar() -> None:
    # Case #1: not a single number
    with pytest.raises(TypeError, match='must be a float, int'):
        hlp.extend_scalar(np.ones(3), 2)

    # Case #2: `length` is something strange
    assert np.allclose(hlp.extend_scalar(2.5, ()), np.array(2.5))

    # Case #3: `length` is an integer
    assert np.allclose(hlp.extend_scalar(2.5, 3), np.array([2.5, 2.5, 2.5]))

    # Case #4: `length` is not an integer
    with pytest.raises(
        TypeError,
        match=re.escape(
            "expected a sequence of integers or a single integer, got '3.5'"
        ),
    ):
        hlp.extend_scalar(2.5, 3.5)


def test_check_length_or_extend_to_array() -> None:
    # Case #1: a 2D numpy array -- error
    a = np.array([[1, 2], [3, 4]])
    with pytest.raises(TypeError, match='must be a 1D numpy array'):
        hlp.check_length_or_extend_to_array(a, 3)

    # Case #2: a 1D numpy array with correct length
    hlp.check_length_or_extend_to_array(np.array([1, 2, 3]), 3)

    # Case #3: a 1D numpy array with incorrect length
    with pytest.raises(ValueError, match='have length 6, but not 3'):
        hlp.check_length_or_extend_to_array(np.array([1, 2, 3]), 6)

    # Case #4: a single value
    array_bench = np.array([3.4, 3.4, 3.4, 3.4, 3.4])
    array = hlp.check_length_or_extend_to_array(3.4, 5)
    assert np.allclose(array, array_bench)

    # Case #5: other data types
    with pytest.raises(TypeError, match='must be a 1D numpy array'):
        hlp.check_length_or_extend_to_array(None, 3)


def test_extract_from_curve_format() -> None:
    data = np.genfromtxt(f_dir / 'curve_FKSH14.txt')[:, :8]
    GGmax, damping = hlp.extract_from_curve_format(data)

    strain = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]

    # fmt: off
    GGmax_1 = [
        0.99038, 0.97403, 0.92539, 0.8188, 0.59912, 0.35256,
        0.15261, 0.061578, 0.021241, 0.0078452,
    ]
    GGmax_2 = [
        0.99452, 0.98511, 0.95629, 0.88852, 0.72498, 0.48992,
        0.24108, 0.10373, 0.036868, 0.013755,
    ]
    damping_1 = [
        1.6683, 1.8386, 2.4095, 3.8574, 7.4976, 12.686, 18.102,
        21.005, 21.783, 21.052,
    ]
    damping_2 = [
        0.99457, 1.0872, 1.4039, 2.2497, 4.6738, 9.0012, 14.898,
        19.02, 21.021, 20.947,
    ]
    # fmt: on

    GGmax_bench = [
        np.column_stack((strain, GGmax_1)),
        np.column_stack((strain, GGmax_2)),
    ]
    damping_bench = [
        np.column_stack((strain, damping_1)),
        np.column_stack((strain, damping_2)),
    ]
    assert np.allclose(GGmax, GGmax_bench)
    assert np.allclose(damping, damping_bench)


def test_extract_from_param_format() -> None:
    data = np.genfromtxt(f_dir / 'HH_X_FKSH14.txt')
    param = hlp.extract_from_param_format(data)
    param_bench = [
        np.array([
            0.010161,
            1,
            0.10468,
            39.317,
            0.630114,
            18.7975,
            149.535,
            29.053,
            1,
        ]),
        np.array([
            0.027916,
            1.01507,
            0.0851825,
            23.468,
            0.638322,
            5.84163,
            183.507,
            29.7071,
            1,
        ]),
        np.array([
            0.0479335,
            1.00849,
            0.276801,
            35.9504,
            0.643012,
            5.04279,
            193.483,
            54.8234,
            1,
        ]),
        np.array([
            0.0516179,
            1.0215,
            0.153973,
            21.8676,
            0.654707,
            1.44752,
            179.24,
            22.4495,
            1,
        ]),
        np.array([
            0.0340815,
            1.02711,
            0.202054,
            25.2326,
            0.667001,
            3.97622,
            195.136,
            34.601,
            1,
        ]),
    ]
    assert np.allclose(param, param_bench)


def test_merge_curve_matrices() -> None:
    m1 = np.array(
        [
            [1, 2, 3],
            [-1, -2, -3],
            [1, 2, 3],
            [-2, -3, -4],
            [1, 2, 3],
            [-3, -4, -5],
            [1, 2, 3],
            [-4, -5, -6],
        ],
    ).T
    m2 = np.array(
        [
            [1, 2, 3],
            [10, 20, 30],
            [1, 2, 3],
            [20, 30, 40],
            [1, 2, 3],
            [30, 40, 50],
            [1, 2, 3],
            [40, 50, 60],
        ],
    ).T
    benchmark = np.array(
        [
            [1, 2, 3],
            [-1, -2, -3],
            [1, 2, 3],
            [20, 30, 40],
            [1, 2, 3],
            [-3, -4, -5],
            [1, 2, 3],
            [40, 50, 60],
        ],
    ).T
    result = hlp.merge_curve_matrices(m1, m2)
    assert np.allclose(result, benchmark)
