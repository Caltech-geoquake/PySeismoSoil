import operator
import re
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import PySeismoSoil.helper_hh_model as hh
import PySeismoSoil.helper_mkz_model as mkz
from PySeismoSoil.class_parameters import (
    HH_Param,
    HH_Param_Multi_Layer,
    MKZ_Param,
    MKZ_Param_Multi_Layer,
    Parameter,
)

f_dir = Path(__file__).resolve().parent / 'files'


def _HH_param_from_column(column: np.ndarray) -> HH_Param:
    return HH_Param(hh.deserialize_array_to_params(column))


def _H4_param_from_column(column: np.ndarray) -> MKZ_Param:
    # A column of an "H4_G_*.txt" or "H4_x_*.txt" file: gamma_ref, 0, s, beta
    return MKZ_Param(mkz.deserialize_array_to_params(column, from_files=True))


def test_init__ensure_invalid_parameter_names_are_blocked() -> None:
    invalid_data = {'key': 1, 'lock': 2}
    with pytest.raises(KeyError, match='Invalid keys exist in your input'):
        HH_Param(invalid_data)


def test_init__querying_nonexistent_parameter_name_raises_KeyError() -> None:
    data = {
        'gamma_t': 1,
        'a': 2,
        'gamma_ref': 3,
        'beta': 4,
        's': 5,
        'Gmax': 6,
        'mu': 7,
        'Tmax': 8,
        'd': 9,
    }
    hhp = HH_Param(data)
    with pytest.raises(KeyError, match="'haha'"):
        hhp['haha']


def test_init__allowable_keys_is_required() -> None:
    with pytest.raises(
        TypeError,
        match="missing 1 required keyword-only argument: 'allowable_keys'",
    ):
        Parameter({'a': 1.0})

    with pytest.raises(TypeError, match='should be a set of str'):
        Parameter({'a': 1.0}, allowable_keys=None)

    param = Parameter({'a': 1.0}, allowable_keys={'a'})
    assert dict(param) == {'a': 1.0}


@pytest.mark.parametrize(
    ('values', 'expected'),
    [
        pytest.param(
            [0.1, 2, 2.5, 1.0],
            '{\n  gamma_ref: 0.1,\n  s: 2,\n  beta: 2.5,\n  Gmax: 1.0\n}',
            id='Python_float_and_int',
        ),
        pytest.param(
            np.array([0.1, 2, 2.5, 1.0]),
            '{\n  gamma_ref: 0.1,\n  s: 2.0,\n  beta: 2.5,\n  Gmax: 1.0\n}',
            id='float64_array',
        ),
        pytest.param(
            np.array([0.25, 2, 2.5, 1.0], dtype=np.float32),
            '{\n  gamma_ref: 0.25,\n  s: 2.0,\n  beta: 2.5,\n  Gmax: 1.0\n}',
            id='float32_array',
        ),
        pytest.param(
            np.array([1, 2, 3, 4], dtype=np.int64),
            '{\n  gamma_ref: 1.0,\n  s: 2.0,\n  beta: 3.0,\n  Gmax: 4.0\n}',
            id='int64_array',
        ),
    ],
)
def test_repr__python_and_numpy_numbers(
        values: list[float] | np.ndarray,
        expected: str,
) -> None:
    # The values from an array are NumPy scalars, as in the parameters from
    # `deserialize_array_to_params()`. They print as floats.
    keys = ['gamma_ref', 's', 'beta', 'Gmax']
    param = MKZ_Param(dict(zip(keys, values, strict=True)))
    assert repr(param) == expected


def test_get_GGmax__actual_HH_G_param_from_profile_350_750_01() -> None:
    # Actual HH_G parameter from profile 350_750_01
    params = np.array(
        [
            0.000116861,
            100,
            0.000314814,
            1,
            0.919,
            9.04e07,
            0.0718012,
            59528,
            0.731508,
        ],
    )
    HH_G = _HH_param_from_column(params)
    GGmax = HH_G.get_GGmax(strain_in_pct=np.logspace(-4, 1, num=50))

    # fmt: off
    GGmax_bench = [
        0.994964, 0.993758, 0.992265, 0.990419, 0.988137,
        0.985319, 0.981846, 0.977568, 0.972312, 0.965866,
        0.957985, 0.948382, 0.936729, 0.922659, 0.905775,
        0.885662, 0.861911, 0.83415, 0.802089, 0.765572,
        0.724631, 0.669318, 0.612187, 0.557676, 0.50573,
        0.456335, 0.409512, 0.365315, 0.323816, 0.285101,
        0.249252, 0.216336, 0.186389, 0.15941, 0.13535,
        0.114114, 0.0955634, 0.0795192, 0.0657761, 0.0541104,
        0.0442915, 0.0360909, 0.02929, 0.0236855, 0.0190929,
        0.0153483, 0.0123084, 0.00985001, 0.00786843, 0.00627576,
    ]
    # fmt: on

    assert np.allclose(GGmax, GGmax_bench, atol=1e-4, rtol=0.0)


def test_get_GGmax__the_0th_layer_of_actual_H4_G_parameter_of_IBRH17() -> None:
    params = np.array([0.00028511, 0, 0.919, 1.7522])
    H4_G = _H4_param_from_column(params)
    GGmax = H4_G.get_GGmax(strain_in_pct=np.geomspace(0.0001, 6, num=50))

    # fmt: off
    GGmax_bench = [
        0.99038, 0.9882, 0.98553, 0.98228, 0.9783, 0.97346,
        0.96758, 0.96044, 0.95182, 0.94142, 0.92895, 0.91406,
        0.89641, 0.87562, 0.85135, 0.82331, 0.79127, 0.75514,
        0.71502, 0.67118, 0.62415, 0.57465, 0.52361, 0.47207,
        0.42112, 0.37179, 0.325, 0.28146, 0.24167, 0.20588,
        0.17418, 0.14646, 0.1225, 0.10199, 0.084583, 0.069916,
        0.057631, 0.047395, 0.038902, 0.03188, 0.026091, 0.02133,
        0.017423, 0.01422, 0.0116, 0.0094575, 0.0077078, 0.0062797,
        0.0051149, 0.0041652,
    ]
    # fmt: on

    assert np.allclose(GGmax, GGmax_bench, atol=1e-4, rtol=0.0)


def test_get_damping__actual_HH_x_parameter_from_profile_350_750_01() -> None:
    params = np.array(
        [
            0.014766,
            1.00583,
            0.0410009,
            21.951,
            0.620032,
            6.44725,
            151.838,
            13.0971,
            1,
        ],
    )
    HH_x = _HH_param_from_column(params)
    damping = HH_x.get_damping(strain_in_pct=np.logspace(-4, 1, num=50))

    # Regression benchmark: values computed with this library. It catches
    # unintended changes in the calculation. (After an intended change, compute
    # these values again.)
    # fmt: off
    damping_regression_bench = [
        0.0000, 0.2321, 0.4131, 0.5673, 0.7107, 0.8540,
        1.0049, 1.1690, 1.3511, 1.5552, 1.7850, 2.0440,
        2.3357, 2.6636, 3.0310, 3.4412, 3.8971, 4.4013,
        4.9559, 5.5622, 6.2209, 6.9314, 7.6919, 8.4996,
        9.3499, 10.2373, 11.1545, 12.0931, 13.0436, 13.9953,
        14.9365, 15.8548, 16.7370, 17.5691, 18.3367, 19.0246,
        19.6182, 20.1035, 20.4684, 20.7041, 20.8063, 20.7756,
        20.6179, 20.3433, 19.9646, 19.4953, 18.9483, 18.3349,
        17.6643, 16.9440,
    ]
    # fmt: on
    assert np.allclose(damping, damping_regression_bench, atol=1e-4, rtol=0.0)

    # fmt: off
    damping_bench = [
        1.6815, 1.70007, 1.72351, 1.75306, 1.79029, 1.83716,
        1.89609, 1.97005, 2.06272, 2.17854, 2.32286, 2.50202,
        2.72343, 2.99551, 3.32759, 3.72957, 4.21139, 4.78223,
        5.44944, 6.21726, 7.0856, 8.04891, 9.09572, 10.2088,
        11.3664, 12.5435, 13.7147, 14.8555, 15.944, 16.9621,
        17.8956, 18.7343, 19.4716, 20.104, 20.6311, 21.0548,
        21.3791, 21.6099, 21.7542, 21.8197, 21.8147, 21.7478,
        21.6271, 21.4606, 21.2554, 21.0184, 20.7555, 20.472,
        20.1723, 19.8606,
    ]
    # fmt: on

    # This checks the overall level and shape of the damping curve. The
    # benchmark starts at about 1.7% at the smallest strain, where the model
    # gives 0, so it looks like the target curve that the parameters were
    # fitted to, not the output of the model. The tolerance is therefore high:
    # just above the current largest difference (2.97 percentage points).
    assert np.allclose(damping, damping_bench, atol=3.0, rtol=0.0)


def test_get_damping__0th_layer_of_actual_H4_x_param_from_IBTH17() -> None:
    params = np.array([0.00062111, 0, 0.60001, 1.797])
    H4_x = _H4_param_from_column(params)
    damping = H4_x.get_damping(strain_in_pct=np.geomspace(0.0001, 6, num=50))

    # Regression benchmark: values computed with this library. It catches
    # unintended changes in the calculation. (After an intended change, compute
    # these values again.)
    # fmt: off
    damping_regression_bench = [
        0.0000, 0.2678, 0.4768, 0.6531, 0.8141, 0.9716,
        1.1337, 1.3067, 1.4951, 1.7029, 1.9335, 2.1899,
        2.4750, 2.7917, 3.1425, 3.5299, 3.9560, 4.4227,
        4.9314, 5.4830, 6.0779, 6.7154, 7.3944, 8.1128,
        8.8674, 9.6543, 10.4689, 11.3056, 12.1583, 13.0207,
        13.8859, 14.7472, 15.5980, 16.4321, 17.2439, 18.0282,
        18.7808, 19.4981, 20.1775, 20.8172, 21.4159, 21.9733,
        22.4896, 22.9655, 23.4023, 23.8014, 24.1648, 24.4944,
        24.7924, 25.0610,
    ]
    # fmt: on
    assert np.allclose(damping, damping_regression_bench, atol=1e-4, rtol=0.0)

    # fmt: off
    damping_bench = [
        2.3463, 2.3679, 2.3949, 2.4286, 2.4705, 2.5227,
        2.5876, 2.6682, 2.768, 2.8913, 3.0433, 3.2299,
        3.4578, 3.7348, 4.0692, 4.4697, 4.9449, 5.5026,
        6.149, 6.8874, 7.7176, 8.6347, 9.6289, 10.686,
        11.786, 12.909, 14.032, 15.134, 16.194, 17.195,
        18.124, 18.971, 19.727, 20.389, 20.955, 21.425,
        21.801, 22.089, 22.292, 22.417, 22.471, 22.462,
        22.396, 22.282, 22.125, 21.933, 21.71, 21.463,
        21.197, 20.914,
    ]
    # fmt: on

    # This checks the overall level and shape of the damping curve. The
    # benchmark starts at about 2.3% at the smallest strain, where the model
    # gives 0, so it looks like the target curve that the parameters were
    # fitted to, not the output of the model. The tolerance is therefore high:
    # just above the current largest difference (4.24 percentage points).
    assert np.allclose(damping, damping_bench, atol=4.5, rtol=0.0)


def test_plot_curves() -> None:
    data = {
        'gamma_t': 1,
        'a': 2,
        'gamma_ref': 3,
        'beta': 4,
        's': 5,
        'Gmax': 6,
        'mu': 7,
        'Tmax': 8,
        'd': 9,
    }
    hhp = HH_Param(data)
    hhp.plot_curves()

    data_ = {'gamma_ref': 1, 'beta': 2, 's': 3, 'Gmax': 4}
    mkzp = MKZ_Param(data_)
    mkzp.plot_curves()


@pytest.mark.parametrize(
    'param',
    [
        pytest.param(
            HH_Param({
                'gamma_t': 1e-3,
                'a': 100,
                'gamma_ref': 1e-4,
                'beta': 1,
                's': 1,
                'Gmax': 6e7,
                'mu': 1,
                'Tmax': 1e5,
                'd': 1,
            }),
            id='HH',
        ),
        pytest.param(
            MKZ_Param({'gamma_ref': 5e-4, 's': 0.9, 'beta': 1.2, 'Gmax': 1}),
            id='MKZ',
        ),
    ],
)
def test_plot_curves__pass_kwargs_to_matplotlib(
        param: HH_Param | MKZ_Param,
) -> None:
    _, ax = param.plot_curves(color='red', lw=5)

    # The G/Gmax curve and the damping curve
    lines = [line for ax_ in ax for line in ax_.get_lines()]
    assert len(lines) == 2
    assert {(line.get_color(), line.get_linewidth()) for line in lines} == {
        ('red', 5)
    }


MultiLayerParamClass = type[HH_Param_Multi_Layer | MKZ_Param_Multi_Layer]


# A multi-layer parameter class, a data file, and its number of layers
@pytest.fixture(
    params=[
        pytest.param((HH_Param_Multi_Layer, 'HH_X_FKSH14.txt', 5), id='HH'),
        pytest.param((MKZ_Param_Multi_Layer, 'H4_G_IWTH04.txt', 14), id='MKZ'),
    ],
)
def multi_layer_case(
        request: pytest.FixtureRequest,
) -> tuple[MultiLayerParamClass, str, int]:
    return request.param


def test_HH_MKZ_param_multi_layer__can_initiate_object_from_file(
        multi_layer_case: tuple[MultiLayerParamClass, str, int],
) -> None:
    param_class, file_name, n_layer = multi_layer_case
    param = param_class(str(f_dir / file_name))
    assert len(param) == n_layer
    assert param.n_layer == n_layer


def test_HH_MKZ_param_multi_layer__can_initiate_object_from_2D_array(
        multi_layer_case: tuple[MultiLayerParamClass, str, int],
) -> None:
    param_class, file_name, n_layer = multi_layer_case
    param_array = np.genfromtxt(f_dir / file_name)
    param_from_array = param_class(param_array)
    assert len(param_from_array) == n_layer
    assert param_from_array.n_layer == n_layer


def test_HH_MKZ_param_multi_layer__identical_objects_from_file_or_array(
        multi_layer_case: tuple[MultiLayerParamClass, str, int],
) -> None:
    param_class, file_name, _ = multi_layer_case
    param = param_class(str(f_dir / file_name))
    param_array = np.genfromtxt(f_dir / file_name)
    param_from_array = param_class(param_array)
    assert np.allclose(
        param.serialize_to_2D_array(),
        param_from_array.serialize_to_2D_array(),
    )


def test_HH_MKZ_param_multi_layer__list_operations(
        multi_layer_case: tuple[MultiLayerParamClass, str, int],
) -> None:
    param_class, file_name, n_layer = multi_layer_case
    param = param_class(str(f_dir / file_name))
    del param[3]
    assert len(param) == n_layer - 1
    assert param.n_layer == n_layer - 1


@pytest.mark.parametrize(
    'change_layers',
    [
        # Each slice operation is applied to the multi-layer object and to a
        # plain list of its layers
        pytest.param(
            lambda layers: operator.delitem(layers, slice(1, 4)),
            id='delete_a_slice',
        ),
        pytest.param(
            lambda layers: operator.setitem(layers, slice(0, 3), []),
            id='assign_an_empty_list_to_a_slice',
        ),
        pytest.param(
            lambda layers: operator.setitem(layers, slice(0, 3), [layers[4]]),
            id='assign_a_shorter_list_to_a_slice',
        ),
        pytest.param(
            lambda layers: operator.setitem(
                layers, slice(1, 2), [layers[0], layers[2], layers[4]]
            ),
            id='assign_a_longer_list_to_a_slice',
        ),
    ],
)
def test_HH_MKZ_param_multi_layer__n_layer_after_slice_operations(
        multi_layer_case: tuple[MultiLayerParamClass, str, int],
        change_layers: Callable[[object], None],
) -> None:
    param_class, file_name, _ = multi_layer_case
    param = param_class(str(f_dir / file_name))
    expected_layers = list(param.param_list)
    change_layers(expected_layers)
    change_layers(param)

    assert param.param_list == expected_layers
    assert len(param) == len(expected_layers)
    assert param.n_layer == len(expected_layers)
    assert param[len(param) - 1] is expected_layers[-1]


@pytest.mark.parametrize(
    ('param_class', 'file_name', 'wrong_item'),
    [
        pytest.param(
            HH_Param_Multi_Layer,
            'HH_X_FKSH14.txt',
            MKZ_Param({'gamma_ref': 1, 's': 2, 'beta': 3, 'Gmax': 4}),
            id='MKZ_Param_into_HH',
        ),
        pytest.param(
            HH_Param_Multi_Layer,
            'HH_X_FKSH14.txt',
            'not a parameter',
            id='str_into_HH',
        ),
        pytest.param(
            MKZ_Param_Multi_Layer,
            'H4_G_IWTH04.txt',
            HH_Param({
                'gamma_t': 1,
                'a': 2,
                'gamma_ref': 3,
                'beta': 4,
                's': 5,
                'Gmax': 6,
                'mu': 7,
                'Tmax': 8,
                'd': 9,
            }),
            id='HH_Param_into_MKZ',
        ),
    ],
)
@pytest.mark.parametrize('use_slice', [False, True], ids=['index', 'slice'])
def test_HH_MKZ_param_multi_layer__setitem_rejects_wrong_type(
        param_class: MultiLayerParamClass,
        file_name: str,
        wrong_item: object,
        *,
        use_slice: bool,
) -> None:
    param = param_class(str(f_dir / file_name))
    layers = list(param.param_list)
    if use_slice:
        # Only the 2nd new item has a wrong type
        index, new_item = slice(0, 2), [param[0], wrong_item]
    else:
        index, new_item = 1, wrong_item

    with pytest.raises(TypeError, match='must be of type'):
        param[index] = new_item

    assert param.param_list == layers  # unchanged


def test_HH_MKZ_param_multi_layer__numpy_integer_index(
        multi_layer_case: tuple[MultiLayerParamClass, str, int],
) -> None:
    param_class, file_name, _ = multi_layer_case
    param = param_class(str(f_dir / file_name))
    assert param[np.int64(1)] is param[1]
    assert param[np.int32(-1)] is param[-1]

    with pytest.raises(TypeError, match='Indices must be integers or slices'):
        param[1.0]


def test_hh_param_multi_layer__test_contents_of_list_elements() -> None:
    HH_x = HH_Param_Multi_Layer(str(f_dir / 'HH_X_FKSH14.txt'))
    HH_x_1 = HH_x[1]
    assert isinstance(HH_x_1, HH_Param)
    assert sorted(HH_x_1.keys()) == sorted([
        'gamma_t',
        'a',
        'gamma_ref',
        'beta',
        's',
        'Gmax',
        'mu',
        'Tmax',
        'd',
    ])
    assert np.allclose(
        hh.serialize_params_to_array(HH_x_1),
        [
            0.027916,
            1.01507,
            0.0851825,
            23.468,
            0.638322,
            5.84163,
            183.507,
            29.7071,
            1,
        ],
    )


def test_mkz_param_multi_layer__test_contents_of_list_elements() -> None:
    H4_G = MKZ_Param_Multi_Layer(str(f_dir / 'H4_G_IWTH04.txt'))
    H4_G_1 = H4_G[1]
    assert isinstance(H4_G_1, MKZ_Param)
    assert sorted(H4_G_1.keys()) == sorted({
        'gamma_ref',
        'beta',
        's',
        'Gmax',
    })
    # Column 1 of the file is: gamma_ref, b (always 0), s, beta. The file has
    # no Gmax, so Gmax is 1.0.
    assert dict(H4_G_1) == pytest.approx({
        'gamma_ref': 0.00085636,
        's': 0.88832,
        'beta': 1.7492,
        'Gmax': 1.0,
    })


def _HH_G_data(changes: dict[tuple[int, int], float]) -> np.ndarray:
    # Valid HH parameters (9 rows, 5 layers), except for the given changes
    data = np.genfromtxt(f_dir / 'HH_G_FKSH14.txt')
    for (row, layer), value in changes.items():
        data[row, layer] = value

    return data


@pytest.mark.parametrize(
    ('data', 'expected_message'),
    [
        pytest.param(
            _HH_G_data({(4, 1): np.nan}),  # "s" of layer #1
            'Layer #1 (0-based): HH parameters must be finite numbers',
            id='NaN',
        ),
        pytest.param(
            _HH_G_data({(7, 3): np.inf}),  # "Tmax" of layer #3
            'Layer #3 (0-based): HH parameters must be finite numbers',
            id='infinite',
        ),
        pytest.param(
            _HH_G_data({})[:-1],
            'Layer #0 (0-based): HH parameters must have 9 values (gamma_t, '
            'a, gamma_ref, beta, s, Gmax, mu, Tmax, d), but there are 8.',
            id='too_few_rows',
        ),
    ],
)
@pytest.mark.parametrize('from_file', [True, False], ids=['file', '2D_array'])
def test_hh_param_multi_layer__invalid_parameters_raise_error(
        tmp_path: Path,
        data: np.ndarray,
        expected_message: str,
        *,
        from_file: bool,
) -> None:
    filename_or_data: str | np.ndarray = data
    if from_file:
        filename_or_data = str(tmp_path / 'HH_G_test.txt')
        np.savetxt(filename_or_data, data, delimiter='\t')

    with pytest.raises(ValueError, match=re.escape(expected_message)):
        HH_Param_Multi_Layer(filename_or_data)


def test_hh_param_multi_layer__trailing_delimiter_raises_error(
        tmp_path: Path,
) -> None:
    # A trailing tab on each line gives an extra column of NaN
    lines = (f_dir / 'HH_G_FKSH14.txt').read_text().splitlines()
    file_name = tmp_path / 'HH_G_test.txt'
    file_name.write_text(''.join(f'{line}\t\n' for line in lines))
    expected_message = (
        'Layer #5 (0-based): HH parameters must be finite numbers, but they '
        'are [nan, nan, nan, nan, nan, nan, nan, nan, nan]. Is there an empty '
        'cell or a trailing delimiter in the file?'
    )
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        HH_Param_Multi_Layer(str(file_name))


def test_hh_param_multi_layer__empty_cell_raises_error(tmp_path: Path) -> None:
    lines = (f_dir / 'HH_G_FKSH14.txt').read_text().splitlines()
    rows = [line.split('\t') for line in lines]
    rows[4][1] = ''  # "s" of layer #1
    file_name = tmp_path / 'HH_G_test.txt'
    file_name.write_text(''.join('\t'.join(row) + '\n' for row in rows))
    expected_message = (
        'Layer #1 (0-based): HH parameters must be finite numbers'
    )
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        HH_Param_Multi_Layer(str(file_name))


def test_mkz_param_multi_layer__save_txt_and_load_back(tmp_path: Path) -> None:
    params = MKZ_Param_Multi_Layer([
        {'gamma_ref': 0.0005, 's': 0.9, 'beta': 1.2, 'Gmax': 1.0},
        {'gamma_ref': 0.002, 's': 0.7, 'beta': 0.8, 'Gmax': 3.5e7},
    ])

    # Same format as the "H4_G_*.txt" and "H4_x_*.txt" files: one column per
    # layer, with the rows gamma_ref, 0, s, beta. Gmax is not saved, so the
    # Gmax of layer 1 (not 1.0) gives a warning.
    file_format = [[0.0005, 0.002], [0, 0], [0.9, 0.7], [1.2, 0.8]]
    file_name = str(tmp_path / 'H4_G_test.txt')
    with pytest.warns(UserWarning, match='has no Gmax'):
        param_2D_array = params.serialize_to_2D_array()

    with pytest.warns(UserWarning, match='has no Gmax'):
        params.save_txt(file_name)

    assert np.allclose(param_2D_array, file_format)
    assert np.allclose(np.genfromtxt(file_name), file_format)

    # Loading the file or the 2D array gives back the same parameters, except
    # that Gmax is 1.0
    params_from_file = MKZ_Param_Multi_Layer(file_name)
    params_from_array = MKZ_Param_Multi_Layer(param_2D_array)
    for j, param in enumerate(params.param_list):
        expected = {**param, 'Gmax': 1.0}
        assert dict(params_from_file[j]) == pytest.approx(expected)
        assert dict(params_from_array[j]) == pytest.approx(expected)


@pytest.mark.parametrize(
    'serialize',
    [
        pytest.param(
            lambda params, _: params.serialize_to_2D_array(),
            id='serialize_to_2D_array',
        ),
        pytest.param(
            lambda params, tmp_path: params.save_txt(
                str(tmp_path / 'H4_G_test.txt')
            ),
            id='save_txt',
        ),
    ],
)
def test_mkz_param_multi_layer__one_Gmax_warning_at_the_caller(
        tmp_path: Path,
        serialize: Callable[[MKZ_Param_Multi_Layer, Path], object],
) -> None:
    params = MKZ_Param_Multi_Layer([
        {'gamma_ref': 0.0005, 's': 0.9, 'beta': 1.2, 'Gmax': 2.0e7},
        {'gamma_ref': 0.001, 's': 0.8, 'beta': 1.0, 'Gmax': 1.0},
        {'gamma_ref': 0.002, 's': 0.7, 'beta': 0.8, 'Gmax': 3.5e7},
    ])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        serialize(params, tmp_path)

    # One warning (not one per layer), which names the layers whose Gmax is
    # dropped, and points at the line that called the method (this file)
    assert len(record) == 1
    assert issubclass(record[0].category, UserWarning)
    assert str(record[0].message).endswith(
        'Layers whose Gmax is not 1.0 (0-based): [0, 2].'
    )
    assert record[0].filename == __file__


@pytest.mark.parametrize('n_layer', [1, 3])
def test_mkz_param_multi_layer__Gmax_warning_if_every_layer_is_affected(
        n_layer: int,
) -> None:
    # For example, Gmax from a Vs profile: the warning does not list every
    # layer number
    params = MKZ_Param_Multi_Layer([
        {'gamma_ref': 0.001, 's': 0.8, 'beta': 1.0, 'Gmax': 2.0e7 + j}
        for j in range(n_layer)
    ])
    expected_end = re.escape('Gmax is not 1.0 in every layer.') + '$'
    with pytest.warns(UserWarning, match=expected_end) as record:
        params.serialize_to_2D_array()

    assert len(record) == 1


def test_mkz_param_multi_layer__save_txt_without_warning_if_Gmax_is_1(
        tmp_path: Path,
) -> None:
    # Parameters read from an H4 file have Gmax = 1.0, so nothing is lost
    params = MKZ_Param_Multi_Layer(str(f_dir / 'H4_G_IWTH04.txt'))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        params.save_txt(str(tmp_path / 'H4_G_test.txt'))


def test_HH_MKZ_param_multi_layer__one_layer_file_loads_back(
        tmp_path: Path,
        multi_layer_case: tuple[MultiLayerParamClass, str, int],
) -> None:
    param_class, file_name, _ = multi_layer_case
    param = param_class(str(f_dir / file_name))[:1]

    # A one-layer file has one column, which `np.genfromtxt()` reads as 1D
    one_layer_file = str(tmp_path / 'one_layer.txt')
    param.save_txt(one_layer_file)
    assert np.genfromtxt(one_layer_file).ndim == 1

    param_from_file = param_class(one_layer_file)
    assert param_from_file.n_layer == 1
    assert np.allclose(
        param_from_file.serialize_to_2D_array(),
        param.serialize_to_2D_array(),
    )


@pytest.mark.parametrize(
    ('data', 'expected_message'),
    [
        pytest.param(
            # The rows written by older versions: gamma_ref, s, beta, Gmax
            [[0.0005, 0.002], [0.9, 0.7], [1.2, 0.8], [1.0, 3.5e7]],
            'Layer #0 (0-based): The 2nd value ("b") of H4 parameters '
            '(gamma_ref, b, s, beta) must be 0, but it is 0.9. H4 files '
            'written by PySeismoSoil 0.7.1 or earlier',
            id='old_format',
        ),
        pytest.param(
            [[0.0005, 0.002], [0, 0.1], [0.9, 0.7], [1.2, 0.8]],
            'Layer #1 (0-based): The 2nd value ("b") of H4 parameters '
            '(gamma_ref, b, s, beta) must be 0, but it is 0.1.',
            id='one_layer_with_nonzero_b',
        ),
        pytest.param(
            [[0.0005, 0.002], [0, 0], [0.9, np.nan], [1.2, 0.8]],
            'Layer #1 (0-based): H4 parameters must be finite numbers',
            id='NaN',
        ),
        pytest.param(
            [[0.0005, 0.002], [0, 0], [0.9, 0.7]],
            'Layer #0 (0-based): H4 parameters must have 4 values (gamma_ref, '
            'b, s, beta), but there are 3.',
            id='too_few_rows',
        ),
        pytest.param(
            np.genfromtxt(f_dir / 'HH_G_FKSH14.txt'),  # HH: 9 rows
            'Layer #0 (0-based): H4 parameters must have 4 values (gamma_ref, '
            'b, s, beta), but there are 9.',
            id='HH_parameters',
        ),
    ],
)
@pytest.mark.parametrize('from_file', [True, False], ids=['file', '2D_array'])
def test_mkz_param_multi_layer__invalid_H4_parameters_raise_error(
        tmp_path: Path,
        data: list[list[float]] | np.ndarray,
        expected_message: str,
        *,
        from_file: bool,
) -> None:
    filename_or_data: str | np.ndarray = np.array(data)
    if from_file:
        filename_or_data = str(tmp_path / 'H4_G_test.txt')
        np.savetxt(filename_or_data, np.array(data), delimiter='\t')

    with pytest.raises(ValueError, match=re.escape(expected_message)):
        MKZ_Param_Multi_Layer(filename_or_data)


def test_mkz_param_multi_layer__trailing_delimiter_raises_error(
        tmp_path: Path,
) -> None:
    # A trailing tab on each line gives an extra column of NaN
    lines = (f_dir / 'H4_G_IWTH04.txt').read_text().splitlines()
    file_name = tmp_path / 'H4_G_test.txt'
    file_name.write_text(''.join(f'{line}\t\n' for line in lines))
    expected_message = (
        'Layer #14 (0-based): H4 parameters must be finite numbers, but they '
        'are [nan nan nan nan]. Is there an empty cell or a trailing '
        'delimiter in the file?'
    )
    with pytest.raises(ValueError, match=re.escape(expected_message)):
        MKZ_Param_Multi_Layer(str(file_name))


def test_mkz_param_multi_layer__b_close_to_0_is_accepted() -> None:
    data = np.genfromtxt(f_dir / 'H4_G_IWTH04.txt')
    data[1, :] = 1e-12  # for example, round-off errors
    params = MKZ_Param_Multi_Layer(data)
    assert params.n_layer == data.shape[1]


@pytest.mark.parametrize(
    ('param_class', 'file_name', 'curves_index', 'param_from_column'),
    [
        # `construct_curves()` returns the G/Gmax curves (index 0) and the
        # damping curves (index 1). Check the G/Gmax curves for the G
        # parameters, and the damping curves for the x parameters.
        pytest.param(
            HH_Param_Multi_Layer,
            'HH_G_FKSH14.txt',
            0,
            _HH_param_from_column,
            id='from_HH_G_parameters',
        ),
        pytest.param(
            HH_Param_Multi_Layer,
            'HH_X_FKSH14.txt',
            1,
            _HH_param_from_column,
            id='from_HH_x_parameters',
        ),
        pytest.param(
            MKZ_Param_Multi_Layer,
            'H4_G_IWTH04.txt',
            0,
            _H4_param_from_column,
            id='from_H4_G_parameters',
        ),
        pytest.param(
            MKZ_Param_Multi_Layer,
            'H4_x_IWTH04.txt',
            1,
            _H4_param_from_column,
            id='from_H4_x_parameters',
        ),
    ],
)
def test_construct_curves(
        param_class: type[HH_Param_Multi_Layer | MKZ_Param_Multi_Layer],
        file_name: str,
        curves_index: int,
        param_from_column: Callable[[np.ndarray], HH_Param | MKZ_Param],
) -> None:
    param = param_class(str(f_dir / file_name))
    curves_object = param.construct_curves()[curves_index]
    curves = curves_object.get_curve_matrix()
    assert curves_object.n_layer == param.n_layer
    assert curves.shape[1] == param.n_layer * 4

    # The curve of a layer should be the same as the curve of the parameters
    # in that layer's column of the file
    layer = 1
    param_of_layer = param_from_column(
        np.genfromtxt(f_dir / file_name)[:, layer]
    )
    curve = curves_object[layer]
    get_values = [param_of_layer.get_GGmax, param_of_layer.get_damping]
    expected = get_values[curves_index](strain_in_pct=curve.strain)
    assert np.allclose(curve.values, expected)


@pytest.mark.parametrize(
    ('param_class', 'data', 'benchmark'),
    [
        pytest.param(
            HH_Param,
            {
                'gamma_t': 1,
                'a': 2,
                'gamma_ref': 3,
                'beta': 4,
                's': 5,
                'Gmax': 6,
                'mu': 7,
                'Tmax': 8,
                'd': 9,
            },
            [1, 2, 3, 4, 5, 6, 7, 8, 9],
            id='from_HH_x_parameters',
        ),
        pytest.param(
            MKZ_Param,
            {'gamma_ref': 5, 's': 6, 'beta': 7, 'Gmax': 8},
            [5, 6, 7, 8],
            id='from_H4_x_parameters',
        ),
    ],
)
def test_param_serialize(
        param_class: type[HH_Param | MKZ_Param],
        data: dict[str, float],
        benchmark: list[float],
) -> None:
    param = param_class(data)
    param_array = param.serialize()
    assert np.allclose(param_array, benchmark)


@pytest.mark.parametrize(
    ('param_class', 'file_name'),
    [
        pytest.param(
            HH_Param_Multi_Layer, 'HH_X_FKSH14.txt', id='from_HH_x_parameters'
        ),
        pytest.param(
            MKZ_Param_Multi_Layer, 'H4_G_IWTH04.txt', id='from_H4_G_parameters'
        ),
    ],
)
def test_serialize_to_2D_array(
        param_class: type[HH_Param_Multi_Layer | MKZ_Param_Multi_Layer],
        file_name: str,
) -> None:
    param = param_class(str(f_dir / file_name))
    param_2D_array = param.serialize_to_2D_array()
    param_2D_array_bench = np.genfromtxt(f_dir / file_name)
    assert np.allclose(param_2D_array, param_2D_array_bench)
