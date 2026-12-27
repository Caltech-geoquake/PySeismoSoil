from pathlib import Path

import numpy as np
import pytest

from PySeismoSoil.class_curves import Multiple_GGmax_Curves
from PySeismoSoil.class_hh_calibration import HH_Calibration
from PySeismoSoil.class_parameters import HH_Param_Multi_Layer
from PySeismoSoil.class_Vs_profile import Vs_Profile

f_dir = Path(__file__).resolve().parent / 'files'


def test_init__success_without_curve() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    HH_Calibration(vs_profile)


def test_init__wrong_vs_profile_type() -> None:
    with pytest.raises(TypeError, match='must be of type Vs_Profile'):
        HH_Calibration(np.array([1, 2, 3, 4, 5]))


def test_init__success_with_vs_profile_and_curve() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    curves = Multiple_GGmax_Curves(str(f_dir / 'curve_FKSH14.txt'))
    HH_Calibration(vs_profile, GGmax_curves=curves)


def test_init__incorrect_curves_type() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    msg = (
        'If `GGmax_curves` is not `None`, it must be of type'
        ' Multiple_GGmax_Curves'
    )
    with pytest.raises(TypeError, match=msg):
        HH_Calibration(vs_profile, GGmax_curves=np.array([1, 2, 3]))


def test_init__incorrect_length_of_curves() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    curves = Multiple_GGmax_Curves(str(f_dir / 'curve_FKSH14.txt'))
    del curves[-1]  # remove the last layer
    msg = (
        'The number of layers implied in `GGmax_curves` and `vs_profile`'
        ' must be the same.'
    )
    with pytest.raises(ValueError, match=msg):
        HH_Calibration(vs_profile, GGmax_curves=curves)


@pytest.mark.parametrize(
    ('Tmax', 'exception', 'match'),
    [
        pytest.param(
            [1, 2, 3, 4, 5],
            TypeError,
            '`Tmax_profile` must be a 1D numpy array.',
            id='incorrect_Tmax_type',
        ),
        pytest.param(
            np.array([1, 2, 3]),
            ValueError,
            'The length of `Tmax_profile` needs to equal',
            id='incorrect_Tmax_length',
        ),
    ],
)
def test_init__incorrect_Tmax(
        Tmax: list[float] | np.ndarray, exception: type[Exception], match: str
) -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    curves = Multiple_GGmax_Curves(str(f_dir / 'curve_FKSH14.txt'))
    with pytest.raises(exception, match=match):
        HH_Calibration(vs_profile, GGmax_curves=curves, Tmax_profile=Tmax)


def test_init__success_with_curves_and_Tmax() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    curves = Multiple_GGmax_Curves(str(f_dir / 'curve_FKSH14.txt'))
    Tmax = np.array([1, 2, 3, 4, 5])
    hh_c = HH_Calibration(vs_profile, GGmax_curves=curves, Tmax_profile=Tmax)
    assert isinstance(hh_c.vs_profile, Vs_Profile)
    assert isinstance(hh_c.GGmax_curves, Multiple_GGmax_Curves)
    assert isinstance(hh_c.Tmax_profile, np.ndarray)


def test_fit__case_1_with_only_Vs_profile() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    hh_c = HH_Calibration(vs_profile)
    HH_G_param = hh_c.fit(verbose=False)
    HH_G_param_benchmark = HH_Param_Multi_Layer(str(f_dir / 'HH_G_FKSH14.txt'))
    assert np.allclose(
        HH_G_param.serialize_to_2D_array(),
        HH_G_param_benchmark.serialize_to_2D_array(),
        rtol=1e-5,
        atol=0.0,
    )


def test_fit__case_2_with_both_Vs_profile_and_GGmax_curves() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    curves = Multiple_GGmax_Curves(str(f_dir / 'curve_FKSH14.txt'))
    hh_c = HH_Calibration(vs_profile, GGmax_curves=curves)
    HH_G_param = hh_c.fit(verbose=False)
    HH_G_benchmark_data = np.array(
        [
            [
                3.0000000e-04,
                1.0000000e-04,
                1.0000000e-04,
                1.0000000e-05,
                1.0000000e-04,
            ],
            [
                1.0000000e02,
                1.0000000e02,
                1.0000000e02,
                1.0000000e02,
                1.0000000e02,
            ],
            [
                2.8507234e-04,
                5.1624545e-04,
                9.4453471e-04,
                1.2979909e-03,
                1.4497853e-03,
            ],
            [
                1.7522706e00,
                1.7145687e00,
                1.6405793e00,
                1.5863492e00,
                1.5645630e00,
            ],
            [
                9.1900098e-01,
                9.1900268e-01,
                9.1899964e-01,
                9.1900711e-01,
                9.1899869e-01,
            ],
            [
                2.1110400e07,
                6.8590000e07,
                1.4896000e08,
                2.2544125e09,
                3.2839763e09,
            ],
            [
                2.3335679e-01,
                1.9914917e-01,
                2.5378449e-01,
                4.1906791e-02,
                6.5981061e-02,
            ],
            [
                2.6500966e04,
                6.4856617e04,
                1.4880507e05,
                8.0485491e05,
                1.1078508e06,
            ],
            [
                9.3773869e-01,
                8.5090452e-01,
                8.6175879e-01,
                1.0300000e00,
                6.8809045e-01,
            ],
        ],
    )
    HH_G_param_benchmark = HH_Param_Multi_Layer(HH_G_benchmark_data)
    assert np.allclose(
        HH_G_param.serialize_to_2D_array(),
        HH_G_param_benchmark.serialize_to_2D_array(),
        rtol=1e-2,
        atol=0.0,
    )


@pytest.mark.parametrize('use_curves', [False, True])
def test_fit__one_layer_without_half_space(*, use_curves: bool) -> None:
    layer = [10.0, 200.0, 0.02, 1800.0, 1.0]
    half_space = [0.0, 1000.0, 0.01, 2200.0, 0.0]
    curves = None
    if use_curves:
        curves = Multiple_GGmax_Curves(str(f_dir / 'curve_FKSH14.txt'))
        del curves[1:]  # only keep the curve of the first layer

    param, param_with_half_space = [
        HH_Calibration(Vs_Profile(np.array(rows)), GGmax_curves=curves).fit(
            verbose=False
        )
        for rows in ([layer], [layer, half_space])
    ]
    assert param.n_layer == 1
    assert np.allclose(
        param.serialize_to_2D_array(),
        param_with_half_space.serialize_to_2D_array(),
        rtol=1e-6,
        atol=0.0,
    )


@pytest.mark.parametrize('use_curves', [False, True])
def test_fit__several_layers_without_half_space(*, use_curves: bool) -> None:
    layers = [
        [5.0, 200.0, 0.02, 1800.0, 1.0],
        [10.0, 300.0, 0.02, 1900.0, 2.0],
        [15.0, 400.0, 0.01, 2000.0, 3.0],
    ]
    half_space = [0.0, 1000.0, 0.01, 2200.0, 0.0]
    curves = None
    if use_curves:
        curves = Multiple_GGmax_Curves(str(f_dir / 'curve_FKSH14.txt'))
        del curves[3:]  # only keep the curves of the three layers

    # The last layer used to be taken as the half space (and left out)
    param, param_with_half_space = [
        HH_Calibration(Vs_Profile(np.array(rows)), GGmax_curves=curves).fit(
            verbose=False
        )
        for rows in (layers, [*layers, half_space])
    ]
    assert param.n_layer == 3
    assert np.allclose(
        param.serialize_to_2D_array(),
        param_with_half_space.serialize_to_2D_array(),
        rtol=1e-6,
        atol=0.0,
    )


def test_fit__several_layers_without_half_space__with_Tmax() -> None:
    # `HH_Calibration()` used to need 3 values, and `fit()` only 2
    vs_profile = Vs_Profile(np.array([[5.0, 200.0], [10, 300], [15, 400]]))
    hh_c = HH_Calibration(vs_profile, Tmax_profile=np.array([3e4, 6e4, 9e4]))
    param = hh_c.fit(verbose=False)
    assert [p['Tmax'] for p in param.param_list] == pytest.approx([
        3e4,
        6e4,
        9e4,
    ])


def test_fit__one_layer_without_half_space__with_Tmax() -> None:
    vs_profile = Vs_Profile(np.array([[10.0, 200.0]]))
    hh_c = HH_Calibration(vs_profile, Tmax_profile=np.array([5e4]))
    param = hh_c.fit(verbose=False)
    assert param.param_list[0]['Tmax'] == pytest.approx(5e4)


def test_fit__only_a_half_space() -> None:
    hh_c = HH_Calibration(Vs_Profile(np.array([[0.0, 760.0]])))
    with pytest.raises(ValueError, match='is only a half space'):
        hh_c.fit(verbose=False)
