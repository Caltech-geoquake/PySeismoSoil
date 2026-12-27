from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from PySeismoSoil.class_damping_calibration import Damping_Calibration
from PySeismoSoil.class_parameters import (
    HH_Param_Multi_Layer,
    MKZ_Param_Multi_Layer,
)
from PySeismoSoil.class_Vs_profile import Vs_Profile

f_dir = Path(__file__).resolve().parent / 'files'


def test_init__case_1_incorrect_input_type() -> None:
    vs_profile_array = np.genfromtxt(f_dir / 'profile_FKSH14.txt')
    with pytest.raises(TypeError, match='must be of type Vs_Profile'):
        Damping_Calibration(vs_profile_array)


def test_init__case_2_correct_input_type() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    Damping_Calibration(vs_profile)


def test_get_damping_curves__check_n_layers_correct() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    d_cal = Damping_Calibration(vs_profile)
    strain_in_pct = np.logspace(-2, 1, num=23)
    mdc = d_cal.get_damping_curves(
        strain_in_pct=strain_in_pct,
        use_Darendeli_Dmin=True,
        show_fig=True,
    )
    assert mdc.n_layer == vs_profile.n_layer


def test_get_damping_curves__check_two_things() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    d_cal = Damping_Calibration(vs_profile)
    strain_in_pct = np.logspace(-2, 1, num=23)
    mdc = d_cal.get_damping_curves(
        strain_in_pct=strain_in_pct,
        use_Darendeli_Dmin=True,
        show_fig=True,
    )

    # Check two things:
    #  (1) The unit of strains are correct (i.e., %), and no interpolation
    #      happened
    #  (2) The unit of the damping ratios are correct (i.e., %)
    curve_matrix = mdc.get_curve_matrix()
    for i in range(mdc.n_layer):
        gamma = curve_matrix[:, i * 4 + 2]
        xi = curve_matrix[:, i * 4 + 3]
        assert np.allclose(gamma, strain_in_pct, atol=1e-5, rtol=0.0)

        # last element of each damping curve
        assert xi[-1] >= 1.0


def test_get_damping_curves__check_use_Darendeli_Dmin_correct() -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    d_cal = Damping_Calibration(vs_profile)
    strain_in_pct = np.logspace(-2, 1, num=23)
    mdc = d_cal.get_damping_curves(
        strain_in_pct=strain_in_pct,
        use_Darendeli_Dmin=True,
        show_fig=True,
    )
    curve_matrix = mdc.get_curve_matrix()

    # Check `use_Darendeli_Dmin` operates as expected:
    mdc_ = d_cal.get_damping_curves(
        strain_in_pct=strain_in_pct,
        use_Darendeli_Dmin=False,
        show_fig=True,
    )
    curve_matrix_ = mdc_.get_curve_matrix()
    for i in range(mdc_.n_layer):
        # damping with Darendeli's D_min
        xi = curve_matrix[:, i * 4 + 3]

        # damping specified in `vs_profile`
        xi_ = curve_matrix_[:, i * 4 + 3]
        assert np.allclose(
            xi_[0], vs_profile.vs_profile[i, 2] * 100, atol=1e-5, rtol=0.0
        )
        assert np.allclose(xi_ - xi_[0], xi - xi[0])


@pytest.mark.parametrize('use_Darendeli_Dmin', [False, True])
@pytest.mark.parametrize(
    ('layers', 'half_space'),
    [
        pytest.param(
            [[10.0, 200.0]], [0.0, 1000.0], id='one_layer__two_columns'
        ),
        pytest.param(
            [[10.0, 200.0, 0.02, 1800.0, 1.0]],
            [0.0, 1000.0, 0.01, 2200.0, 0.0],
            id='one_layer__five_columns',
        ),
        pytest.param(
            [[5.0, 200.0], [10.0, 300.0], [15.0, 400.0]],
            [0.0, 1000.0],
            id='three_layers__two_columns',
        ),
        pytest.param(
            [
                [5.0, 200.0, 0.02, 1800.0, 1.0],
                [10.0, 300.0, 0.02, 1900.0, 2.0],
                [15.0, 400.0, 0.01, 2000.0, 3.0],
            ],
            [0.0, 1000.0, 0.01, 2200.0, 0.0],
            id='three_layers__five_columns',
        ),
    ],
)
def test_get_damping_curves__without_half_space(
        layers: list[list[float]],
        half_space: list[float],
        *,
        use_Darendeli_Dmin: bool,
) -> None:
    # The stress in a layer doesn't depend on what is below it, so the half
    # space must not change the damping curves
    mdc, mdc_with_half_space = [
        Damping_Calibration(Vs_Profile(np.array(rows))).get_damping_curves(
            use_Darendeli_Dmin=use_Darendeli_Dmin
        )
        for rows in (layers, [*layers, half_space])
    ]
    assert mdc.n_layer == len(layers)
    assert np.allclose(
        mdc.get_curve_matrix(),
        mdc_with_half_space.get_curve_matrix(),
        rtol=1e-10,
        atol=0.0,
    )


def test_get_damping_curves__only_a_half_space() -> None:
    d_cal = Damping_Calibration(Vs_Profile(np.array([[0.0, 760.0]])))
    with pytest.raises(ValueError, match='is only a half space'):
        d_cal.get_damping_curves()


@pytest.mark.parametrize(
    ('get_param', 'expected_class', 'expected_keys'),
    [
        pytest.param(
            Damping_Calibration.get_HH_x_param,
            HH_Param_Multi_Layer,
            {
                'gamma_t',
                'a',
                'gamma_ref',
                'beta',
                's',
                'Gmax',
                'mu',
                'Tmax',
                'd',
            },
            id='HH_x',
        ),
        pytest.param(
            Damping_Calibration.get_H4_x_param,
            MKZ_Param_Multi_Layer,
            {'gamma_ref', 's', 'beta', 'Gmax'},
            id='H4_x',
        ),
    ],
)
def test_get_HH_x_or_H4_x_param(
        get_param: Callable[..., HH_Param_Multi_Layer | MKZ_Param_Multi_Layer],
        expected_class: type[HH_Param_Multi_Layer | MKZ_Param_Multi_Layer],
        expected_keys: set[str],
) -> None:
    vs_profile = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    d_cal = Damping_Calibration(vs_profile)
    param = get_param(
        d_cal,
        pop_size=1,
        n_gen=1,
        save_txt=False,
        use_scipy=True,
        show_fig=True,
    )
    assert isinstance(param, expected_class)
    assert param.n_layer == vs_profile.n_layer
    for layer_param in param.param_list:
        assert set(layer_param.keys()) == expected_keys
