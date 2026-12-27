from pathlib import Path

import numpy as np
import pytest

import PySeismoSoil.helper_hh_calibration as hhc

f_dir = Path(__file__).resolve().parent / 'files'


def test_calc_rho() -> None:
    h = np.array([2, 3, 4, 5])
    Vs = np.array([200, 300, 400, 500])
    rho = hhc._calc_rho(h, Vs)
    expected_rho = np.array([2.0691, 2.0699, 2.1127, 2.1533]) * 1000
    assert np.allclose(rho, expected_rho, rtol=0.001, atol=0.0)


def test_calc_Gmax() -> None:
    rho = np.array([1600, 1700, 1800])
    Vs = np.array([200, 300, 400])
    assert np.allclose(
        hhc._calc_Gmax(Vs, rho),
        [6.4e7, 1.53e8, 2.88e8],
        rtol=1e-2,
        atol=0.0,
    )


def test_calc_vertical_stress() -> None:
    h = np.array([80, 90, 100])
    rho = np.array([1600, 1700, 1800])
    sigma = hhc._calc_vertical_stress(h, rho)
    sigma_ = [627840, 2006145, 3639510]  # from MATLAB
    assert np.allclose(sigma, sigma_, rtol=1e-3, atol=0.0)


def test_calc_vertical_stress__zero_last_thickness() -> None:
    # A 0 m last layer (half space) is counted as 1 m thick, without changing
    # the caller's array
    h = np.array([5.0, 0.0])
    rho = np.array([1800.0, 2000.0])
    sigma = hhc._calc_vertical_stress(h, rho)
    assert np.allclose(sigma, [44145.0, 98100.0], rtol=1e-12, atol=0.0)
    assert np.array_equal(h, [5.0, 0.0])


def test_calc_vertical_stress__empty_array() -> None:
    with pytest.raises(ValueError, match='`h` should have at least one layer'):
        hhc._calc_vertical_stress(np.array([]), np.array([]))


def test_calc_vertical_stress__density_unit_warning(
        capsys: pytest.CaptureFixture[str],
) -> None:
    h = np.array([80.0, 90.0])
    rho = np.array([1.6, 1.7])  # g/cm^3 instead of kg/m^3
    hhc._calc_vertical_stress(h, rho)
    assert 'Warning in _calc_vertical_stress():' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('kwargs', 'OCR_bench'),
    [
        pytest.param(
            {}, [4.26254237, 5.80208548, 7.08490535], id='no_upper_limit'
        ),
        pytest.param(
            {'OCR_upper_limit': 6.0},
            [4.26254237, 5.80208548, 6.0],
            id='with_an_upper_limit_of_6',
        ),
    ],
)
def test_calc_OCR(kwargs: dict[str, float], OCR_bench: list[float]) -> None:
    Vs = np.array([200, 300, 400])
    rho = np.array([1600, 1700, 1800])
    sigma_v0 = np.array([6e4, 8e4, 1e5])
    OCR = hhc._calc_OCR(Vs, rho, sigma_v0, **kwargs)
    assert np.allclose(OCR, OCR_bench)


@pytest.mark.parametrize(
    ('phi', 'K0_bench'),
    [
        pytest.param(
            30, [0.5, 0.707, 0.866, 1.0, 1.118], id='phi_is_a_scalar'
        ),
        pytest.param(
            np.array([30, 40, 50, 60, 70]),
            [0.5, 0.5577, 0.54279, 0.44506, 0.2736],
            id='phi_is_a_vector',
        ),
    ],
)
def test_calc_K0(phi: float | np.ndarray, K0_bench: list[float]) -> None:
    OCR = np.array([1, 2, 3, 4, 5])
    K0 = hhc._calc_K0(OCR, phi=phi)
    assert K0.shape == (5,)  # `np.allclose()` also accepts, e.g., (1, 5)
    assert np.allclose(K0, K0_bench, atol=1e-3, rtol=0.0)


def test_calc_PI() -> None:
    Vs = np.array([100, 300, 500])
    PI = hhc._calc_PI(Vs)
    assert np.allclose(PI, [10, 5, 0])


def test_calc_shear_strength() -> None:
    Vs = np.array([300, 600, 900])
    OCR = np.array([8, 6, 4])
    sigma_v0 = np.array([6e4, 8e4, 1e5])
    K0 = 0.4
    phi = 35.0
    Tmax = hhc._calc_shear_strength(Vs, OCR, sigma_v0, K0=K0, phi=phi)
    Tmax_bench = [106405.11792473, 112706.83771548, 44359.02160861]
    assert np.allclose(Tmax, Tmax_bench, rtol=1e-3, atol=0.0)


def test_calc_mean_confining_stress() -> None:
    sigma_v0 = np.array([1e6, 1.5e6, 2.2e6])
    K0 = np.array([0.4, 0.55, 0.7])
    sigma_m0 = hhc._calc_mean_confining_stress(sigma_v0, K0)
    assert np.allclose(sigma_m0, [0.6e6, 1.05e6, 1.76e6])


def test_produce_Darendeli_curves__normal_case() -> None:
    # Case #1: normal case
    strain = np.array([0.001, 0.01])
    sigma_v0 = np.array([3000, 6000, 9000])
    PI = np.array([10, 10, 10])
    K0 = np.array([0.4, 0.4, 0.4])
    OCR = np.array([2, 2, 2])
    GGmax, D, gamma_ref = hhc.produce_Darendeli_curves(
        sigma_v0,
        PI=PI,
        OCR=OCR,
        K0=K0,
        strain_in_pct=strain * 100,
    )

    GGmax_bench = np.array(
        [
            [0.1223930, 0.1482878, 0.165438],  # from MATLAB
            [0.0165279, 0.0205492, 0.023331],
        ],
    )
    assert np.allclose(GGmax, GGmax_bench, atol=1e-5, rtol=0.0)

    D_bench = np.array([
        [0.2041934, 0.1906769, 0.1827475],
        [0.2305960, 0.2260726, 0.2236005],
    ])
    assert np.allclose(D, D_bench, atol=1e-5, rtol=0.0)

    gamma_ref_bench = np.array([0.1172329, 0.1492445, 0.1718822]) * 1e-3
    assert np.allclose(gamma_ref, gamma_ref_bench, atol=1e-5, rtol=0.0)


def test_produce_Darendeli_curves__an_input_has_incorrect_length() -> None:
    # Case #2: one of the inputs has incorrect length
    strain = np.array([0.001, 0.01])
    sigma_v0 = np.array([3000, 6000, 9000])
    PI = np.array([10, 10, 10])
    K0 = np.array([0.4, 0.4, 0.4])
    OCR = np.array([2, 2, 2])
    with pytest.raises(ValueError, match='`PI` must have length 3, but not 6'):
        hhc.produce_Darendeli_curves(
            sigma_v0,
            PI=np.append(PI, PI),
            OCR=OCR,
            K0=K0,
            strain_in_pct=strain * 100,
        )


def test_produce_Darendeli_curves__default_strain() -> None:
    sigma_v0 = np.array([3000.0, 6000.0, 9000.0])
    GGmax, D, gamma_ref = hhc.produce_Darendeli_curves(sigma_v0)
    GGmax_, D_, gamma_ref_ = hhc.produce_Darendeli_curves(
        sigma_v0,
        strain_in_pct=np.geomspace(1e-4, 10, 400),
    )
    assert GGmax.shape == (400, 3)
    assert np.array_equal(GGmax, GGmax_)
    assert np.array_equal(D, D_)
    assert np.array_equal(gamma_ref, gamma_ref_)


# Comparing results with MATLAB for different test cases
@pytest.mark.parametrize(
    ('x_ref', 'Gmax', 'Tmax', 'mu', 'param_bench'),
    [
        pytest.param(
            0.000924894,
            5711500000.0,
            1111840.0,
            1.0,
            [100.0, 0.000104122, 0.944975],  # results by MATLAB
            id='case_1',
        ),
        pytest.param(
            0.000423305,
            238271000.0,
            120482.0,
            0.0605238,
            [100.0, 0.000101161, 0.702563],
            id='case_2',
        ),
        pytest.param(
            0.000600213,
            1112580000.0,
            450959.0,
            0.045854,
            [100.0, 5.06128e-05, 0.686577],
            id='case_3',
        ),
        pytest.param(
            0.000898872,
            5932650000.0,
            1031310.0,
            1.0,
            [100.0, 0.000101161, 0.934121],
            id='case_4',
        ),
    ],
)
def test_optimization_kernel(
        x_ref: float,
        Gmax: float,
        Tmax: float,
        mu: float,
        param_bench: list[float],
) -> None:
    x = np.geomspace(1e-6, 0.1, num=400)  # unit: 1
    beta = 1.0
    s = 0.919
    a, x_t, d = hhc._optimization_kernel(x, x_ref, beta, s, Gmax, Tmax, mu)
    assert np.allclose([a, x_t, d], param_bench)


def test_hh_param_from_profile() -> None:
    vs_profile = np.genfromtxt(f_dir / 'profile_FKSH14.txt')
    HH_G_param = hhc.hh_param_from_profile(
        vs_profile,
        show_fig=False,
        verbose=False,
    )

    # calculated by MATLAB
    HH_G_benchmark = np.genfromtxt(f_dir / 'HH_G_FKSH14.txt')

    # use low tolerance because the whole process is highly reproducible
    assert np.allclose(HH_G_param, HH_G_benchmark, rtol=1e-5, atol=0.0)


# The density, the stress, and the strength of a layer don't depend on what is
# below it, so the half space must not change the HH parameters
@pytest.mark.parametrize(
    'Vs',
    [
        pytest.param([150.0], id='one_layer__Vs_150'),
        pytest.param([300.0], id='one_layer__Vs_300'),
        pytest.param([600.0], id='one_layer__Vs_600'),
        pytest.param([900.0], id='one_layer__Vs_900'),
        pytest.param([150.0, 600.0], id='two_layers'),
        pytest.param([150.0, 300.0, 900.0], id='three_layers'),
    ],
)
def test_hh_param_from_profile__without_half_space(Vs: list[float]) -> None:
    layers = [[10.0, Vs_] for Vs_ in Vs]
    param = hhc.hh_param_from_profile(np.array(layers), verbose=False)
    param_with_half_space = hhc.hh_param_from_profile(
        np.array([*layers, [0.0, 1000.0]]), verbose=False
    )
    assert param.shape == (9, len(Vs))
    assert np.allclose(param, param_with_half_space, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize(
    ('layers', 'half_space'),
    [
        pytest.param(
            [[10.0, 200.0]], [0.0, 1000.0], id='one_layer__two_columns'
        ),
        pytest.param(
            [[10.0, 200.0, 0.02, 1800.0, 2.0]],
            [0.0, 1000.0, 0.01, 2200.0, 0.0],
            id='one_layer__five_columns',
        ),
        pytest.param(
            [[10.0, 200.0], [5.0, 300.0]],
            [0.0, 1000.0],
            id='two_layers__two_columns',
        ),
        pytest.param(
            [[10.0, 200.0, 0.02, 1800.0, 2.0], [5.0, 300.0, 0.02, 1900.0, 1]],
            [0.0, 1000.0, 0.01, 2200.0, 0.0],
            id='two_layers__five_columns',
        ),
    ],
)
def test_hh_param_from_curves__without_half_space(
        layers: list[list[float]], half_space: list[float]
) -> None:
    curves = np.genfromtxt(f_dir / 'curve_FKSH14.txt')
    param = hhc.hh_param_from_curves(np.array(layers), curves, verbose=False)
    param_with_half_space = hhc.hh_param_from_curves(
        np.array([*layers, half_space]), curves, verbose=False
    )
    assert param.shape == (9, len(layers))
    assert np.allclose(param, param_with_half_space, rtol=1e-6, atol=0.0)


def test_hh_param_from_curves__one_layer_hand_calculated_case() -> None:
    curves = np.genfromtxt(f_dir / 'curve_FKSH14.txt')
    vs_profile = np.array([[10.0, 200.0, 0.02, 1800.0, 1.0]])
    param = hhc.hh_param_from_curves(vs_profile, curves, verbose=False)

    Gmax = 1800.0 * 200.0**2
    sigma_v0 = 1800.0 * 9.81 * 5.0  # at the middle of the layer
    OCR = 106.0 * 200.0**1.47 / sigma_v0
    Tmax = 1.2 * 0.28 * OCR**0.8 * sigma_v0
    assert np.allclose(param[[5, 7], 0], [Gmax, Tmax], rtol=1e-10, atol=0.0)


@pytest.mark.parametrize(
    'vs_profile',
    [
        pytest.param([[10.0, 200.0, 0.02, 1800.0, 0.0]], id='one_layer'),
        pytest.param(
            [[10.0, 200.0, 0.02, 1800.0, 1], [5.0, 760.0, 0.01, 2200.0, 0.0]],
            id='last_of_two_layers',
        ),
    ],
)
def test_hh_param_from_curves__soil_layer_with_material_number_0(
        vs_profile: list[list[float]],
) -> None:
    curves = np.genfromtxt(f_dir / 'curve_FKSH14.txt')
    with pytest.raises(ValueError, match='material number of a soil layer'):
        hhc.hh_param_from_curves(np.array(vs_profile), curves, verbose=False)


@pytest.mark.parametrize(
    'vs_profile',
    [
        pytest.param([[10.0, 200.0], [5.0, 300.0]], id='without_half_space'),
        pytest.param(
            [[10.0, 200.0], [5.0, 300.0], [0.0, 760.0]], id='with_half_space'
        ),
        pytest.param(
            [[10.0, 200.0, 0.02, 1800.0, 2.0], [0.0, 760.0, 0.01, 2200.0, 0]],
            id='large_material_number',
        ),
    ],
)
def test_hh_param_from_curves__not_enough_curves(
        vs_profile: list[list[float]],
) -> None:
    curves = np.genfromtxt(f_dir / 'curve_FKSH14.txt')
    curves_of_one_layer = curves[:, :4]
    with pytest.raises(ValueError, match=r'`curves` has 1 set.* need 2'):
        hhc.hh_param_from_curves(
            np.array(vs_profile), curves_of_one_layer, verbose=False
        )


def test_hh_param__only_a_half_space() -> None:
    curves = np.genfromtxt(f_dir / 'curve_FKSH14.txt')
    half_space = np.array([[0.0, 760.0]])
    with pytest.raises(ValueError, match='is only a half space'):
        hhc.hh_param_from_profile(half_space, verbose=False)

    with pytest.raises(ValueError, match='is only a half space'):
        hhc.hh_param_from_curves(half_space, curves, verbose=False)


def test_hh_param_from_curves__case_1() -> None:
    # Case 1: Fit G/Gmax curves generated using Darendeli (2001)
    vs_profile = np.genfromtxt(f_dir / 'profile_FKSH14.txt')
    curves = np.genfromtxt(f_dir / 'curve_FKSH14.txt')
    HH_G_param = hhc.hh_param_from_curves(
        vs_profile,
        curves,
        show_fig=False,
        verbose=False,
    )
    HH_G_benchmark = np.array(
        [
            [
                3.000000e-04,
                1.000000e-04,
                1.000000e-04,
                1.000000e-05,
                1.000000e-04,
            ],
            [
                1.000000e02,
                1.000000e02,
                1.000000e02,
                1.000000e02,
                1.000000e02,
            ],
            [
                2.850723e-04,
                5.162455e-04,
                9.445347e-04,
                1.297991e-03,
                1.449785e-03,
            ],
            [
                1.752271e00,
                1.714569e00,
                1.640579e00,
                1.586349e00,
                1.564563e00,
            ],
            [
                9.190010e-01,
                9.190027e-01,
                9.189996e-01,
                9.190071e-01,
                9.189987e-01,
            ],
            [
                2.111040e07,
                6.859000e07,
                1.489600e08,
                2.254412e09,
                3.283976e09,
            ],
            [
                2.333568e-01,
                1.991492e-01,
                2.537845e-01,
                4.190679e-02,
                6.598106e-02,
            ],
            [
                2.650097e04,
                6.485662e04,
                1.488051e05,
                8.048549e05,
                1.107851e06,
            ],
            [
                9.377387e-01,
                8.509045e-01,
                8.617588e-01,
                1.030000e00,
                6.880905e-01,
            ],
        ],
    )

    # use higher tolerance because MKZ curve fitting has room for small
    # errors
    assert np.allclose(HH_G_param, HH_G_benchmark, rtol=1e-2, atol=0.0)


def test_hh_param_from_curves__case_2() -> None:
    # Case 2: Fit manually specified ("real-world") G/Gmax curves
    #         (Unable to benchmark because MKZ curve fitting can produce
    #          different parameters with similar curve-fitting error.)
    #         The user needs to do a visual inspection.
    vs_profile = np.genfromtxt(f_dir / 'profile_P001.txt')
    curves = np.genfromtxt(f_dir / 'curve_P001.txt')
    hhc.hh_param_from_curves(
        vs_profile,
        curves,
        show_fig=True,
        verbose=False,
    )
