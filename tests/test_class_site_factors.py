import itertools
from pathlib import Path

import numpy as np
import pytest

from PySeismoSoil.class_frequency_spectrum import Frequency_Spectrum as FS
from PySeismoSoil.class_site_factors import Site_Factors as SF


def test_range_check() -> None:
    assert SF._range_check(174, 10, 0.6) == ['Vs30 out of range']
    assert SF._range_check(951, 10, 0.6) == ['Vs30 out of range']
    assert SF._range_check(300, 7, 0.6) == ['z1 out of range']
    assert SF._range_check(300, 901, 0.6) == ['z1 out of range']
    assert SF._range_check(300, 600, 0.0009) == ['PGA out of range']
    assert SF._range_check(300, 600, 1.501) == ['PGA out of range']
    assert SF._range_check(300, 900, 0.5) == []
    assert SF._range_check(400, 900, 0.5) == []
    assert SF._range_check(450, 750, 0.5) == []
    assert SF._range_check(450, 900, 0.5) == []
    assert SF._range_check(450, 600, 0.5) == []
    assert SF._range_check(451, 600, 0.5) == []
    assert SF._range_check(451, 601, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(451, 750, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(550, 600, 0.5) == []
    assert SF._range_check(551, 600, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(550, 601, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(600, 450, 0.5) == []
    assert SF._range_check(601, 450, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(600, 451, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(650, 300, 0.5) == []
    assert SF._range_check(651, 300, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(650, 301, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(750, 150, 0.5) == []
    assert SF._range_check(751, 150, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(750, 151, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(800, 75, 0.5) == []
    assert SF._range_check(801, 75, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(800, 76, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(850, 36, 0.5) == []
    assert SF._range_check(851, 36, 0.5) == ['Invalid Vs30-z1 combination']
    assert SF._range_check(850, 37, 0.5) == ['Invalid Vs30-z1 combination']


def _has_data(Vs30: int, z1: int) -> bool:
    dir_amplif = Path(SF(300, 100, 0.5).dir_amplif)
    return (dir_amplif / f'{Vs30}_{z1:03d}_freq.csv').exists()


def test_range_check__reference_points_with_data() -> None:
    # The range check must accept exactly the reference points that have data
    for Vs30, z1 in itertools.product(SF.Vs30_array, SF.z1_array):
        assert (SF._range_check(Vs30, z1, 0.5) == []) == _has_data(Vs30, z1)


def test_range_check__between_reference_points() -> None:
    # A point between reference points is valid if all 4 (Vs30, z1) reference
    # points around it have data, because all of them are used
    for Vs30_pair, z1_pair in itertools.product(
        itertools.pairwise(SF.Vs30_array), itertools.pairwise(SF.z1_array)
    ):
        is_valid = all(
            itertools.starmap(_has_data, itertools.product(Vs30_pair, z1_pair))
        )
        for Vs30, z1 in itertools.product(
            (Vs30_pair[0] + 0.5, Vs30_pair[1] - 0.5),
            (z1_pair[0] + 0.5, z1_pair[1] - 0.5),
        ):
            assert (SF._range_check(Vs30, z1, 0.5) == []) == is_valid


@pytest.mark.parametrize(
    ('Vs30', 'z1'), [(450, 900), (430, 800), (401, 751), (450, 751)]
)
def test_deep_basin_with_Vs30_between_400_and_450(
        Vs30: float, z1: float
) -> None:
    # The results must be within the values of the 8 reference points
    sf = SF(Vs30, z1, 0.25)
    for data, data_dir, method, result in [
        ('amplif', sf.dir_amplif, 'nl_hh', sf.get_amplification()),
        ('phase', sf.dir_phase, 'eq_hh', sf.get_phase_shift()),
    ]:
        factors = result.spectrum
        references = [
            SF._query(data, *point, method=method, data_dir=data_dir)[1]
            for point in itertools.product((400, 450), (600, 900), (0.2, 0.3))
        ]
        references = np.array(references)[:, : len(factors)]
        assert np.all(factors >= references.min(axis=0) - 1e-9)
        assert np.all(factors <= references.max(axis=0) + 1e-9)


def test_deep_basin_with_Vs30_450__same_as_data_file() -> None:
    sf = SF(450, 900, 0.3)
    factors = sf.get_amplification().spectrum
    _, expected = SF._query('amplif', 450, 900, 0.3, data_dir=sf.dir_amplif)
    assert np.allclose(factors, expected[: len(factors)], rtol=1e-9, atol=0.0)


def test_search_sorted() -> None:
    z1000_array = [8, 16, 24, 36, 75, 150, 300, 450, 600, 750, 900]

    loc = SF._search_sorted(24, z1000_array)
    assert loc == (1, 2)

    loc = SF._search_sorted(25, z1000_array)
    assert loc == (2, 3)

    loc = SF._search_sorted(60, z1000_array)
    assert loc == (3, 4)

    loc = SF._search_sorted(150, z1000_array)
    assert loc == (4, 5)

    loc = SF._search_sorted(8, z1000_array)
    assert loc == (0, 1)

    loc = SF._search_sorted(900, z1000_array)
    assert loc == (9, 10)


def test_find_neighbors() -> None:
    Vs30, z1000, PGA = 190, 60, 0.85
    locations = SF._find_neighbors(Vs30, z1000, PGA)
    assert locations[0] == (0, 1)
    assert locations[1] == (3, 4)
    assert locations[2] == (7, 8)

    Vs30, z1000, PGA = 175, 900, 0.05
    locations = SF._find_neighbors(Vs30, z1000, PGA)
    assert locations[0] == (0, 1)
    assert locations[1] == (8, 9)
    assert locations[2] == (0, 1)

    Vs30, z1000, PGA = 950, 120, 0.01
    locations = SF._find_neighbors(Vs30, z1000, PGA)
    assert locations[0] == (15, 16)
    assert locations[1] == (4, 5)
    assert locations[2] == (0, 1)


@pytest.mark.parametrize(
    'order',
    [
        pytest.param([0, 1, 2, 3, 4, 5, 6, 7], id='original_order'),
        pytest.param([0, 1, 2, 3, 5, 6, 4, 7], id='another_order'),
        pytest.param([7, 6, 5, 4, 3, 2, 1, 0], id='reversed_order'),
        pytest.param([3, 0, 6, 5, 1, 7, 4, 2], id='shuffled_order'),
    ],
)
@pytest.mark.parametrize(
    ('point', 'expected_product'),
    [
        pytest.param((1.5, 15, 150), 3375, id='center'),
        pytest.param((1.2, 13, 190), 1.2 * 13 * 190, id='inside'),
        pytest.param((1.2, 20, 200), 1.2 * 20 * 200, id='on_an_edge'),
        pytest.param((2, 10, 200), 4000, id='at_a_corner'),
    ],
)
def test_interpolate(
        order: list[int],
        point: tuple[float, float, float],
        expected_product: float,
) -> None:
    x = [1, 2]
    y = [10, 20]
    z = [100, 200]

    # Trilinear interpolation is exact for `x * y * z` (unlike interpolation
    # in tetrahedra, which is only exact for functions such as `x + y + z`)
    vertices = [list(itertools.product(x, y, z))[i] for i in order]
    values_at_vertices = [[a * b * c, a + b + c] for a, b, c in vertices]
    answer = SF._interpolate(vertices, values_at_vertices, point)
    assert np.allclose(answer, [expected_product, sum(point)])


@pytest.mark.parametrize(
    'factor',
    [
        'Fourier_nl_hh',
        'Fourier_eq_hh',
        'response_spectrum_nl_hh',
        'response_spectrum_eq_hh',
        'phase',
    ],
)
def test_factors__trilinear_interpolation(factor: str) -> None:
    # Compare with a weighted average of the 8 reference curves: the geometric
    # mean for the amplification factors, the arithmetic mean for the phase
    Vs30, z1, PGA = 265, 128, 0.25
    weights = [
        {250: 0.7, 300: 0.3},
        {75: 22 / 75, 150: 53 / 75},
        {0.2: 0.5, 0.3: 0.5},
    ]
    sf = SF(Vs30, z1, PGA)
    query = {'amplif_or_phase': 'amplif', 'data_dir': sf.dir_amplif}
    if factor == 'Fourier_nl_hh':
        result = sf.get_amplification()
    elif factor == 'Fourier_eq_hh':
        result = sf.get_amplification(method='eq_hh')
        query['method'] = 'eq_hh'
    elif factor == 'response_spectrum_nl_hh':
        result = sf.get_amplification(Fourier=False)
        query['Fourier'] = False
    elif factor == 'response_spectrum_eq_hh':
        result = sf.get_amplification(method='eq_hh', Fourier=False)
        query.update({'method': 'eq_hh', 'Fourier': False})
    else:
        result = sf.get_phase_shift()
        query = {'amplif_or_phase': 'phase', 'data_dir': sf.dir_phase}
        query['method'] = 'eq_hh'

    actual = result.spectrum
    if factor.startswith('response_spectrum'):
        actual = actual[::-1]  # the data files are in the order of the period

    expected = np.zeros_like(actual)
    for Vs30_, z1_, PGA_ in itertools.product(*weights):
        weight = weights[0][Vs30_] * weights[1][z1_] * weights[2][PGA_]
        _, curve = SF._query(Vs30=Vs30_, z1=z1_, PGA=PGA_, **query)
        curve = curve[: len(expected)]
        expected += weight * (curve if factor == 'phase' else np.log(curve))

    if factor != 'phase':
        expected = np.exp(expected)

    assert np.allclose(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize('spectrum', ['fs', 'rs'])
@pytest.mark.parametrize('method', ['nl_hh', 'eq_hh'])
def test_amplification_data__positive(spectrum: str, method: str) -> None:
    # Because the logarithms of the amplification factors are interpolated
    dir_amplif = Path(SF(300, 100, 0.3).dir_amplif)
    files = list(dir_amplif.glob(f'*_af_{spectrum}_{method}_avg.csv'))
    assert len(files) == 128
    for file in files:
        assert np.all(np.loadtxt(file, delimiter=',') > 0)


@pytest.mark.parametrize(
    ('index', 'point'),
    [
        pytest.param(7, (1, 10, 100), id='duplicate_corner'),
        pytest.param(7, (3, 20, 200), id='not_a_corner'),
    ],
)
def test_interpolate__not_a_cuboid(
        index: int, point: tuple[float, float, float]
) -> None:
    vertices = list(itertools.product([1, 2], [10, 20], [100, 200]))
    vertices[index] = point
    with pytest.raises(ValueError, match='must be the 8 corners of a cuboid'):
        SF._interpolate(vertices, [[1.0]] * 8, (1.5, 15, 150))


def test_site_factors__assert_data_type() -> None:
    sf = SF(265, 128, 0.012)
    amp = sf.get_amplification(Fourier=False, show_interp_plots=False)
    assert isinstance(amp, FS)


def test_site_factors__linear_amp_factor_is_approx_1_at_small_freq() -> None:
    sf = SF(265, 128, 0.012)
    amp = sf.get_amplification(Fourier=True, show_interp_plots=False)
    assert isinstance(amp, FS)
    assert np.allclose(amp.raw_data[0, 1], 1.0, atol=0.1, rtol=0.0)


def test_site_factors__assert_phase_starts_from_approx_0_at_small_freq() -> (
    None
):
    sf = SF(265, 128, 0.012)
    phase = sf.get_phase_shift(show_interp_plots=False, method='eq_hh')
    assert isinstance(phase, FS)
    assert np.allclose(phase.raw_data[0, 1], 0.0, atol=0.1, rtol=0.0)


@pytest.mark.parametrize(
    ('Vs30', 'z1', 'PGA', 'match'),
    [
        pytest.param(
            174, 125, 0.3, 'Vs30 should be between', id='out_of_bound_Vs30'
        ),
        pytest.param(
            180, 901, 0.3, 'z1_in_m should be between', id='out_of_bound_z1'
        ),
        pytest.param(
            180, 650, 1.6, 'PGA should be between', id='out_of_bound_PGA'
        ),
        pytest.param(
            650,
            900,
            1.0,
            'combination not valid',
            id='invalid_combination',
        ),
    ],
)
def test_site_factors__not_lenient(
        Vs30: float, z1: float, PGA: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        SF(Vs30, z1, PGA, lenient=False)


@pytest.mark.parametrize(
    ('out_of_bound_values', 'values_at_the_bound'),
    [
        pytest.param((170, 125, 0.3), (175, 125, 0.3), id='Vs30_case_1'),
        pytest.param((980, 10, 0.3), (950, 10, 0.3), id='Vs30_case_2'),
        pytest.param((275, 5, 0.3), (275, 8, 0.3), id='z1_case_1'),
        pytest.param((275, 980, 0.3), (275, 900, 0.3), id='z1_case_2'),
        pytest.param((430, 980, 0.3), (430, 900, 0.3), id='z1_case_3'),
        pytest.param((300, 120, 0.008), (300, 120, 0.01), id='PGA_case_1'),
        pytest.param((300, 120, 1.75), (300, 120, 1.5), id='PGA_case_2'),
    ],
)
def test_site_factors__out_of_bound__lenient(
        out_of_bound_values: tuple[float, float, float],
        values_at_the_bound: tuple[float, float, float],
) -> None:
    sf1 = SF(*out_of_bound_values, lenient=True)
    sf2 = SF(*values_at_the_bound)
    assert np.allclose(
        sf1.get_amplification().spectrum, sf2.get_amplification().spectrum
    )
    assert np.allclose(
        sf1.get_phase_shift().spectrum, sf2.get_phase_shift().spectrum
    )


def test_interp_plots() -> None:
    vs30, z1000, pga = 365, 247, 0.75
    sf = SF(vs30, z1000, pga)
    sf.get_both_amplf_and_phase(show_interp_plots=True)
    sf.get_amplification(Fourier=False, show_interp_plots=True)
    sf.get_amplification(Fourier=True, show_interp_plots=True)
    sf.get_amplification(method='eq_hh', Fourier=True, show_interp_plots=True)
    sf.get_phase_shift(show_interp_plots=True)


@pytest.mark.parametrize('lenient', [False, True])
@pytest.mark.parametrize(
    ('Vs30', 'z1', 'PGA', 'match'),
    [
        pytest.param(np.nan, 100, 0.3, 'Vs30 must not be NaN', id='Vs30'),
        pytest.param(300, np.nan, 0.3, 'z1_in_m must not be NaN', id='z1'),
        pytest.param(300, 100, np.nan, 'PGA_in_g must not be NaN', id='PGA'),
    ],
)
def test_site_factors__nan_input(
        Vs30: float, z1: float, PGA: float, match: str, *, lenient: bool
) -> None:
    with pytest.raises(ValueError, match=match):
        SF(Vs30, z1, PGA, lenient=lenient)


def test_site_factors__single_precision_PGA_slightly_below_the_bound() -> None:
    # In single precision, 0.01 is slightly smaller than the smallest valid PGA
    PGA = np.float32(0.01)
    assert float(PGA) < 0.01

    # `print(PGA)` shows 0.01, so the message needs to show the actual value
    with pytest.raises(
        ValueError, match=r'PGA should be between .*, not 0\.00999999977'
    ):
        SF(300, 100, PGA)

    sf = SF(300, 100, PGA, lenient=True)
    assert pytest.approx(0.01, rel=1e-12, abs=0) == sf.PGA
    # This used to raise "One of the requested xi is out of bounds"
    assert np.allclose(
        sf.get_amplification().spectrum,
        SF(300, 100, 0.01).get_amplification().spectrum,
    )


@pytest.mark.parametrize('data_type', [np.float32, np.float64, np.int64, int])
def test_site_factors__numeric_data_types(data_type: type) -> None:
    sf = SF(data_type(300), data_type(100), data_type(1))
    assert (sf.Vs30, sf.z1, sf.PGA) == (300, 100, 1)
    assert all(type(value) is float for value in (sf.Vs30, sf.z1, sf.PGA))


@pytest.mark.parametrize(
    ('out_of_bound_values', 'values_at_the_bound'),
    [
        pytest.param((170, 5, 0), (175, 8, 0.01), id='smallest_values'),
        pytest.param((170, 1000, 2), (175, 900, 1.5), id='largest_z1_and_PGA'),
        pytest.param((1000, 10, 1), (950, 10, 1), id='largest_Vs30'),
    ],
)
def test_site_factors__attributes_with_lenient(
        out_of_bound_values: tuple[float, float, float],
        values_at_the_bound: tuple[float, float, float],
) -> None:
    sf = SF(*out_of_bound_values, lenient=True)
    assert (sf.Vs30, sf.z1, sf.PGA) == values_at_the_bound
    assert all(type(value) is float for value in (sf.Vs30, sf.z1, sf.PGA))


@pytest.mark.parametrize(
    ('Vs30', 'z1', 'PGA', 'match'),
    [
        pytest.param('300', 100, 0.3, 'Vs30 must be int, float', id='Vs30'),
        pytest.param(300, '100', 0.3, 'z1_in_m must be int, float', id='z1'),
        pytest.param(300, 100, '0.3', 'PGA_in_g must be int, float', id='PGA'),
        pytest.param(300, None, 0.3, 'z1_in_m must be int, float', id='None'),
    ],
)
def test_site_factors__incorrect_data_type(
        Vs30: float | str, z1: float | str | None, PGA: float | str, match: str
) -> None:
    # A string must not be accepted, although `float('300')` works
    with pytest.raises(TypeError, match=match):
        SF(Vs30, z1, PGA)
