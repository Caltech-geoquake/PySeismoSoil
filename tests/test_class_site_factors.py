import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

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


def test_interpolate() -> None:
    def f(x: float, y: float, z: float) -> float:
        return x + y + z

    x = [1, 2]
    y = [10, 20]
    z = [100, 200]

    vertices = list(itertools.product(x, y, z))
    point = (1.5, 15, 150)  # point at which you want to know the value

    data = f(*np.meshgrid(x, y, z, indexing='ij', sparse=False))
    my_interpolating_function = RegularGridInterpolator((x, y, z), data)

    benchmark = my_interpolating_function(point)

    values_at_vertices = [[f(*vertex)] for vertex in vertices]

    answer = SF._interpolate(vertices, values_at_vertices, point)

    assert answer == benchmark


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
