import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from test_class_simulation import KERNEL_ERROR, fail_next_kernel_run

from PySeismoSoil.class_batch_simulation import Batch_Simulation
from PySeismoSoil.class_curves import Multiple_GGmax_Damping_Curves
from PySeismoSoil.class_ground_motion import Ground_Motion
from PySeismoSoil.class_parameters import (
    HH_Param_Multi_Layer,
    MKZ_Param_Multi_Layer,
)
from PySeismoSoil.class_simulation import (
    Equiv_Linear_Simulation,
    Linear_Simulation,
    Nonlinear_Simulation,
)
from PySeismoSoil.class_Vs_profile import Vs_Profile

f_dir = Path(__file__).resolve().parent / 'files'


@pytest.mark.parametrize(
    ('list_of_simulations', 'exception', 'match'),
    [
        pytest.param(
            1.4,
            TypeError,
            re.escape('`list_of_simulations` should be a list.'),
            id='case_1_not_a_list',
        ),
        pytest.param(
            [],
            ValueError,
            'should have at least one element',
            id='case_2_a_list_of_0_length',
        ),
        pytest.param(
            [1, 2, 3],
            TypeError,
            'Elements of `list_of_simulations` should be of type',
            id='case_3_wrong_type',
        ),
    ],
)
def test_init__failure(
        list_of_simulations: float | list[float],
        exception: type[Exception],
        match: str,
) -> None:
    with pytest.raises(exception, match=match):
        Batch_Simulation(list_of_simulations)


def test_init__case_4_inhomogeneous_element_type() -> None:
    gm = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    prof = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    mgdc = Multiple_GGmax_Damping_Curves(data=str(f_dir / 'curve_FKSH14.txt'))
    lin_sim = Linear_Simulation(prof, gm)
    equiv_sim = Equiv_Linear_Simulation(prof, gm, mgdc)
    with pytest.raises(TypeError, match='should be of the same type'):
        Batch_Simulation([lin_sim, equiv_sim])


def test_linear() -> None:
    gm = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')
    prof_1 = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    prof_2 = Vs_Profile(str(f_dir / 'profile_P001.txt'))

    sim_1 = Linear_Simulation(prof_1, gm, boundary='elastic')
    sim_2 = Linear_Simulation(prof_2, gm, boundary='elastic')
    sim_list = [sim_1, sim_2]

    batch_sim = Batch_Simulation(sim_list)
    options = {'show_fig': False, 'save_txt': False, 'verbose': True}
    non_par_results = batch_sim.run(parallel=False, n_cores=2, options=options)
    par_results = batch_sim.run(parallel=True, options=options)

    accel_out_1_non_par = non_par_results[1].accel_on_surface.accel
    accel_out_1_par = par_results[1].accel_on_surface.accel

    assert np.allclose(
        accel_out_1_non_par, accel_out_1_par, atol=0.0, rtol=1e-3
    )


def test_equiv_linear() -> None:
    gm_raw = Ground_Motion(str(f_dir / 'sample_accel.txt'), unit='gal')

    # Make a very weak motion to speed up equivalent linear calculation
    gm = gm_raw.scale_motion(target_PGA_in_g=0.001)

    prof_2 = Vs_Profile(str(f_dir / 'profile_P001.txt'))
    mgdc_2 = Multiple_GGmax_Damping_Curves(data=str(f_dir / 'curve_P001.txt'))

    sim_2 = Equiv_Linear_Simulation(prof_2, gm, mgdc_2, boundary='elastic')
    sim_list = [sim_2]

    batch_sim = Batch_Simulation(sim_list)
    options = {'show_fig': False, 'save_txt': False, 'verbose': True}
    non_par_results = batch_sim.run(parallel=False, options=options)
    par_results = batch_sim.run(parallel=True, n_cores=2, options=options)

    accel_out_0_non_par = non_par_results[0].accel_on_surface.accel
    accel_out_0_par = par_results[0].accel_on_surface.accel

    assert np.allclose(
        accel_out_0_non_par, accel_out_0_par, atol=0.0, rtol=1e-3
    )


def test_nonlinear() -> None:
    accel_data = np.genfromtxt(f_dir / 'sample_accel.txt')
    accel_downsample = accel_data[::50]  # for faster testing speed
    gm = Ground_Motion(accel_downsample, unit='gal')
    prof = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    hh_g = HH_Param_Multi_Layer(str(f_dir / 'HH_G_FKSH14.txt'))
    hh_x = HH_Param_Multi_Layer(str(f_dir / 'HH_X_FKSH14.txt'))
    sim = Nonlinear_Simulation(prof, gm, G_param=hh_g, xi_param=hh_x)

    batch_sim = Batch_Simulation([sim])
    options = {
        'show_fig': False,
        'save_txt': False,
        'remove_sim_dir': True,
    }

    non_par_results = batch_sim.run(parallel=False, options=options)
    par_results = batch_sim.run(parallel=True, n_cores=2, options=options)

    accel_out_0_non_par = non_par_results[0].accel_on_surface.accel
    accel_out_0_par = par_results[0].accel_on_surface.accel

    assert np.allclose(
        accel_out_0_non_par, accel_out_0_par, atol=0.0, rtol=1e-3
    )


@pytest.mark.parametrize(
    'make_sim',
    [
        pytest.param(Linear_Simulation, id='linear'),
        pytest.param(
            lambda prof, gm: Nonlinear_Simulation(
                prof,
                gm,
                G_param=HH_Param_Multi_Layer(str(f_dir / 'HH_G_FKSH14.txt')),
                xi_param=HH_Param_Multi_Layer(str(f_dir / 'HH_X_FKSH14.txt')),
            ),
            id='nonlinear',
        ),
    ],
)
def test_run__options_of_the_caller_are_unchanged(
        tmp_path: Path,
        make_sim: Callable[
            [Vs_Profile, Ground_Motion],
            Linear_Simulation | Nonlinear_Simulation,
        ],
) -> None:
    accel_data = np.genfromtxt(f_dir / 'sample_accel.txt')
    gm = Ground_Motion(accel_data[::50], unit='gal')  # for faster testing
    prof = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    batch_sim = Batch_Simulation([make_sim(prof, gm), make_sim(prof, gm)])
    options = {'show_fig': False, 'save_txt': False, 'verbose': False}
    batch_sim.run(
        parallel=False, base_output_dir=str(tmp_path), options=options
    )

    # The output directory of each simulation (`output_dir` or `sim_dir`) is
    # not added to the dict, so it can be used again for another batch
    assert options == {'show_fig': False, 'save_txt': False, 'verbose': False}


def test_nonlinear__catch_errors_catches_a_kernel_failure(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    accel_data = np.genfromtxt(f_dir / 'sample_accel.txt')
    gm = Ground_Motion(accel_data[::50], unit='gal')  # for faster testing
    prof = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    hh_g = HH_Param_Multi_Layer(str(f_dir / 'HH_G_FKSH14.txt'))
    hh_x = HH_Param_Multi_Layer(str(f_dir / 'HH_X_FKSH14.txt'))
    sim = Nonlinear_Simulation(prof, gm, G_param=hh_g, xi_param=hh_x)
    batch_sim = Batch_Simulation([sim, sim])
    fail_next_kernel_run(monkeypatch)  # only in the 1st simulation
    sim_results = batch_sim.run(
        base_output_dir='batch', catch_errors=True, options={'verbose': False}
    )

    # The failure of the kernel is a `ValueError`, so it is caught, and its
    # message (with the error output of the kernel) is shown. Then the
    # working directory is restored, so the 2nd simulation runs in its own
    # directory.
    assert sim_results[0] is None
    warning = capsys.readouterr().out
    assert 'Warning: ValueError encountered: The nonlinear kernel' in warning
    assert KERNEL_ERROR in warning
    assert sim_results[1] is not None
    assert Path.cwd() == tmp_path
    assert sorted(p.name for p in (tmp_path / 'batch').iterdir()) == ['0', '1']


def test_nonlinear__catch_errors_in_parallel_with_show_fig(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('MPLBACKEND', 'Agg')  # for the child processes
    accel_data = np.genfromtxt(f_dir / 'sample_accel.txt')
    gm = Ground_Motion(accel_data[::50], unit='gal')  # for faster testing
    prof = Vs_Profile(str(f_dir / 'profile_FKSH14.txt'))
    hh_g = HH_Param_Multi_Layer(str(f_dir / 'HH_G_FKSH14.txt'))
    hh_x = HH_Param_Multi_Layer(str(f_dir / 'HH_X_FKSH14.txt'))
    good_sim = Nonlinear_Simulation(prof, gm, G_param=hh_g, xi_param=hh_x)
    bad_sim = Nonlinear_Simulation(prof, gm, G_param=hh_g, xi_param=hh_x)

    # The kernel itself fails with MKZ parameters (which `__init__()` rejects)
    bad_sim.G_param = MKZ_Param_Multi_Layer([
        {'gamma_ref': 0.0005 * (j + 1), 's': 0.9, 'beta': 1.2, 'Gmax': 1.0}
        for j in range(5)
    ])

    # The figures are made after all the simulations. A failed simulation has
    # no figures, and does not keep the other results from being returned.
    sim_results = Batch_Simulation([bad_sim, good_sim]).run(
        parallel=True,
        n_cores=2,
        base_output_dir=str(tmp_path),
        catch_errors=True,
        options={'show_fig': True, 'save_fig': True, 'verbose': False},
    )
    assert sim_results[0] is None
    assert sim_results[1] is not None
    assert len(list((tmp_path / '1').glob('*.png'))) == 2
