from __future__ import annotations

import importlib.resources
import os
import pathlib
import shutil
import stat
import subprocess  # noqa: S404
import sys
from typing import Literal

import numpy as np

from PySeismoSoil import helper_generic as hlp
from PySeismoSoil import helper_signal_processing as sig
from PySeismoSoil import helper_simulations as sim
from PySeismoSoil import helper_site_response as sr
from PySeismoSoil.class_curves import Multiple_GGmax_Damping_Curves
from PySeismoSoil.class_frequency_spectrum import Frequency_Spectrum
from PySeismoSoil.class_ground_motion import Ground_Motion
from PySeismoSoil.class_parameters import (
    HH_Param_Multi_Layer,
    MKZ_Param_Multi_Layer,
    Param_Multi_Layer,
)
from PySeismoSoil.class_simulation_results import Simulation_Results
from PySeismoSoil.class_Vs_profile import Vs_Profile

# Parameters of the G/Gmax or damping curve model (HH or MKZ) of all soil
# layers
HH_Or_MKZ_Param_Multi_Layer = HH_Param_Multi_Layer | MKZ_Param_Multi_Layer


class Simulation:
    """
    Class implementation of a base site response simulation.

    Parameters
    ----------
    soil_profile : Vs_Profile
        Soil profile. Its last row must be the half space, i.e., have zero
        thickness. (``Vs_Profile(..., add_halfspace=True)`` adds a half space
        to a profile that does not have one.)
    input_motion : Ground_Motion
        Input ground motion. It should be the "rock outcrop" motion if
        ``boundary`` is set to ``"elastic"``, and it should be the recorded
        motion at the bottom of the Vs profile (i.e., the "borehole" motion) if
        ``boundary`` is set to ``"rigid"``.
    boundary : Literal['elastic', 'rigid'], default='elastic'
        Boundary condition. "Elastic" means that the boundary allows waves to
        propagate through. "Rigid" means that all downgoing waves are reflected
        back to the soil medium.
    G_param : HH_Or_MKZ_Param_Multi_Layer | None, default=None
        Parameters that describe the G/Gmax curves: an ``HH_Param_Multi_Layer``
        or ``MKZ_Param_Multi_Layer`` object (or ``None``). The only subclass
        that uses it, ``Nonlinear_Simulation``, accepts only
        ``HH_Param_Multi_Layer``, because its kernel supports only HH
        parameters.
    xi_param : HH_Or_MKZ_Param_Multi_Layer | None, default=None
        Parameters that describe the damping curves: an
        ``HH_Param_Multi_Layer`` or ``MKZ_Param_Multi_Layer`` object (or
        ``None``). As for ``G_param``, ``Nonlinear_Simulation`` accepts only
        ``HH_Param_Multi_Layer``.
    GGmax_and_damping_curves : Multiple_GGmax_Damping_Curves | None, default=None
        G/Gmax and damping curves of every soil layer: a
        ``Multiple_GGmax_Damping_Curves`` object (or ``None``).

    Attributes
    ----------
    soil_profile : Vs_Profile
        Same as the input parameter ``soil_profile``.
    input_motion : Ground_Motion
        Same as the input parameter ``input_motion``.
    boundary : Literal['elastic', 'rigid']
        Same as the input parameter ``boundary``.
    G_param : HH_Or_MKZ_Param_Multi_Layer | None
        Same as the input parameter ``G_param``.
    xi_param : HH_Or_MKZ_Param_Multi_Layer | None
        Same as the input parameter ``xi_param``.
    GGmax_and_damping_curves : Multiple_GGmax_Damping_Curves | None
        Same as the input parameter ``GGmax_and_damping_curves``.

    Raises
    ------
    TypeError
        When input arguments have incorrect or incompatible types
    ValueError
        When input arguments have incorrect or invalid values
    """  # noqa: E501

    soil_profile: Vs_Profile
    input_motion: Ground_Motion
    boundary: Literal['elastic', 'rigid']
    G_param: HH_Or_MKZ_Param_Multi_Layer | None
    xi_param: HH_Or_MKZ_Param_Multi_Layer | None
    GGmax_and_damping_curves: Multiple_GGmax_Damping_Curves | None

    def __init__(
            self,
            soil_profile: Vs_Profile,
            input_motion: Ground_Motion,
            *,
            boundary: Literal['elastic', 'rigid'] = 'elastic',
            G_param: HH_Or_MKZ_Param_Multi_Layer | None = None,
            xi_param: HH_Or_MKZ_Param_Multi_Layer | None = None,
            GGmax_and_damping_curves: Multiple_GGmax_Damping_Curves
            | None = None,
    ) -> None:
        if not isinstance(soil_profile, Vs_Profile):
            raise TypeError('`soil_profile` must be of class `Vs_Profile`.')

        thickness_of_last_row = soil_profile.vs_profile[-1, 0]
        if thickness_of_last_row != 0:
            raise ValueError(
                '`soil_profile` has no half space, which simulations need: the'
                f' thickness of its last row is {thickness_of_last_row:g} m,'
                ' not 0. If all its rows are soil layers, use'
                ' `Vs_Profile(..., add_halfspace=True)`, which adds a half'
                ' space with the properties of the last layer. If the last row'
                ' is meant to be the half space, set its thickness to 0.'
            )

        if not isinstance(input_motion, Ground_Motion):
            raise TypeError('`input_motion` must be of class `Ground_Motion`.')

        if boundary not in {'elastic', 'rigid'}:
            raise ValueError('`boundary` should be "elastic" or "rigid".')

        if type(G_param) is not type(xi_param):
            raise TypeError(
                '`G_param` and `xi_param` must be of the same type.'
            )

        if G_param is not None and not isinstance(G_param, Param_Multi_Layer):
            raise TypeError(
                '`G_param` must be of a subclass of '
                '`Param_Multi_Layer`, e.g., `HH_Param_Multi_Layer` '
                'or `MKZ_Param_Multi_Layer`.',
            )

        if xi_param is not None and not isinstance(
            xi_param, Param_Multi_Layer
        ):
            raise TypeError(
                '`xi_param` must be of a subclass of '
                '`Param_Multi_Layer`, e.g., `HH_Param_Multi_Layer` '
                'or `MKZ_Param_Multi_Layer`.',
            )

        if GGmax_and_damping_curves is not None and not isinstance(
            GGmax_and_damping_curves,
            Multiple_GGmax_Damping_Curves,
        ):
            raise TypeError(
                '`GGmax_and_damping_curves` must be a '
                '`Multiple_GGmax_Curves` object.',
            )

        self.input_motion = input_motion
        self.soil_profile = soil_profile
        self.boundary = boundary
        self.G_param = G_param
        self.xi_param = xi_param
        self.GGmax_and_damping_curves = GGmax_and_damping_curves


class Linear_Simulation(Simulation):
    """
    Linear site response simulation.

    Parameters
    ----------
    soil_profile : Vs_Profile
        Soil profile. Its last row must be the half space, i.e., have zero
        thickness. (``Vs_Profile(..., add_halfspace=True)`` adds a half space
        to a profile that does not have one.)
    input_motion : Ground_Motion
        Input ground motion. It should be the "rock outrcop" motion if
        ``boundary`` is set to ``"elastic"``, and it should be the recorded
        motion at the bottom of the Vs profile (i.e., the "borehole" motion) if
        ``boundary`` is set to ``"rigid"``.
    boundary : Literal['elastic', 'rigid']
        Boundary condition. "Elastic" means that the boundary allows waves to
        propagate through. "Rigid" means that all downgoing waves are reflected
        back to the soil medium.

    Attributes
    ----------
    soil_profile : Vs_Profile
        Same as the input parameter ``soil_profile``.
    input_motion : Ground_Motion
        Same as the input parameter ``input_motion``.
    boundary : Literal['elastic', 'rigid']
        Same as the input parameter ``boundary``.
    """

    soil_profile: Vs_Profile
    input_motion: Ground_Motion
    boundary: Literal['elastic', 'rigid']

    def run(
            self,
            *,
            every_layer: bool = True,
            deconv: bool = False,
            show_fig: bool = False,
            save_fig: bool = False,
            motion_name: str | None = None,
            save_txt: bool = False,
            save_full_time_history: bool = False,
            output_dir: str | None = None,
            verbose: bool = True,
    ) -> Simulation_Results:
        """
        Run linear simulation.

        Parameters
        ----------
        every_layer : bool, default=True
            If ``True``, use the algorithm that can produce ground motion time
            histories of every soil layer. If ``False``, use a simpler and
            faster algorithm to produce the motion on the ground surface only.
        deconv : bool, default=False
            Whether this operation is deconvolution. If ``True``, it means that
            the ``input_motion`` will be propagated downwards, and the motion
            at the bottom will be collected. Only effective if ``every_layer``
            is set to ``False``.
        show_fig : bool, default=False
            Whether to show figures of the simulation results.
        save_fig : bool, default=False
            Whether to save figures to ``output_dir``. Only effective when
            ``show_fig`` is set to ``True``.
        motion_name : str | None, default=None
            Name of the input ground motion. For example, "Northridge". If not
            provided (i.e., ``None``), the current time stamp will be used.
        save_txt : bool, default=False
            Whether to save the results as text files to ``output_dir``.
        save_full_time_history : bool, default=False
            When saving simulation results, whether to save the full time
            histories (i.e., every time step, every depth) of the acceleration,
            velocity, displacement, stress, and strain. Only effective if
            ``every_layer`` is ``True``.
        output_dir : str | None, default=None
            Directory for saving the figures and/or result files.
        verbose : bool, default=True
            Whether to show simulation progress.

        Returns
        -------
        sim_results : Simulation_Results
            An object that contains all the simulation results.
        """
        if verbose:
            print('Linear site response simulation running... ', end='')

        if every_layer:
            results = sim.linear(
                self.soil_profile.vs_profile,
                self.input_motion.accel,
                boundary=self.boundary,
            )
            (
                new_profile,
                freq_array,
                tf,
                accel_on_surface,
                out_a,
                out_v,
                out_d,
                out_gamma,
                out_tau,
                max_avd,
                max_gt,
            ) = results

            sim_results = Simulation_Results(
                self.input_motion,
                Ground_Motion(accel_on_surface, unit='m'),
                Vs_Profile(new_profile),  # density unit: kg/m^3
                max_a_v_d=max_avd,
                max_strain_stress=max_gt,
                trans_func=Frequency_Spectrum(
                    tf, df=freq_array[1] - freq_array[0]
                ),
                time_history_accel=out_a,
                time_history_veloc=out_v,
                time_history_displ=out_d,
                time_history_strain=out_gamma,
                time_history_stress=out_tau,
                motion_name=motion_name,
                output_dir=output_dir,
            )
            if show_fig:
                sim_results.plot(save_fig=save_fig, amplif_func_ylog=False)
        else:  # `every_layer` is `False`
            response, tf = sr.linear_site_resp(
                self.soil_profile.vs_profile,
                self.input_motion.accel,  # unit: m/s/s
                boundary=self.boundary,
                show_fig=show_fig,
                deconv=deconv,
            )
            trans_func = Frequency_Spectrum(tf[1], df=tf[0][1] - tf[0][0])
            sim_results = Simulation_Results(
                self.input_motion,
                Ground_Motion(response, unit='m'),
                self.soil_profile,
                trans_func=trans_func,
            )

        if save_txt:
            sim_results.to_txt(save_full_time_history=save_full_time_history)

        if verbose:
            print('done.')

        return sim_results


class Equiv_Linear_Simulation(Simulation):
    """
    Equivalent linear site response simulation.

    Parameters
    ----------
    soil_profile : Vs_Profile
        Soil profile. Its last row must be the half space, i.e., have zero
        thickness. (``Vs_Profile(..., add_halfspace=True)`` adds a half space
        to a profile that does not have one.)
    input_motion : Ground_Motion
        Input ground motion. It should be the "rock outcrop" motion if
        ``boundary`` is set to ``"elastic"``, and it should be the recorded
        motion at the bottom of the Vs profile (i.e., the "borehole" motion) if
        ``boundary`` is set to ``"rigid"``.
    GGmax_and_damping_curves : Multiple_GGmax_Damping_Curves
        G/Gmax and damping curves of every soil layer.
    boundary : Literal['elastic', 'rigid'], default='elastic'
        Boundary condition. "Elastic" means that the boundary allows waves to
        propagate through. "Rigid" means that all downgoing waves are reflected
        back to the soil medium.

    Raises
    ------
    TypeError
        When ``GGmax_and_damping_curves`` is None
    """

    def __init__(
            self,
            soil_profile: Vs_Profile,
            input_motion: Ground_Motion,
            GGmax_and_damping_curves: Multiple_GGmax_Damping_Curves,
            boundary: Literal['elastic', 'rigid'] = 'elastic',
    ) -> None:
        if GGmax_and_damping_curves is None:
            raise TypeError('`GGmax_and_damping_curves` cannot be None.')

        super().__init__(
            soil_profile,
            input_motion,
            GGmax_and_damping_curves=GGmax_and_damping_curves,
            boundary=boundary,
        )
        sim.check_layer_count(
            soil_profile,
            GGmax_and_damping_curves=GGmax_and_damping_curves,
        )

    def run(
            self,
            *,
            verbose: bool = True,
            show_fig: bool = False,
            save_fig: bool = False,
            motion_name: str | None = None,
            save_txt: bool = False,
            save_full_time_history: bool = False,
            output_dir: str | None = None,
    ) -> Simulation_Results:
        """
        Start equivalent linear simulation.

        Parameters
        ----------
        verbose : bool, default=True
            Whether to print iteration progress on the console.
        show_fig : bool, default=False
            Whether to show figures of the simulation results (input and output
            motions, maximum accel/veloc/displ/strain/stress profiles)
        save_fig : bool, default=False
            Whether to save figures to ``output_dir``. Only effective when
            ``show_fig`` is set to ``True``.
        motion_name : str | None, default=None
            Name of the input ground motion. For example, "Northridge". If not
            provided (i.e., ``None``), the current time stamp will be used.
        save_txt : bool, default=False
            Whether to save the results as text files to ``output_dir``.
        save_full_time_history : bool, default=False
            When saving simulation results, whether to save the full time
            histories (i.e., every time step, every depth) of the acceleration,
            velocity, displacement, stress, and strain.
        output_dir : str | None, default=None
            Directory for saving the figures and/or result files.

        Returns
        -------
        sim_results : Simulation_Results
            An object that contains all the simulation results.
        """
        vs_profile = self.soil_profile.vs_profile
        input_accel = self.input_motion.accel
        curve = self.GGmax_and_damping_curves.get_curve_matrix()

        results = sim.equiv_linear(
            vs_profile,
            input_accel,
            curve,
            boundary=self.boundary,
            verbose=verbose,
        )

        (
            new_profile,
            freq_array,
            tf,
            accel_on_surface,
            out_a,
            out_v,
            out_d,
            out_gamma,
            out_tau,
            max_avd,
            max_gt,
        ) = results

        sim_results = Simulation_Results(
            self.input_motion,
            Ground_Motion(accel_on_surface, unit='m'),
            Vs_Profile(new_profile),  # density unit: kg/m^3
            max_a_v_d=max_avd,
            max_strain_stress=max_gt,
            trans_func=Frequency_Spectrum(
                tf, df=freq_array[1] - freq_array[0]
            ),
            time_history_accel=out_a,
            time_history_veloc=out_v,
            time_history_displ=out_d,
            time_history_strain=out_gamma,
            time_history_stress=out_tau,
            motion_name=motion_name,
            output_dir=output_dir,
        )

        if show_fig:
            sim_results.plot(save_fig=save_fig, amplif_func_ylog=False)

        if save_txt:
            sim_results.to_txt(
                save_full_time_history=save_full_time_history,
                verbose=verbose,
            )

        return sim_results


class Nonlinear_Simulation(Simulation):
    """
    Nonlinear site response simulation.

    Parameters
    ----------
    soil_profile : Vs_Profile
        Soil profile. Its last row must be the half space, i.e., have zero
        thickness. (``Vs_Profile(..., add_halfspace=True)`` adds a half space
        to a profile that does not have one.)
    input_motion : Ground_Motion
        Input ground motion. It should be the "rock outcrop" motion if
        ``boundary`` is set to ``"elastic"``, and it should be the recorded
        motion at the bottom of the Vs profile (i.e., the "borehole" motion) if
        ``boundary`` is set to ``"rigid"``.
    G_param : HH_Param_Multi_Layer | None
        Parameters that describe the G/Gmax curves: an ``HH_Param_Multi_Layer``
        object. The nonlinear kernel supports only HH parameters, so
        ``MKZ_Param_Multi_Layer`` objects are not accepted.
    xi_param : HH_Param_Multi_Layer | None
        Parameters that describe the damping curves: an
        ``HH_Param_Multi_Layer`` object (as for ``G_param``,
        ``MKZ_Param_Multi_Layer`` objects are not accepted).
    boundary : Literal['elastic', 'rigid'], default='elastic'
        Boundary condition. "Elastic" means that the boundary allows waves to
        propagate through. "Rigid" means that all downgoing waves are reflected
        back to the soil medium.

    Attributes
    ----------
    soil_profile : Vs_Profile
        Same as the input parameter ``soil_profile``.
    input_motion : Ground_Motion
        Same as the input parameter ``input_motion``.
    G_param : HH_Param_Multi_Layer | None
        Same as the input parameter ``G_param``.
    xi_param : HH_Param_Multi_Layer | None
        Same as the input parameter ``xi_param``.
    boundary : Literal['elastic', 'rigid']
        Same as the input parameter ``boundary``.

    Raises
    ------
    TypeError
        When ``G_param`` or ``xi_param`` is ``None``, or is not an
        ``HH_Param_Multi_Layer`` object (for example, an
        ``MKZ_Param_Multi_Layer`` object)
    """

    soil_profile: Vs_Profile
    input_motion: Ground_Motion
    G_param: HH_Param_Multi_Layer | None
    xi_param: HH_Param_Multi_Layer | None
    boundary: Literal['elastic', 'rigid']

    def __init__(
            self,
            soil_profile: Vs_Profile,
            input_motion: Ground_Motion,
            *,
            G_param: HH_Param_Multi_Layer | None,
            xi_param: HH_Param_Multi_Layer | None,
            boundary: Literal['elastic', 'rigid'] = 'elastic',
    ) -> None:
        if G_param is None:
            raise TypeError('`G_param` cannot be None.')

        if xi_param is None:
            raise TypeError('`xi_param` cannot be None.')

        # NLHH, the only nonlinear kernel in PySeismoSoil, reads HH parameters
        for name, param in [('G_param', G_param), ('xi_param', xi_param)]:
            if not isinstance(param, HH_Param_Multi_Layer):
                raise TypeError(
                    f'`{name}` must be an `HH_Param_Multi_Layer` object, not'
                    f' `{type(param).__name__}`: the nonlinear kernel'
                    ' supports only HH parameters.'
                )

        super().__init__(
            soil_profile,
            input_motion,
            G_param=G_param,
            xi_param=xi_param,
            boundary=boundary,
        )
        sim.check_layer_count(soil_profile, G_param=G_param, xi_param=xi_param)

    def run(  # noqa: C901, PLR0915
            self,
            sim_dir: str | None = None,
            motion_name: str | None = None,
            *,
            save_txt: bool = False,
            save_full_time_history: bool = True,
            show_fig: bool = False,
            save_fig: bool = False,
            remove_sim_dir: bool = False,
            verbose: bool = True,
    ) -> Simulation_Results:
        """
        Start nonlinear simulation.

        Parameters
        ----------
        sim_dir : str | None, default=None
            Directory for storing temporary input files and storing permenant
            output files/figures.
        motion_name : str | None, default=None
            Name of the input ground motion. For example, "Northridge". If not
            provided (i.e., ``None``), the current time stamp will be used.
        save_txt : bool, default=False
            Whether to save the simulation results as text files to
            ``sim_dir``.
        save_full_time_history : bool, default=True
            When saving simulation results, whether to save the full time
            histories (i.e., every time step, every depth) of the acceleration,
            velocity, displacement, stress, and strain.
        show_fig : bool, default=False
            Whether to show figures of the simulation results (input and output
            motions, maximum accel/veloc/displ/strain/stress profiles)
        save_fig : bool, default=False
            Whether to save figures to ``sim_dir``. Only effective when
            ``show_fig`` is set to ``True``.
        remove_sim_dir : bool, default=False
            Whether to remove ``sim_dir`` from the hard drive after
            simulations, only effective when ``save_txt`` and ``save_fig`` are
            both set to ``False``.
        verbose : bool, default=True
            Whether to show simulation progress on the console.

        Returns
        -------
        sim_results : Simulation_Results
            An object that contains all the simulation results.

        Raises
        ------
        ValueError
            When unknown operating system is encountered, or when the nonlinear
            kernel fails (exits with a non-zero status). The error message
            includes the error output of the kernel, and the files of the
            simulation are kept in ``sim_dir``.
        """
        if verbose:
            print('Nonlinear simulation running...')

        # Mapping from user input to Fortran kernel:
        #
        #   User input   |  MATLAB SeismoSoil  |  `n_bound` for Fortran
        # ---------------+---------------------+ ------------------------
        #     rigid      |       borehole      |          3
        #    elastic     |       elastic       |          1
        #      N/A (*)   |        rigid        |          2
        #
        # "n_bound = 2" option shall not be exposed to PySeismoSoil users.
        n_bound = 3 if self.boundary == 'rigid' else 1

        if sim_dir is None:
            current_time = hlp.get_current_time(for_filename=True)
            sim_dir = f'./nonlinear_sim_{current_time}'

        if pathlib.Path(sim_dir).exists():
            sim_dir += '_'

        pathlib.Path(sim_dir).mkdir(parents=True)
        pathlib.Path(sim_dir).chmod(
            stat.S_IRWXU
            | stat.S_IRGRP
            | stat.S_IXGRP
            | stat.S_IROTH
            | stat.S_IXOTH
        )

        f_max = 30  # maximum frequency modeled, unit is Hz
        ppw = 10  # points per wavelength
        n_dt = 30  # number of sub-steps in one time step
        N_spr = 120  # number of Iwan springs
        N_obs = 50  # number of strain points in a curve
        n_ma = self.G_param.n_layer
        strain_in_pct = np.geomspace(0.0001, 6, num=N_obs)

        # Three coefficients (tau, alpha, beta) for modeling Q, from Table 1
        # of Liu and Archuleta (2006) BSSA
        tabk = np.array(
            [
                [1.72333e-03, 1.66958e-02, 8.98758e-02],
                [1.80701e-03, 3.81644e-02, 6.84635e-02],
                [5.38887e-03, 9.84666e-03, 9.67052e-02],
                [1.99322e-02, -1.36803e-02, 1.20172e-01],
                [8.49833e-02, -2.85125e-02, 1.30728e-01],
                [4.09335e-01, -5.37309e-02, 1.38746e-01],
                [2.05951e00, -6.65035e-02, 1.40705e-01],
                [1.32629e01, -1.33696e-01, 2.14647e-01],
            ],
        )

        # --------- Re-discretize Vs profile ----------------------------------
        new_profile = sr.stratify(self.soil_profile.vs_profile)
        new_profile[:, 3] /= 1000.0  # convert to g/cm3 to pass to NLHH

        n_layer = new_profile.shape[0] - 1  # exclude bedrock

        input_accel = self.input_motion.accel.copy()

        # On 05/26/2019, confirmed with MATLAB SeismoSoil that this is correct:
        if self.boundary == 'elastic':
            input_accel[:, 1] /= 2  # convert to incident motion

        t = input_accel[:, 0]
        nt_out = len(t)

        # --------- Create a dummy "curves" for Fortran -----------------------
        mgc, _ = self.G_param.construct_curves(
            strain_in_pct=strain_in_pct, curve_type='ggmax'
        )
        _, mdc = self.xi_param.construct_curves(
            strain_in_pct=strain_in_pct, curve_type='xi'
        )
        mgdc = Multiple_GGmax_Damping_Curves(mgc_and_mdc=(mgc, mdc))
        curves = mgdc.get_curve_matrix()

        # --------- Prepare tabk.dat file -------------------------------------
        if hlp.detect_OS() == 'Windows':
            exec_ext = 'exe'
        elif hlp.detect_OS() == 'Darwin':
            exec_ext = 'mac'
        elif hlp.detect_OS() == 'Linux':
            exec_ext = 'unix'
        else:
            raise ValueError('Unknown operating system.')

        package_path = importlib.resources.files('PySeismoSoil')
        dir_exec_files = str(package_path / 'exec_files')
        sim_path = pathlib.Path(sim_dir)
        shutil.copy(pathlib.Path(dir_exec_files) / f'NLHH.{exec_ext}', sim_dir)
        np.savetxt(str(sim_path / 'tabk.dat'), tabk, delimiter='\t')

        # -------- Prepare control.dat file -----------------------------------
        (sim_path / 'control.dat').write_text(
            f'{f_max:6.1f} {ppw:6.0f} {n_dt:6.0f} {n_bound:6.0f}'
            f' {n_layer:6.0f} {nt_out:10.0f} {n_ma:6.0f} {N_spr:6.0f}'
            f' {N_obs:6.0f}',
            encoding='utf-8',
        )

        # -------- Write data to files for the Fortran kernel to read ---------
        np.savetxt(str(sim_path / 'profile.dat'), new_profile)
        np.savetxt(str(sim_path / 'incident.dat'), input_accel)
        np.savetxt(str(sim_path / 'curve.dat'), curves)
        np.savetxt(
            str(sim_path / 'HH_G.dat'),
            self.G_param.serialize_to_2D_array(),
        )
        np.savetxt(
            str(sim_path / 'HH_x.dat'),
            self.xi_param.serialize_to_2D_array(),
        )

        # ------- Execute Fortran kernel --------------------------------------
        # The kernel shows its progress on stdout (captured only on Linux when
        # not `verbose`), and its errors (such as "forrtl: severe ...") on
        # stderr, which is captured for the error message below.
        cwd = pathlib.Path.cwd()
        os.chdir(sim_dir)
        try:
            if hlp.detect_OS() == 'Windows':
                # Without a console (such as in IDLE, or with `pythonw.exe`),
                # there is no stdout to inherit. As stderr is redirected,
                # `subprocess` would then give the kernel a closed pipe as its
                # stdout, and the kernel fails when it cannot write to stdout.
                no_console = sys.__stdout__ is None
                kernel = subprocess.run(
                    'NLHH.exe',  # noqa: S607
                    stdout=subprocess.DEVNULL if no_console else None,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            elif hlp.detect_OS() == 'Darwin':
                current_status = pathlib.Path('NLHH.mac').stat().st_mode
                pathlib.Path('NLHH.mac').chmod(
                    current_status | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
                )
                kernel = subprocess.run(
                    './NLHH.mac',
                    stdout=True,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            elif hlp.detect_OS() == 'Linux':
                current_status = pathlib.Path('NLHH.unix').stat().st_mode
                pathlib.Path('NLHH.unix').chmod(
                    current_status | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
                )
                if verbose:
                    kernel = subprocess.run(
                        './NLHH.unix',
                        stdout=True,
                        stderr=subprocess.PIPE,
                        check=False,
                    )
                else:
                    kernel = subprocess.run(
                        './NLHH.unix', capture_output=True, check=False
                    )
            else:
                raise ValueError('Unknown operating system.')

            if kernel.returncode != 0:
                error_output = kernel.stderr.decode(errors='replace').strip()
                raise ValueError(
                    f'The nonlinear kernel (NLHH.{exec_ext}) failed with exit'
                    f' status {kernel.returncode}, so the simulation has no'
                    f' results. Its files are kept in {sim_dir}. Error output'
                    f' of the kernel:\n{error_output or "(none)"}'
                )

            # After a successful run, show what the kernel wrote to stderr
            # (such as a note from the Fortran runtime), unless its stdout is
            # captured too (on Linux when not `verbose`)
            if kernel.stderr and kernel.stdout is None:
                kernel_note = kernel.stderr.decode(errors='replace')
                print(kernel_note, end='', file=sys.stderr)

            if verbose:
                print('Simulation finished. Now post processing.')

            # ------------ Post-process files ---------------------------------
            layer_boundary_depth = np.genfromtxt('node_depth.dat').T
            layer_midpoint_depth = np.genfromtxt('layer_depth.dat').T
            out_a = np.genfromtxt('out_a.dat')
            out_v = np.genfromtxt('out_v.dat')
            out_d = np.genfromtxt('out_d.dat')
            out_gamma = np.genfromtxt('out_gamma.dat')
            out_tau = np.genfromtxt('out_tau.dat')

            dat_files = pathlib.Path().glob('*.dat')
            for dat_file in dat_files:
                pathlib.Path(dat_file).unlink()

            if hlp.detect_OS() == 'Windows':
                pathlib.Path('NLHH.exe').unlink()
            elif hlp.detect_OS() == 'Darwin':
                pathlib.Path('NLHH.mac').unlink()
            elif hlp.detect_OS() == 'Linux':
                pathlib.Path('NLHH.unix').unlink()
            else:
                raise ValueError('Unknown operating system.')
        finally:
            os.chdir(cwd)

        # max of every column (i.e., layer)
        max_a = np.max(np.abs(out_a), axis=0).T
        max_v = np.max(np.abs(out_v), axis=0).T
        max_d = np.max(np.abs(out_d), axis=0).T
        max_gamma = np.max(np.abs(out_gamma), axis=0).T
        max_tau = np.max(np.abs(out_tau), axis=0).T

        max_avd = np.column_stack((layer_boundary_depth, max_a, max_v, max_d))
        max_gt = np.column_stack((layer_midpoint_depth, max_gamma, max_tau))

        accel_surface = out_a[:, 0]
        accel_surface_2col = np.column_stack((t, accel_surface))
        tf_unsmoothed = sig.calc_transfer_function(
            self.input_motion.accel,
            accel_surface_2col,
            amplitude_only=False,
        )
        tf_smoothed = sig.calc_transfer_function(
            self.input_motion.accel,
            accel_surface_2col,
            amplitude_only=True,
            smooth_signal=True,
        )

        # ------------ Create sim_results object and plot and/or save ---------
        sim_results = Simulation_Results(
            self.input_motion,
            Ground_Motion(accel_surface_2col, unit='m'),
            Vs_Profile(new_profile, density_unit='g/cm^3'),
            max_a_v_d=max_avd,
            max_strain_stress=max_gt,
            trans_func=Frequency_Spectrum(tf_unsmoothed),
            trans_func_smoothed=Frequency_Spectrum(tf_smoothed),
            time_history_accel=out_a,
            time_history_veloc=out_v,
            time_history_displ=out_d,
            time_history_strain=out_gamma,
            time_history_stress=out_tau,
            motion_name=motion_name,
            output_dir=sim_dir,
        )

        if verbose:
            print('Done.')

        if show_fig:
            sim_results.plot(save_fig=save_fig, amplif_func_ylog=True)

        if save_txt:
            sim_results.to_txt(
                save_full_time_history=save_full_time_history,
                verbose=verbose,
            )

        if not save_txt and not save_fig and remove_sim_dir:
            os.removedirs(sim_dir)
            if verbose:
                print(f'`sim_dir` ({sim_dir}) removed.')

        return sim_results
