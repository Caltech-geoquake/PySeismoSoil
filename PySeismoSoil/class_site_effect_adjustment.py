from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from PySeismoSoil import helper_site_response as sr
from PySeismoSoil.class_ground_motion import Ground_Motion
from PySeismoSoil.class_site_factors import MIN_Z1_M, Site_Factors

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class Site_Effect_Adjustment:
    """
    Adjusts rock-outcrop ground motions by applying site effect adjustment
    using the SAG19 site factors.

    Parameters
    ----------
    input_motion : Ground_Motion
        Input ground motion.
    Vs30_in_meter_per_sec : float
        Vs30 values in SI unit.
    z1_in_m : float | None, default=None
        z1 (basin depth) in meters. If ``None``, it will be estimated from Vs30
        using an empirical correlation (see ``calc_z1_from_Vs30()`` function in
        ``helper_site_response.py``). If the estimate is below 8 m, which is
        the smallest z1 for which there are site factors (this happens when
        Vs30 is above about 945.8 m/s), 8 m is used instead.
    ampl_method : Literal['nl_hh', 'eq_hh'], default='nl_hh'
        Which site response simulation method was used to calculate the
        amplification factors. 'nl_hh' uses the results from nonlinear site
        response simulation, which is recommended.
    lenient : bool, default=False
        Whether to accept Vs30, z1, and PGA values outside the valid range. If
        ``False``, such values raise a ``ValueError``. If ``True``, they are
        treated as the closest boundary values (e.g., Vs30 = 170 m/s is treated
        as 175 m/s). This option does not apply to invalid Vs30-z1
        combinations, which always raise a ``ValueError``.

    Attributes
    ----------
    input_motion : Ground_Motion
        Same as the input parameter ``input_motion``.
    Vs30 : float
        Vs30 of the site (Unit: m/s).
    z1 : float
        z1 (basin depth) of the site (Unit: m). It is the input parameter
        ``z1_in_m``, or the estimated value (at least 8 m) if ``z1_in_m`` is
        ``None``.
    PGA_in_g : float
        Peak ground acceleration of the input motion (Unit: g).
    site_factor : Site_Factors
        Site factors object for the given Vs30, z1, and PGA values.

    Raises
    ------
    TypeError
        When input arguments do not have correct type
    ValueError
        When the value of ``ampl_method`` is not one of {'nl_hh', 'eq_hh'}
    """

    input_motion: Ground_Motion
    Vs30: float
    z1: float
    PGA_in_g: float
    site_factor: Site_Factors

    def __init__(
            self,
            input_motion: Ground_Motion,
            Vs30_in_meter_per_sec: float,
            z1_in_m: float | None = None,
            ampl_method: Literal['nl_hh', 'eq_hh'] = 'nl_hh',
            *,
            lenient: bool = False,
    ) -> None:
        if not isinstance(input_motion, Ground_Motion):
            raise TypeError('`input_motion` must be of class `Ground_Motion`.')

        if not isinstance(Vs30_in_meter_per_sec, (int, float, np.number)):
            msg = (
                '`Vs30_in_meter_per_sec` must be int, float, or numpy.number.'
            )
            raise TypeError(msg)

        if not isinstance(z1_in_m, (int, float, np.number, type(None))):
            msg = '`z1_in_m` must be int, float, numpy.number, or None.'
            raise TypeError(msg)

        if ampl_method not in {'nl_hh', 'eq_hh'}:
            raise ValueError("Currently, only 'nl_hh' and 'eq_hh' are valid.")

        if z1_in_m is None:
            # The estimate is slightly below the smallest valid z1 when Vs30 is
            # close to its upper limit (e.g., 7.9 m for 950 m/s)
            z1_in_m = max(
                sr.calc_z1_from_Vs30(Vs30_in_meter_per_sec), float(MIN_Z1_M)
            )

        PGA_in_g = input_motion.pga_in_g

        site_factor = Site_Factors(
            Vs30_in_meter_per_sec,
            z1_in_m,
            PGA_in_g,
            lenient=lenient,
        )

        self.input_motion = input_motion
        self.Vs30 = Vs30_in_meter_per_sec
        self.z1 = z1_in_m
        self.PGA_in_g = PGA_in_g
        self.site_factor = site_factor
        self._lenient = lenient
        self._ampl_method = ampl_method

    def run(
            self,
            *,
            show_fig: bool = False,
            dpi: float = 100,
            return_fig_obj: bool = False,
    ) -> tuple[Ground_Motion, Figure | None, Axes | None]:
        """
        Run the site effect adjustment by querying the SAG19 site factors.

        Parameters
        ----------
        show_fig : bool, default=False
            Whether to show a figure demonstrating how the adjustment works.
        dpi : float, default=100
            Desired DPI for the figure; only effective when ``show_fig`` is
            ``True``.
        return_fig_obj : bool, default=False
            Whether to return the figure and axes objects.

        Returns
        -------
        output_motion : Ground_Motion
            Output ground motion with site effects included.
        fig : Figure | None
            The figure object.
        ax : Axes | None
            The axes object.
        """
        fig = None
        ax = None

        sf = self.site_factor
        af = sf.get_amplification(method=self._ampl_method, Fourier=True)
        phf = sf.get_phase_shift(method='eq_hh')  # only `eq_hh` is valid

        if not np.allclose(af.freq, phf.freq):
            print(
                'Warning in Site_Effect_Adjustment.run(): the frequency '
                'arrays of the amplification factor '
                'and the phase factor are not identical---something may '
                'be wrong in class_site_factors.py.',
            )

        if af.iscomplex:
            print(
                'Warning in Site_Effect_Adjustment.run(): the '
                'amplification factor is complex, rather than '
                'real---something may be wrong in class_site_factors.py',
            )

        if phf.iscomplex:
            print(
                'Warning in Site_Effect_Adjustment.run(): the phase '
                'factor is complex, rather than '
                'real---something may be wrong in class_site_factors.py',
            )

        freq = af.freq
        amp_tf = af.spectrum
        phase_tf = phf.spectrum

        accel_in = self.input_motion.accel  # acceleration in m/s/s
        result = sr.amplify_motion(
            accel_in,
            (freq, (amp_tf, phase_tf)),
            show_fig=show_fig,
            dpi=dpi,
            return_fig_obj=show_fig,
            extrap_tf=True,
        )
        if show_fig:
            accel_out, fig, ax = result
            ax[0].set_ylabel('Accel. [m/s/s]')
            ax[0].set_title(
                f'$V_{{S30}}$={self.Vs30:.1f}m/s, $z_1$={self.z1:.1f}m,'
                rf' $\mathrm{{PGA}}_{{\mathrm{{input}}}}$='
                f'{self.PGA_in_g:.3g}$g$',
            )
            ax[1].set_ylabel('Amplif. factor')
            ax[2].set_ylabel('Phase factor [rad]')
        else:
            accel_out = result[0]

        output_motion = Ground_Motion(accel_out, unit='m')
        if return_fig_obj:
            if not show_fig:
                fig, ax = None, None

            return output_motion, fig, ax

        return output_motion, None, None
