"""Vs profile class."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from PySeismoSoil import helper_generic as hlp
from PySeismoSoil import helper_site_response as sr
from PySeismoSoil.class_frequency_spectrum import Frequency_Spectrum

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

# Allowed units of mass density
DensityUnit = Literal['kg/m^3', 'g/cm^3', 'kg/m3', 'g/cm3']

# One ``numpy.savetxt()``-style format specifier for each column of a (full)
# Vs profile: thickness, Vs, damping, density, and material number
PrecisionSpecifiers = tuple[str, str, str, str, str]

# Default precision of each column when writing a Vs profile to a text file
DEFAULT_PRECISION: PrecisionSpecifiers = ('%.2f', '%.2f', '%.4g', '%.5g', '%d')


class Vs_Profile:
    r"""
    Class implementation of a Vs profile.

    Parameters
    ----------
    data : str | np.ndarray
        - If str: the full file name on the hard drive containing the data.
        - If np.ndarray: the numpy array containing the Vs profile data. It
          can have an integer type, and it is not changed (the unit
          conversions are done on a copy).

        The provided data needs to have either 2 or 5 columns.

        The correct format for a Vs profile should be:

         +---------------+----------+---------+---------+-----------------+
         | Thickness (m) | Vs (m/s) | Damping | Density | Material Number |
         +===============+==========+=========+=========+=================+
         |      ...      |   ...    |   ...   |   ...   |      ...        |
         +---------------+----------+---------+---------+-----------------+

        Note that the surface layer is recommended to have a thickness of at
        least 1.0 meter, to ensure realistic overburden pressure.

        (The "material numbers" are integer indices that map each layer to
        their G/Gmax and damping curves.)

    damping_unit : Literal['1', '%'], default='1'
        The unit for the damping ratio in ``data``. It only applies to 5-column
        data.
    density_unit : DensityUnit, default='kg/m^3'
        The unit for the mass density of soils in ``data``. It can be 'kg/m^3',
        'g/cm^3', 'kg/m3', or 'g/cm3'. It only applies to 5-column data.
    sep : str, default='\t'
        Delimiter character for reading the text file. If ``data`` is supplied
        as a numpy array, this parameter is ignored.
    add_halfspace : bool, default=False
        If ``True``, add a "half space" (represented by a layer of 0 m
        thickness) at the bottom of the profile, if such a layer does not
        already exist. The half space has material number 0. If the layer above
        it has material number 0 too, that layer gets a new material number
        (the largest one plus 1), as in ``truncate()``.
    xi_rho_formula : Literal[1, 2, 3], default=3
        The formula identifier to determine damping and mass density. See the
        documentation of ``helper_site_response.get_xi_rho()`` for the
        definitions of these three identifiers.
    **kwargs_to_genfromtxt : dict[Any, Any]
        Any extra keyword arguments will be passed to ``numpy.genfromtxt()``
        function for loading the data from the hard drive (if applicable).

    Attributes
    ----------
    vs_profile : np.ndarray
        The full 5-column Vs profile data. If the supplied Vs profile only has
        2 columns, damping and density and material numbers are automatically
        filled in. The damping always has the unit 1 (not %), and the density
        always has the unit kg/m^3, regardless of ``damping_unit`` and
        ``density_unit``.
    vs30 : float
        The Vs30 value of this profile. (Definition of Vs30: reciprocal of the
        weighted average travel time through the top 30 m.) Unit: m/s.
    damping_unit : str
        Same meaning as the input parameter. (It is not the unit of the damping
        in ``vs_profile``.)
    density_unit : str
        Same meaning as the input parameter. (It is not the unit of the density
        in ``vs_profile``.)
    z_max : float
        Maximum depth of the profile. Unit: m.
    n_layer : int
        Number of soil layers (not including the half space).

    Raises
    ------
    TypeError
        When the value of ``data`` is not a string or numpy array
    ValueError
        When the value of input arguments is incorrect or invalid
    """

    vs_profile: np.ndarray
    vs30: float
    damping_unit: str
    density_unit: str
    z_max: float
    n_layer: int

    def __init__(  # noqa: C901, PLR0915
            self,
            data: str | np.ndarray,
            *,
            damping_unit: Literal['1', '%'] = '1',
            density_unit: DensityUnit = 'kg/m^3',
            sep: str = '\t',
            add_halfspace: bool = False,
            xi_rho_formula: Literal[1, 2, 3] = 3,
            **kwargs_to_genfromtxt: dict[Any, Any],
    ) -> None:
        if isinstance(data, str):  # "data" is a file name
            self._path_name, self._file_name = os.path.split(data)
            data_ = np.genfromtxt(data, delimiter=sep, **kwargs_to_genfromtxt)
        elif isinstance(data, np.ndarray):
            data_ = data
            self._path_name, self._file_name = None, None
        else:
            raise TypeError('`data` must be a file name or a numpy array.')

        hlp.check_Vs_profile_format(data_)

        # A float copy, so that the unit conversions below don't change the
        # caller's array, and work for an integer array
        data_ = np.array(data_, dtype=float)

        if damping_unit not in {'1', '%'}:
            raise ValueError("`damping_unit` must be '1' or '%'.")

        if density_unit not in {'kg/m^3', 'g/cm^3', 'kg/m3', 'g/cm3'}:
            raise ValueError("`density_unit` must be 'kg/m^3' or 'g/cm^3'.")

        thk = data_[:, 0]
        vs = data_[:, 1]
        n_layer_tmp, n_col = data_.shape

        if n_col == hlp.NUM_COLUMNS_THICKNESS_AND_VS:
            xi, rho = sr.get_xi_rho(vs, formula_type=xi_rho_formula)
            if thk[-1] == 0:  # last layer is an "infinity" layer
                material_number = np.append(np.arange(1, n_layer_tmp), [0])
            else:
                material_number = np.arange(1, n_layer_tmp + 1)

            # If surface layer has a thickness less than 1.0 meter
            if thk[0] < 1.0:
                print(
                    'Warning in initializing Vs_Profile: surface layer '
                    f'thickness lower than 1.0 m (user provided = {thk[0]}).',
                    'May result in unrealistic surface layer overburden'
                    ' pressure.',
                )

            full_data = np.column_stack((thk, vs, xi, rho, material_number))
        else:  # 5 columns, as checked by `check_Vs_profile_format()`
            xi = data_[:, 2]
            rho = data_[:, 3]
            if (
                density_unit in {'kg/m^3', 'kg/m3'}
                and min(rho) <= hlp.MIN_PLAUSIBLE_DENSITY_KG_M3
            ):
                print(
                    'Warning in initializing Vs_Profile: min(density) is '
                    f'lower than {hlp.MIN_PLAUSIBLE_DENSITY_KG_M3:,} kg/m^3. '
                    'Possible error.',
                )
            elif density_unit in {'g/cm^3', 'g/cm3'} and min(rho) <= 1.0:
                print(
                    'Warning in initializing Vs_Profile: min(density) is '
                    'lower than 1.0 g/cm^3. Possible error.',
                )

            if damping_unit == '1' and max(xi) > 1:
                print(
                    'Warning in initializing Vs_Profile: max(damping) '
                    'larger than 100%. Possible error.',
                )

            if density_unit in {'g/cm^3', 'g/cm3'}:
                data_[:, 3] *= 1000.0  # g/cm^3 --> kg/m^3

            if damping_unit == '%':
                data_[:, 2] /= 100.0  # percent --> 1

            full_data = data_

        if add_halfspace and thk[-1] != 0:
            last_row = full_data[-1, :]
            half_space = last_row.copy()
            half_space[0] = 0  # set thickness to 0 meters
            half_space[4] = 0  # set material number to 0

            # The old last layer is no longer the last layer, so it needs a
            # positive material number (as in `truncate()`)
            if full_data[-1, 4] == 0:
                full_data[-1, 4] = np.max(full_data[:, 4]) + 1

            full_data = np.vstack((full_data, half_space))

        # The private arrays are views of `self.vs_profile`
        thk, vs, xi, rho, material_number = full_data.T

        self._thk = thk
        self._vs = vs
        self._xi = xi
        self._rho = rho
        self._material_number = material_number
        self.vs_profile = full_data
        self.vs30 = sr.calc_Vs30(full_data)
        self.damping_unit = damping_unit
        self.density_unit = density_unit
        self.z_max = np.sum(thk)
        self.n_layer = len(vs) - 1 if thk[-1] == 0 else len(vs)

    def __repr__(self) -> str:
        """Define a presentation of the basic info of a Vs profile."""
        text = '\n----------+----------+-------------+------------------+--------------\n'  # noqa: E501
        text += '  Thk [m] | Vs [m/s] | Damping [%] | Density [kg/m^3] | Material No. \n'  # noqa: E501
        text += '----------+----------+-------------+------------------+--------------\n'  # noqa: E501

        n_layer_all, _ = self.vs_profile.shape
        for j in range(n_layer_all):
            text += '{:^10}|'.format(f'{self.vs_profile[j, 0]:.2f}')
            text += '{:^10}|'.format(f'{self.vs_profile[j, 1]:.1f}')
            text += '{:^13}|'.format(f'{self.vs_profile[j, 2] * 100.0:.3f}')
            text += '{:^18}|'.format(f'{self.vs_profile[j, 3]:.1f}')
            text += '{:^14}'.format(f'{int(self.vs_profile[j, 4])}')
            text += '\n'

        text += '----------+----------+-------------+------------------+--------------\n'  # noqa: E501
        text += f'\n(Vs30 = {self.vs30:.1f} m/s)\n'

        return text

    def plot(
            self,
            fig: Figure | None = None,
            ax: Axes | None = None,
            figsize: tuple[float, float] = (2.6, 3.2),
            dpi: float = 100,
            **kwargs: dict[Any, Any],
    ) -> tuple[Figure, Axes, Line2D]:
        """
        Plot Vs profile.

        Parameters
        ----------
        fig : Figure | None, default=None
            Figure object. If None, a new figure will be created.
        ax : Axes | None, default=None
            Axes object. If None, a new axes will be created.
        figsize : tuple[float, float], default=(2.6, 3.2)
            Figure size in inches, as a tuple of two numbers. The figure size
            of ``fig`` (if not ``None``) will override this parameter.
        dpi : float, default=100
            Figure resolution. The dpi of ``fig`` (if not ``None``) will
            override this parameter.
        **kwargs : dict[Any, Any]
            Extra keyword arguments to be passed to the function
            ``helper_site_response.plot_Vs_profile()``.

        Returns
        -------
        fig : Figure
            The figure object being created or being passed into this function.
        ax : Axes
            The axes object being created or being passed into this function.
        h_line : Line2D
            The line object.
        """
        if self._file_name:
            title_text = self._file_name
        elif 'title' in kwargs:
            title_text = kwargs['title']
            kwargs.pop('title')
        else:
            title_text = None

        fig, ax, hl = sr.plot_Vs_profile(
            self.vs_profile,
            title=title_text,
            fig=fig,
            ax=ax,
            figsize=figsize,
            dpi=dpi,
            **kwargs,
        )
        return fig, ax, hl

    def get_ampl_function(
            self,
            *,
            show_fig: bool = False,
            freq_resolution: float = 0.05,
            fmax: float = 30.0,
    ) -> tuple[Frequency_Spectrum, Frequency_Spectrum, Frequency_Spectrum]:
        """
        Get amplification function of the Vs profile. The last row of the
        profile is used as the half space, whatever its thickness is.

        Parameters
        ----------
        show_fig : bool, default=False
            Whether show figures of the amplification function.
        freq_resolution : float, default=0.05
            Frequency resolution of the frequency spectrum.
        fmax : float, default=30.0
            Maximum frequency of interest. The frequencies are from
            ``freq_resolution`` up to ``fmax`` (included if it is a multiple of
            ``freq_resolution``), in steps of ``freq_resolution``.

        Returns
        -------
        af_RO : Frequency_Spectrum
            Amplification function between soil surface and rock outcrop.
        af_BH : Frequency_Spectrum
            Amplification function between soil surface and borehole.
        af_IN : Frequency_Spectrum
            Amplification function between soil surface and incident motion.
        """
        freq, af_ro, _, _f0_ro, af_in, _, af_bh, _, _f0_bh = sr.linear_tf(
            self.vs_profile,
            show_fig=show_fig,
            fmax=fmax,
            freq_resolution=freq_resolution,
        )
        af_RO = Frequency_Spectrum(np.column_stack((freq, af_ro)))
        af_BH = Frequency_Spectrum(np.column_stack((freq, af_bh)))
        af_IN = Frequency_Spectrum(np.column_stack((freq, af_in)))
        return af_RO, af_BH, af_IN

    def get_transfer_function(
            self,
            *,
            show_fig: bool = False,
            freq_resolution: float = 0.05,
            fmax: float = 30.0,
    ) -> tuple[Frequency_Spectrum, Frequency_Spectrum, Frequency_Spectrum]:
        """
        Get transfer function (complex-valued) of the Vs profile. The last row
        of the profile is used as the half space, whatever its thickness is.

        Parameters
        ----------
        show_fig : bool, default=False
            Whether show figures of the transfer function.
        freq_resolution : float, default=0.05
            Frequency resolution of the frequency spectrum.
        fmax : float, default=30.0
            Maximum frequency of interest. The frequencies are from
            ``freq_resolution`` up to ``fmax`` (included if it is a multiple of
            ``freq_resolution``), in steps of ``freq_resolution``.

        Returns
        -------
        tf_RO : Frequency_Spectrum
            Transfer function between soil surface and rock outcrop.
        tf_BH : Frequency_Spectrum
            Transfer function between soil surface and borehole.
        tf_IN : Frequency_Spectrum
            Transfer function between soil surface and incident motion.
        """
        freq, _, tf_ro, _f0_ro, _, tf_in, _, tf_bh, _f0_bh = sr.linear_tf(
            self.vs_profile,
            show_fig=show_fig,
            fmax=fmax,
            freq_resolution=freq_resolution,
        )

        tf_RO = Frequency_Spectrum(np.column_stack((freq, tf_ro)))
        tf_BH = Frequency_Spectrum(np.column_stack((freq, tf_bh)))
        tf_IN = Frequency_Spectrum(np.column_stack((freq, tf_in)))
        return tf_RO, tf_BH, tf_IN

    def get_f0_RO(self) -> float:
        """
        Return the rock-outcrop fundamental frequency. The last row of the
        profile is used as the half space, whatever its thickness is.

        Returns
        -------
        f0_RO : float
            Rock-outcrop fundamental frequency.
        """
        return self.get_ampl_function(show_fig=False)[0].get_f0()

    def get_f0_BH(self) -> float:
        """
        Return the borehole fundamental frequency. The last row of the profile
        is used as the half space, whatever its thickness is.

        Returns
        -------
        f0_BH : float
            Borehole fundamental frequency.
        """
        return self.get_ampl_function(show_fig=False)[1].get_f0()

    def get_depth_array(self) -> np.ndarray:
        """
        Return the depth array.

        Returns
        -------
        dep : np.ndarray
            The depth array of the Vs profile.
        """
        return sr.thk2dep(self._thk)

    def truncate(
            self,
            depth: float | None = None,
            Vs: float = 1000.0,
    ) -> Vs_Profile:
        """
        Truncate Vs profile at a given ``depth``.

        The truncated profile is "glued" to a given ``Vs``.

        Parameters
        ----------
        depth : float | None, default=None
            The depth at which to truncate the original Vs profile. It can be
            deeper than z_max (total depth).
        Vs : float, default=1000.0
            The velocity of the bedrock.

        Returns
        -------
        truncated : Vs_Profile
            The truncated Vs profile, as a new object. This profile is not
            changed.

        Raises
        ------
        ValueError
            When the value of the input argument is incorrect or invalid
        """
        if depth is None or depth <= 0:
            raise ValueError('`depth` needs to be a positive number.')

        if Vs is None or Vs <= 0:
            raise ValueError('`Vs` needs to be a positive number.')

        # Copies of the rows, so that changing the thickness of the last row
        # below does not change this profile
        profile_ = []
        total_depth = 0
        for j in range(len(self._vs)):
            if total_depth + self._thk[j] >= depth:
                last_thk = depth - total_depth
                last_row = self.vs_profile[j, :].copy()
                last_row[0] = last_thk
                profile_.append(last_row)
                break

            profile_.append(self.vs_profile[j, :].copy())
            total_depth += self._thk[j]
        else:  # `depth` > total depth of the current profile
            last_thk = profile_[-1][0]  # thickness of the original last layer

            # extend to `depth`
            profile_[-1][0] = depth + last_thk - total_depth

        xi, rho = sr.get_xi_rho(np.array([Vs]))
        if isinstance(xi, np.ndarray):  # xi and rho are 1D numpy arrays
            bedrock = [0, Vs, xi[0], rho[0], 0]
        else:  # just numbers
            bedrock = [0, Vs, xi, rho, 0]

        profile_.append(bedrock)  # add half space whose Vs is `Vs`
        profile_ = np.array(profile_)

        # last "material number" before appending is 0
        if profile_[-2, -1] == 0:
            # require add'l material
            profile_[-2, -1] = np.max(profile_[:, -1]) + 1

        return Vs_Profile(profile_)

    def query_Vs_at_depth(
            self,
            depth: float | np.ndarray,
            *,
            as_profile: bool = False,
            show_fig: bool = False,
    ) -> float | np.ndarray | Vs_Profile:
        """
        Query Vs values at given ``depth`` values.

        If the given depth values happen to be at layer interfaces, return the
        Vs of the layer *below* the interface.

        Parameters
        ----------
        depth : float | np.ndarray
            Value(s) of depths to query the Vs value at. Unit should be m.
        as_profile : bool, default=False
            If ``True``, return a Vs profile object. If False, only return the
            array of Vs.
        show_fig : bool, default=False
            Whether to show a figure

        Returns
        -------
        vs_array : float | np.ndarray | Vs_Profile
            Vs values corresponding to the given depths. Its type depends on
            the type of ``depth``.

        Raises
        ------
        ValueError
            When the values of some input arguments are incorrect or invalid
        """
        (
            vs_queried,
            is_scalar,
            has_duplicate_values,
            is_sorted,
        ) = sr.query_Vs_at_depth(
            self.vs_profile,
            depth,
        )

        if as_profile:
            if not is_sorted:
                raise ValueError(
                    'If `as_profile` is set to True, the given '
                    '`depth` needs to be monotonically increasing.',
                )

            if has_duplicate_values:
                raise ValueError(
                    'If `as_profile` is set to True, the given '
                    '`depth` should not contain duplicate values.',
                )

        if as_profile:
            if not np.any(depth == 0):
                thk_array = sr.dep2thk(np.append([0], depth))
                vs_queried = np.append(vs_queried[0:1], vs_queried)
            else:
                # `depth` has been guaranteed to be sorted with no duplicates
                thk_array = sr.dep2thk(depth)

            vs_ = np.column_stack((thk_array, vs_queried))

            if show_fig:
                fig, ax, _ = self.plot()
                sr.plot_Vs_profile(vs_, fig=fig, ax=ax, c='orange', alpha=0.75)

            # A halfspace is already implicitly added by sr.depth2thk()
            return Vs_Profile(vs_, add_halfspace=False)

        if show_fig:
            self._plot_queried_Vs(vs_queried, depth)

        if is_scalar:
            return float(vs_queried[0])

        return vs_queried

    def query_Vs_given_thk(
            self,
            thk: float | np.ndarray,
            n_layers: int | None = None,
            *,
            as_profile: bool = False,
            at_midpoint: bool = True,
            add_halfspace: bool = True,
            show_fig: bool = False,
    ) -> np.ndarray | Vs_Profile:
        """
        Query Vs values from a thickness layer ``thk``.

        The starting point of querying is the ground surface.

        Parameters
        ----------
        thk : float | np.ndarray
            Thickness array, or a single value that means a constant thickness.
        n_layers : int | None, default=None
            Number of layers to query. This parameter has no effect if ``thk``
            is a numpy array (because the number of layers can be inferred from
            ``thk``). If ``None``, it is automatically inferred from ``thk``
            and the maximum depth of the profile.
        as_profile : bool, default=False
            If ``True``, return a Vs profile object. If ``False``, only return
            the array of Vs.
        at_midpoint : bool, default=True
            If ``True``, the Vs values are queried at the mid-point depths of
            each layer. If ``False``, at the top of each layer.
        add_halfspace : bool, default=True
            If ``True``, add a "half space" (represented by a layer of 0 m
            thickness) at the bottom, if such a layer does not already exist.
        show_fig : bool, default=False
            Whether to show a figure

        Returns
        -------
        vs_array : np.ndarray | Vs_Profile
            Vs values corresponding to the given depths. Its type depends on
            ``as_profile``.
        """
        if n_layers is None and isinstance(thk, (int, float, np.number)):
            n_layers = int(np.ceil(self.z_max / thk))

        vs_queried, thk_array = sr.query_Vs_given_thk(
            self.vs_profile,
            thk,
            n_layers=n_layers,
            at_midpoint=at_midpoint,
        )

        if not as_profile:
            if show_fig:
                depth = sr.thk2dep(thk_array, midpoint=at_midpoint)
                self._plot_queried_Vs(vs_queried, depth)

            return vs_queried

        vs_ = np.column_stack((thk_array, vs_queried))
        if show_fig:
            fig, ax, _ = self.plot()
            sr.plot_Vs_profile(vs_, fig=fig, ax=ax, c='orange', alpha=0.75)

        return Vs_Profile(vs_, add_halfspace=add_halfspace)

    def _plot_queried_Vs(
            self,
            vs_queried: float | np.ndarray,
            depth: float | np.ndarray,
            dpi: float = 100,
    ) -> None:
        """
        Plot the queried Vs values on top of the Vs profile.

        Parameters
        ----------
        vs_queried : float | np.ndarray
            Queried Vs values.
        depth : float | np.ndarray
            Depth.
        dpi : float, default=100
            The resolution of the plot
        """
        _fig, ax, _ = self.plot(dpi=dpi)
        ax.plot(vs_queried, depth, c='red', marker='o', ls='', alpha=0.55)
        y_lim = ax.get_ylim()
        if np.max(y_lim) <= np.max(depth):
            ax.set_ylim((np.max(depth), np.min(y_lim)))

    def get_basin_depth(self, bedrock_Vs: float = 1000.0) -> float:
        """
        Query the depth of the basin as indicated in the Vs profile data.

        The basin is defined as the material whose Vs is at least
        ``bedrock_Vs``.

        Parameters
        ----------
        bedrock_Vs : float, default=1000.0
            The shear-wave velocity that you consider as the bedrock.

        Returns
        -------
        basin_depth : float
            The basin depth. If no Vs values in the profile reaches
            ``bedrock_Vs``, return total depth (bottom) of the profile.
        """
        return sr.calc_basin_depth(self.vs_profile, bedrock_Vs=bedrock_Vs)

    def get_z1(self) -> float:
        """
        Get z1 (the depth to Vs = 1000 m/s).

        Returns
        -------
        z1 : float
            The depth to Vs = 1000 m/s.
        """
        return sr.calc_z1(self.vs_profile)

    def get_slowness(self) -> np.ndarray:
        """
        Get "slowness" as a 2D numpy array (including the thickness array).

        "Slowness" is the reciprocal of wave velocity.

        Returns
        -------
        slowness : np.ndarray
            The slowness array.
        """
        slowness = np.ones_like(self.vs_profile)
        slowness[:, 0] = self.vs_profile[:, 0]
        slowness[:, 1] = 1.0 / self.vs_profile[:, 1]
        return slowness

    def output_as_km_unit(self) -> np.ndarray:
        """
        Output the Vs profile in km and km/s unit.

        Returns
        -------
        np.ndarray
            The Vs profile in km and km/s unit.
        """
        tmp = self.vs_profile.copy()
        tmp[:, 0] /= 1000.0
        tmp[:, 1] /= 1000.0
        return tmp

    def summary(self) -> None:
        """Display the Vs profile on the console and plot Vs profile."""
        print(self)
        self.plot()

    def to_txt(
            self,
            fname: str,
            sep: str = '\t',
            precision: PrecisionSpecifiers | list[str] = DEFAULT_PRECISION,
    ) -> None:
        r"""
        Write Vs profile to a text file.

        Parameters
        ----------
        fname : str
            File name (including path).
        sep : str, default='\t'
            Delimiter for the output file.
        precision : PrecisionSpecifiers | list[str], default=DEFAULT_PRECISION
            A tuple or list of precision specifiers, each for the five columns
            of the Vs profile. Default is ``DEFAULT_PRECISION``: '%.2f' for
            thickness and Vs, '%.4g' for damping, '%.5g' for density, and '%d'
            for material number.

        Raises
        ------
        TypeError
            When ``precision`` is not a tuple or a list
        ValueError
            When the length of ``precision`` is not 5
        """
        if not isinstance(precision, (tuple, list)):
            raise TypeError('precision must be a tuple or a list.')

        if len(precision) != hlp.NUM_COLUMNS_OF_FULL_VS_PROFILE:
            raise ValueError('Length of precision must be 5.')

        np.savetxt(fname, self.vs_profile, fmt=precision, delimiter=sep)
