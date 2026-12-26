from __future__ import annotations

import collections
import json
import numbers
import warnings
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, TypeAlias

import matplotlib.pyplot as plt
import numpy as np

from PySeismoSoil import helper_generic as hlp
from PySeismoSoil import helper_hh_model as hh
from PySeismoSoil import helper_mkz_model as mkz
from PySeismoSoil import helper_site_response as sr

if TYPE_CHECKING:  # to avoid circular imports
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from PySeismoSoil.class_curves import (
        Multiple_Damping_Curves,
        Multiple_GGmax_Curves,
    )

STRAIN_RANGE_PCT = np.logspace(-2, 1)

# A function that calculates shear stress from the model parameters
StressFunction = Callable[[dict[str, float], ...], np.ndarray]

# Valid ways of initializing HH_Param_Multi_Layer and MKZ_Param_Multi_Layer
HH_Param_Input: TypeAlias = (
    str | np.ndarray | list[dict[str, float]] | list['HH_Param']
)
MKZ_Param_Input: TypeAlias = (
    str | np.ndarray | list[dict[str, float]] | list['MKZ_Param']
)


class Parameter(collections.UserDict):
    """
    Class implementation of parameters for different soil constitutive models.
    Its objects have dictionary-like behaviors. The keys in the dictionary are
    the parameter names (such as "gamma_ref", "Gmax").

    Inheriting from this base class provides you the ability to control the
    allowable keys that a potential user may provide, making it safer for
    subsequent computations.

    Parameters
    ----------
    param_dict : dict[str, float]
        Name-value pairs of the parameters.
    allowable_keys : set[str]
        The allowable parameter names of the constitutive model.
    func_stress : StressFunction | None, default=None
        A function to calculate shear stress from the parameters. It is called
        as ``func_stress(strain, **params)``, where ``strain`` is a numpy array
        (in absolute value, not in %), and returns a numpy array.

    Attributes
    ----------
    data : dict[str, float]
        The original data, stored as a regular dictionary.
    allowable_keys : set[str]
        Same as the input parameter.
    func_stress : StressFunction | None
        A function to calculate shear stress from the parameters.

    Raises
    ------
    TypeError
        When input arguments have invalid types
    KeyError
        When keys outside ``allowable_keys`` exist in ``param_dict``
    """

    data: dict[str, float]
    allowable_keys: set[str]
    func_stress: StressFunction | None

    def __init__(
            self,
            param_dict: dict[str, float],
            *,
            allowable_keys: set[str],
            func_stress: StressFunction | None = None,
    ) -> None:
        if not isinstance(param_dict, dict):
            raise TypeError('`param_dict` must be a dictionary.')

        if not isinstance(allowable_keys, set) or any(
            not isinstance(_, str) for _ in allowable_keys
        ):
            raise TypeError('`allowable_keys` should be a set of str.')

        if param_dict.keys() != allowable_keys:
            raise KeyError(
                'Invalid keys exist in your input data. We only'
                f' allow {allowable_keys}.',
            )

        self.allowable_keys = allowable_keys
        self.func_stress = func_stress
        super().__init__(param_dict)

    def __repr__(self) -> str:
        # Convert the NumPy scalars that `json` cannot encode (such as
        # `np.int64` and `np.float32`) to float
        return json.dumps(self.data, indent=2, default=float).replace('"', '')

    def __setitem__(self, key: str, item: float) -> None:
        if key not in self.allowable_keys:
            raise KeyError(f"The model does not have a '{key}' parameter.")

        self.data[key] = item

    def __delitem__(self, key: str) -> None:
        raise ValueError(
            'Deleting items from the parameter set is not allowed.'
        )

    def serialize(self) -> np.ndarray:
        """
        Serialize the parameter values into an array of floats. The order of
        the parameters are arbitrary, so any subclass of this class is
        recommended to override this method.

        Returns
        -------
        result : np.ndarray
            Serialized parameters.
        """
        param_array = list(self.data.values())

        return np.array(param_array)

    def get_stress(
            self, strain_in_pct: np.ndarray = STRAIN_RANGE_PCT
    ) -> np.ndarray | None:
        """
        Get the shear stress array inferred from the set of parameters

        Parameters
        ----------
        strain_in_pct : np.ndarray, default=STRAIN_RANGE_PCT
            Strain array. Must be a 1D numpy array. Unit: %

        Returns
        -------
        np.ndarray | None
            The shear stress array, with the same shape as the strain array.
            Its unit is identical to the unit of Gmax (one of the HH
            parameters).
        """
        if self.func_stress is None:
            print('You did not provide a function to calculate shear stress.')
            return None

        hlp.assert_1D_numpy_array(strain_in_pct, name='`strain_in_pct`')
        return self.func_stress(strain_in_pct / 100.0, **self.data)

    def get_GGmax(
            self, strain_in_pct: np.ndarray = STRAIN_RANGE_PCT
    ) -> np.ndarray:
        """
        Get the G/Gmax array inferred from the set of parameters

        Parameters
        ----------
        strain_in_pct : np.ndarray, default=STRAIN_RANGE_PCT
            Strain array. Must be a 1D numpy array. Unit: %

        Returns
        -------
        np.ndarray
            The G/Gmax array, with the same shape as the strain array.
        """
        tau = self.get_stress(strain_in_pct=strain_in_pct)
        if tau is None:
            print('You did not provide a function to calculate shear stress.')
            return None

        Gmax = self.data['Gmax']
        strain_in_1 = strain_in_pct / 100.0
        return sr.calc_GGmax_from_stress_strain(strain_in_1, tau, Gmax=Gmax)

    def get_damping(
            self, strain_in_pct: np.ndarray = STRAIN_RANGE_PCT
    ) -> np.ndarray:
        """
        Get the damping array inferred from the set of parameters

        Parameters
        ----------
        strain_in_pct : np.ndarray, default=STRAIN_RANGE_PCT
            Strain array. Must be a 1D numpy array. Unit: %

        Returns
        -------
        result : np.ndarray
            The damping array (unit: %), with the same shape as the strain
            array
        """
        if self.func_stress is None:
            print('You did not provide a function to calculate shear stress.')
            return None

        damping_in_1 = sr.calc_damping_from_param(
            self.data,
            strain_in_pct / 100.0,
            self.func_stress,
        )
        return damping_in_1 * 100

    def plot_curves(
            self,
            figsize: tuple[float, float] | None = None,
            dpi: float = 100,
            **kwargs_to_matplotlib: dict[Any, Any],
    ) -> tuple[Figure, list[Axes]]:
        """
        Plot G/Gmax and damping curves from the model parameters

        Parameters
        ----------
        figsize : tuple[float, float] | None, default=None
            Figure size in inches, as a tuple of two numbers. If ``None``, use
            (3, 6).
        dpi : float, default=100
            Figure resolution. If ``None``, use 100.
        **kwargs_to_matplotlib : dict[Any, Any]
            Keyword arguments to be passed to ``matplotlib.pyplot.plot()``.

        Returns
        -------
        fig : Figure
            The figure object.
        ax : list[Axes]
            A list of two axes objects.
        """
        strain = np.logspace(-4, 1)  # unit: percent
        GGmax = self.get_GGmax(strain)
        damping = self.get_damping(strain)

        if figsize is None:
            figsize = (6, 3)

        if dpi is None:
            dpi = 100

        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = [None, None]
        ax[0] = plt.subplot(121)
        ax[0].semilogx(strain, GGmax, **kwargs_to_matplotlib)
        ax[0].grid(ls=':')
        ax[0].set_xlabel('Strain [%]')
        ax[0].set_ylabel('G/Gmax')

        ax[1] = plt.subplot(122)
        ax[1].semilogx(strain, damping, **kwargs_to_matplotlib)
        ax[1].grid(ls=':')
        ax[1].set_xlabel('Strain [%]')
        ax[1].set_ylabel('Damping [%]')

        fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.5)

        return fig, ax


class HH_Param(Parameter):
    """
    Class implementation of the HH model parameters. After initialization, you
    can access/modify individual parameter values just like a dictionary.

    Parameters
    ----------
    param_dict : dict[str, float]
        Values of the HH model parameters. Acceptable key names are: gamma_t,
        a, gamma_ref, beta, s, Gmax, mu, Tmax, d

    Attributes
    ----------
    data : dict[str, float]
        HH model parameters with the keys listed above.
    allowable_keys : set[str]
        Valid parameter names of the HH model.
    """

    data: dict[str, float]
    allowable_keys: set[str]

    def __init__(self, param_dict: dict[str, float]) -> None:
        allowable_keys = {
            'gamma_t',
            'a',
            'gamma_ref',
            'beta',
            's',
            'Gmax',
            'mu',
            'Tmax',
            'd',
        }
        super().__init__(
            param_dict,
            func_stress=hh.tau_HH,
            allowable_keys=allowable_keys,
        )

    def serialize(self) -> np.ndarray:
        """
        Return an array of parameter values in the order of: {'gamma_t', 'a',
        'gamma_ref', 'beta', 's', 'Gmax', 'mu', 'Tmax', 'd'}
        """
        return hh.serialize_params_to_array(self.data)


class MKZ_Param(Parameter):
    """
    Class implementation of the MKZ model parameters. After initialization, you
    can access/modify individual parameter values just like a dictionary.

    Parameters
    ----------
    param_dict : dict[str, float]
        Values of the HH model parameters. Acceptable key names are: gamma_ref,
        s, beta, Gmax

    Attributes
    ----------
    data : dict[str, float]
        MKZ model parameters with the keys listed above.
    allowable_keys : set[str]
        Valid parameter names of the MKZ model.
    """

    data: dict[str, float]
    allowable_keys: set[str]

    def __init__(self, param_dict: dict[str, float]) -> None:
        allowable_keys = {'gamma_ref', 's', 'beta', 'Gmax'}
        super().__init__(
            param_dict,
            func_stress=mkz.tau_MKZ,
            allowable_keys=allowable_keys,
        )

    def serialize(self) -> np.ndarray:
        """
        Return an array of parameter values in the order of: {'gamma_ref', 's',
        'beta', 'Gmax'}
        """
        return mkz.serialize_params_to_array(self.data)


class Param_Multi_Layer:
    """
    Class implementation of multiple curves.

    Its behavior is similar to a list, but with a more stringent requirement:
    all elements are of the same data type, i.e., ``element_class``.

    The list-like behaviors available are:
        - indexing: foo[3]
        - slicing: foo[:4]
        - setting values: foo[2] = ...
        - length: len(foo)
        - deleting item: del foo[2]
        - checking existance: bar in foo

    Parameters
    ----------
    list_of_param_data : list[dict[str, float]] | list[Parameter]
        List of dict or a list of valid parameter class (such as ``HH_Param``),
        which contain data for parameters of each layer.
    element_class : type[Parameter]
        A class name, such as ``HH_Param``. Each element of
        ``list_of_param_dict`` will be used to initialize an object of
        ``element_class``.

    Attributes
    ----------
    element_class : type[Parameter]
        Same as the input parameter.
    param_list : list[Parameter]
        A list of param objects whose type is specified by the user.
    n_layer : int
        The number of soil layers (i.e., the length of the list).

    Raises
    ------
    TypeError
        When an element in ``list_of_param_data`` has invalid type
    """

    element_class: type[Parameter]
    param_list: list[Parameter]
    n_layer: int

    def __init__(
            self,
            list_of_param_data: list[dict[str, float]] | list[Parameter],
            *,
            element_class: type[Parameter],
    ) -> None:
        param_list: list[Parameter] = []
        for param_data in list_of_param_data:
            if isinstance(param_data, dict):
                param_list.append(element_class(param_data))
            elif isinstance(param_data, element_class):
                param_list.append(param_data)
            else:
                raise TypeError(
                    'An element in ``list_of_param_data`` has invalid type.',
                )

        self.element_class = element_class
        self.param_list = param_list

    @property
    def n_layer(self) -> int:
        """The number of soil layers (i.e., the length of the list)."""
        return len(self.param_list)

    def __contains__(self, item: Any) -> bool:
        return item in self.param_list

    def __len__(self) -> int:
        return self.n_layer

    def __setitem__(
            self,
            i: int | np.integer | slice,
            item: Parameter | Iterable[Parameter],
    ) -> None:
        if isinstance(i, slice):
            item = list(item)  # an iterable of new items
            if not all(isinstance(_, self.element_class) for _ in item):
                raise TypeError(
                    f'Each new item must be of type {self.element_class}.'
                )
        elif not isinstance(item, self.element_class):
            raise TypeError(
                f'The new `item` must be of type {self.element_class}.'
            )

        self.param_list[i] = item

    def __getitem__(
            self, i: int | np.integer | slice
    ) -> Parameter | Param_Multi_Layer:
        if isinstance(i, numbers.Integral):  # including NumPy integers
            return self.param_list[i]

        if isinstance(i, slice):
            # return an object of the same class, filled with the sliced data
            return self.__class__(self.param_list[i])

        raise TypeError(f'Indices must be integers or slices, not {type(i)}')

    def __delitem__(self, i: int | np.integer | slice) -> None:
        del self.param_list[i]

    def construct_curves(
            self,
            strain_in_pct: np.ndarray = STRAIN_RANGE_PCT,
            curve_type: str | None = None,
    ) -> tuple[Multiple_GGmax_Curves, Multiple_Damping_Curves]:
        """
        Construct G/Gmax and damping curves from parameter values.

        Parameters
        ----------
        strain_in_pct : np.ndarray, default=STRAIN_RANGE_PCT
            Strain array. Must be a 1D numpy array. Unit: %
        curve_type : str | None, default=None
            Either "ggmax" or "xi" for option to calculate only one of them.
            "None" will be returned for the other curve object in this case.

        Returns
        -------
        mgc : Multiple_GGmax_Curves
            G/Gmax curves for each soil layer.
        mdc : Multiple_Damping_Curves
            Damping curves for each soil layer.
        """
        # Importing within the method to avoid circular imports
        # (``class_curves`` imports this module when it is imported)
        from PySeismoSoil.class_curves import (  # noqa: PLC0415
            Multiple_Damping_Curves,
            Multiple_GGmax_Curves,
            Multiple_GGmax_Damping_Curves,
        )

        curves = None
        for param in self.param_list:
            GGmax = param.get_GGmax(strain_in_pct=strain_in_pct)
            damping = param.get_damping(strain_in_pct=strain_in_pct)
            if curves is None:
                curves = np.column_stack((
                    strain_in_pct,
                    GGmax,
                    strain_in_pct,
                    damping,
                ))
            else:
                curves = np.column_stack(
                    (curves, strain_in_pct, GGmax, strain_in_pct, damping),
                )

        if curve_type == 'ggmax':
            GGmax_curve_list, _ = hlp.extract_from_curve_format(
                curves,
                ensure_non_negative=False,
            )
            mgc = Multiple_GGmax_Curves(GGmax_curve_list)
            mdc = None
        elif curve_type == 'xi':
            _, damping_curves_list = hlp.extract_from_curve_format(
                curves,
                ensure_non_negative=False,
            )
            mgc = None
            mdc = Multiple_Damping_Curves(damping_curves_list)
        else:
            mgdc = Multiple_GGmax_Damping_Curves(data=curves)
            mgc, mdc = mgdc.get_MGC_MDC_objects()

        return mgc, mdc

    def serialize_to_2D_array(self) -> np.ndarray:
        """
        Serialize the parameter data to a 2D numpy array.

        The array has the layout of the parameter files that the subclass reads
        (such as "HH_x_SITE_NAME.txt" or "H4_x_SITE_NAME.txt"; see the
        docstring of the subclass), so ``save_txt()`` writes files that the
        subclass can read back.

        Returns
        -------
        param_2D_array : np.ndarray
            A 2D numpy array whose columns are parameters of each layer.
        """
        output = [self._serialize_layer(param) for param in self.param_list]
        return np.array(output).T

    @staticmethod
    def _serialize_layer(param: Parameter) -> np.ndarray:
        """
        Serialize the parameters of one layer into one column of the 2D array.

        Subclasses whose parameter files have a different layout than
        ``Parameter.serialize()`` override this method.

        Parameters
        ----------
        param : Parameter
            The parameters of one layer.

        Returns
        -------
        np.ndarray
            The column of the 2D array for this layer.
        """
        return param.serialize()

    def save_txt(
            self,
            filename: str,
            precision: str = hlp.PARAM_FILE_PRECISION,
            sep: str = '\t',
            **kw_to_savetxt: dict[Any, Any],
    ) -> None:
        r"""
        Save data as text file.

        Parameters
        ----------
        filename : str
            File name (including path) of the output file.
        precision : str, default=hlp.PARAM_FILE_PRECISION
            Precision of the numbers to be saved. The default (``'%.6g'``) is
            the same as in the files that the curve-fitting methods (such as
            ``get_all_HH_x_params()``) save.
        sep : str, default='\t'
            Delimiter identifier.
        **kw_to_savetxt : dict[Any, Any]
            Additional keyword arguments to pass to ``numpy.savetxt()``.
        """
        param_2D_array = self.serialize_to_2D_array()
        np.savetxt(
            filename,
            param_2D_array,
            fmt=precision,
            delimiter=sep,
            **kw_to_savetxt,
        )


class HH_Param_Multi_Layer(Param_Multi_Layer):
    r"""
    Class implementation of multiple sets of HH parameters for multiple layers.

    Its behavior is similar to a list, but with a more stringent requirement:
    all elements are of the same data type, i.e., HH_Param.

    The list-like behaviors available are:
        - indexing: foo[3]
        - slicing: foo[:4]
        - setting values: foo[2] = ...
        - length: len(foo)
        - deleting item: del foo[2]
        - checking existence: bar in foo

    Parameters
    ----------
    filename_or_data : HH_Param_Input
        A file name of a validly formatted "parameter file", i.e., having the
        following format:
            +----------------+-----------------+-----------------+-----+
            |  param_layer_1 |  param_layer_2  |  param_layer_3  | ... |
            +================+=================+=================+=====+
            |      1.1       |      2.2        |      3.3        | ... |
            +----------------+-----------------+-----------------+-----+
            |      1.2       |      2.3        |      3.4        | ... |
            +----------------+-----------------+-----------------+-----+
            |      ...       |      ...        |      ...        | ... |
            +----------------+-----------------+-----------------+-----+

        or a 2D numpy array containing the data of the format above, or a list
        containing HH parameter data (dictionaries or ``HH_Param`` objects).
    sep : str, default='\t'
        Delimiter of the file to be imported. If ``filename_or_data`` is not a
        file name, ``sep`` has no effect.

    Attributes
    ----------
    param_list : list[HH_Param]
        A list of HH model parameters.
    n_layer : int
        The number of soil layers (i.e., the length of the list).

    Raises
    ------
    TypeError
        When the type of ``filename_or_data`` is not valid
    ValueError
        When a column of the file or the 2D array is not valid HH parameters:
        it does not have 9 values, or it has NaN (for example, from an empty
        cell or a trailing delimiter in the file) or infinite values.
    """

    param_list: list[HH_Param]
    n_layer: int

    def __init__(
            self,
            filename_or_data: HH_Param_Input,
            *,
            sep: str = '\t',
    ) -> None:
        if isinstance(filename_or_data, str):  # file name
            self._filename = filename_or_data
            # ``ndmin=2`` keeps a one-layer file (one column) 2D
            data = np.genfromtxt(filename_or_data, delimiter=sep, ndmin=2)
        else:
            data = filename_or_data

        if isinstance(data, np.ndarray):
            hlp.assert_2D_numpy_array(data, name='`filename_or_data`')
            list_of_param = []
            list_of_param_array = hlp.extract_from_param_format(data)
            for j, param_array in enumerate(list_of_param_array):
                try:
                    param = hh.deserialize_array_to_params(param_array)
                except ValueError as e:
                    msg = f'Layer #{j} (0-based): {e}'
                    raise ValueError(msg) from e

                list_of_param.append(param)
        elif isinstance(data, list):
            self._filename = None
            list_of_param = data
        else:
            raise TypeError('Unrecognized type for ``filename_or_data``.')

        self._sep = sep

        super().__init__(
            list_of_param,
            element_class=HH_Param,
        )


class MKZ_Param_Multi_Layer(Param_Multi_Layer):
    r"""
    Class implementation of multiple sets of MKZ parameters for multiple
    layers.

    Its behavior is similar to a list, but with a more stringent requirement:
    all elements are of the same data type, i.e., MKZ_Param.

    The list-like behaviors available are:
        - indexing: foo[3]
        - slicing: foo[:4]
        - setting values: foo[2] = ...
        - length: len(foo)
        - deleting item: del foo[2]
        - checking existance: bar in foo

    Parameters
    ----------
    filename_or_data : MKZ_Param_Input
        A file name of a validly formatted "parameter file" (such as
        "H4_G_SITE_NAME.txt" or "H4_x_SITE_NAME.txt"), i.e., having the
        following format:
            +----------------+-----------------+-----------------+-----+
            |  param_layer_1 |  param_layer_2  |  param_layer_3  | ... |
            +================+=================+=================+=====+
            |   gamma_ref    |   gamma_ref     |   gamma_ref     | ... |
            +----------------+-----------------+-----------------+-----+
            |       0        |       0         |       0         | ... |
            +----------------+-----------------+-----------------+-----+
            |       s        |       s         |       s         | ... |
            +----------------+-----------------+-----------------+-----+
            |      beta      |      beta       |      beta       | ... |
            +----------------+-----------------+-----------------+-----+

        or a 2D numpy array containing the data of the format above, or a list
        containing MKZ parameter data (dictionaries or ``MKZ_Param`` objects).
        The 2nd row ("b") is always 0, for historical reasons. This format has
        no Gmax, so when reading a file or a 2D array, Gmax of each layer is
        set to 1.0 (Gmax does not affect the G/Gmax or damping curves).
    sep : str, default='\t'
        Delimiter of the file to be imported. If ``filename_or_data`` is not a
        file name, ``sep`` has no effect.

    Attributes
    ----------
    param_list : list[MKZ_Param]
        A list of MKZ model parameters.
    n_layer : int
        The number of soil layers (i.e., the length of the list).

    Raises
    ------
    TypeError
        When then type of ``filename_or_data`` is not valid
    ValueError
        When a column of the file or the 2D array is not valid H4 parameters:
        it does not have 4 values, it has NaN (for example, from an empty cell
        or a trailing delimiter in the file), or its 2nd value ("b") is not 0.
        H4 files written by PySeismoSoil 0.7.1 or earlier (with
        ``MKZ_Param_Multi_Layer.save_txt()`` or
        ``get_all_H4_x_params(save_txt=True)``) have the rows gamma_ref, s,
        beta, Gmax instead, so they raise this error. The error message says
        how to convert them.
    """

    param_list: list[MKZ_Param]
    n_layer: int

    def __init__(
            self,
            filename_or_data: MKZ_Param_Input,
            *,
            sep: str = '\t',
    ) -> None:
        if isinstance(filename_or_data, str):  # file name
            self._filename = filename_or_data
            # ``ndmin=2`` keeps a one-layer file (one column) 2D
            data = np.genfromtxt(filename_or_data, delimiter=sep, ndmin=2)
        else:
            data = filename_or_data

        if isinstance(data, np.ndarray):
            hlp.assert_2D_numpy_array(data, name='`filename_or_data`')
            list_of_param = []
            list_of_param_array = hlp.extract_from_param_format(data)
            for j, param_array in enumerate(list_of_param_array):
                try:
                    param = mkz.deserialize_array_to_params(
                        param_array, from_files=True
                    )
                except ValueError as e:
                    msg = f'Layer #{j} (0-based): {e}'
                    raise ValueError(msg) from e

                list_of_param.append(param)
        elif isinstance(data, list):
            self._filename = None
            list_of_param = data
        else:
            raise TypeError('Unrecognized type for ``filename_or_data``.')

        self._sep = sep

        super().__init__(
            list_of_param,
            element_class=MKZ_Param,
        )

    def serialize_to_2D_array(self) -> np.ndarray:
        """
        Serialize the parameter data to a 2D numpy array in the H4 file layout.

        Each column is one layer, with the rows gamma_ref, 0, s, beta (see the
        class docstring). This layout has no Gmax. If the Gmax of any layer is
        not 1.0, one ``UserWarning`` names those layers (or says that it is
        every layer).

        Returns
        -------
        param_2D_array : np.ndarray
            A 2D numpy array whose columns are parameters of each layer.
        """
        layers = [
            j
            for j, param in enumerate(self.param_list)
            if param['Gmax'] != mkz.H4_FILE_GMAX
        ]
        if layers:
            if len(layers) == len(self.param_list):
                which_layers = 'Gmax is not 1.0 in every layer.'
            else:
                which_layers = (
                    f'Layers whose Gmax is not 1.0 (0-based): {layers}.'
                )

            warnings.warn(
                f'{mkz.H4_FILE_GMAX_WARNING} {which_layers}',
                UserWarning,
                stacklevel=hlp._find_stack_level(),  # noqa: SLF001
            )

        return super().serialize_to_2D_array()

    @staticmethod
    def _serialize_layer(param: Parameter) -> np.ndarray:
        """
        Serialize the parameters of one layer into the H4 file layout.

        The layout is gamma_ref, 0, s, beta. Gmax is not included, so a file
        written by ``save_txt()`` loads back with Gmax = 1.0 for each layer.
        (``serialize_to_2D_array()`` has already warned about the layers whose
        Gmax is not 1.0.)

        Parameters
        ----------
        param : Parameter
            The MKZ parameters of one layer.

        Returns
        -------
        np.ndarray
            The column of the 2D array for this layer.
        """
        param_without_Gmax = {**param.data, 'Gmax': mkz.H4_FILE_GMAX}
        return mkz.serialize_params_to_array(param_without_Gmax, to_files=True)
