"""Generic helper functions."""

from __future__ import annotations

import inspect
import os
import platform
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

AxesProjection = Literal[
    'aitoff', 'hammer', 'lambert', 'mollweide', 'polar', 'rectilinear'
]

NDIM_2D_ARRAY = 2
NUM_COLUMNS_TWO_COL_DATA = 2

# Precision of the numbers in the parameter files (such as "HH_x_SITE.txt" or
# "H4_x_SITE.txt") that PySeismoSoil writes
PARAM_FILE_PRECISION = '%.6g'

# A Vs profile has either 2 columns (thickness, Vs) or 5 columns (thickness,
# Vs, damping, density, material number)
NUM_COLUMNS_THICKNESS_AND_VS = 2
NUM_COLUMNS_OF_FULL_VS_PROFILE = 5

# If the density of a profile (in kg/m^3) is at or below this value, it is
# likely to be in a wrong unit (g/cm^3), so a warning is printed
MIN_PLAUSIBLE_DENSITY_KG_M3 = 1000
DELTA_UNIFORMITY_REL_TOL = 1e-8

# Status codes returned by ``check_numbers_valid()`` (0 means all valid)
CHECK_STATUS_NON_NUMERIC = -1
CHECK_STATUS_NOT_FINITE = -2
CHECK_STATUS_NEGATIVE = -3


def _find_stack_level() -> int:
    """
    Find the ``stacklevel`` for ``warnings.warn()`` that points at user code.

    A warning issued deep inside PySeismoSoil (for example, from
    ``serialize_to_2D_array()`` when it is called by ``save_txt()``) would
    otherwise point at a line of this library. This function counts the frames
    inside the PySeismoSoil package, starting from the function that calls it,
    so that the warning points at the first line outside of it.

    Returns
    -------
    int
        The ``stacklevel`` to pass to ``warnings.warn()``.
    """
    package_dir = f'{Path(__file__).parent}{os.sep}'
    frame = inspect.currentframe()
    frame = frame.f_back if frame is not None else None  # the caller
    level = 1
    while frame is not None and frame.f_code.co_filename.startswith(
        package_dir
    ):
        frame = frame.f_back
        level += 1

    return level


def detect_OS() -> str:
    """
    Check which operating system is currently running.

    Returns
    -------
    str
        One of 'Windows', 'Linux', or 'Darwin'.
    """
    return platform.system()


def get_current_time(*, for_filename: bool = True) -> str:
    """
    Get current time as a string (e.g., 2001-01-01 23:59:59).

    Parameters
    ----------
    for_filename : bool, default=True
        Whether the returned string is for filenames or not. If so, colons are
        substituted with dashes, and the space is substituted with an
        underscore.

    Returns
    -------
    str
        The current time as a string (such as "2001-01-01 23:59:59")
    """
    if for_filename:
        return datetime.now().astimezone().strftime('%Y-%m-%d_%H-%M-%S')

    return datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S')


def find_closest_index(
        array: np.ndarray,
        value: float,
) -> tuple[int | None, float | None]:
    """
    Find the index in ``array`` of the value closest to ``value``.

    Parameters
    ----------
    array : np.ndarray
        A 1D numpy array. It does not need to be sorted, because this function
        has an O(n) time complexity.
    value : float
        The value to search for.

    Returns
    -------
    index : int | None
        The index whose value is closest to the given ``value``.
    closest_value : float | None
        The value in ``array`` that is closest to the given ``value``.

    Raises
    ------
    TypeError
        When ``value`` is not a single number
    """
    assert_1D_numpy_array(array, name='`array`')
    if not isinstance(value, (int, float, np.number)):
        raise TypeError('`value` must be a single number (such as a float).')

    if len(array) == 0:
        index = None
        closest_value = None
    else:
        deviation = np.abs(array - value)
        index = np.argmin(deviation)
        closest_value = array[index]

    return index, closest_value


def _process_fig_ax_objects(
        fig: Figure | None,
        ax: Axes | None,
        figsize: tuple[float, float] | None = None,
        dpi: float | None = None,
        ax_proj: AxesProjection | None = None,
        *,
        bypass_ax_creation: bool = False,
) -> tuple[Figure, Axes]:
    """
    Process figure and axes objects.

    If ``fig`` and ``ax`` are None, creates new figure and new axes according
    to ``figsize``, ``dpi``, and ``ax_proj``. Otherwise, uses the passed-in
    ``fig`` and/or ``ax``.

    Parameters
    ----------
    fig : Figure | None
        Figure object. If None, a new figure will be created.
    ax : Axes | None
        Axes object. If None, a new axes will be created.
    figsize : tuple[float, float] | None, default=None
        Figure size in inches, as a tuple of two numbers. The figure size of
        ``fig`` (if not ``None``) will override this parameter.
    dpi : float | None, default=None
        Figure resolution. The dpi of ``fig`` (if not ``None``) will override
        this parameter.
    ax_proj : AxesProjection | None, default=None
        The projection type of the axes. One of 'aitoff', 'hammer', 'lambert',
        'mollweide', 'polar', 'rectilinear'. The default None results in a
        'rectilinear' projection.
    bypass_ax_creation : bool, default=False
        If True, do not create an ``ax`` object if ``ax`` is ``None``

    Returns
    -------
    fig : Figure
        The figure object being created or being passed into this function.
    ax : Axes
        The axes object being created or being passed into this function.
    """
    if fig is None:  # if a figure handle is not provided, create new figure
        fig = plt.figure(figsize=figsize, dpi=dpi)
    else:  # if provided, plot to the specified figure
        plt.figure(fig.number)

    if ax is None and not bypass_ax_creation:
        if ax_proj is None:
            ax = fig.add_subplot(1, 1, 1)
        else:
            # create new axes and plot lines on it
            ax = plt.axes(projection=ax_proj)
    else:
        ax = ax  # plot lines on the provided axes handle  # noqa: PLW0127

    return fig, ax


def read_two_column_stuff(
        data: str | np.ndarray,
        delta: float | None = None,
        sep: str = '\t',
        **kwargs_to_genfromtxt: dict[Any, Any],
) -> tuple[np.ndarray, float]:
    r"""
    Process "data" into a two-columned "data_".

    Parameters
    ----------
    data : str | np.ndarray
        - If str: the full file name on the hard drive containing the data.
        - If np.ndarray: the numpy array containing the data.

        The data can have one column (which contains the motion/spectrum) or
        two columns (1st column: time/freq; 2nd column: motion/spectrum). If
        only one column is supplied, another input parameter "d_" must also be
        supplied.
    delta : float | None, default=None
        The time or frequency interval. If data is a file name, this parameter
        is ignored.
    sep : str, default='\t'
        The file delimiter. If data is not a file name, this parameter is
        ignored.
    **kwargs_to_genfromtxt : dict[Any, Any]
        Any extra keyword arguments will be passed to ``numpy.genfromtxt()``
        function for loading the data from the hard drive.

    Returns
    -------
    data_ : np.ndarray
        A two column numpy array containing the "delta array" (such as the time
        array or the frequency array) and the data.
    delta : float
        The "delta value", such as dt or df.

    Raises
    ------
    TypeError
        When ``data`` is not a file name or a numpy array
    ValueError
        When 'delta' such as dt or df is not provided for one-column data
    """
    if isinstance(data, str):  # "data" is a file name
        data_ = np.genfromtxt(data, delimiter=sep, **kwargs_to_genfromtxt)
    elif isinstance(data, np.ndarray):
        data_ = data
    else:
        raise TypeError('`data` must be a file name or a numpy array.')

    if data_.ndim == 1 or (
        data_.ndim == NDIM_2D_ARRAY and min(data_.shape) == 1
    ):
        if delta is None:
            raise ValueError(
                '`delta` (such as dt or df) is needed for one-column `data`.',
            )

        n = len(data_)
        col1 = np.linspace(delta, n * delta, num=n)
        assert (
            np.abs(col1[1] - col1[0] - delta) / delta
            <= DELTA_UNIFORMITY_REL_TOL
        )
        data_ = np.column_stack((col1, data_))
    elif (
        data_.ndim == NDIM_2D_ARRAY
        and data_.shape[1] == NUM_COLUMNS_TWO_COL_DATA
    ):  # two columns
        col1 = data_[:, 0]
        delta = col1[1] - col1[0]
    elif data_.shape[1] != NUM_COLUMNS_TWO_COL_DATA:
        raise TypeError(
            'The provided data should be a two-column 2D numpy '
            'array, or a one-column array with a `delta` value.',
        )
    else:
        raise TypeError('"data" must be a file name or a numpy array.')

    return data_, delta


def assert_1D_numpy_array(something: Any, name: str | None = None) -> None:
    """
    Assert that ``something`` is a 1D numpy array.

    Parameters
    ----------
    something : Any
        Any Python object.
    name : str | None, default=None
        The name of ``something`` to be displayed in the potential error
        message.

    Raises
    ------
    TypeError
        ``something`` is not a 1D numpy array
    """
    if not isinstance(something, np.ndarray) or something.ndim != 1:
        name = '`something`' if name is None else name
        raise TypeError(f'{name} must be a 1D numpy array.')


def assert_array_length(
        something: Any,
        length: int | None,
        name: str = '`something`',
) -> None:
    """
    Assert that ``something`` is a 1D of length ``length``.

    Parameters
    ----------
    something : Any
        Any Python object
    length : int | None
        The length that ``something`` must have.
    name : str, default='`something`'
        The name of ``something`` for displaying the error message, if
        necessary.

    Raises
    ------
    ValueError
        When the length of ``something`` is not the same as ``length``
    """
    assert_1D_numpy_array(something, name=name)
    if len(something) != length:
        raise ValueError(
            f'{name} must have length {length}, but not {len(something)}.',
        )


def extend_scalar(
        scalar: float | np.number,
        length: int,
) -> np.ndarray:
    """
    "Extend" a scalar (float, int, or numpy.number type) into a 1D array.

    The output is a 1D numpy array whose length is ``length`` and whose
    elements are all ``scalar``.

    Parameters
    ----------
    scalar : float | np.number
        A single number.
    length : int
        The length of the desired output.

    Returns
    -------
    np.ndarray
        A 1D numpy array with length ``length`` and elements of value
        ``scalar``.

    Raises
    ------
    TypeError
        When ``scalar`` is not of a supported type
    """
    if not isinstance(scalar, (float, int, np.number)):
        raise TypeError(
            '`scalar` must be a float, int, or a numpy.number type.'
        )

    return scalar * np.ones(length)


def check_length_or_extend_to_array(
        something: Any,
        length: int,
        name: str = '`something`',
) -> np.ndarray:
    """
    Check that ``something`` is a 1D numpy array with length ``length``.

    If ``something`` is a single value, extend it to a 1D numpy array whose
    length is ``length`` and elements are all ``something``.

    Parameters
    ----------
    something : Any
        Any Python object.
    length : int
        The desired length of array.
    name : str, default='`something`'
        The name of ``something`` for displaying the error message, if
        necessary.

    Returns
    -------
    array : np.ndarray
        The array that ``something`` is extended to (if ``something`` is a
        single value). Or ``something`` itself.
    """
    if isinstance(something, (float, int, np.number)):
        array = extend_scalar(something, length)
    else:
        assert_array_length(something, length, name=name)
        array = something

    return array


def assert_2D_numpy_array(something: Any, name: str | None = None) -> None:
    """
    Assert that ``something`` is a 2D numpy array.

    Parameters
    ----------
    something : Any
        Any Python object.
    name : str | None, default=None
        The name of ``something`` to be displayed in the potential error
        message.

    Raises
    ------
    TypeError
        When ``something`` is not a 2D numpy array
    """
    if (
        not isinstance(something, np.ndarray)
        or something.ndim != NDIM_2D_ARRAY
    ):
        name = '`something`' if name is None else name
        raise TypeError(f'{name} must be a 2D numpy array.')


def check_two_column_format(
        something: Any,
        name: str | None = None,
        *,
        ensure_non_negative: bool = False,
        at_least_two_columns: bool = False,
) -> None:
    """
    Check that ``something`` is a 2D numpy array with two columns.

    Raises an error if ``something`` is the wrong format.

    Parameters
    ----------
    something : Any
        Any Python object.
    name : str | None, default=None
        The name of ``something`` to be displayed in the potential error
        message.
    ensure_non_negative : bool, default=False
        Whether to ensure that all values in ``something`` >= 0.
    at_least_two_columns : bool, default=False
        Whether to relax the constraints to from "exactly 2 columns" to "at
        least two columns".

    Raises
    ------
    TypeError
        When the input has unexpected type
    ValueError
        When the input has unexpected value
    """
    if name is None:
        name = '`something`'

    if not isinstance(something, np.ndarray):
        raise TypeError(f'{name} should be a numpy array.')

    if something.ndim != NDIM_2D_ARRAY:
        raise TypeError(f'{name} should be a 2D numpy array.')

    if (
        not at_least_two_columns
        and something.shape[1] != NUM_COLUMNS_TWO_COL_DATA
    ):
        raise TypeError(f'{name} should have two columns.')

    if at_least_two_columns and something.shape[1] < NUM_COLUMNS_TWO_COL_DATA:
        raise TypeError(f'{name} should have >= 2 columns.')

    check_status = check_numbers_valid(something)
    if check_status == CHECK_STATUS_NON_NUMERIC:
        raise ValueError(f'{name} should only contain numeric elements.')

    if check_status == CHECK_STATUS_NOT_FINITE:
        raise ValueError(f'{name} should contain no NaN or infinite values.')

    if ensure_non_negative and check_status == CHECK_STATUS_NEGATIVE:
        raise ValueError(f'{name} should have all non-negative values.')


def check_Vs_profile_format(data: Any) -> None:
    """
    Check that ``data`` is in a valid format as a Vs profile.

    A valid Vs profile is a 2D numpy array with two or five columns,
    non-negative or positive values, etc.

    Parameters
    ----------
    data : Any
        Any Python object.

    Raises
    ------
    TypeError
        When the input has unexpected type
    ValueError
        When the input has unexpected value
    """
    if not isinstance(data, np.ndarray):
        raise TypeError('`data` should be a numpy array.')

    check_status = check_numbers_valid(data)
    if check_status == CHECK_STATUS_NON_NUMERIC:
        raise ValueError('`data` should only contain numeric elements.')

    if check_status == CHECK_STATUS_NOT_FINITE:
        raise ValueError('`data` should contain no NaN or infinite values.')

    if data.ndim != NDIM_2D_ARRAY:
        raise ValueError('`data` should be a 2D numpy array.')

    if data.shape[1] not in {
        NUM_COLUMNS_THICKNESS_AND_VS,
        NUM_COLUMNS_OF_FULL_VS_PROFILE,
    }:
        raise ValueError(
            '`data` should have either '
            f'{NUM_COLUMNS_THICKNESS_AND_VS} or '
            f'{NUM_COLUMNS_OF_FULL_VS_PROFILE} columns.'
        )

    if data.shape[0] == 0:
        raise ValueError('`data` should have at least one layer.')

    thk = data[:, 0]
    Vs = data[:, 1]
    if np.any(thk[:-1] <= 0):
        raise ValueError(
            'The thickness column should be all positive, except for the'
            ' last layer.',
        )

    if np.any(thk[-1] < 0):
        raise ValueError('The last layer thickness should be non-negative.')

    if np.any(Vs <= 0):
        raise ValueError('The Vs column should be all positive.')

    if data.shape[1] == NUM_COLUMNS_OF_FULL_VS_PROFILE:
        _check_damping_density_and_material_number(data)


def _check_damping_density_and_material_number(data: np.ndarray) -> None:
    """
    Check the last three columns of a five-column Vs profile.

    Parameters
    ----------
    data : np.ndarray
        The Vs profile, with five columns.

    Raises
    ------
    ValueError
        When the damping, density, or material numbers are not valid
    """
    xi = data[:, 2]
    rho = data[:, 3]
    mat = data[:, 4]
    if np.any(xi <= 0) or np.any(rho <= 0):
        raise ValueError('The damping and density columns should be positive.')

    if not all(is_int(_) for _ in mat):
        raise ValueError(
            'The "material number" column should be all integers.'
        )

    if np.any(mat[:-1] <= 0):
        raise ValueError(
            'The "material number" column should be all '
            'positive, except for the last layer.',
        )

    if np.any(mat[-1] < 0):
        raise ValueError(
            'The material number of the last layer should be non-negative.',
        )


def check_half_space(vs_profile: np.ndarray) -> None:
    """
    Check that a Vs profile has a half space, i.e., that the thickness of its
    last row is 0. If not, raise an exception.

    Parameters
    ----------
    vs_profile : np.ndarray
        Vs profile, in the format that ``check_Vs_profile_format()`` accepts.

    Raises
    ------
    ValueError
        When the thickness of the last row is not 0
    """
    thickness_of_last_row = vs_profile[-1, 0]
    if thickness_of_last_row != 0:
        raise ValueError(
            'The Vs profile has no half space, which the simulation needs: the'
            f' thickness of its last row is {thickness_of_last_row:g} m, not'
            ' 0. If all its rows are soil layers, add a row for the rock below'
            ' them, with zero thickness, or use'
            ' `Vs_Profile(..., add_halfspace=True)`, which gives the half'
            ' space the properties of the last layer. If the last row is meant'
            ' to be the half space, set its thickness to 0.'
        )


def extract_soil_layers(vs_profile: np.ndarray) -> np.ndarray:
    """
    Get the rows of a Vs profile that are soil layers.

    If the thickness of the last row is 0, it is the half space, so it is left
    out. Otherwise, the profile has no half space, and all its rows are soil
    layers (as counted by ``Vs_Profile.n_layer``).

    Parameters
    ----------
    vs_profile : np.ndarray
        Vs profile, in the format that ``check_Vs_profile_format()`` accepts.

    Returns
    -------
    np.ndarray
        The rows of the soil layers, with all the columns of ``vs_profile``.

    Raises
    ------
    ValueError
        When ``vs_profile`` is only a half space
    """
    if vs_profile[-1, 0] != 0:
        return vs_profile

    if len(vs_profile) == 1:
        raise ValueError(
            'The Vs profile is only a half space (a single row with zero '
            'thickness). It needs at least one soil layer.'
        )

    return vs_profile[:-1]


def is_int(number: Any) -> bool:
    """
    Check that a ``number`` represents an integer value.

    Its data type does not need to be int or numpy.integer.

    Parameters
    ----------
    number : Any
        Any Python object.

    Returns
    -------
    bool
        Whether the given number is an integer
    """
    if not isinstance(number, (int, float, np.number)):
        return False

    if isinstance(number, (int, np.integer)):
        return True

    try:
        if number.is_integer():
            return True
    except AttributeError:
        return False


def check_numbers_valid(array: np.ndarray) -> int:
    """
    Check the contents in ``array`` is valid.

    Valid contents are numbers that are not infinite and are positive.

    Parameters
    ----------
    array : np.ndarray
        The numpy array to be tested.

    Returns
    -------
    error_flag : int
        Flag indicating type of errors.
    """
    assert isinstance(array, np.ndarray)

    if not np.issubdtype(array.dtype, np.number):
        return CHECK_STATUS_NON_NUMERIC

    if not np.isfinite(array).all():
        return CHECK_STATUS_NOT_FINITE

    if np.any(array < 0):
        return CHECK_STATUS_NEGATIVE

    return 0


def interpolate(
        x_query_min: float,
        x_query_max: float,
        n_pts: int,
        x_ref: np.ndarray,
        y_ref: np.ndarray,
        *,
        log_scale: bool = True,
        **kwargs_to_interp: dict[Any, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate data (``x_ref`` and ``y_ref``) at x query points.

    The x query points are defined by ``x_query_min``, ``x_query_max``, and
    ``n_pts``.

    Parameters
    ----------
    x_query_min : float
        Minimum x value at which you want to query (inclusive).
    x_query_max : float
        Maximum x value at which you want to query (inclusive).
    n_pts : int
        An array of x values are constructed between ``x_query_min`` and
        ``x_query_max``, at which we query the y values. ``n_pts`` controls the
        length of this array.
    x_ref : np.ndarray
        Reference x values for interpolation. Must be a 1D numpy array.
    y_ref : np.ndarray
        Reference y values for interpolation. Must be a 1D numpy array.
    log_scale : bool, default=True
        Whether to construct the query array in log or linear scale.
    **kwargs_to_interp : dict[Any, Any]
        Extra keyword arguments to be passed to ``numpy.interp()``.

    Returns
    -------
    x_query_array : np.ndarray
        A 1D numpy array constructed from ``x_query_min``, ``x_query_max``, and
        ``n_pts``.
    y_query_array : np.ndarray
        The interpolation result. Same shape as ``x_query_array``.
    """
    if log_scale:
        x_query_array = np.logspace(
            np.log10(x_query_min),
            np.log10(x_query_max),
            n_pts,
        )
    else:
        x_query_array = np.linspace(x_query_min, x_query_max, n_pts)

    assert_1D_numpy_array(x_ref, name='`x_ref`')
    assert_1D_numpy_array(y_ref, name='`y_ref`')
    y_query_array = np.interp(x_query_array, x_ref, y_ref, **kwargs_to_interp)

    return x_query_array, y_query_array


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate the mean absolute error between ground truth and prediction.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth. Needs to be 1D numpy array.
    y_pred : np.ndarray
        Prediction. Needs to be 1D numpy array.

    Returns
    -------
    float
        Mean absolute error.
    """
    assert_1D_numpy_array(y_true, name='`y_true`')
    assert_1D_numpy_array(y_pred, name='`y_pred`')
    return np.mean(np.abs(y_true - y_pred))


def extract_from_curve_format(
        curves: np.ndarray,
        *,
        ensure_non_negative: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Extract G/Gmax and damping curves from a "curve formatted" 2D numpy array.

    All G/Gmax curves are organized into a list, and all damping curves are
    organized into another list.

    Parameters
    ----------
    curves : np.ndarray
        A 2D numpy array that follows the following format:

            +------------+--------+------------+-------------+-------------+--------+-----+
            | strain [%] | G/Gmax | strain [%] | damping [%] |  strain [%] | G/Gmax | ... |
            +============+========+============+=============+=============+========+=====+
            |    ...     |  ...   |    ...     |    ...      |    ...      |  ...   | ... |
            +------------+--------+------------+-------------+-------------+--------+-----+

        Such an array can be constructed by hand, or by directly imported from
        a "curve_STATION_NAME.txt" file.
    ensure_non_negative : bool, default=True
        If ``True``, raise an exception if there exists at least one negative
        G/Gmax value or damping value in the data in ``curves``.

    Returns
    -------
    GGmax_curves_list : list[np.ndarray]
        The parsed G/Gmax curves. Each element in the list is a 2D numpy array
        with 2 columns (strain and G/Gmax). The units are shown in the above
        table.
    damping_curves_list : list[np.ndarray]
        The parsed damping curves. Each element in the list is a 2D numpy array
        with 2 columns (strain and damping). The units are shown in the above
        table.

    Raises
    ------
    TypeError
        When the input has unexpected type
    ValueError
        When the input has unexpected value
    """  # noqa: E501
    if not isinstance(curves, np.ndarray):
        raise TypeError('`curves` needs to be a numpy array.')

    if curves.ndim != NDIM_2D_ARRAY:
        raise TypeError('If `curves` is a numpy array, it needs to be 2D.')

    if curves.shape[1] % 4 != 0:
        raise ValueError(
            'If `curves` is a numpy array, its number of '
            'columns needs to be a multiple of 4.',
        )

    n_layer = curves.shape[1] // 4

    GGmax_curves_list = []
    damping_curves_list = []
    for j in range(n_layer):
        GGmax = curves[:, j * 4 + 0 : j * 4 + 2]
        damping = curves[:, j * 4 + 2 : j * 4 + 4]
        check_two_column_format(
            GGmax,
            name=f'G/Gmax curve for layer #{j}',
            ensure_non_negative=ensure_non_negative,
        )
        check_two_column_format(
            damping,
            name=f'Damping curve for layer #{j}',
            ensure_non_negative=ensure_non_negative,
        )
        GGmax_curves_list.append(GGmax)
        damping_curves_list.append(damping)

    return GGmax_curves_list, damping_curves_list


def extract_from_param_format(params: np.ndarray) -> list[np.ndarray]:
    """
    Extract soil constitutive model parameters from a 2D numpy array.

    The 2D numpy array should follow the following format:
        +----------------+-----------------+-----------------+-----+
        |  param_layer_1 |  param_layer_2  |  param_layer_3  | ... |
        +================+=================+=================+=====+
        |      1.1       |      2.2        |      3.3        | ... |
        +----------------+-----------------+-----------------+-----+
        |      1.2       |      2.3        |      3.4        | ... |
        +----------------+-----------------+-----------------+-----+
        |      ...       |      ...        |      ...        | ... |
        +----------------+-----------------+-----------------+-----+

    Parameters
    ----------
    params : np.ndarray
        A 2D numpy array containing soil constitutive model parameters for each
        soil layer. Such an array can be constructed by hand, or directly
        imported from a "HH_x_STATION_NAME.txt" file or something similar.

    Returns
    -------
    list[np.ndarray]
        The parsed parameters for each layer. Each element of ``param_list`` is
        a 1D numpy array with length N, where N is the number of parameters for
        the particular soil constitutive model.

    Raises
    ------
    TypeError
        When the input has invalid types
    """
    if not isinstance(params, np.ndarray) or params.ndim != NDIM_2D_ARRAY:
        raise TypeError('`params` needs to be a 2D numpy array.')

    n_layer = params.shape[1]
    return [params[:, j] for j in range(n_layer)]


def merge_curve_matrices(
        GGmax_matrix: np.ndarray,
        xi_matrix: np.ndarray,
) -> np.ndarray:
    """
    Merge G/Gmax curves matrix and damping curves matrix.

    Both matrices need to have the following format:

        +------------+--------+------------+-------------+-------------+--------+-----+
        | strain [%] | G/Gmax | strain [%] | damping [%] |  strain [%] | G/Gmax | ... |
        +============+========+============+=============+=============+========+=====+
        |    ...     |  ...   |    ...     |    ...      |    ...      |  ...   | ... |
        +------------+--------+------------+-------------+-------------+--------+-----+

    They need to have the same shape. This function will take the G/Gmax
    information from ``GGmax_matrix`` and the damping information from
    ``xi_matrix``, and produce a new matrix.

    Parameters
    ----------
    GGmax_matrix : np.ndarray
        A 2D numpy array of the format above that contains G/Gmax information.
    xi_matrix : np.ndarray
        A 2D numpy array of the format above that contains damping information.

    Returns
    -------
    merged : np.ndarray
        The merged 2D numpy array.

    Raises
    ------
    ValueError
        When the input has invalid values
    """  # noqa: E501
    assert_2D_numpy_array(GGmax_matrix, name='`GGmax_matrix`')
    assert_2D_numpy_array(xi_matrix, name='`xi_matrix`')
    if GGmax_matrix.shape[1] % 4 != 0:
        raise ValueError(
            'The number of columns of `GGmax_matrix` needs '
            'to be a multiple of 4. However, your'
            f' `GGmax_matrix` has {GGmax_matrix.shape[1]} columns.',
        )

    if xi_matrix.shape[1] % 4 != 0:
        raise ValueError(
            'The number of columns of `xi_matrix` needs '
            'to be a multiple of 4. However, your'
            f' `xi_matrix` has {xi_matrix.shape[1]} columns.',
        )

    if GGmax_matrix.shape[1] != xi_matrix.shape[1]:
        raise ValueError(
            '`GGmax_matrix` and `xi_matrix` need to have the '
            'same number of columns. You can use trim one or both'
            'of them outside this function to make the shape '
            'identical. Sorry for the inconvenience.',
        )

    if GGmax_matrix.shape[0] != xi_matrix.shape[0]:
        raise ValueError(
            '`GGmax_matrix` and `xi_matrix` need to have the '
            'same number of rows. You can use interpolation '
            'outside of this function to make the lengths '
            'identical. Sorry for the inconvenience.',
        )

    n_layer = GGmax_matrix.shape[1] // 4
    merged = np.column_stack((GGmax_matrix[:, :2], xi_matrix[:, 2:4]))
    for k in range(1, n_layer):
        merged = np.column_stack(
            (
                merged,
                GGmax_matrix[:, k * 4 : k * 4 + 2],
                xi_matrix[:, k * 4 + 2 : k * 4 + 4],
            ),
        )

    return merged
