"""Helper functions for the MKZ model."""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from PySeismoSoil import helper_generic as hlp
from PySeismoSoil import helper_site_response as sr

# Number of parameters in the MKZ model: gamma_ref, s, beta, Gmax
NUM_MKZ_PARAMS = 4

# The H4 file layout (gamma_ref, b, s, beta) has no Gmax, so Gmax is set to
# this value when reading it
H4_FILE_GMAX = 1.0

# "b" in the H4 file layout is not used by any calculation, and must be 0.
# Values this close to 0 (such as round-off errors) count as 0.
H4_FILE_B_TOLERANCE = 1e-8

# Warning when a Gmax other than 1.0 is dropped when writing the H4 file layout
H4_FILE_GMAX_WARNING = (
    'The H4 file layout (gamma_ref, 0, s, beta) has no Gmax, so a Gmax other '
    'than 1.0 is not saved, and it is read back as 1.0. (Gmax does not affect '
    'the G/Gmax or damping curves.)'
)


def tau_MKZ(
        gamma: np.ndarray,
        *,
        gamma_ref: float,
        beta: float,
        s: float,
        Gmax: float,
) -> np.ndarray:
    """
    Calculate the MKZ shear stress.

    The MKZ model is proposed in Matasovic and Vucetic (1993), and has the
    following form::

                              Gmax * gamma
        T(gamma) = ---------------------------------------
                      1 + beta * (gamma / gamma_ref)^s

    where:
        + T         = shear stress
        + gamma     = shear strain
        + Gmax      = initial shear modulus
        + beta      = a shape parameter of the MKZ model
        + gamma_ref = reference strain, another shape parameter of MKZ model
        + s         = another shape parameter of the MKZ model

    Parameters
    ----------
    gamma : np.ndarray
        The shear strain array. Must be a 1D array. Its unit should be '1',
        rather than '%'.
    gamma_ref : float
        Reference shear strain, a shape parameter of the MKZ model. Unit: 1.
    beta : float
        A shape parameter of the MKZ model.
    s : float
        A shape parameter of the MKZ model.
    Gmax : float
        Initial shear modulus. Its unit can be arbitrary, but we recommend Pa.

    Returns
    -------
    T_MKZ : np.ndarray
        The shear stress determined by the formula above. Same shape as ``x``,
        and same unit as ``Gmax``.
    """
    hlp.assert_1D_numpy_array(gamma, name='`gamma`')
    T_MKZ = Gmax * gamma / (1 + beta * (np.abs(gamma) / gamma_ref) ** s)

    return T_MKZ  # noqa: RET504


def fit_H4_x_single_layer(
        damping_data_in_pct: np.ndarray,
        *,
        use_scipy: bool = True,
        pop_size: int = 800,
        n_gen: int = 100,
        lower_bound_power: float = -4,
        upper_bound_power: float = 6,
        eta: float = 0.1,
        seed: int = 0,
        show_fig: bool = False,
        verbose: bool = False,
        suppress_warnings: bool = True,
        parallel: bool = False,
        n_cores: int | None = None,
) -> dict[str, float]:
    """
    Perform H4_x curve fitting for one damping curve.

    The genetic algorithm is used for the fitting.

    Parameters
    ----------
    damping_data_in_pct : np.ndarray
        Damping data. Needs to have 2 columns (strain and damping ratio). Both
        columns need to use % as unit.
    use_scipy : bool, default=True
        Whether to use the "differential_evolution" algorithm in scipy
        (https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html)
        to perform the optimization. If ``False``, use the algorithm in the
        DEAP package.
    pop_size : int, default=800
        The number of individuals in a generation. A larger number leads to
        potentially better curve-fitting, but a longer computing time.
    n_gen : int, default=100
        Number of generations that the evolution lasts. A larger number leads
        to potentially better curve-fitting, but a longer computing time.
    lower_bound_power : float, default=-4
        The 10-based power of the lower bound of all the 9 parameters. For
        example, if your desired lower bound is 0.26, then set this parameter
        to be numpy.log10(0.26).
    upper_bound_power : float, default=6
        The 10-based power of the upper bound of all the 9 parameters.
    eta : float, default=0.1
        Crowding degree of the mutation or crossover. A high ``eta`` will
        produce children resembling to their parents, while a low ``eta`` will
        produce solutions much more different.
    seed : int, default=0
        Seed value for the random number generator.
    show_fig : bool, default=False
        Whether to show the curve fitting results as a figure.
    verbose : bool, default=False
        Whether to display information (statistics of the loss in each
        generation) on the console.
    suppress_warnings : bool, default=True
        Whether to suppress warning messages. For this particular task,
        overflow warnings are likely to occur.
    parallel : bool, default=False
        Whether to use multiple processors in the calculation. All CPU cores
        will be used if set to ``True``.
    n_cores : int | None, default=None
        The number of CPU cores to use in the curve fitting

    Returns
    -------
    best_param : dict[str, float]
        The best parameters found in the optimization.
    """
    hlp.check_two_column_format(damping_data_in_pct, ensure_non_negative=True)

    init_damping = damping_data_in_pct[0, 1]  # small-strain damping

    # Offset a copy, so that the caller's array is not changed, and the figure
    # below shows the data as given (``_plot_damping_curve_fit()`` adds
    # ``init_damping`` back to the fitted curve)
    shifted_data_in_pct = np.array(damping_data_in_pct, dtype=float)
    shifted_data_in_pct[:, 1] -= init_damping  # offset all dampings
    damping_data_in_unit_1 = shifted_data_in_pct / 100  # unit: percent --> 1

    n_param = 3  # number of MKZ model parameters; do not change this
    N = 122  # denser strain array for more accurate damping calculation
    strain_dense = np.logspace(-6, -1, N)
    damping_dense = np.interp(
        strain_dense,
        damping_data_in_unit_1[:, 0],
        damping_data_in_unit_1[:, 1],
    )

    damping_data_ = np.column_stack((strain_dense, damping_dense))

    crossover_prob = 0.8  # hard-coded, because not much useful to tune them
    mutation_prob = 0.8

    result = sr.ga_optimization(
        n_param,
        lower_bound_power,
        upper_bound_power,
        damping_misfit,
        damping_data_,
        use_scipy=use_scipy,
        pop_size=pop_size,
        n_gen=n_gen,
        eta=eta,
        seed=seed,
        crossover_prob=crossover_prob,
        mutation_prob=mutation_prob,
        suppress_warnings=suppress_warnings,
        verbose=verbose,
        parallel=parallel,
        n_cores=n_cores,
    )

    best_param = {}
    best_param['gamma_ref'] = 10 ** result[0]
    best_param['s'] = 10 ** result[1]
    best_param['beta'] = 10 ** result[2]
    best_param['Gmax'] = 1.0

    if show_fig:
        sr._plot_damping_curve_fit(damping_data_in_pct, best_param, tau_MKZ)  # noqa: SLF001

    return best_param


def damping_misfit(
        param_without_Gmax: tuple[float, float, float],
        damping_data: np.ndarray,
) -> float:
    """
    Calculate the misfit given a set of MKZ parameters.

    Note that the values in ``param`` are actually the 10-based power of the
    actual MKZ parameters. Using the powers in the genetic algorithm searching
    turns out to work much better for this particular problem.

    Parameters
    ----------
    param_without_Gmax : tuple[float, float, float]
        MKZ model parameters, in the order specified below: gamma_ref, s, beta
    damping_data : np.ndarray
        2D numpy array with two columns (strain and damping value). Both
        columns need to use "1" as the unit, not percent.

    Returns
    -------
    float
        The mean absolute error between the true damping values and the
        predicted damping values at each strain level.
    """
    gamma_ref_, s_, beta_ = param_without_Gmax

    gamma_ref = 10**gamma_ref_
    beta = 10**beta_
    s = 10**s_
    Gmax = 1.0  # does not affect damping, because it gets cancels out

    strain = damping_data[:, 0]
    damping_true = damping_data[:, 1]

    Tau_MKZ = tau_MKZ(strain, gamma_ref=gamma_ref, beta=beta, s=s, Gmax=Gmax)
    damping_pred = sr.calc_damping_from_stress_strain(strain, Tau_MKZ, Gmax)
    return hlp.mean_absolute_error(damping_true, damping_pred)


def serialize_params_to_array(
        param: dict[str, float],
        *,
        to_files: bool = False,
) -> np.ndarray:
    """
    Convert the MKZ parameters from a dictionary to an array.

    The order is: gamma_ref, s, beta, Gmax.

    Parameters
    ----------
    param : dict[str, float]
        A dictionary containing the parameters of the MKZ model.
    to_files : bool, default=False
        Whether the result is for writing to files. If so, the last parameter,
        Gmax, is removed, and a dummy parameter, b, which is always 0, is
        inserted between gamma_ref and s. This is for historical reasons: the
        text files recognizable by MATLAB and Fortran functions have the
        convention of "gamma_ref, 0.0, s, beta". If Gmax is not 1.0, a
        ``UserWarning`` is issued, because the files cannot store it (it is
        read back as 1.0).

    Returns
    -------
    param_array : np.ndarray
        A numpy array of shape (4,) containing the parameters of the MKZ model
        in the order specified above.

    Raises
    ------
    ValueError
        When ``param`` does not have 4 values
    """
    order = ['gamma_ref', 's', 'beta', 'Gmax']
    if len(param) != NUM_MKZ_PARAMS:
        msg = (
            f'MKZ parameters must have {NUM_MKZ_PARAMS} values '
            f'({", ".join(order)}), but there are {len(param)}.'
        )
        raise ValueError(msg)

    param_array = [param[key] for key in order]

    if to_files:
        if param_array[3] != H4_FILE_GMAX:
            warnings.warn(
                H4_FILE_GMAX_WARNING,
                UserWarning,
                stacklevel=hlp._find_stack_level(),  # noqa: SLF001
            )

        param_array = [param_array[0], 0.0, param_array[1], param_array[2]]

    return np.array(param_array)


def deserialize_array_to_params(
        array: np.ndarray,
        *,
        from_files: bool = False,
) -> dict[str, float]:
    """
    Reconstruct a MKZ model parameter dictionary from an array of values.

    The users need to ensure the order of values in ``array`` are in this
    order:

    - gamma_ref, s, beta, Gmax (if ``from_files`` is ``False``)
    - gamma_ref, b, s, beta (if ``from_files`` is ``True``)

    (b is always 0, for historical reasons)

    Parameters
    ----------
    array : np.ndarray
        A 1D numpy array of MKZ parameter values in this order: gamma_ref, s,
        beta, Gmax
    from_files : bool, default=False
        Whether the array was directly imported from a "H4_x_SITE_NAME.txt"
        file. If so, the 1st (0-based indexing) element, "b", which must be 0,
        is neglected, and a dummy Gmax value (1.0) is padded at the end. The
        presence of "b" is due to historical reasons.

    Returns
    -------
    param : dict[str, float]
        The dictionary with parameter name as keys and values as values.

    Raises
    ------
    ValueError
        When ``array`` does not have 4 values. Or, if ``from_files`` is
        ``True``, when a value is NaN or infinite, or when "b" is not 0 (as in
        H4 files written by PySeismoSoil 0.7.1 or earlier, whose rows are
        gamma_ref, s, beta, Gmax).
    """
    hlp.assert_1D_numpy_array(array)
    if from_files:
        name, layout = 'H4 parameters', 'gamma_ref, b, s, beta'
    else:
        name, layout = 'MKZ parameters', 'gamma_ref, s, beta, Gmax'

    if len(array) != NUM_MKZ_PARAMS:
        msg = (
            f'{name} must have {NUM_MKZ_PARAMS} values ({layout}), but there '
            f'are {len(array)}.'
        )
        raise ValueError(msg)

    if from_files:
        if not np.all(np.isfinite(array)):
            msg = (
                f'H4 parameters must be finite numbers, but they are {array}. '
                'Is there an empty cell or a trailing delimiter in the file?'
            )
            raise ValueError(msg)

        if abs(array[1]) > H4_FILE_B_TOLERANCE:
            msg = (
                'The 2nd value ("b") of H4 parameters (gamma_ref, b, s, beta) '
                f'must be 0, but it is {array[1]:g}. H4 files written by '
                'PySeismoSoil 0.7.1 or earlier (with `save_txt()` or '
                '`get_all_H4_x_params(save_txt=True)`) have the rows '
                'gamma_ref, s, beta, Gmax instead. To convert such a file, '
                'delete its 4th row (Gmax) and insert a row of zeros as its '
                '2nd row.'
            )
            raise ValueError(msg)

        param = {}
        param['gamma_ref'] = array[0]
        param['s'] = array[2]
        param['beta'] = array[3]
        param['Gmax'] = H4_FILE_GMAX  # H4 files don't have Gmax info
    else:
        param = {}
        param['gamma_ref'] = array[0]
        param['s'] = array[1]
        param['beta'] = array[2]
        param['Gmax'] = array[3]

    return param


def fit_MKZ(
        curve_data: np.ndarray,
        *,
        show_fig: bool = False,
        verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit MKZ model to G/Gmax curves.

    Parameters
    ----------
    curve_data : np.ndarray
        A 2D numpy array that represents G/Gmax and damping curves of each
        layer, in the following format:
         +------------+--------+------------+-------------+-------------+--------+-----+
         | strain [%] | G/Gmax | strain [%] | damping [%] |  strain [%] | G/Gmax | ... |
         +============+========+============+=============+=============+========+=====+
         |    ...     |  ...   |    ...     |    ...      |    ...      |  ...   | ... |
         +------------+--------+------------+-------------+-------------+--------+-----+

        The damping information is neglected in this function, so users can
        supply some dummy values.
    show_fig : bool, default=False
        Whether to show curve-fitting results.
    verbose : bool, default=False
        Whether to show messages about the calculation progress on the console.

    Returns
    -------
    param : np.ndarray
        The fitted MKZ parameters. Shape: (n_mat, 4), where ``n_mat`` is the
        number of materials implied in ``curve_data``.
    fitted_curves : np.ndarray
        The fitted curves. Shape: (nr, 4 * n_mat), where ``nr`` is the length
        of the strain array. Currently hard-coded as 109.
    """  # noqa: E501
    hlp.assert_2D_numpy_array(curve_data, name='`curve_data`')

    nr = 109
    fitted_curves = np.zeros((nr, curve_data.shape[1]))

    n_ma = int(curve_data.shape[1] / 4.0)  # number of materials
    length = curve_data.shape[0]  # length of strain array

    ref_strain = np.zeros(n_ma)
    s_value = np.zeros(n_ma)
    beta = np.zeros(n_ma)

    gamma = np.zeros((length, n_ma))
    GGmax = np.zeros((length, n_ma))
    for k in range(n_ma):
        gamma[:, k] = curve_data[:, k * 4 + 0] / 100.0  # percent --> 1
        GGmax[:, k] = curve_data[:, k * 4 + 1]

    gamma_ = np.geomspace(1e-6, 0.1, num=nr)  # unit: 1
    GGmax_ = np.zeros((nr, n_ma))
    damping_ = np.zeros((nr, n_ma))

    # -------------- Curve-fitting, layer by layer ----------------------------
    def func(
            x: np.ndarray,
            beta: float,
            gamma_ref: float,
            s: float,
    ) -> np.ndarray:
        return 1.0 / (1 + beta * (x / gamma_ref) ** s)

    if verbose:
        print(f'Fitting MKZ model to G/Gmax data. Total: {n_ma} layers.')

    for j in range(n_ma):
        if verbose:
            print(f'  Layer #{j}')

        x_data = gamma[:, j]
        y_data = GGmax[:, j]
        popt, _ = curve_fit(
            func,
            x_data,
            y_data,
            p0=[1, 0.005, 0.8],
            bounds=([0.2, 0, 0.6], [1.8, 0.1, 0.999]),
        )
        beta[j] = popt[0]
        ref_strain[j] = popt[1]
        s_value[j] = popt[2]

    param = np.column_stack((ref_strain, np.zeros(n_ma), s_value, beta))

    # ------------ Calculate the fitted curve ---------------------------------
    for k in range(n_ma):
        param_k = param[k, :]
        T_MKZ = tau_MKZ(
            gamma_,
            gamma_ref=param_k[0],
            s=param_k[2],
            beta=param_k[3],
            Gmax=1.0,
        )
        GGmax_k = sr.calc_GGmax_from_stress_strain(gamma_, T_MKZ, Gmax=1.0)
        GGmax_[:, k] = GGmax_k

    # ------------ Plotting ---------------------------------------------------
    if show_fig:
        ncol = 4
        nrow = int(np.ceil(n_ma / ncol))
        plt.figure(figsize=(ncol * 3.5, nrow * 3))
        for k in range(n_ma):
            plt.subplot(nrow, ncol, k + 1)
            plt.semilogx(
                gamma[:, k] * 100,
                GGmax[:, k],
                ls='-',
                marker='o',
                lw=1.5,
                alpha=0.8,
                label='Data points',
            )
            plt.semilogx(
                gamma_ * 100,
                GGmax_[:, k],
                lw=1.5,
                label='Curve fit',
            )
            plt.xlabel('Shear strain [%]')
            plt.ylabel('G/Gmax')
            plt.legend(loc='lower left')
            plt.grid(ls=':', lw=0.5)
            plt.title(
                rf'$\gamma_{{\mathrm{{ref}}}}$ = {ref_strain[k]:.3g},'
                rf' s = {s_value[k]:.3g}, $\beta$ = {beta[k]:.3g}',
            )

        plt.tight_layout(pad=0.5, h_pad=0.5, w_pad=0.5)

    # ---------- Produce fitting curves ---------------------------------------
    for k in range(n_ma):
        fitted_curves[:, k * 4 + 0] = gamma_ * 100
        fitted_curves[:, k * 4 + 1] = GGmax_[:, k]
        fitted_curves[:, k * 4 + 2] = gamma_ * 100
        fitted_curves[:, k * 4 + 3] = damping_[:, k] * 100

    return param, fitted_curves
