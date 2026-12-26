"""Helper functions for signal processing."""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import scipy.fftpack
import scipy.signal

from PySeismoSoil import helper_generic as hlp
from PySeismoSoil import helper_site_response as sr

# Names of the smoothing windows that ``log_smooth()`` and ``lin_smooth()``
# can use
WindowName = Literal['flat', 'hanning', 'hamming', 'bartlett', 'blackman']

# Band-pass and band-stop filters need two cut-off frequencies (low and high)
NUM_CUTOFF_FREQS_BAND_FILTER = 2

# Smoothing windows shorter than this (number of points) have no effect
MIN_SMOOTHING_WINDOW_LEN = 3


def lowpass(
        orig_signal: np.ndarray,
        cutoff_freq: float,
        *,
        show_fig: bool = False,
        filter_order: int = 4,
        padlen: int | None = None,
) -> np.ndarray:
    """
    IIR low pass filter with zero phase distortion.

    Parameters
    ----------
    orig_signal : np.ndarray
        The signal to be filtered (2 columns).
    cutoff_freq : float
        Cut-off frequency, in Hz
    show_fig : bool, default=False
        Whether to show a figure of before/after spectra
    filter_order : int, default=4
        Filter order.
    padlen : int | None, default=None
        Pad length (the number of elements by which to extend x at both ends of
        axis before applying the filter). If ``None``, use the default value.
        (https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)
        The signal must have more elements than the pad length.

    Returns
    -------
    filtered : np.ndarray
        Filtered signal, in two columns, where the 0th is the time and the 1st
        is the signal value.
    """
    return _filter_kernel(
        orig_signal,
        cutoff_freq,
        'lowpass',
        show_fig=show_fig,
        filter_order=filter_order,
        padlen=padlen,
    )


def highpass(
        orig_signal: np.ndarray,
        cutoff_freq: float,
        *,
        show_fig: bool = False,
        filter_order: int = 4,
        padlen: int | None = None,
) -> np.ndarray:
    """
    IIR high pass filter with zero phase distortion.

    Parameters
    ----------
    orig_signal : np.ndarray
        The signal to be filtered (2 columns)
    cutoff_freq : float
        Cut-off frequency, in Hz
    show_fig : bool, default=False
        Whether to show a figure of before/after spectra
    filter_order : int, default=4
        Filter order.
    padlen : int | None, default=None
        Pad length (the number of elements by which to extend x at both ends of
        axis before applying the filter). If ``None``, use the default value.
        (https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)
        The signal must have more elements than the pad length.

    Returns
    -------
    filtered : np.ndarray
        Filtered signal, in two columns, where the 0th is the time and the 1st
        is the signal value.
    """
    return _filter_kernel(
        orig_signal,
        cutoff_freq,
        'highpass',
        show_fig=show_fig,
        filter_order=filter_order,
        padlen=padlen,
    )


def bandpass(
        orig_signal: np.ndarray,
        cutoff_freq: tuple[float, float],
        *,
        show_fig: bool = False,
        filter_order: int = 4,
        padlen: int | None = None,
) -> np.ndarray:
    """
    IIR band pass filter with zero phase distortion.

    Parameters
    ----------
    orig_signal : np.ndarray
        The signal to be filtered (2 columns)
    cutoff_freq : tuple[float, float]
        Cut-off frequencies, from low to high, in Hz
    show_fig : bool, default=False
        Whether to show a figure of before/after spectra
    filter_order : int, default=4
        Filter order.
    padlen : int | None, default=None
        Pad length (the number of elements by which to extend x at both ends of
        axis before applying the filter). If ``None``, use the default value
        (https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html).
        The signal must have more elements than the pad length.

    Returns
    -------
    filtered : np.ndarray
        Filtered signal, in two columns, where the 0th is the time and the 1st
        is the signal value.
    """
    return _filter_kernel(
        orig_signal,
        cutoff_freq,
        'bandpass',
        show_fig=show_fig,
        filter_order=filter_order,
        padlen=padlen,
    )


def bandstop(
        orig_signal: np.ndarray,
        cutoff_freq: tuple[float, float],
        *,
        show_fig: bool = False,
        filter_order: int = 4,
        padlen: int | None = None,
) -> np.ndarray:
    """
    IIR band stop filter with zero phase distorsion.

    Parameters
    ----------
    orig_signal : np.ndarray
        The signal to be filtered (2 columns)
    cutoff_freq : tuple[float, float]
        Cut-off frequencies, from low to high, in Hz
    show_fig : bool, default=False
        Whether to show a figure of before/after spectra
    filter_order : int, default=4
        Filter order.
    padlen : int | None, default=None
        Pad length (the number of elements by which to extend x at both ends of
        axis before applying the filter). If ``None``, use the default value
        (https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html).
        The signal must have more elements than the pad length.

    Returns
    -------
    filtered : np.ndarray
        Filtered signal, in two columns, where the 0th is the time and the 1st
        is the signal value.
    """
    return _filter_kernel(
        orig_signal,
        cutoff_freq,
        'bandstop',
        show_fig=show_fig,
        filter_order=filter_order,
        padlen=padlen,
    )


def _filter_kernel(  # noqa: C901, PLR0915
        orig_signal: np.ndarray,
        cutoff_freq: float,
        filter_type: str,
        *,
        show_fig: bool = False,
        filter_order: int = 4,
        padlen: int | None = None,
) -> np.ndarray:
    if filter_type in {'bandpass', 'bandstop'}:
        if not isinstance(cutoff_freq, (list, tuple, np.ndarray)):
            raise TypeError(
                '`cutoff_freq` must be a list, tuple, or numpy array.'
            )

        if len(cutoff_freq) != NUM_CUTOFF_FREQS_BAND_FILTER:
            raise ValueError(
                '`cutoff_freq` must have length '
                f'{NUM_CUTOFF_FREQS_BAND_FILTER}.'
            )

        if cutoff_freq[1] <= cutoff_freq[0]:
            raise ValueError(
                '`cutoff_freq` must be two values from smaller to larger.'
            )

        fmin, fmax = cutoff_freq

    elif filter_type in {'highpass', 'lowpass'}:
        if not isinstance(cutoff_freq, (float, int, np.number)):
            raise TypeError(
                '`cutoff_freq` must be float, int, or numpy.number.'
            )
    else:
        raise ValueError(
            '`filter_type` must be in'
            " {'highpass', 'lowpass', 'bandpass', 'bandstop'}.",
        )

    hlp.check_two_column_format(orig_signal, name='`orig_signal`')

    x = orig_signal[:, 1]
    time = orig_signal[:, 0]
    dt = time[1] - time[0]

    sampling_rate = 1.0 / dt
    f_nyquist = sampling_rate / 2.0
    df = 1.0 / (len(x) * dt)
    Wn = np.array(cutoff_freq) / f_nyquist

    if filter_type == 'highpass' and cutoff_freq <= 0:
        return orig_signal

    if filter_type == 'lowpass' and cutoff_freq >= f_nyquist:
        return orig_signal

    if filter_type == 'bandpass':
        if fmax >= f_nyquist * 0.9999:
            return _filter_kernel(
                orig_signal,
                fmin,
                'highpass',
                show_fig=show_fig,
                filter_order=filter_order,
                padlen=padlen,
            )

        if fmin <= df:
            return _filter_kernel(
                orig_signal,
                fmax,
                'lowpass',
                show_fig=show_fig,
                filter_order=filter_order,
                padlen=padlen,
            )

    if filter_type == 'bandstop':
        if fmax >= f_nyquist * 0.9999:
            return _filter_kernel(
                orig_signal,
                fmin,
                'lowpass',
                show_fig=show_fig,
                filter_order=filter_order,
                padlen=padlen,
            )

        if fmin <= df:
            return _filter_kernel(
                orig_signal,
                fmax,
                'highpass',
                show_fig=show_fig,
                filter_order=filter_order,
                padlen=padlen,
            )

    sos = scipy.signal.butter(
        filter_order, Wn, btype=filter_type, output='sos'
    )
    y = scipy.signal.sosfiltfilt(sos, x, padlen=padlen)

    if show_fig:
        plt.figure()
        plt.subplot(221)
        plt.plot(time, x)
        plt.title('Original')
        plt.ylabel('Signal')
        plt.grid(ls=':')

        plt.subplot(223)
        plt.plot(time, y)
        plt.title('After filtering')
        plt.xlabel('Time [sec]')
        plt.ylabel('Signal')
        plt.grid(ls=':')

        ax = plt.subplot(222)
        freq_orig, spec_orig = fourier_transform(orig_signal).T
        plt.plot(freq_orig, spec_orig)
        ylim = ax.get_ylim()
        if (
            isinstance(cutoff_freq, (list, np.ndarray))
            and len(cutoff_freq) >= 1
        ):
            plt.plot([cutoff_freq[0]] * 2, ylim, c='orange')
            plt.plot([cutoff_freq[1]] * 2, ylim, c='orange')
        else:
            plt.plot([cutoff_freq] * 2, ylim, c='orange')

        plt.xscale('log')
        plt.xlim(0.01)
        plt.ylim(0, np.max(spec_orig[1:]))
        plt.grid(ls=':')
        plt.xlabel('Frequency [Hz]')
        plt.ylabel('Fourier amplitude')

        ax = plt.subplot(224)
        freq, spec = fourier_transform(np.column_stack((time, y))).T
        plt.plot(freq, spec)
        ylim = ax.get_ylim()
        if (
            isinstance(cutoff_freq, (list, np.ndarray))
            and len(cutoff_freq) >= 1
        ):
            plt.plot([cutoff_freq[0]] * 2, ylim, c='orange')
            plt.plot([cutoff_freq[1]] * 2, ylim, c='orange')
        else:
            plt.plot([cutoff_freq] * 2, ylim, c='orange')

        plt.xscale('log')
        plt.xlim(0.01)
        plt.ylim(0, np.max(spec[1:]))
        plt.grid(ls=':')
        plt.xlabel('Frequency [Hz]')
        plt.ylabel('Fourier amplitude')

        plt.tight_layout(pad=0.3, h_pad=0.5, w_pad=0.5)

    return np.column_stack((time, y))


def baseline(  # noqa: PLR0915
        orig_signal: np.ndarray,
        *,
        show_fig: bool = False,
        cutoff_freq: float = 0.20,
) -> np.ndarray:
    """
    Baseline correction of a time-domain signal using high pass filtering.

    Parameters
    ----------
    orig_signal : np.ndarray
        Original signal. Must have two columns.
    show_fig : bool, default=False
        Whether to show figures comparing before and after.
    cutoff_freq : float, default=0.20
        The frequency (unit: Hz) for high passing. Energies below this
        frequency are filtered out.

    Returns
    -------
    corrected : np.ndarray
        The corrected signal.
    """
    hlp.check_two_column_format(orig_signal, name='`orig_signal`')

    a = orig_signal[:, 1]
    time = orig_signal[:, 0]
    dt = time[1] - time[0]
    n0 = len(a)

    # ---------- Remove pre-event mean ----------------------------------------
    pre_mean = (a[0] + a[1] + a[2] + a[3] + a[4]) / 5.0
    # not in-place: `a` is a view of the caller's array (and may be int dtype)
    a = a - pre_mean  # noqa: PLR6104

    # ---------- Obtain first and last zero crossing --------------------------
    cross_bound_left = 0
    cross_bound_right = len(a)

    flag1 = 1 if a[0] >= 0 else -1

    for i in range(1, len(a)):
        flag2 = 1 if a[i] >= 0 else -1

        if flag1 * flag2 < 0:
            cross_bound_left = i
            break

    glaf1 = 1 if a[-1] >= 0 else -1

    for j in range(len(a) - 2, -1, -1):
        glaf2 = 1 if a[j] >= 0 else -1

        if glaf1 * glaf2 < 0:
            cross_bound_right = j
            break

    # ---------- Pad zeros on both ends ---------------------------------------
    a_cut = a[cross_bound_left : cross_bound_right + 1]

    filter_order = 2
    t_zpad = 1.5 * filter_order / cutoff_freq  # time span of zeros
    nr_zpad = int(
        np.max([1000, np.round(t_zpad / dt), cross_bound_left + 1]),
    )  # number of zeros added

    a_cut = np.append(np.zeros(nr_zpad), np.append(a_cut, np.zeros(nr_zpad)))
    t_cut = np.linspace(dt, len(a_cut) * dt, len(a_cut), endpoint=True)

    # ----------- Step 4: High-pass filter ------------------------------------
    a_new = highpass(np.column_stack((t_cut, a_cut)), cutoff_freq)
    a_new = a_new[:, 1]

    # ----------- Shift a_new in time to match original signal ----------------
    a_new = a_new[nr_zpad - cross_bound_left - 1 :]

    if len(a_new) >= n0:
        a_new = a_new[:n0]
    else:
        a_new = np.append(a_new, np.zeros(n0 - len(a_new)))

    a_new = np.column_stack((time, a_new))

    # ---------- Remove trend (assumed straight light) in displacement --------
    _, u_new = sr.num_int(a_new)
    u_new2 = _remove_linear_trend(u_new)

    v_new2 = sr.num_diff(u_new2)
    a_new2 = sr.num_diff(v_new2)

    # ----------- Show plots --------------------------------------------------
    if show_fig:
        v, u = sr.num_int(orig_signal)
        v_, u_ = sr.num_int(a_new2)

        plt.figure(figsize=(12, 7))

        ax = plt.subplot(331)
        ax.plot(time, a, c='b')
        ax.set_title('Uncorrected')
        ax.set_ylabel('Acceleration')
        ax.grid(ls=':')

        ax = plt.subplot(334)
        ax.plot(v[:, 0], v[:, 1], c='b')
        ax.set_ylabel('Velocity')
        ax.grid(ls=':')

        ax = plt.subplot(337)
        ax.plot(u[:, 0], u[:, 1], c='b')
        ax.set_ylabel('Displacement')
        ax.grid(ls=':')

        ax = plt.subplot(332)
        ax.plot(a_new2[:, 0], a_new2[:, 1], c='m')
        ax.set_title('Baseline corrected')
        ax.set_ylabel('Acceleration')
        ax.grid(ls=':')

        ax = plt.subplot(335)
        ax.plot(v_[:, 0], v_[:, 1], c='m')
        ax.set_ylabel('Velocity')
        ax.grid(ls=':')

        ax = plt.subplot(338)
        ax.plot(u_[:, 0], u_[:, 1], c='m')
        ax.set_ylabel('Displacement')
        ax.grid(ls=':')

        freq_o, spec_o = fourier_transform(orig_signal).T
        freq_n, spec_n = fourier_transform(a_new2).T

        ax = plt.subplot(333)
        ax.plot(freq_o, spec_o, c='b', lw=1.75)
        ax.plot(freq_n, spec_n, c='m', lw=1.15)
        ax.set_xscale('log')
        ax.set_xlim(0.01)
        ax.set_ylim(0, np.max(spec_o[1:]))
        ax.set_xlabel('Frequency [Hz]')
        ax.set_title('Fourier spectra')
        ax.grid(ls=':')

        plt.tight_layout(pad=0.3)

    return a_new2


def _remove_linear_trend(signal: np.ndarray) -> np.ndarray:
    t = signal[:, 0]
    x = signal[:, 1]

    slope, intercept = np.polyfit(t, x, 1)
    baseline = slope * t + intercept

    return np.column_stack((t, x - baseline))


def fourier_transform(
        signal_2_col: np.ndarray,
        *,
        real_val: bool = True,
        double_sided: bool = False,
        show_fig: bool = False,
) -> np.ndarray:
    """
    Fourier transform using FFT.

    Parameters
    ----------
    signal_2_col : np.ndarray
        Signal in two columns (time array and signal array).
    real_val : bool, default=True
        Whether to return the amplitude (or "magnitude") of the complex
        numbers.
    double_sided : bool, default=False
        Whether to return the second half of the spectrum (i.e. beyond the
        Nyquist frequency).
    show_fig : bool, default=False
        Whether to show figures of the spectrum.

    Returns
    -------
    spectra : np.ndarray
        A two-column array containing [freq_array, spectrum].
    """
    hlp.check_two_column_format(signal_2_col, '`signal_2_col`')

    signal_ = signal_2_col

    time_array = signal_[:, 0]
    x = signal_[:, 1]
    N = len(time_array)

    dt = float(time_array[1] - time_array[0])

    X = scipy.fftpack.fft(x)

    if not double_sided:
        freq_array = np.arange(1, int(np.ceil(N / 2.0)) + 1, 1) / (N * dt)
        if real_val:  # absolute Fourier spectra
            X = abs(X[0 : int(np.ceil(N / 2.0))])
            spectrum = X
        else:  # complex Fourier spectra
            X = X[0 : int(np.ceil(N / 2.0))]
            spectrum = X
    else:
        freq_array = np.arange(1, N + 1, 1) / (N * dt)
        if real_val:  # absolute Fourier spectra
            X = abs(X)
            spectrum = X
        else:  # complex Fourier spectra
            spectrum = X

    if show_fig:
        plt.figure(1)

        plt.subplot(211)
        plt.plot(time_array, x)
        plt.xlabel('Time [sec]')
        plt.ylabel('Acceleration')
        plt.grid(ls=':')

        plt.subplot(212)
        plt.plot(freq_array, abs(spectrum))
        plt.xlabel('Frequency [Hz]')
        plt.ylabel('Amplitude')
        plt.ylim(0, np.max(spectrum[1:]))
        plt.xlim(0.01)
        plt.grid(ls=':')
        if double_sided is False:
            plt.xscale('log')
        elif double_sided is True:
            pass

        plt.show()

    return np.column_stack((freq_array, spectrum))


def taper_Tukey(input_signal: np.ndarray, width: float = 0.05) -> np.ndarray:
    """
    Taper a time-domain signal on both ends with a Tukey window.

    Parameters
    ----------
    input_signal : np.ndarray
        Signal to be tapered. Can be 1D numpy array or 2D array with 2 columns.
    width : float, default=0.05
        The width of the Tukey window. The two tapered (cosine-shaped) ends
        together span ``width / 2`` of the signal length (``width / 4`` at each
        end), i.e., ``width / 2`` is the ``alpha`` parameter of
        ``scipy.signal.windows.tukey()``.

    Returns
    -------
    output : np.ndarray
        The tapered signal. If ``input_signal`` has 2 columns, the 0th column
        (time) is unchanged.

    Raises
    ------
    TypeError
        When the input signal is not a numpy array
    """
    if not isinstance(input_signal, np.ndarray):
        raise TypeError('`input_signal` should be a numpy array.')

    if input_signal.ndim == hlp.NDIM_2D_ARRAY:  # two columns
        time_array = input_signal[:, 0]
        second_col = input_signal[:, 1]
        ll = len(time_array)
        window = scipy.signal.windows.tukey(ll, alpha=width / 2.0)
        output = np.column_stack((time_array, second_col * window))
    elif input_signal.ndim == 1:
        ll = len(input_signal)
        window = scipy.signal.windows.tukey(ll, alpha=width / 2.0)
        output = input_signal * window
    else:
        raise TypeError(
            '`input_signal` should be either 1 or 2 dimensional. '
            'And if 2D, should have 2 columns.',
        )

    return output


def cumulative_Arias_intensity(accel_in_SI_unit: np.ndarray) -> np.ndarray:
    """
    Calculate the cumulative Arias intensity, pi / (2g) * integral of a^2 dt,
    of an acceleration time history.

    Parameters
    ----------
    accel_in_SI_unit : np.ndarray
        Acceleration in SI unit (i.e., m/s^2). It needs to be in two columns,
        with the first column being time array, and the second column being
        acceleration.

    Returns
    -------
    Ia : np.ndarray
        Arias intensity as a function of time (unit: m/s). It also has two
        columns. The intensity is 0 at the first time step, and the value at
        each later time step does not include the acceleration at that step.
    """
    g = 9.81  # unit: m/s/s

    t = accel_in_SI_unit[:, 0]
    a = accel_in_SI_unit[:, 1]

    dt = t[1] - t[0]
    increments = np.pi / (2 * g) * a[:-1] ** 2.0 * dt
    Ia = np.concatenate(([0.0], np.cumsum(increments, dtype=np.float64)))

    return np.column_stack((t, Ia))


def calc_transfer_function(
        input_signal: np.ndarray,
        output_signal: np.ndarray,
        *,
        amplitude_only: bool = True,
        smooth_signal: bool = False,
) -> np.ndarray:
    """
    Calculate transfer function between the output and input signals.

    The signals are in the time domain. The two signals need to have the same
    time interval and same length.

    Parameters
    ----------
    input_signal : np.ndarray
        Input signal in the time domain. Needs to have two columns.
    output_signal : np.ndarray
        Output signal in the time domain. Needs to have two columns.
    amplitude_only : bool, default=True
        Whether to keep only the amplitude of the transfer function.
    smooth_signal : bool, default=False
        Whether to smooth the amplitude spectrum. If ``smooth`` is ``True`` and
        ``amplitude_only`` is ``False``, an error will be raised.

    Returns
    -------
    trans_func_2col : np.ndarray
        The complex-valued or real-valued transfer function with two columns
        (frequency and ratio).

    Raises
    ------
    ValueError
        When the input or output signal contains invalid values
    """
    hlp.check_two_column_format(input_signal, name='`input_signal`')
    hlp.check_two_column_format(output_signal, name='`output_signal`')
    if hlp.check_numbers_valid(input_signal) in {
        hlp.CHECK_STATUS_NON_NUMERIC,
        hlp.CHECK_STATUS_NOT_FINITE,
    }:
        raise ValueError('`input_signal` contains invalid values.')

    if hlp.check_numbers_valid(output_signal) in {
        hlp.CHECK_STATUS_NON_NUMERIC,
        hlp.CHECK_STATUS_NOT_FINITE,
    }:
        raise ValueError('`output_signal` contains invalid values.')

    dt_in = input_signal[1, 0] - input_signal[0, 0]
    dt_out = output_signal[1, 0] - output_signal[0, 0]
    if not np.allclose(dt_in, dt_out, atol=1e-6):
        raise ValueError(
            'Time intervals of the input and output should match.'
        )

    N_in = input_signal.shape[0]
    N_out = output_signal.shape[0]
    if N_in != N_out:
        raise ValueError(
            'Length of the input and output signals should match.'
        )

    result_in = fourier_transform(input_signal, real_val=False)
    result_out = fourier_transform(output_signal, real_val=False)

    freq_in = result_in[:, 0]
    spectrum_in = result_in[:, 1]
    freq_out = result_out[:, 0]
    spectrum_out = result_out[:, 1]

    if not np.allclose(freq_in, freq_out, atol=1e-6):
        print(
            'WARNING in `calc_transfer_function()`: The frequency arrays '
            'of the output and input Fourier spectra do not match.',
        )

    freq = freq_in
    transfer_func = spectrum_out / spectrum_in

    if not amplitude_only and smooth_signal:
        raise ValueError(
            'If `smooth_signal` is set to True, `amplitude_only` '
            'needs to be also set to True.',
        )

    if not smooth_signal:
        if amplitude_only:
            trans_func_2col = np.column_stack((freq, np.abs(transfer_func)))
        else:
            trans_func_2col = np.column_stack((freq, transfer_func))
    else:
        transfer_func = lin_smooth(np.abs(transfer_func))
        trans_func_2col = np.column_stack((freq, transfer_func))

    return trans_func_2col


def log_smooth(
        signal: np.ndarray,
        win_len: int = 15,
        window: WindowName = 'hanning',
        *,
        lin_space: bool = True,
        fmin: float | None = None,
        fmax: float | None = None,
        n_pts: int | None = None,
        fix_ends: bool = True,
        beta1: float = 0.9,
        beta2: float = 0.9,
) -> np.ndarray:
    """
    Smooth a frequency spectrum with constant window size in logarithmic space.

    Parameters
    ----------
    signal : np.ndarray
        The signal to be smoothed. Must be a 1D numpy array.
    win_len : int, default=15
        The length of the convolution window.
    window : WindowName, default='hanning'
        The name of the window. One of 'flat', 'hanning', 'hamming',
        'bartlett', 'blackman'.
    lin_space : bool, default=True
        Whether the points of the signal is uniformly spaced linearly. If
        ``False``, the signal is treated as uniformaly spaced logarithmically.
    fmin : float | None, default=None
        Minimum frequency (in Hz) that the signal is spaced within. Only
        effective when ``lin_space`` is ``True``.
    fmax : float | None, default=None
        Maximum frequency (in Hz) that the signal is spaced within. Only
        effective when ``lin_space`` is ``True``.
    n_pts : int | None, default=None
        The number of points of the logarithmically interpolated the signal.
        Only effective when ``lin_space`` is ``True``.
    fix_ends : bool, default=True
        Whether to fix the two ends of the smoothed signal, so that the
        "boundary effect" from convolution can be corrected. If ``True``, the
        first and last n points will be adjusted using the exponentially
        weighted averaging method. (n is half of ``win_len``.)
    beta1 : float, default=0.9
        The "strength" of exponentially weighted averaging. For the head and
        the tail ends, respectively. Values should be within [0, 1].
    beta2 : float, default=0.9
        The "strength" of exponentially weighted averaging. For the head and
        the tail ends, respectively. Values should be within [0, 1].

    Returns
    -------
    smoothed_signal : np.ndarray
        The smoothed signal which has the same dimension as the original
        signal.

    Raises
    ------
    ValueError
        When the input values are not entirely valid
    """
    hlp.assert_1D_numpy_array(signal, name='`signal`')
    if signal.size < win_len:
        raise ValueError('Input vector needs to be bigger than window size.')

    if win_len < MIN_SMOOTHING_WINDOW_LEN:
        return signal

    if window not in {'flat', 'hanning', 'hamming', 'bartlett', 'blackman'}:
        raise ValueError(
            "'Window' should be 'flat', 'hanning', 'hamming', 'bartlett',"
            " or 'blackman'",
        )

    if lin_space and (fmin is None or fmax is None):
        raise ValueError(
            'If `lin_space` is `True`, `fmin` and `fmax` must be specified.',
        )

    if n_pts is None:
        n_pts = len(signal)

    if lin_space:
        lin_freq = np.linspace(fmin, fmax, n_pts)
        log_freq = np.logspace(np.log10(fmin), np.log10(fmax), n_pts)
        x = np.interp(log_freq, lin_freq, signal)  # interpolate into log space
    else:
        x = np.copy(signal)

    y = lin_smooth(x, win_len, window)

    if fix_ends:
        n = win_len // 2

        if beta1 < 0 or beta1 > 1:
            raise ValueError('`beta1` should be within [0, 1].')

        if beta2 < 0 or beta2 > 1:
            raise ValueError('`beta2` should be within [0, 1].')

        y[0] = np.mean(x[:n])
        for j in range(1, n):  # exponentially weighted average
            y[j] = beta1 * y[j - 1] + (1 - beta1) * x[j]

        y[-1] = np.mean(x[len(y) - n :])
        for j in range(len(y) - 2, len(y) - n - 1, -1):
            y[j] = beta2 * y[j + 1] + (1 - beta2) * x[j]

    smoothed_signal = y
    return smoothed_signal  # noqa: RET504


def lin_smooth(
        x: np.ndarray,
        window_len: int = 15,
        window: WindowName = 'hanning',
) -> np.ndarray:
    """
    Smooth the data using a window with requested size.

    This method is based on the convolution of a scaled window with the signal.
    The signal is prepared by introducing reflected copies of the signal (with
    the window size) in both ends so that transient parts are minimized in the
    begining and end part of the output signal.

    Parameters
    ----------
    x : np.ndarray
        The input signal. Should be a 1D numpy array
    window_len : int, default=15
        The dimension of the smoothing window; should be an odd integer
    window : WindowName, default='hanning'
        The type of window. One of 'flat', 'hanning', 'hamming', 'bartlett',
        'blackman'. A 'flat' window will produce a moving average smoothing.

    Returns
    -------
    np.ndarray
        The smoothed signal (same dimension as ``x``)

    Raises
    ------
    ValueError
        When the input values are not entirely valid

    See Also
    --------
    numpy.hanning, numpy.hamming, numpy.bartlett, numpy.blackman,
    numpy.convolve, scipy.signal.lfilter

    Notes
    -----
    - length(output) != length(input), to correct
      this: return y[(window_len/2-1):-(window_len/2)] instead of just y.
    - Copied from: http://scipy-cookbook.readthedocs.io/items/SignalSmooth.html
    - TO-DO: The window parameter could be the window itself if an array
      instead of a string

    Examples
    --------
    >>> t = linspace(-2, 2, 0.1)
    >>> x = sin(t) + randn(len(t)) * 0.1
    >>> y = lin_smooth(x)
    """
    if x.ndim != 1:
        raise ValueError('smooth only accepts one-dimensional arrays.')

    if x.size < window_len:
        raise ValueError('Input vector needs to be bigger than window size.')

    if window_len < MIN_SMOOTHING_WINDOW_LEN:
        return x

    if window not in {'flat', 'hanning', 'hamming', 'bartlett', 'blackman'}:
        raise ValueError(
            "'Window' should be 'flat', 'hanning', 'hamming', 'bartlett',"
            " or 'blackman'",
        )

    if window == 'flat':  # moving average
        w = np.ones(window_len, 'd')
    else:
        w = getattr(np, window)(window_len)

    return np.convolve(w / w.sum(), x, mode='same')


def sine_smooth(
        signal: np.ndarray,
        window_span: float = 0.3,
) -> np.ndarray:
    """
    Smooth a Fourier amplitude spectrum using a sine-shaped window.

    The amplitudes are converted to a one-sided power spectrum, which is
    convolved with a Parzen window (whose shape is ``(sin(u) / u) ** 4``) and
    converted back to amplitudes. The parts of the window that fall beyond the
    first and the last frequencies are folded back in, by mirroring them about
    those frequencies.

    Parameters
    ----------
    signal : np.ndarray
        A 2D numpy array with 2 columns: evenly spaced frequencies (in Hz) and
        the Fourier amplitudes.
    window_span : float, default=0.3
        Width (bandwidth) of the smoothing window, in Hz.

    Returns
    -------
    sm_signal : np.ndarray
        The smoothed Fourier amplitudes (a 1D numpy array), at the frequencies
        of ``signal``.
    """
    x = signal[:, 1]
    n = x.shape[0]

    freqs = signal[:, 0]

    df = freqs[1] - freqs[0]
    T = 1 / df

    udf = 1.854305 / window_span * df

    # One half of the symmetric window: ``w[l]`` is the weight at ``l`` bins
    # from the center. The window spans ``pad`` bins on each side.
    lmax = int(np.floor(2 / udf) + 1)
    pad = lmax - 1
    w = np.zeros(lmax)

    w[0] = 0.75 * udf
    dif = 1.570796 * np.arange(1, lmax) * udf
    w[1:] = w[0] * (np.sin(dif) / dif) ** 4

    # One-sided power spectrum
    g = 2 * x**2 / T
    g[0] = x[0] ** 2 / T
    g[-1] = x[-1] ** 2 / T

    # ``g_conv[pad + k]`` is the convolution at the k-th bin. ``g_conv`` also
    # has ``pad`` values beyond the first bin and beyond the last bin.
    g_conv = np.convolve(g, np.concatenate((w[:0:-1], w)))
    g_smoothed = g_conv[pad : pad + n].copy()

    # Fold the parts beyond the first bin and beyond the last bin back in, by
    # mirroring them about those bins. If the window spans more bins than the
    # spectrum has, the parts that this mirroring puts beyond the other end of
    # the spectrum are dropped.
    n_mirrored = min(pad, n - 1)
    before_first = g_conv[pad - n_mirrored : pad]
    after_last = g_conv[pad + n : pad + n + n_mirrored]
    g_smoothed[1 : n_mirrored + 1] += before_first[::-1]
    g_smoothed[n - 1 - n_mirrored : n - 1] += after_last[::-1]

    sm_signal = np.sqrt(g_smoothed * T / 2.0)
    sm_signal[0] = np.sqrt(g_smoothed[0] * T)
    sm_signal[-1] = np.sqrt(g_smoothed[-1] * T)

    return sm_signal
