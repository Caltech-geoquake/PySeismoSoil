# Change Log

## [Unreleased]

- Changed
  - `GOF_Scores.calc_scores()` now discards the scores of its earlier calls, so
    `get_scores()`, `scores`, and `print()` only have the scores of the last
    call. Before, scores that the last call did not calculate kept their old
    values, which could be for another frequency band, and the printed average
    included them. Code that calculates the groups of scores in separate calls,
    and then uses `get_scores()` or `print()`, needs to calculate them in one
    call instead. `scores` is now a new array after each call, so an array from
    an earlier `get_scores()` call no longer changes (#169)
  - The attributes `Vs30`, `z1`, and `PGA` of `Site_Factors` are now always
    `float`, also for integer inputs (e.g., 300.0 instead of 300). Code that
    puts them into file names, for example, may need to change (#170)
  - With `lenient=True` and without `z1_in_m`, `Site_Effect_Adjustment.z1` (and
    the title of the figure of `run()`) is now 8 m when the z1 estimated from
    Vs30 is below 8 m, instead of the estimate. The output motion does not
    change, because 8 m was already used for it (#168)
  - `Linear_Simulation()`, `Equiv_Linear_Simulation()`, and
    `Nonlinear_Simulation()` now raise a `ValueError` when the Vs profile has
    no half space, i.e., when the thickness of its last row is not 0. If all
    the rows are soil layers, add a row for the rock below them, with zero
    thickness, or use `Vs_Profile(..., add_halfspace=True)`, which gives the
    half space the properties of the last layer. If the last row is meant to be
    the half space, set its thickness to 0. Before, `run()` failed with unclear
    errors for such a profile. The only exception was
    `Linear_Simulation.run(every_layer=False)`, which used the last soil layer
    as the half space and ignored its thickness, without a warning. Code that
    did this needs to change, and its results may change too. To get the same
    results as before, set the thickness of the last row to 0 (#166)
  - This also applies to the profiles that `SVM.get_randomized_profile()`
    returns without a half space, which happens when the Vs of the last layer
    is 1,000 m/s or higher (#48, #166)
  - `helper_simulations.linear()` and `equiv_linear()` now raise the same
    error, instead of an unclear one about array dimensions (#166)
  - `Ground_Motion.amplify()`, `Ground_Motion.deconvolve()`, and the
    amplification functions, transfer functions, and fundamental frequencies of
    `Vs_Profile` do not change. They still use the last row of the profile as
    the half space, whatever its thickness is. Their docstrings now say so
    (#166)
  - With G/Gmax curves, `HH_Calibration.fit()` and `hh_param_from_curves()` now
    raise a `ValueError` when the last row of the Vs profile has a thickness
    larger than 0 and material number 0, because this row is a soil layer.
    Before, they returned the parameters of the other layers (#166)
  - `hh_param_from_curves()` now raises a `ValueError` with a message when
    `curves` does not have the curves of every soil layer. Before, it raised an
    `AssertionError` without a message, or left out the last layer if the
    profile had no half space (#166)
  - `SVM.get_discretized_profile()` now raises a `ValueError` that names the
    argument when `Vs_increment` or `fixed_thk` is not positive (#82)
- Fixed
  - `Site_Effect_Adjustment()` without `z1_in_m` no longer raises a
    `ValueError` about z1 for valid Vs30 values above about 945.8 m/s (up to
    950 m/s). The z1 that it estimates from Vs30 is slightly below 8 m for
    them, which is the smallest z1 that has site factors, so it now uses 8 m. A
    `z1_in_m` below 8 m that the user gives still raises the error (#168)
  - `Site_Factors()` now converts Vs30, z1, and PGA to `float` before it checks
    their ranges. With `PGA_in_g=np.float32(0.01)`, which is slightly smaller
    than 0.01, it now raises the same error as for other PGA values that are
    too small, or uses 0.01 g with `lenient=True`. Before,
    `get_amplification()` and `get_phase_shift()` failed with "One of the
    requested xi is out of bounds in dimension 2" in both cases. The errors
    about values out of range now also show the value (#170)
  - The calibration functions no longer leave out the last soil layer of a Vs
    profile that has several soil layers and no half space. This affects
    `HH_Calibration.fit()`, `hh_param_from_profile()`,
    `hh_param_from_curves()`, `Damping_Calibration.get_damping_curves()`,
    `get_HH_x_param()`, and `get_H4_x_param()`: they now leave out the last row
    only if its thickness is 0, the same as `Vs_Profile.n_layer`. The results
    for the other layers do not change. `HH_Calibration` can now also calibrate
    such a profile with `Tmax_profile`, which always raised a `ValueError`
    before (#166)
  - `SVM.get_discretized_profile()` failing for many valid values of
    `Vs_increment` (such as 1 m/s, or values close to the max Vs), because the
    half space was treated as a soil layer (#82)

## [0.8.0] - 2026-12-27

- Changed
  - `save_txt()` of `HH_Param_Multi_Layer` and `MKZ_Param_Multi_Layer` now
    writes 6 significant digits by default (was 5), the same as the files that
    `get_all_HH_x_params()` and `get_all_H4_x_params()` save
  - `helper_mkz_model.deserialize_array_to_params()` now raises a `ValueError`
    with a message when the array does not have 4 values, instead of a bare
    `AssertionError` (which `python -O` skips)
  - `MKZ_Param_Multi_Layer.serialize_to_2D_array()` now returns the layout of
    the H4 parameter files that the class reads (rows gamma_ref, 0, s, beta),
    instead of the rows gamma_ref, s, beta, Gmax. Code that reads rows of its
    result by position needs to change. Like `save_txt()`, it warns when it
    drops a Gmax other than 1.0 (#79)
  - `Vs_Profile()` no longer converts the units of the numpy array that it is
    given. Code that used the array in SI units after building a profile from
    it with `damping_unit='%'` or `density_unit='g/cm^3'` needs to pass these
    units again when it builds another profile from the array (as the demo
    notebook `Demo_02_Vs_Profile.ipynb` now does) (#95)
  - `Vs_Profile(add_halfspace=True)` now gives a new material number (the
    largest one plus 1, as `Vs_Profile.truncate()` does) to the old last layer
    when it has material number 0, because it is no longer the last layer. An
    equivalent-linear or nonlinear simulation with such a profile needs G/Gmax
    and damping curves (or parameters) for this material number too. (Before,
    every simulation with such a profile raised a `ValueError`) (#106)
  - `Nonlinear_Simulation()` now raises a `TypeError` when `G_param` or
    `xi_param` is not an `HH_Param_Multi_Layer` object, such as an
    `MKZ_Param_Multi_Layer` object, which the docstrings said it accepted. The
    nonlinear kernel (NLHH) reads only HH parameters, so `run()` failed with
    MKZ parameters (#124)
  - `Batch_Simulation.run(catch_errors=True)` now prints the message of each
    `ValueError` that it catches (such as the error output of the nonlinear
    kernel), instead of only "Warning: ValueError encountered." (#124)
  - `raw_data` of `Curve`, `GGmax_Curve`, `Damping_Curve` and `Stress_Curve` is
    now a copy of the input array (not the array itself), in the same units as
    the other attributes: strain and damping in %, and stress in kPa. With
    `interpolate=True`, it used to keep the units of the input (e.g., strain in
    unit 1 for `strain_unit='1'`), although `plot(plot_interpolated=False)`
    plots it on a "Strain [%]" axis and the damping fits take it in %. The
    other attributes (`strain`, `values`, `GGmax`, `damping`, `stress`) are no
    longer views of `raw_data` (they were with `interpolate=False`).
    `raw_data`, `strain` and `values` are now float arrays, even for integer
    input (#85)
  - `linear_tf()`, and so `Vs_Profile.get_ampl_function()` and
    `Vs_Profile.get_transfer_function()`, now return frequencies up to `fmax`:
    with the defaults (`fmax=30`, `freq_resolution=0.05`), 600 frequencies
    ending at 30 Hz, instead of 599 ending at 29.95 Hz.
    `Vs_Profile.get_f0_RO()` and `get_f0_BH()` now also look at 30 Hz. The
    transfer function that `linear_site_resp()` returns (and that
    `Linear_Simulation` keeps) can also have one more frequency, above the
    highest frequency of the input motion. This changes the output motions only
    by rounding errors, except for input motions that have about 40 points or
    fewer, or that are shorter than about twice the time that waves take to
    travel through the soil (such as 0.5 s, or a few seconds for soil 1 km
    deep) (#98)
  - `Site_Effect_Adjustment.run()` no longer accepts `deconv` and `taper`, two
    undocumented keywords that it passed on to `amplify_motion()` through
    `**kwargs_to_plot`. It now raises a `TypeError` for them. (`taper=True`
    already failed on SciPy 1.13 and later, see #69.) To taper the input
    motion, taper it before creating the `Site_Effect_Adjustment`, e.g.,
    `Ground_Motion(helper_signal_processing.taper_Tukey(gm.accel), unit='m')`
    (#90)
  - `Site_Factors` (and so `Site_Effect_Adjustment`) now uses trilinear
    interpolation between the 8 reference points around the given Vs30, z1, and
    PGA. Before, it interpolated within one tetrahedron of a triangulation of
    these points, so that the result depended on how the points were split. For
    the amplification factors, which are ratios, the natural logarithms are now
    interpolated. This changes the amplification and phase factors between the
    reference points. Among 64,960 points that cover all the cells of the grid,
    the largest change of the Fourier amplification factors (`nl_hh`) over all
    frequencies is up to 3.1% at half of the points, up to 7.8% at 90% of them,
    up to 16% at 99% of them, and 37% at the worst one. The changes are larger
    with `method='eq_hh'`, especially above 10 Hz (#105, #100)
  - `Ground_Motion.compare()` and `helper_site_response.compare_two_accel()`
    now interpolate the two records onto a time array that starts at the
    earlier start time of the two records, instead of at the time step. The
    time histories in the figure now start there (e.g., at 0 for records that
    start at 0), and the transfer function is computed from a different number
    of samples, so its frequency points shift slightly (#96)
  - `get_curve_matrix()` of `Multiple_GGmax_Curves` and
    `Multiple_Damping_Curves` now raises a `ValueError` when `save_to_file` is
    `True` and `full_file_name` is `None`. Before, `save_to_file` was ignored
    (#64)
  - `Ground_Motion()` now raises a `ValueError` when `unit` is a velocity unit
    ('m/s', 'cm/s') and `motion_type` is not 'veloc', or an acceleration unit
    ('m/s/s', 'cm/s/s', 'gal', 'g') and `motion_type` is not 'accel'. The units
    'm' and 'cm' are still accepted with every `motion_type`. The docstring
    already said so, but only 'g' and 'gal' were checked (#92)
  - `log_scale` of `Frequency_Spectrum.get_smoothed()` now defaults to `True`
    (the same default as in `Frequency_Spectrum()`), so it no longer needs to
    be passed (#68)
  - `n_layer` of `HH_Param_Multi_Layer`, `MKZ_Param_Multi_Layer`,
    `Multiple_Damping_Curves` and `Multiple_GGmax_Curves` is now a read-only
    property that returns the length of the list (`param_list` or `curves`), so
    it can no longer be set (#83)
  - `HH_Param_Multi_Layer` and `MKZ_Param_Multi_Layer` now raise a `TypeError`
    when an item assigned with `param[i] = ...` is not an `HH_Param` (or
    `MKZ_Param`), and when any item assigned to a slice (`param[i:j] = [...]`)
    is not. Before, any item was accepted, which made the object fail later
    (for example, in `serialize_to_2D_array()`) (#83)
  - `serialize_params_to_array()` of `helper_hh_model` and `helper_mkz_model`,
    and `helper_hh_model.deserialize_array_to_params()`, now raise a
    `ValueError` with a message when the number of parameters is wrong, instead
    of a bare `AssertionError` (which `python -O` skips) (#89)
  - `HH_Param_Multi_Layer` and `helper_hh_model.deserialize_array_to_params()`
    now raise a `ValueError` when a parameter is NaN (for example, from an
    empty cell or a trailing delimiter in the file) or infinite. Before, they
    loaded it, and the curves of that layer were NaN. The errors of
    `HH_Param_Multi_Layer()` name the layer, as those of
    `MKZ_Param_Multi_Layer()` do (#125)
  - The tests of the damping fits with DEAP (`use_scipy=False`) now show as
    skipped when DEAP is not installed, instead of passing without fitting
    anything. `tox` (and so CI) and `requirements.dev` now install DEAP, so
    these tests run (#76)
  - Three test assertions that passed whatever the code under test returned (or
    that tested a different line) can now fail: the correlation of the
    integrated displacement, the type check of `Multiple_Curves.append()`, and
    the shape of K0 (#100)
  - `helper_gof_scores.calc_AriasIntensity()` and `Ground_Motion` now compute
    the Arias intensity with one shared function,
    `helper_signal_processing.cumulative_Arias_intensity()`, which uses
    `np.cumsum()` instead of a Python loop. The results are identical (#46)
  - The cross-correlation score d10 (`helper_gof_scores.d_10()`, and
    `GOF_Scores.calc_scores(score_cross_correlation=True)`) is now
    `10 * (1 - max(r, 0))`, where `r` is the normalized cross-correlation: 0 is
    a perfect match, like in the other scores, and 10 is no (or a negative)
    correlation. It was `1 / (10 * |r|)`, which was higher for a worse match,
    and which did not see a difference in sign. It now also uses `fmin` and
    `fmax`, which it ignored before: frequencies outside this band are filtered
    out of both records first (and the figure shows the filtered records).
    `d_10()` now raises a `ValueError` when the time steps of the two records
    differ by more than 0.1%, when `fmin` is not lower than the Nyquist
    frequency, and when `fmax` is too low for the length of the records (#43)
  - The average score that `GOF_Scores` prints is now the average of d1 to d9.
    It no longer includes the cross-correlation score d10, which is very
    sensitive to small misalignments, and which is never negative, so that a
    worse d10 could make a negative average look better. d10 is printed below
    the average instead (#43)
  - Tests that were too weak to catch errors are now stricter: the MKZ fitting
    test checks R^2 (it checked r), the damping curves of two actual sets of
    parameters (HH and H4) are compared with regression benchmarks, and the
    lower limit of 0 on the damping values is tested (#112)
- Fixed
  - `Damping_Calibration.get_H4_x_param()` returning HH parameters
    (`HH_Param_Multi_Layer`) instead of H4 (MKZ) parameters
    (`MKZ_Param_Multi_Layer`) (#60)
  - The low-pass, high-pass, band-pass, and band-stop filters shifting the
    signal in time (not zero-phase) and ignoring `padlen`. This also affected
    `baseline()`, `Ground_Motion.baseline_correct()`, and the GoF scores. The
    filters now run forward and backward, so they attenuate twice as much (in
    dB) as before (e.g., the gain at the cut-off frequency is 1/2 instead of
    1/sqrt(2)). They also raise a `ValueError` when the signal does not have
    more time steps than the pad length (150 by default in `Ground_Motion`'s
    filter methods) (#77)
  - `amplify_motion()` (also used by `linear_site_resp()`, `Ground_Motion`, and
    `Site_Effect_Adjustment`) applying the transfer function one frequency bin
    too high, and, with `extrap_tf=False`, downsampling the motion even if the
    transfer function reached the Nyquist frequency (#78)
  - `MKZ_Param_Multi_Layer` reading H4 parameter files (and 2D arrays) in the
    wrong row order, which made `s` 0 and the G/Gmax and damping curves flat.
    Its `save_txt()` and `get_all_H4_x_params(save_txt=True)` now also write
    the file format (gamma_ref, 0, s, beta). This format has no Gmax, so
    `save_txt()` warns (once, naming the layers) when it drops a Gmax other
    than 1.0. A file or 2D array that is not valid H4 parameters now raises a
    `ValueError` that names the layer: its 2nd row ("b") is not 0, it has NaN
    (for example, from a trailing delimiter), or it does not have 4 rows. H4
    files written by 0.7.1 or earlier have the rows gamma_ref, s, beta, Gmax,
    so they raise this error. To convert one, delete its 4th row and insert a
    row of zeros as its 2nd row, e.g.,
    `np.insert(np.genfromtxt(old_file, ndmin=2)[:3], 1, 0, axis=0)` (#79)
  - `HH_Param_Multi_Layer` and `MKZ_Param_Multi_Layer` failing to load a
    one-layer parameter file, including one written by `save_txt()` (#86)
  - `Vs_Profile()` converting the damping (`damping_unit='%'`) and density
    (`density_unit='g/cm^3'`) units of a 5-column numpy array inside the
    caller's array, so that a second profile from the same array converted them
    twice, and raising a `TypeError` for an integer array. The private arrays
    of the profile (`_thk`, `_vs`, etc.) were also views of the caller's array
    instead of `vs_profile`, so changing that array afterwards changed the
    results of `get_depth_array()` and `truncate()` (#95)
  - `Vs_Profile.truncate()` changing the layer thicknesses of the original
    profile (#75)
  - `Vs_Profile.to_txt()` raising a `TypeError` with its default `precision` (a
    tuple). It now accepts a tuple or a list (#63)
  - `Vs_Profile(add_halfspace=True)` leaving material number 0 on the old last
    layer, so the new profile failed the format check, e.g.,
    `Vs_Profile(prof.vs_profile)` raised a `ValueError` (#106)
  - `Nonlinear_Simulation.run()` not checking the exit status of the nonlinear
    kernel: when the kernel failed, `run()` read its empty output files and
    failed with an unrelated `ValueError`. It now raises a `ValueError` that
    includes the error output of the kernel (such as
    `forrtl: severe (24): end-of-file during read`), and keeps the files of the
    simulation in `sim_dir`. `Batch_Simulation(catch_errors=True)` still
    catches this error (#124)
  - `Nonlinear_Simulation.run()` leaving the working directory changed to
    `sim_dir` when it failed. With `Batch_Simulation(catch_errors=True)`, the
    next simulations then created their directories inside that `sim_dir`,
    unless `base_output_dir` was an absolute path (#124)
  - `Batch_Simulation.run()` adding an `output_dir` (or `sim_dir`) key to the
    caller's `options` dict (with `parallel=False`), so that using the dict
    again for a nonlinear batch raised a `TypeError` (#101)
  - `Batch_Simulation.run()` raising an `AttributeError` (and returning no
    results) with `parallel=True`, `catch_errors=True` and `show_fig` when a
    simulation failed (#124)
  - `Simulation_Results.plot(save_fig=True, output_dir=...)` saving the
    max-profiles figure to the `output_dir` of the object instead of the given
    `output_dir` (and failing when that directory did not exist) (#61)
  - `Curve`, `GGmax_Curve`, `Damping_Curve` and `Stress_Curve` converting units
    inside the caller's array: `strain_unit='1'` (the default of
    `Stress_Curve`), `damping_unit='1'`, and a `stress_unit` other than 'kPa'.
    `Stress_Curve` also no longer raises a `TypeError` for an integer array
    with a `stress_unit` other than 'kPa' (#85)
  - `Damping_Curve.get_HH_x_param()`/`get_H4_x_param()` and
    `Multiple_Damping_Curves.get_all_HH_x_params()`/`get_all_H4_x_params()`
    fitting strain (or damping) values 100 times too small for curves created
    with `interpolate=True` and `strain_unit='1'` (or `damping_unit='1'`) (#85)
  - `Curve`, `GGmax_Curve` and `Damping_Curve` with `interpolate=True` and
    `strain_unit='1'` reading `min_strain` and `max_strain` in unit 1 instead
    of %, so the default range (1e-4 to 10) gave a strain array from 0.01% to
    1000%, and the curve was cut off at small strains and flat at large
    strains. The data is now converted to % before it is interpolated. Code
    that passes `min_strain` and `max_strain` in unit 1 to get the right range
    (e.g., 1e-6 and 0.1) needs to pass them in % instead (1e-4 and 10) (related
    to #85)
  - `helper_hh_model.fit_HH_x_single_layer()` and
    `helper_mkz_model.fit_H4_x_single_layer()` subtracting the initial damping
    inside the caller's array. Through `Damping_Curve.get_HH_x_param()`/
    `get_H4_x_param()` and `Multiple_Damping_Curves.get_all_HH_x_params()`/
    `get_all_H4_x_params()` (with `parallel=False`), this shifted the curves
    down by their initial damping: `raw_data` (the caller's array) and, for
    curves that are not interpolated, also `damping` and `get_curve_matrix()`.
    So `show_fig=True` of `get_all_HH_x_params()`/`get_all_H4_x_params()` also
    plotted the shifted data, unlike with `parallel=True`. The figure of
    `fit_HH_x_single_layer(show_fig=True)` and
    `fit_H4_x_single_layer(show_fig=True)` (and so of
    `Damping_Curve.get_HH_x_param()`/`get_H4_x_param()`) now also shows the
    damping data as given (it showed the data shifted to start at 0), like
    `get_all_HH_x_params()`/`get_all_H4_x_params()` (#84)
  - `find_f0()` (and so `Frequency_Spectrum.get_f0()`,
    `Vs_Profile.get_f0_RO()`, and `Vs_Profile.get_f0_BH()`) returning the last
    frequency instead of the peak when the first peak is at the second-to-last
    frequency, returning the first frequency when the spectrum dips slightly
    (or is flat) at the start before it rises to its first peak, and raising
    `UnboundLocalError` for a spectrum with one frequency (#94)
  - The frequency array of `linear_tf()` stopping one step short of `fmax` for
    many inputs, including the defaults (`fmax=30`, `freq_resolution=0.05`),
    because `np.floor_divide(fmax, freq_resolution)` rounds down the exact
    quotient of the binary floats (599 for 30 / 0.05). When `fmax` is smaller
    than `freq_resolution` (an empty frequency array), `linear_tf()` (and so
    `Vs_Profile.get_ampl_function()` and `get_transfer_function()`) now raises
    a `ValueError` with a message, instead of an `UnboundLocalError` (#98)
  - `Parameter()` documenting a default, `allowable_keys=None`, that always
    raised a `TypeError`. `allowable_keys` is now a required keyword argument
    (with no default), as `HH_Param` and `MKZ_Param` already pass it (#110)
  - `repr()` and `print()` of `HH_Param` and `MKZ_Param` raising a `TypeError`
    when a parameter value is a NumPy `int64` or `float32`, for example, in
    `HH_Param_Multi_Layer` or `MKZ_Param_Multi_Layer` made from an integer or
    float32 array. These values now print as floats, such as `1.0` (#88)
  - `Site_Effect_Adjustment.run()` documenting `**kwargs_to_plot` as keyword
    arguments for `matplotlib.pyplot.plot()`, while matplotlib keywords such as
    `color` raised a `TypeError` (from `amplify_motion()`, which received
    them). `run()` now has a documented `dpi` parameter (the only plotting
    option that worked) instead of `**kwargs_to_plot`, so matplotlib keywords
    raise a `TypeError` from `run()` itself (#90)
  - `Ground_Motion.compare()` and `helper_site_response.compare_two_accel()`
    dropping the first sample of records that start at 0, filling the time from
    the time step to the start of records that start later with copies of their
    first value, and (because of rounding in the time columns) sometimes adding
    time steps past the end of both records (#96)
  - `get_curve_matrix()` of `Multiple_GGmax_Curves` and
    `Multiple_Damping_Curves` raising a `ValueError` ("Geometric sequence
    cannot include zero") when the curves have different numbers of points, and
    a shorter curve starts at a strain of 0. The shorter curves are
    interpolated at strains evenly spaced in log scale. For such a curve, the
    first strain now stays 0, and the others start from its smallest positive
    strain (#109)
  - Documented parameters that were accepted but ignored: `Ground_Motion()`
    ignored `**kwargs_to_genfromtxt` (such as `skip_header`) when reading a
    file; `Multiple_Curves.plot()` (and so `plot()` of `Multiple_GGmax_Curves`
    and `Multiple_Damping_Curves`) and `Parameter.plot_curves()` (of `HH_Param`
    and `MKZ_Param`) ignored `**kwargs_to_matplotlib` (such as `color`); and
    `get_curve_matrix()` of `Multiple_GGmax_Curves` and
    `Multiple_Damping_Curves` ignored `save_to_file` and `full_file_name`. The
    keyword arguments are now passed to `numpy.genfromtxt()` and matplotlib,
    and `save_to_file=True` now saves the curve matrix to `full_file_name`,
    with the same delimiter (`sep`) as the curve file that the object was read
    from (tab by default) (#64)
  - `helper_site_response.fit_all_damping_curves()` failing only after all the
    (possibly long) fitting when `save_txt=True` without `func_serialize` or
    `txt_filename`, or when `save_fig=True` without `fig_filename`. It now
    raises a `ValueError` before the fitting starts (#97)
  - `save_fig=True` saving no figure unless `show_fig` was also `True`, in
    `fit_all_damping_curves()` and in `get_all_HH_x_params()` and
    `get_all_H4_x_params()` of `Multiple_Damping_Curves` (and so in
    `Damping_Calibration.get_HH_x_param()` and `get_H4_x_param()`). The figure
    is now saved; with `show_fig=False`, it is then closed instead of shown.
    Without `fig_filename`, the `get_all_*()` methods of an object created from
    a "curve" file save it as "HH_x_SITE_NAME.png" or "H4_x_SITE_NAME.png" in
    the current working directory (#97)
  - `fit_all_damping_curves()`, `response_spectra()` (and so
    `Ground_Motion.get_response_spectra()`), and `Batch_GOF_Scores.run()` not
    closing their multiprocessing pools when `parallel=True`. The worker
    processes kept running until the pool was garbage-collected, which also
    emitted a `ResourceWarning` (#99)
  - `response_spectra()` accepting a time array whose steps shrink, and then
    computing the spectra with the first time step for the whole record. Like a
    time array whose steps grow, it now raises a `ValueError`. This also
    applies to `Ground_Motion.get_response_spectra()` and to the spectra scores
    (d8 and d9, `score_spectra=True`) of `GOF_Scores.calc_scores()`. The steps
    also shrink when the time column of an evenly sampled record is rounded so
    that its first step is too long, such as 0, 0.006667, 0.013333, 0.02 for
    150 Hz. Such a record is now also rejected; give `Ground_Motion` only the
    motion (one column) and the exact `dt` instead (#66)
  - The band-pass and band-stop filters (`helper_signal_processing.bandpass()`
    and `bandstop()`, and the `Ground_Motion` methods) raising Python's generic
    unpacking error, instead of their own `TypeError` or `ValueError` that
    explains the problem, when `cutoff_freq` is a scalar or does not have 2
    values (#67)
  - `str()` of a `GOF_Scores` object raising `ZeroDivisionError` when no score
    has been calculated (e.g., before `calc_scores()` is run). It now shows the
    average score as `nan` (#65)
  - `helper_gof_scores.S_()` changing the caller's arrays (it clipped the
    values below machine epsilon in place) (#45)
  - `sine_smooth()` raising `IndexError` for spectra with more than about 4490
    frequencies whose spacing is coarser than `window_span / 1.854305` (about
    0.16 Hz at the default `window_span=0.3`). It now uses a convolution
    instead of Python loops, which is also much faster on long spectra (such as
    those that `GOF_Scores.calc_scores()` smooths), with the same results to
    within rounding (#44)
  - `helper_hh_calibration.produce_Darendeli_curves()` raising a `TypeError`
    when `strain_in_pct` is not given (the default, `None`, now uses
    `numpy.geomspace(1e-4, 10, 400)` as documented) (#87)
  - `helper_hh_calibration._calc_vertical_stress()` setting a 0 m last
    thickness to 1 m in the caller's array (it now does this on a copy), and
    its density-unit warning naming `__calc_vertical_stress()` (#120)
  - `Ground_Motion()` converting the unit inside the caller's two-column array,
    and keeping that array as its `accel` (or `veloc`/`displ`), so that later
    changes to one changed the other. For an integer array, the conversion also
    truncated the values (e.g., 420 gal became 4 m/s/s instead of 4.2). It now
    converts a float copy (#59)
  - `Ground_Motion.save_accel()` rescaling the object's own `accel` when saving
    in g, gal, or cm/s/s, so that every later save and method used the rescaled
    data (#58)
  - `taper_Tukey()` raising an `AttributeError` on SciPy 1.13 and later (which
    removed `scipy.signal.tukey()`), which also broke `taper=True` of
    `amplify_motion()` and `Ground_Motion.amplify_by_tf()`, and raising a
    `TypeError` for 2-column input (#69)
  - `Frequency_Spectrum.get_smoothed()` raising an `UnboundLocalError` unless
    `show_fig=True`. It now returns `None` as the figure and axes when
    `show_fig` is `False` (#68)
  - `len()` and `n_layer` of `HH_Param_Multi_Layer`, `MKZ_Param_Multi_Layer`,
    `Multiple_Damping_Curves` and `Multiple_GGmax_Curves` being wrong after
    deleting a slice (`del obj[1:4]`), or after assigning a list of a different
    length to a slice of the parameter classes (`param[0:3] = []`). Then
    `obj[len(obj) - 1]` raised an `IndexError`, and `Nonlinear_Simulation`
    accepted too few sets of parameters for the material numbers of the Vs
    profile, and told the solver the wrong number of sets (`n_ma` in
    `control.dat`) (#83)
  - Indexing these four classes with a NumPy integer (such as `np.int64(0)`)
    raising a `TypeError` (#83)
  - The `rediscretized_profile` in the results of `Linear_Simulation.run()`
    (with `every_layer=True`, the default) and `Equiv_Linear_Simulation.run()`
    (also when run by `Batch_Simulation`) having densities 1000 times too
    large, e.g., 1,900,000 instead of 1,900 kg/m^3. The re-discretized profile
    file (`*_re-discretized_profile.txt`) that `Simulation_Results.to_txt()` or
    `run(save_txt=True)` saves had the same error, so its density column
    changes too. The simulations themselves used the correct densities, so the
    other results do not change (#36)
  - `hh_param_from_profile()`, `hh_param_from_curves()`, `HH_Calibration.fit()`
    and `Damping_Calibration.get_damping_curves()` now work for a Vs profile
    with a single soil layer and no half space, instead of failing with an
    `IndexError`. A profile that is only a half space raises a `ValueError`
    that says so (#119)
  - The docstrings of `Site_Factors` and `Site_Effect_Adjustment` describing
    `lenient` the wrong way around: out-of-range values raise a `ValueError`
    with `lenient=False`, and are replaced with the closest boundary values
    with `lenient=True` (#91)
  - `Site_Factors()` and `Site_Effect_Adjustment()` accepting NaN for Vs30, z1,
    or PGA, so that `get_amplification()` failed later with an unrelated error.
    They now raise a `ValueError` that names the NaN input, also with
    `lenient=True` (#93)
  - `Site_Factors()` and `Site_Effect_Adjustment()` rejecting z1 between 750 m
    and 900 m for Vs30 between 400 m/s and 450 m/s, although there are site
    factors for this range. The limit was a leftover from an older version of
    the data. With `lenient=True`, z1 above 900 m is now also accepted for
    these Vs30 values, and treated as 900 m (#104)
  - `calc_GGmax_from_stress_strain()` and `calc_damping_from_stress_strain()`
    returning a wrong curve when the strain or the stress array has only one
    value and the other one has more. They now raise a `ValueError` when the
    two arrays have different lengths (#108)
  - Slices of `Multiple_Damping_Curves` and `Multiple_GGmax_Curves` (e.g.,
    `curves[:2]`) forgetting the `sep` of the original object, and saving text
    files with tabs instead. A slice does not keep the original file name, so
    that it does not overwrite the output file of the full object. The error
    for a missing output file name now says to provide `txt_filename` or
    `fig_filename` (#111)
  - The error message of `Vs_Profile()` for a material number that is not
    positive saying "except for the last error" instead of "except for the last
    layer" (#121)
  - `Vs_Profile()` raising an `IndexError` instead of a `ValueError` for an
    array with no rows, and `Vs_Profile()` and the functions that take
    two-column data reporting infinite values as NaN. The docstring of
    `Vs_Profile` now says that `damping_unit` and `density_unit` only apply to
    5-column data (#107)
  - A comment in `helper_hh_calibration._optimization_kernel()` that described
    the lower bound of gamma_t in the last attempt incorrectly. The code does
    not change (#113)
- Full diff
  - https://github.com/Caltech-geoquake/PySeismoSoil/compare/v0.7.0...v0.8.0

## [0.7.1] - 2026-10-11

This version was not released on GitHub or PyPI, so its changes are first
released with 0.8.0.

- Added
  - An introduction in the README to the main capabilities (linear,
    equivalent-linear, and nonlinear site response, the sediment velocity
    model, site amplification factors, and goodness-of-fit scores)
  - A pre-commit hook, `copy_readme`, that copies `README.md` into the
    documentation homepage (`docs/source/index.md`) so the published docs stay
    in step with the README
- Changed
  - `PySeismoSoil.__version__` is read from the installed package metadata
    instead of a hard-coded string
  - `muff-check` and `muff-format` now run only as pre-commit hooks (removed
    the duplicate `tox` envs, which CI ran separately). CI now also
    format-checks `scripts/`, `docs/`, and the example notebooks. When a hook
    modifies a file in CI, the log shows the diff, and the lint rules that
    `muff-check` fixed
  - The formatters (`muff-format`, `format-docstring`, and the other formatting
    hooks) now also run on `tests/`, and the test files are formatted. Only the
    data files in `tests/files/` are still excluded from all hooks.
  - `muff-check` now also lints `tests/`, and the lint violations there are
    fixed. Tests use plain `assert` statements and `pytest.raises()` instead of
    the `unittest`-style assertion methods, and read the data files via
    `pathlib`
  - The tests are now plain `pytest` functions instead of methods of
    `unittest.TestCase` classes. Shared setup is now in `pytest` fixtures or
    module-level constants
  - Test functions that differ only in their inputs and expected results are
    now combined into parametrized tests (`pytest.mark.parametrize`). Each case
    still runs (and is reported) as a separate test
- Full diff
  - https://github.com/Caltech-geoquake/PySeismoSoil/compare/v0.7.0...69aff68

## [0.7.0] - 2026-10-06

- Changed
  - Modernized the CI pipeline: replaced `isort`, `cercis`, and `flake8` with
    `muff-format`, `pydoclint`, and an updated set of pre-commit hooks (same as
    in [bootstrap2](https://github.com/jsh9/bootstrap2))
  - Auto-formatted code and docstrings with the new formatters
  - Added the `muff-check` linter (with auto-fix) to pre-commit, `tox`, and CI
    (`tests/` is excluded), and fixed the lint violations in the library, the
    example notebooks, `scripts/`, and `docs/`
  - Boolean arguments (e.g., `show_fig`, `verbose`, `parallel`) of functions
    and methods are now keyword-only, so they must be passed by name (this also
    makes the arguments that follow them keyword-only)
  - `Batch_Simulation.run()` writes to `batch_sim_<time>` (instead of
    `./batch_sim_<time>`) by default, which is the same location
  - `get_current_time()` returns a timezone-aware local time (same format)
  - Minimum numpy version is now 2.4.0
  - `SVM.get_randomized_profile()` no longer calls `np.random.seed()`, so it
    leaves numpy's global random state alone, with or without a `seed`. Code
    that relied on it to seed later `np.random` calls needs to call
    `np.random.seed()` itself
- Removed
  - Python 3.10 support (minimum version is now 3.11)
- Fixed
  - `Vs_Profile.query_Vs_at_depth()` raising `TypeError` for a scalar depth
    with numpy 2.4+
  - `d_89()` and `d_10()` in `helper_gof_scores.py` raising `TypeError` when
    `fmin` or `fmax` is `None`
  - `GOF_Scores.calc_scores()` failing with numpy 2.4+ when computing the Arias
    intensity / energy integral scores (d1-d4) or the spectral scores (d8-d9)
    (#38)
  - `sine_smooth()` corrupting the first and last bins of the smoothed spectrum
    (the window was folded back in about the wrong points at both ends). This
    skewed the Fourier spectra score (d9), whose default frequency range
    reaches the Nyquist frequency
  - `SVM.get_randomized_profile()` with `seed=None` using the current time in
    seconds as the seed. It could only give 60 different profiles, and the
    search for a compliant profile (`vs30_z1_compliance=True`) repeated the
    same profile until the next second. A given `seed` still gives the same
    profile as before
- Added
  - Tests for the goodness-of-fit scores and for `sine_smooth()`
  - A `notebooks` tox env and CI job that execute every example notebook on
    every PR (#40)
  - A first cell in every example notebook that prints when the notebook was
    last run (in Pacific Time)
  - A pre-commit hook, `check-notebooks-were-run`, that checks that every
    example notebook was re-run (in order, starting from cell 1) in the current
    branch
  - A script to re-run all example notebooks and save their outputs
    (`scripts/run_notebooks.py`), and a `run-notebooks` tox env that runs it
- Maintenance
  - Re-ran all example notebooks with the current code and saved their outputs
    (#40)
  - Made `test_get_randomized_profile` use a fixed seed, so that it no longer
    fails randomly (#48)
- Full diff
  - https://github.com/Caltech-geoquake/PySeismoSoil/compare/0.6.3...0.7.0

## [0.6.3] - 2025-10-15

- Added
  - Python 3.12 and 3.13 support
  - Development requirements in requirements.dev
- Changed
  - Updated docstrings throughout the codebase
  - Auto-formatted code for consistency
  - Migrated from setup.cfg to pyproject.toml
  - Removed 760m/s boundary on mu estimation formula when generating G/Gmax
    curve parameters for the hybrid hyperbolic model
- Removed
  - Python 3.8 support (minimum version is now 3.9)
- Fixed
  - Python 3.12 pipeline issues
  - GitHub Pages deployment workflow permissions by adding environment
    configuration
