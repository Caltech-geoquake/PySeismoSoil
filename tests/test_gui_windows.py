import functools
import io as std_io
import os
import pathlib
import shutil
import sys

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
# Skip these tests if PySide6 is not installed. (If only a system library that
# it needs is missing, recent versions of pytest raise an error instead.)
pytest.importorskip('PySide6.QtWidgets')
pytest.importorskip('pytestqt')

from PySide6.QtCore import Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QFileDialog,
    QMessageBox,
)
from pytestqt.qtbot import QtBot

from PySeismoSoil.gui import analyses as an
from PySeismoSoil.gui import app as gui_app
from PySeismoSoil.gui import navigation
from PySeismoSoil.gui.data_io import load_matrix, save_matrix
from PySeismoSoil.gui.widgets import (
    BackgroundTask,
    Console,
    FigureWindow,
    button,
)
from PySeismoSoil.gui.windows.analysis import AnalysisPanel
from PySeismoSoil.gui.windows.post_processing import frame_schedule

f_dir = pathlib.Path(__file__).parent / 'files'
TIMEOUT_MS = 300_000


class Dialogs:
    """Record the messages that the GUI shows, instead of showing them."""

    def __init__(self) -> None:
        self.messages: list[str] = []
        self.opened: list[str] = []
        self.answer = QMessageBox.StandardButton.Yes
        self.directory = ''
        self.save_name = ''

    def text(self) -> str:
        return '\n'.join(self.messages)


@pytest.fixture
def gui(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> Dialogs:
    assert gui_app.get_app() is qapp
    dialogs = Dialogs()

    def record(*args: object, **_: object) -> QMessageBox.StandardButton:
        dialogs.messages.append(str(args[2]))
        return QMessageBox.StandardButton.Ok

    def question(*args: object, **_: object) -> QMessageBox.StandardButton:
        dialogs.messages.append(str(args[2]))
        return dialogs.answer

    monkeypatch.setattr(QMessageBox, 'warning', staticmethod(record))
    monkeypatch.setattr(QMessageBox, 'information', staticmethod(record))
    monkeypatch.setattr(QMessageBox, 'question', staticmethod(question))
    monkeypatch.setattr(
        QMessageBox, 'open', lambda box: record(0, 0, box.text())
    )
    monkeypatch.setattr(
        QDesktopServices,
        'openUrl',
        staticmethod(lambda url: dialogs.opened.append(url.toLocalFile())),
    )
    monkeypatch.setattr(
        QFileDialog,
        'getExistingDirectory',
        staticmethod(lambda *_: dialogs.directory),
    )
    monkeypatch.setattr(
        QFileDialog,
        'getSaveFileName',
        staticmethod(lambda *_: (dialogs.save_name, '')),
    )
    # Faster genetic algorithms
    monkeypatch.setattr(
        an,
        'fit_damping_params',
        functools.partial(an.fit_damping_params, pop_size=20, n_gen=5),
    )
    yield dialogs
    for window in navigation.open_windows():
        window.close()

    FigureWindow.close_all()


def _wait(qtbot: QtBot, task: BackgroundTask | None) -> None:
    assert task is not None
    qtbot.waitUntil(lambda: task.done, timeout=TIMEOUT_MS)
    assert task.error is None


def _wait_all(qtbot: QtBot) -> None:
    tasks = BackgroundTask.running()
    assert tasks
    for task in tasks:
        _wait(qtbot, task)


def _short_motion(
        tmp_path: pathlib.Path, name: str, n_pts: int = 1200
) -> pathlib.Path:
    data = load_matrix(f_dir / 'Accel_02_weak_motion_(unit_gal).txt')[:n_pts]
    path = tmp_path / name
    save_matrix(path, data, precision=8)
    return path


def _copy(
        name: str, tmp_path: pathlib.Path, new_name: str | None = None
) -> pathlib.Path:
    return pathlib.Path(
        shutil.copy(f_dir / name, tmp_path / (new_name or name))
    )


# ----------------------------------------------------------------------------
# All windows, navigation, and the console
# ----------------------------------------------------------------------------
def test_all_windows_open(gui: Dialogs) -> None:
    names = navigation.registered_names()
    assert len(names) == 29
    for name in names:
        window = navigation.open_window(name)
        assert window.isVisible()
        assert window.windowTitle()
        window.close()

    assert not gui.messages


@pytest.mark.usefixtures('gui')
def test_buttons_are_not_squeezed(qapp: QApplication) -> None:
    for name in navigation.registered_names():
        window = navigation.open_window(name)
        qapp.processEvents()
        for btn in window.findChildren(QAbstractButton):
            if btn.isVisible():
                assert btn.height() >= btn.minimumSizeHint().height(), (
                    f'{name}: {btn.text()}'
                )

        window.close()


@pytest.mark.usefixtures('gui')
def test_navigation() -> None:
    main = navigation.open_window('main')
    tools = main.open_sub_panel('tools')
    assert tools in navigation.open_windows()
    assert main not in navigation.open_windows()
    filters = tools.open_sub_panel('tool_signal_filters')
    filters.go_back()
    assert type(navigation.open_windows()[-1]).__name__ == 'ToolsPanel'
    navigation.open_windows()[-1].go_back()
    assert type(navigation.open_windows()[-1]).__name__ == 'MainPanel'


@pytest.mark.usefixtures('gui')
def test_console(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'stdout', std_io.StringIO())
    console = Console.instance()
    console.redirect_std_streams()
    console.clear()
    print('hello console')
    qtbot.waitUntil(lambda: 'hello console' in console.text())
    console.clear()
    assert console.text() == ''


def test_console__stdout_cannot_encode_the_text(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = std_io.BytesIO()  # e.g., redirected to a file on Windows
    stdout = std_io.TextIOWrapper(raw, encoding='cp1252', write_through=True)
    monkeypatch.setattr(sys, 'stdout', stdout)
    console = Console.instance()
    console.redirect_std_streams()
    console.clear()
    print('profile_\u5730.txt')
    qapp.processEvents()
    assert console.text() == 'profile_\u5730.txt\n'
    assert b'profile_\\u5730.txt' in raw.getvalue()


# ----------------------------------------------------------------------------
# Analysis windows
# ----------------------------------------------------------------------------
def _setup_hh(
        window: AnalysisPanel, tmp_path: pathlib.Path, n_motions: int = 1
) -> None:
    assert window.load_profile(f_dir / 'profile_FKSH14.txt')
    assert window.site_code == 'FKSH14'
    assert window.load_curve(f_dir / 'curve_FKSH14.txt')
    assert window.load_param(f_dir / 'HH_G_FKSH14.txt', 'G')
    assert window.load_param(f_dir / 'HH_X_FKSH14.txt', 'x')
    paths = [
        _short_motion(tmp_path, f'motion_{k}.txt') for k in range(n_motions)
    ]
    assert window.load_motions(paths) == n_motions
    window.accel_unit.set_index(1)  # gal
    window.output_dir = tmp_path / 'results'


def test_analysis_hh(
        gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('analysis_nl_hh')
    _setup_hh(window, tmp_path)
    window.view_popup.setChecked(True)
    n_figs = len(FigureWindow.open_windows())
    _wait(qtbot, window.start())
    out = tmp_path / 'results' / 'motion_0'
    assert (out / 'motion_0_accel_on_surface.txt').exists()
    assert (out / 'motion_0_nonlinear_TF_smoothed.txt').exists()
    assert (out / 'motion_0_max_a_v_d_gamma_tau.png').exists()
    assert 'Simulation finished' in gui.text()
    assert len(FigureWindow.open_windows()) == n_figs + 3
    assert str((tmp_path / 'results').resolve()) in gui.opened


@pytest.mark.usefixtures('gui')
def test_analysis_parallel_runs(qtbot: QtBot, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('analysis_nl_hh')
    _setup_hh(window, tmp_path, n_motions=3)
    window.use_parallel.setChecked(True)
    window.open_when_done.setChecked(False)
    _wait(qtbot, window.start())
    results = [
        np.genfromtxt(
            tmp_path
            / 'results'
            / f'motion_{k}'
            / f'motion_{k}_accel_on_surface.txt'
        )
        for k in range(3)
    ]
    # The same motion gives the same results in every thread
    assert np.allclose(results[0], results[1])
    assert np.allclose(results[0], results[2])


def test_analysis_window_is_disabled_while_running(
        gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('analysis_nl_hh')
    _setup_hh(window, tmp_path)
    task = window.start()
    assert not window.isEnabled()  # so the user cannot start it twice
    assert task.dialog.isEnabled()
    task.dialog.canceled.emit()  # the "Cancel" button
    _wait(qtbot, task)
    assert window.isEnabled()
    assert 'Simulation finished' not in gui.text()


def test_close_window_while_running(
        gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('analysis_nl_hh')
    _setup_hh(window, tmp_path)
    task = window.start()
    gui.answer = QMessageBox.StandardButton.No
    assert not window.close()
    assert 'still running' in gui.text()
    assert not task.done
    gui.answer = QMessageBox.StandardButton.Yes
    assert window.close()
    qtbot.waitUntil(lambda: task.done, timeout=TIMEOUT_MS)
    assert BackgroundTask.running() == []
    assert 'Simulation finished' not in gui.text()


@pytest.mark.usefixtures('gui')
def test_stop_all_tasks(tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('analysis_nl_hh')
    _setup_hh(window, tmp_path)
    task = window.start()
    BackgroundTask.stop_all()  # when the application quits
    assert BackgroundTask.running() == []
    assert not task._thread.isRunning()


def test_unexpected_exception_is_shown(
        gui: Dialogs, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, 'excepthook', gui_app.ExceptionHook())
    button('Fail', lambda: int('a')).click()
    assert gui.messages == [
        "ValueError: invalid literal for int() with base 10: 'a'"
    ]


def test_analysis_incomplete_steps(gui: Dialogs) -> None:
    window = navigation.open_window('analysis_nl_h4')
    assert window.start() is None
    assert "haven't finished step(s) 1, 2, 3, 4" in gui.text()


def test_analysis_boundary_checks(
        gui: Dialogs, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('analysis_eql')
    window.load_profile(f_dir / 'profile_FKSH14.txt')
    window.load_curve(f_dir / 'curve_FKSH14.txt')
    window.load_motions([_short_motion(tmp_path, 'm.txt')])
    window.output_dir = tmp_path / 'out'
    window.motion_type.set_index(1)  # borehole, on elastic bedrock
    assert window.start() is None
    assert an.BOREHOLE_ON_ELASTIC_ERROR in gui.text()
    window.motion_type.set_index(2)  # outcrop: ask the user
    gui.answer = QMessageBox.StandardButton.No
    assert window.start() is None
    assert 'Use With Caution' in gui.text()


def test_analysis_invalid_inputs(gui: Dialogs, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('analysis_nl_hh')
    _setup_hh(window, tmp_path)
    window.xi_param = window.xi_param[:, :3]
    assert window.start() is None
    assert 'dimensions do not match' in gui.text()
    bad = tmp_path / 'bad_motion.txt'
    bad.write_text('0 1\n0 2\n')
    assert window.load_motions([bad]) == 0
    assert 'monotonically' in gui.text()


def test_analysis_damping_in_percent(
        gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    profile = load_matrix(f_dir / 'profile_FKSH14.txt')
    profile[:, 2] *= 100
    profile[:, 3] /= 1000
    path = tmp_path / 'profile_PCT.txt'
    save_matrix(path, profile)
    window = navigation.open_window('analysis_linear_fd')
    window.load_profile(path)  # warns about the unit of damping
    assert 'Unit of damping' in gui.text()
    window.xi_unit.set_index(1)  # %
    window.rho_unit.set_index(1)  # g/cm^3
    window.load_motions([_short_motion(tmp_path, 'm.txt')])
    window.output_dir = tmp_path / 'out'
    _wait(qtbot, window.start())
    assert (tmp_path / 'out' / 'm' / 'm_linear_TF.txt').exists()


@pytest.mark.usefixtures('gui')
@pytest.mark.parametrize(
    'name', ['analysis_linear_fd', 'analysis_linear_td', 'analysis_nl_epp']
)
def test_analysis_without_material_numbers(
        qtbot: QtBot, tmp_path: pathlib.Path, name: str
) -> None:
    profile = load_matrix(f_dir / 'profile_FKSH14.txt')
    profile[:, 4] = 0  # as "Vs Profile Generator" saves blank cells
    save_matrix(tmp_path / 'profile.txt', profile)
    window = navigation.open_window(name)
    window.load_profile(tmp_path / 'profile.txt')
    if name == 'analysis_nl_epp':
        window._calc_tau_max()

    window.load_motions([_short_motion(tmp_path, 'm.txt')])
    window.output_dir = tmp_path / 'out'
    _wait(qtbot, window.start())
    result = load_matrix(tmp_path / 'out' / 'm' / 'm_accel_on_surface.txt')
    assert np.all(np.isfinite(result))


def test_output_folder(gui: Dialogs, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('analysis_linear_fd')
    window.load_profile(f_dir / 'profile_FKSH14.txt')
    gui.directory = str(tmp_path)
    window._select_output_dir()
    # The user leaves the text field of the profile name without changing it
    window.profile_name_edit.editingFinished.emit()
    assert window.output_dir == tmp_path
    window.profile_name_edit.setText('Site_2')
    window.profile_name_edit.editingFinished.emit()
    assert window.output_dir.name.startswith('Site_2_')


def test_output_folder__cannot_be_created(
        gui: Dialogs, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('analysis_linear_fd')
    window.load_profile(f_dir / 'profile_FKSH14.txt')
    motion_path = _short_motion(tmp_path, 'm.txt')
    window.load_motions([motion_path])
    window.output_dir = motion_path / 'out'  # inside a file
    assert window.start() is None
    assert 'Cannot create the output folder' in gui.text()


def test_calculated_inputs_are_not_used_with_another_file(
        gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    profile_path = f_dir / 'profile_FKSH14.txt'
    curve_path = f_dir / 'curve_FKSH14.txt'
    epp = navigation.open_window('analysis_nl_epp')
    epp.load_profile(profile_path)
    epp._calc_tau_max()
    epp.load_profile(profile_path)
    assert epp.tau_max is None
    epp._calc_tau_max()
    save_matrix(tmp_path / 'Tau_max.txt', epp.tau_max)
    epp.load_tau_max(tmp_path / 'Tau_max.txt')
    epp.load_profile(profile_path)
    assert epp.tau_max is not None  # it came from a file
    epp.tau_max = epp.tau_max[:2]
    epp.load_motions([_short_motion(tmp_path, 'm.txt')])
    assert epp.start() is None
    assert 'Number of layers in tau_max' in gui.text()

    h2 = navigation.open_window('analysis_nl_h2')
    h2.load_curve(curve_path)
    h2._fit_params('G')
    _wait_all(qtbot)
    assert h2.G_param is not None
    h2.load_curve(curve_path)
    assert h2.G_param is None


def test_linear_tf_buttons__invalid_profile(
        gui: Dialogs, tmp_path: pathlib.Path
) -> None:
    profile = load_matrix(f_dir / 'profile_FKSH14.txt')
    profile[1, 1] = 0
    save_matrix(tmp_path / 'profile.txt', profile)
    window = navigation.open_window('analysis_linear_fd')
    window.load_profile(tmp_path / 'profile.txt')
    gui.messages.clear()
    window._plot_linear_tf()
    assert 'non-positive' in gui.text()


@pytest.mark.usefixtures('gui')
def test_buttons_take_the_focus() -> None:
    # Otherwise (on macOS) the text being edited is not used
    window = navigation.open_window('analysis_linear_fd')
    assert window.start_button.focusPolicy() == Qt.FocusPolicy.StrongFocus


def test_linear_tf_buttons(gui: Dialogs, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('analysis_linear_fd')
    window.load_profile(f_dir / 'profile_FKSH14.txt')
    n_figs = len(FigureWindow.open_windows())
    window._plot_linear_tf()
    assert len(FigureWindow.open_windows()) == n_figs + 1
    gui.directory = str(tmp_path)
    window.bedrock.setCurrentIndex(1)  # rigid
    window._save_linear_tf()
    assert (tmp_path / 'FKSH14_linear_amplification_factor_real.dat').exists()
    assert (
        tmp_path / 'FKSH14_linear_amplification_factor_complex.dat'
    ).exists()


def test_plot_and_baseline_buttons(
        gui: Dialogs, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('analysis_eql')
    window._plot_all_motions()
    assert "haven't selected any motions" in gui.text()
    window.load_profile(f_dir / 'profile_FKSH14.txt')
    window.load_curve(f_dir / 'curve_FKSH14.txt')
    window.load_motions([
        _short_motion(tmp_path, f'm{k}.txt') for k in range(2)
    ])
    n_figs = len(FigureWindow.open_windows())
    window._plot_profile()
    window._plot_curves()
    window._plot_all_motions()
    window.motion_list.setCurrentRow(1)
    window._plot_selected_motions()
    assert len(FigureWindow.open_windows()) == n_figs + 5
    original = window.motions[1].copy()
    window._baseline_correct(all_=False)
    assert window.corrected == [False, True]
    assert not np.allclose(window.motions[1], original)
    window._baseline_correct(all_=True)
    assert window.corrected == [True, True]
    window._baseline_correct(all_=True)
    assert 'will not be processed again' in gui.text()


def test_fit_params_in_analysis_window(
        gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('analysis_nl_h4')
    window.load_profile(f_dir / 'profile_FKSH14.txt')
    window._fit_params('G')
    assert 'select a "curve" file first' in gui.text()
    window.load_curve(f_dir / 'curve_FKSH14.txt')
    window._fit_params('G')
    _wait_all(qtbot)
    window._fit_params('x')
    _wait_all(qtbot)
    assert window.G_param.shape == (4, 5)
    assert window.xi_param.shape == (4, 5)
    assert np.all(window.G_param[1] == 0)
    window.load_motions([_short_motion(tmp_path, 'm.txt')])
    window.output_dir = tmp_path / 'out'
    _wait(qtbot, window.start())


def test_epp_shear_strength(
        gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('analysis_nl_epp')
    window._calc_tau_max()
    assert 'select a Vs profile first' in gui.text()
    window.load_profile(f_dir / 'profile_FKSH14.txt')
    window._calc_tau_max()
    assert window.tau_max.shape == (5,)
    tau_file = tmp_path / 'Tau_max.txt'
    save_matrix(tau_file, window.tau_max[:, None] * 2)
    assert window.load_tau_max(tau_file)
    window.load_motions([_short_motion(tmp_path, 'm.txt')])
    window.output_dir = tmp_path / 'out'
    _wait(qtbot, window.start())
    assert (tmp_path / 'out' / 'm' / 'm_nonlinear_TF_raw.txt').exists()


# ----------------------------------------------------------------------------
# Preparation windows
# ----------------------------------------------------------------------------
def test_vs_profile_generator(gui: Dialogs, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('vs_profile_generator')
    window.n_layers.setValue(2)
    window.auto_calculate()
    assert 'enter both soil and rock Vs' in gui.text()
    for row, (h, vs) in enumerate([(5, 150), (10, 400)]):
        window.set_cell(row, 0, h)
        window.set_cell(row, 1, vs)

    window.set_cell(0, 1, 1200, rock=True)
    window.auto_calculate()
    profile = window.profile()
    assert profile.shape == (3, 5)
    assert np.allclose(profile[:, 1], [150, 400, 1200])
    assert np.all(profile[:, 2] < 1)  # converted from %
    assert np.allclose(profile[:-1, 4], [1, 2])
    gui.save_name = str(tmp_path / 'profile_new.txt')
    window._save()
    assert np.allclose(np.genfromtxt(tmp_path / 'profile_new.txt'), profile)
    window.fourth_column.set_index(1)  # unit weight
    window.set_cell(0, 3, 18.0)
    assert np.isclose(window.profile()[0, 3], 18.0 * 1000 / 9.81)


@pytest.mark.usefixtures('gui')
def test_vs_profile_generator__typing_the_number_of_layers(
        qtbot: QtBot,
) -> None:
    window = navigation.open_window('vs_profile_generator')
    for row in range(5):
        window.set_cell(row, 0, 10 + row)

    window.n_layers.selectAll()
    qtbot.keyClicks(window.n_layers, '12')  # not first 1 row, then 12 rows
    qtbot.keyClick(window.n_layers, Qt.Key.Key_Return)
    assert window.soil_table.rowCount() == 12
    assert window.soil_table.item(4, 0).text() == '14'


def test_vs_profile_generator__blank_cells(
        gui: Dialogs, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('vs_profile_generator')
    window.n_layers.setValue(1)
    for col, value in enumerate((5, 200, 2, 1800)):
        window.set_cell(0, col, value)
        if col > 0:
            window.set_cell(0, col, value, rock=True)

    path = tmp_path / 'profile.txt'
    gui.save_name = str(path)
    window._save()  # the material numbers are optional
    assert path.exists()
    assert not gui.messages
    path.unlink()
    window.soil_table.setItem(0, 1, None)  # no Vs
    gui.answer = QMessageBox.StandardButton.No
    window._save()
    assert 'Save it anyway?' in gui.text()
    assert not path.exists()


@pytest.mark.parametrize('text', ['abc', '-5', 'nan', 'inf'])
def test_modulus_damping__invalid_PI(
        gui: Dialogs, tmp_path: pathlib.Path, text: str
) -> None:
    window = navigation.open_window('modulus_damping')
    window.load_profile(_copy('profile_FKSH14.txt', tmp_path))
    window.PI_edit.setText(text)
    assert window.calculate_curves() is None
    assert 'Plasticity index should be' in gui.text()


def test_modulus_damping_and_fitting(
        gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('modulus_damping')
    assert window.calculate_curves() is None
    path = _copy('profile_FKSH14.txt', tmp_path)
    assert window.load_profile(path)
    assert window.site_code == 'FKSH14'
    curve_path = window.calculate_curves()
    assert curve_path == tmp_path / 'curve_FKSH14.txt'
    assert load_matrix(curve_path).shape == (50, 20)
    window.curve = window.curve[:, :8]  # only 2 layers, to be faster
    _wait(qtbot, window.fit('H2'))
    _wait(qtbot, window.fit('H4'))
    for name in ('H2_n', 'H4_G', 'H4_x'):
        assert load_matrix(tmp_path / f'{name}_FKSH14.txt').shape == (4, 2)

    assert 'H4 curve fitting complete' in gui.text()


@pytest.mark.usefixtures('gui')
def test_mkz_curve_fitting(qtbot: QtBot, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('mkz_curve_fitting')
    curve = load_matrix(f_dir / 'curve_FKSH14.txt')[:, :4]
    path = tmp_path / 'curve_SITE.txt'
    save_matrix(path, curve)
    assert window.load_curve(path)
    window.show_fits.setChecked(False)
    _wait(qtbot, window.fit('H2'))
    assert load_matrix(tmp_path / 'H2_n_SITE.txt').shape == (4, 1)


def test_hh_g_fit(gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('hh_g_fit')
    assert window.calculate() is None
    path = _copy('profile_FKSH14.txt', tmp_path)
    window.load_profile(path)
    window.show_fig.setChecked(True)
    n_figs = len(FigureWindow.open_windows())
    _wait(qtbot, window.calculate())
    params = load_matrix(tmp_path / 'HH_G_FKSH14.txt')
    assert params.shape == (9, 5)
    assert list((tmp_path / 'HH_G_fit_figures_FKSH14').glob('*.png'))
    assert len(FigureWindow.open_windows()) > n_figs
    window.source.set_index(1)  # from a "curve" file
    assert window.calculate() is None
    assert 'choose a "curve" file' in gui.text()
    window.source.set_index(0)
    window.strength_source.set_index(1)  # from a "Tau_max" file
    window.tau_max = np.ones(7)  # of another profile
    assert window.calculate() is None
    assert 'Number of layers in tau_max' in gui.text()


@pytest.mark.usefixtures('gui')
def test_hh_g_fit__show_figures_without_saving(
        qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('hh_g_fit')
    window.load_profile(_copy('profile_FKSH14.txt', tmp_path))
    window.save_fig.setChecked(False)
    window.show_fig.setChecked(True)
    n_figs = len(FigureWindow.open_windows())
    _wait(qtbot, window.calculate())
    assert len(FigureWindow.open_windows()) == n_figs + 5  # 5 layers
    assert not list(tmp_path.rglob('*.png'))


def test_hh_g_fit__cancel(
        gui: Dialogs,
        qtbot: QtBot,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: pathlib.Path,
) -> None:
    def fit(*_: object, **__: object) -> np.ndarray:
        # The user clicks "Cancel" during the calculation
        BackgroundTask.running()[0]._worker.context.cancel()
        return np.ones((9, 5))

    monkeypatch.setattr(an, 'fit_HH_G', fit)
    window = navigation.open_window('hh_g_fit')
    window.load_profile(_copy('profile_FKSH14.txt', tmp_path))
    _wait(qtbot, window.calculate())
    assert not list(tmp_path.glob('HH_G*.txt'))
    assert 'saved as' not in gui.text()


@pytest.mark.usefixtures('gui')
def test_hh_x_fit(qtbot: QtBot, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('hh_x_fit')
    assert not window.calc_button.isEnabled()
    curve = load_matrix(f_dir / 'curve_FKSH14.txt')[:, :8]
    path = tmp_path / 'curve_SITE.txt'
    save_matrix(path, curve)
    window.load_curve(path)
    assert window.calc_button.isEnabled()
    _wait(qtbot, window.calculate(pop_size=20, n_gen=5))
    assert load_matrix(tmp_path / 'HH_X_SITE.txt').shape == (9, 2)
    assert (tmp_path / 'HH_x_fit_SITE_material_2.png').exists()


# ----------------------------------------------------------------------------
# Post processing
# ----------------------------------------------------------------------------
def test_post_processing(
        gui: Dialogs, qtbot: QtBot, tmp_path: pathlib.Path
) -> None:
    job = an.AnalysisJob(
        method='linear_td',
        vs_profile=load_matrix(f_dir / 'profile_FKSH14.txt'),
        setting=an.resolve_boundary('elastic', 'incident', time_domain=True),
        output_dir=tmp_path,
        accel_factor=100,
    )
    motion = load_matrix(f_dir / 'Accel_02_weak_motion_(unit_gal).txt')[:300]
    an.run_motion(job, motion, 'quake.txt')
    window = navigation.open_window('post_processing')
    window.plot_loops(save=False)
    assert 'not selected a folder' in gui.text()
    assert not window.set_results_dir(tmp_path)
    assert window.set_results_dir(tmp_path / 'quake')
    assert window.event_name == 'quake'
    window.n_subplots.setText('25')
    figures = window.plot_loops(save=True)
    n_layers = load_matrix(
        tmp_path / 'quake' / 'quake_time_history_strain.txt'
    ).shape[1]
    assert len(figures) == int(np.ceil(n_layers / 25))
    assert list((tmp_path / 'quake' / 'Stress strain loops').glob('*.png'))
    window.speed.setText('10')
    movie = window.view_movie(save=True)
    assert movie is not None
    _wait_all(qtbot)
    with Image.open(tmp_path / 'quake' / 'quake.gif') as gif:
        n_frames = gif.n_frames
        delay_ms = gif.info['duration']

    assert delay_ms == 20
    # The record is 3 sec long, and the movie is 10 times faster
    assert np.isclose(n_frames * delay_ms / 1000, 0.3)
    window.speed.setText('-1')
    assert window.view_movie(save=False) is None


@pytest.mark.parametrize('ext', ['.txt', '.csv'])
def test_post_processing__results_of_any_text_file(
        gui: Dialogs, tmp_path: pathlib.Path, ext: str
) -> None:
    # The results have the same file extension as the input motion
    (tmp_path / 'a_accelerations.png').touch()
    save_matrix(tmp_path / f'a_time_history_strain{ext}', np.eye(3))
    save_matrix(tmp_path / f'a_time_history_stress{ext}', np.eye(3))
    save_matrix(tmp_path / f'a_re-discretized_profile{ext}', np.ones((4, 5)))
    window = navigation.open_window('post_processing')
    window.set_results_dir(tmp_path)
    assert len(window.plot_loops(save=False)) == 1
    assert not gui.messages


@pytest.mark.parametrize('dt', [0.005, 0.01, 0.02, 0.03, 0.05])
@pytest.mark.parametrize('speed', [1, 20])
def test_frame_schedule(dt: float, speed: int) -> None:
    step, delay_ms = frame_schedule(dt, speed)
    assert delay_ms >= 20  # a shorter delay is shown as 100 ms
    assert delay_ms % 10 == 0
    assert np.isclose(step * dt / (delay_ms / 1000), speed)


# ----------------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------------
def _figure_count() -> int:
    return len(FigureWindow.open_windows())


def test_motion_plotter(gui: Dialogs, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('tool_motion_plotter')
    window.run(selected=False)
    assert "haven't selected any files" in gui.text()
    paths = [_short_motion(tmp_path, f'm{k}.txt') for k in range(3)]
    assert window.load_files(paths) == 3
    window.show_rms.setChecked(True)
    window.arias.setChecked(True)
    n_figs = _figure_count()
    window.run(selected=False)
    window.plot_histogram()
    assert _figure_count() == n_figs + 3 * 2 + 1


@pytest.mark.usefixtures('gui')
def test_profile_plotters() -> None:
    for name in ('tool_vs_profile_plotter', 'tool_linear_ampl_factor'):
        window = navigation.open_window(name)
        window.load_files([
            f_dir / 'profile_FKSH14.txt',
            f_dir / 'profile_P001.txt',
        ])
        n_figs = _figure_count()
        window.file_list.setCurrentRow(1)
        window.run(selected=True)
        assert _figure_count() == n_figs + 1


@pytest.mark.usefixtures('gui')
@pytest.mark.parametrize('filter_index', [0, 1, 2, 3])
def test_signal_filters(tmp_path: pathlib.Path, filter_index: int) -> None:
    window = navigation.open_window('tool_signal_filters')
    path = _short_motion(tmp_path, 'm.txt')
    window.load_files([path])
    window.filter_type.set_index(filter_index)
    window.fc_low.setText('0.5')
    window.fc_high.setText('10')
    window.run(selected=False, save=True)
    kind = window.filter_type.value()
    result = load_matrix(tmp_path / f'm_{kind}_filtered.txt')
    assert result.shape == load_matrix(path).shape


def test_signal_filters__invalid_cutoffs(
        gui: Dialogs, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('tool_signal_filters')
    window.load_files([_short_motion(tmp_path, 'm.txt')])
    window.filter_type.set_index(2)
    window.fc_low.setText('10')
    window.fc_high.setText('1')
    window.run(selected=False)
    assert 'should be lower' in gui.text()


def test_baseline_correction_tool(
        gui: Dialogs, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('tool_baseline_correction')
    window.load_files([_short_motion(tmp_path, 'm.txt')])
    window.run(selected=True, save=True)
    assert (tmp_path / 'm_baseline_corrected.txt').exists()
    assert str(tmp_path) in gui.opened


@pytest.mark.usefixtures('gui')
@pytest.mark.parametrize('smoothing', [0, 1, 2])
def test_fourier_transform_tool(
        tmp_path: pathlib.Path, smoothing: int
) -> None:
    window = navigation.open_window('tool_fourier_transform')
    window.load_files([_short_motion(tmp_path, 'm.txt')])
    window.smoothing.set_index(smoothing)
    window.y_scale.set_index(1)
    window.run(selected=False, save=True)
    absolute = load_matrix(tmp_path / 'm_Fourier_spectrum_absolute.txt')
    complex_ = load_matrix(tmp_path / 'm_Fourier_spectrum_complex.txt')
    assert absolute.shape[1] == 2
    assert complex_.shape[1] == 3
    window.sides.set_index(1)  # double sided
    window.run(selected=False, save=True)
    assert (
        len(load_matrix(tmp_path / 'm_Fourier_spectrum_absolute.txt')) == 1200
    )


def test_response_spectra_tool(gui: Dialogs, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('tool_response_spectra')
    window.load_files([_short_motion(tmp_path, 'm.txt')])
    window.density.setText('20')
    window.max_period.setText('5')
    window.run(selected=False, save=True)
    spectra = load_matrix(tmp_path / 'm_response_spectra.txt')
    assert spectra.shape == (round(20 * np.log10(5 / 0.01)), 6)
    window.max_period.setText('abc')
    window.run(selected=False)
    assert 'should be numbers' in gui.text()


def test_unit_converter(gui: Dialogs, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('tool_unit_converter')
    path = _short_motion(tmp_path, 'm.txt')
    window.load_files([path])
    window.initial_unit.set_index(1)  # gal
    window.desired_unit.set_index(2)  # g
    gui.answer = QMessageBox.StandardButton.No
    window.run(selected=False)
    converted = load_matrix(tmp_path / 'm_in_g.txt')
    assert np.allclose(converted[:, 1], load_matrix(path)[:, 1] / 100 / 9.81)


@pytest.mark.usefixtures('gui')
def test_peer_and_smc_converters(tmp_path: pathlib.Path) -> None:
    from test_gui_data_io import PEER_NEW_FORMAT, _smc_text  # noqa: PLC0415

    peer = tmp_path / 'record.AT2'
    peer.write_text(PEER_NEW_FORMAT)
    window = navigation.open_window('tool_peer_to_2col')
    window.load_files([peer])
    window.desired_unit.set_index(1)  # gal
    window.run(selected=False)
    motion = load_matrix(tmp_path / 'record_(unit=gal).txt')
    assert np.allclose(motion[:, 0], 0.005 * np.arange(1, 8))
    assert np.isclose(motion[0, 1], -0.2537828e-5 * 9.81 * 100)

    smc = tmp_path / 'record.smc'
    smc.write_text(_smc_text([1.0, -2.0, 3.0], sampling_rate=100))
    window = navigation.open_window('tool_smc_to_2col')
    window.load_files([smc])
    window.run(selected=False)
    motion = load_matrix(tmp_path / 'record_(unit=SI).txt')
    assert np.allclose(motion, [[0.01, 0.01], [0.02, -0.02], [0.03, 0.03]])


def test_deconvolution_tool(gui: Dialogs, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('tool_deconvolution')
    assert window.calculate() == []
    path = _short_motion(tmp_path, 'surface.txt')
    window.set_motions([path])
    window.thickness.setText('30')
    window.vs.setText('500')
    window.density.setText('2000')
    window.damping.setText('2')
    for desired in range(3):
        window.desired.set_index(desired)
        outputs = window.calculate()
        assert outputs == [tmp_path / 'surface_deconvolved.txt']

    window.profile_type.set_index(1)
    assert window.calculate() == []
    assert 'select a Vs profile' in gui.text()
    window.load_profile(f_dir / 'profile_FKSH14.txt')
    assert len(window.calculate()) == 1


def test_gof_tool(gui: Dialogs, tmp_path: pathlib.Path) -> None:
    window = navigation.open_window('tool_gof_score')
    meas = _short_motion(tmp_path, 'meas.txt', n_pts=2000)
    simu = tmp_path / 'simu.txt'
    data = load_matrix(meas)
    data[:, 1] *= 0.8 / 100  # in m/s/s
    save_matrix(simu, data[::2], precision=8)  # a different time step
    window.meas_path.setText(str(meas))
    window.simu_path.setText(str(simu))
    window.meas_unit.set_index(1)  # gal
    window.fmax.setText('10')
    scores = window.calculate()
    assert scores is not None
    assert np.all(np.isfinite(scores))
    assert 'Warning: f_min value is invalid' not in gui.text()
    window.simu_path.setText(str(tmp_path / 'missing.txt'))
    assert window.calculate() is None


@pytest.mark.parametrize(
    ('name', 'field', 'value', 'message'),
    [
        ('tool_baseline_correction', 'cutoff', '0', 'should be positive'),
        ('tool_response_spectra', 'damping', '100', 'out of range'),
        ('tool_response_spectra', 'damping', 'nan', 'out of range'),
        ('tool_response_spectra', 'max_period', 'inf', 'out of range'),
    ],
)
def test_tools__invalid_parameters(
        gui: Dialogs,
        tmp_path: pathlib.Path,
        name: str,
        field: str,
        value: str,
        message: str,
) -> None:
    window = navigation.open_window(name)
    window.load_files([_short_motion(tmp_path, 'm.txt')])
    getattr(window, field).setText(value)
    n_figs = _figure_count()
    window.run(selected=False)
    assert message in gui.text()
    assert _figure_count() == n_figs


@pytest.mark.parametrize(
    ('name', 'output'),
    [
        ('tool_unit_converter', 'm_in_SI.txt'),
        ('tool_baseline_correction', 'm_baseline_corrected.txt'),
    ],
)
def test_tools__cannot_save(
        gui: Dialogs, tmp_path: pathlib.Path, name: str, output: str
) -> None:
    window = navigation.open_window(name)
    window.load_files([_short_motion(tmp_path, 'm.txt')])
    (tmp_path / output).mkdir()  # so the file cannot be saved
    window.run(selected=False, save=True)
    assert output in gui.text()


def test_deconvolution_tool__invalid_inputs(
        gui: Dialogs, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('tool_deconvolution')
    good = _short_motion(tmp_path, 'good.txt')
    bad = tmp_path / 'bad.txt'
    save_matrix(bad, np.ones((5, 3)))
    window.set_motions([bad, good])
    assert 'bad.txt has incorrect number of columns' in gui.text()
    assert window.motion_paths == [good]
    for edit, value in (
        (window.thickness, '30'),
        (window.vs, '500'),
        (window.density, '2000'),
        (window.damping, '0'),
    ):
        edit.setText(value)

    assert window.calculate() == []
    assert 'non-positive' in gui.text()
    window.damping.setText('2')
    assert window.calculate() == [tmp_path / 'good_deconvolved.txt']


def test_gof_tool__invalid_inputs(
        gui: Dialogs, tmp_path: pathlib.Path
) -> None:
    window = navigation.open_window('tool_gof_score')
    assert window.calculate() is None
    assert 'Please select both motions' in gui.text()
    motion_path = str(_short_motion(tmp_path, 'm.txt'))
    window.meas_path.setText(motion_path)
    window.simu_path.setText(motion_path)
    window.fmin.setText('5')
    window.fmax.setText('1')
    assert window.calculate() is None
    assert 'F_max should be higher' in gui.text()
