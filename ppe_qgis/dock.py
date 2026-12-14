"""Plant Pixel Extractor dock interface."""

import logging
import json
import os
from html import escape as html_escape
import re
import time
from statistics import median

from qgis.PyQt.QtCore import QEvent, QObject, QSettings, QSize, QStandardPaths, Qt, QTimer, pyqtSignal
from qgis.PyQt.QtCore import QUrl
from qgis.PyQt.QtGui import QBrush, QColor, QDesktopServices
from qgis.PyQt.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStackedWidget,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from qgis.core import Qgis, QgsProject
from osgeo import gdal

from .curve_widget import ThresholdCurveDialog
from .band_dialog import BandFilesDialog
from .plant_parts import likely_parts
from .native_engine import finding_shares
from .crop_tools import PolygonDrawTool, show_crop_areas, to_crs, zone_colors
from .layer_utils import FINDING_COLOURS, ROLE_KEY, canopy_at, load_plot_layer, plot_layer, remove_role, set_plot_labels
from .native_engine import (
    BAND_LABELS,
    PLOT_FILE_FILTER,
    dataset_wavelengths,
    describe_image,
    display_channels,
    guess_plot_id_field,
    list_batch_images,
    open_plot_file,
    plots_over_image,
    scan_band_folder,
    threshold_to_fix,
    read_spot,
    make_check_points,
    read_labels,
    score_labels,
    CHECK_POINTS,
    ZONE_BLEND_M,
)
from .version import PLUGIN_VERSION
from . import diagnostics

_LOG = logging.getLogger(__name__)  # errors PPE deliberately ignores are kept here (debug level)


class _TextHeightKeeper(QObject):
    """Event filter: on resize (and when asked) set a word-wrapped label's minimum height to the
    height its text needs at its width."""

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.fit(obj)
        return False

    @staticmethod
    def fit(label):
        width = label.width() if label.width() > 20 else max(120, label.sizeHint().width())
        # measured from the text alone (heightForWidth would otherwise include the minimum set before)
        margins = label.contentsMargins()
        inner = max(1, width - margins.left() - margins.right())
        rect = label.fontMetrics().boundingRect(0, 0, inner, 100000, int(Qt.TextFlag.TextWordWrap), label.text())
        needed = rect.height() + margins.top() + margins.bottom() + 2
        if label.minimumHeight() != needed:
            label.setMinimumHeight(needed)


class _AdaptiveRow(QWidget):
    """4.12.2: a row of buttons side by side while they fit the panel, stacked one under the other when the
    panel is narrower, so the panel never needs a horizontal scroll bar."""

    def __init__(self, spacing=8, parent=None):
        super().__init__(parent)
        self.box = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(spacing)

    def _buttons(self):
        return [self.box.itemAt(k).widget() for k in range(self.box.count()) if self.box.itemAt(k).widget()]

    def _side_by_side_width(self):
        shown = [w for w in self._buttons() if not w.isHidden()]
        return sum(w.sizeHint().width() for w in shown) + self.box.spacing() * max(0, len(shown) - 1)

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        shown = [w for w in self._buttons() if not w.isHidden()]
        widest = max([w.minimumSizeHint().width() for w in shown] or [0])
        return QSize(widest, hint.height())

    def resizeEvent(self, event):
        wide = event.size().width() >= self._side_by_side_width()
        want = QBoxLayout.Direction.LeftToRight if wide else QBoxLayout.Direction.TopToBottom
        if self.box.direction() != want:
            self.box.setDirection(want)
            self.updateGeometry()
        super().resizeEvent(event)


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'0-9])")


def _bullets(text):
    """A long hint as (first sentence, the rest as bullet points in rich text)."""
    text = " ".join(str(text or "").split())
    parts = [p.strip() for p in _SENTENCE.split(text) if p.strip()]
    if not parts:
        return "", ""
    head, rest = parts[0], parts[1:]
    if len(head) > 90 and ": " in head[:80]:  # e.g. "Output, in the folder: a.gpkg (...), b.csv": the list folds
        head, more = head.split(": ", 1)
        head += ":"
        rest = [m.strip() for m in re.split(r",\s+(?=[\w.-]+\.(?:gpkg|tif|csv|json))", more)] + rest
    if not rest:
        return head, ""
    items = "".join("<li>{}</li>".format(html_escape(p)) for p in rest)
    return head, "<ul style='margin-top:0px; margin-bottom:0px; -qt-list-indent:1;'>{}</ul>".format(items)


class _InfoHint(QWidget):
    """4.14.0: a long hint shows its first sentence; the rest is folded under an ⓘ button as bullet points.
    The original label stays the object the code updates: its setText refills both parts."""

    LIMIT = 100  # hints longer than this (with more than one sentence) are folded

    def attach(self, label):
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        self.head = QLabel()
        self.head.setObjectName("ppeHint")
        self.head.setWordWrap(True)
        self.head.setMinimumWidth(1)
        self.toggle = QToolButton()
        self.toggle.setText("ⓘ")
        self.toggle.setCheckable(True)
        self.toggle.setAutoRaise(True)
        self.toggle.setToolTip("More about this")
        self.toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        top.addWidget(self.head, 1)
        top.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignTop)
        box.addLayout(top)
        self.body = label
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        label.setMinimumWidth(1)
        box.addWidget(label)
        self.toggle.toggled.connect(self._show_more)
        original = label.setText
        self._set_body = original
        hidden = label.isHidden()
        label.setText = self.set_text
        self.set_text(label.text())
        self.setVisible(not hidden)
        label.setVisible = self.setVisible
        label.setHidden = self.setHidden
        label.show = self.show
        label.hide = self.hide

    def set_text(self, text):
        head, rest = _bullets(text)
        self.head.setText(head)
        self._set_body(rest)
        self.toggle.setVisible(bool(rest))
        self._show_more(self.toggle.isChecked())

    def _show_more(self, on):
        QLabel.setVisible(self.body, bool(on) and self.toggle.isVisible())


class _WrapCheck(QWidget):
    """4.12.2: a check box whose text wraps to the panel width (a QCheckBox's own text never wraps and
    kept the panel wide). The original check box stays the one the code reads and sets."""

    def attach(self, check, keeper):
        box = QHBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)
        self.check = check
        self.label = QLabel(check.text())
        self.label.setWordWrap(True)
        self.label.setMinimumWidth(1)
        self.label.setToolTip(check.toolTip())
        self.label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.label.mousePressEvent = self._clicked
        self.label.setEnabled(check.isEnabled())
        box.addWidget(check, 0, Qt.AlignmentFlag.AlignTop)
        box.addWidget(self.label, 1)
        keeper(self.label)
        hidden = check.isHidden()
        check.setText("")
        check.setVisible(True)
        self.setVisible(not hidden)
        # the code keeps using the check box: its text, tooltip, visibility and enabled state follow here
        holder, label = self, self.label
        orig_enabled, orig_tip = check.setEnabled, check.setToolTip
        check.setText = label.setText
        check.text = label.text
        check.setVisible = holder.setVisible
        check.setHidden = holder.setHidden
        check.show = holder.show
        check.hide = holder.hide
        check.isHidden = holder.isHidden

        def set_enabled(on):
            orig_enabled(on)
            label.setEnabled(on)

        def set_tip(tip):
            orig_tip(tip)
            label.setToolTip(tip)

        check.setEnabled = set_enabled
        check.setToolTip = set_tip

    def _clicked(self, event):
        if self.check.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            self.check.click()


class HSIWavelengthDialog(QDialog):
    """Collect and validate the wavelength grid for an unnamed HSI cube."""

    def __init__(self, band_count, minimum=0.0, maximum=0.0, interval=0.0, parent=None):
        super().__init__(parent)
        self.band_count = int(band_count)
        self.setWindowTitle("Hyperspectral wavelength grid")
        self.setMinimumWidth(410)
        layout = QVBoxLayout(self)
        note = QLabel(
            "This cube has {} bands. Enter the wavelength of the first and last band and "
            "the constant band interval. PPE will build blue, green, red, red-edge, and "
            "NIR proxy bands before running the usual ensemble.".format(self.band_count)
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        layout.addLayout(form)
        self.minimum = QDoubleSpinBox()
        self.minimum.setRange(300, 2500)
        self.minimum.setDecimals(3)
        self.minimum.setSuffix(" nm")
        self.maximum = QDoubleSpinBox()
        self.maximum.setRange(300, 2500)
        self.maximum.setDecimals(3)
        self.maximum.setSuffix(" nm")
        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.001, 100)
        self.interval.setDecimals(4)
        self.interval.setSuffix(" nm")
        self.minimum.setValue(minimum if minimum >= 300 else 400)
        self.interval.setValue(interval if interval > 0 else 5)
        inferred_max = self.minimum.value() + max(0, self.band_count - 1) * self.interval.value()
        self.maximum.setValue(maximum if maximum > minimum else min(2500, inferred_max))
        form.addRow("Minimum wavelength", self.minimum)
        form.addRow("Maximum wavelength", self.maximum)
        form.addRow("Band interval", self.interval)
        self.check_label = QLabel()
        self.check_label.setWordWrap(True)
        layout.addWidget(self.check_label)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self._validate_and_accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for field in (self.minimum, self.maximum, self.interval):
            field.valueChanged.connect(self._update_check)
        self._update_check()

    def _update_check(self):
        expected = self.minimum.value() + max(0, self.band_count - 1) * self.interval.value()
        delta = abs(expected - self.maximum.value())
        self.check_label.setText(
            "Grid check: calculated last band {:.3f} nm · difference {:.3f} nm".format(expected, delta)
        )

    def _validate_and_accept(self):
        expected = self.minimum.value() + max(0, self.band_count - 1) * self.interval.value()
        tolerance = max(0.1, self.interval.value() * 0.5)
        if self.maximum.value() <= self.minimum.value() or abs(expected - self.maximum.value()) > tolerance:
            QMessageBox.warning(
                self,
                "Invalid wavelength grid",
                "Minimum + (band count − 1) × interval must match the maximum wavelength.\n\nCalculated last band:"
                " {:.3f} nm".format(expected),
            )
            return
        self.accept()


class PPEDockWidget(QDockWidget):
    generate_requested = pyqtSignal(dict)
    apply_requested = pyqtSignal(dict)
    export_requested = pyqtSignal(dict)
    cancel_requested = pyqtSignal()
    preview_requested = pyqtSignal(dict)
    reset_requested = pyqtSignal()
    zones_requested = pyqtSignal(dict)  # prepare the crop areas (outlines -> crop raster + preview)
    zones_cleared = pyqtSignal()  # back to one threshold for the whole image
    restore_requested = pyqtSignal(dict)  # 4.14.1: show an earlier result again (undo zones, no rerun)
    crop_preview_changed = pyqtSignal()  # a crop slider moved
    pale_layer_toggled = pyqtSignal(bool)  # show / hide the pale-plant layer on the map
    batch_run_requested = pyqtSignal(dict)  # run every image of a folder
    batch_finalize_requested = pyqtSignal(dict)  # write every mask of a batch at its own threshold
    batch_open_requested = pyqtSignal(dict)  # open one image of a batch for review
    count_requested = pyqtSignal(dict)  # count plants in the finalized mask(s)
    training_requested = pyqtSignal(dict)  # cut training tiles + PPE labels
    labels_requested = pyqtSignal(dict)  # create label points / write buffered labels (4.6)
    closing = pyqtSignal()

    def __init__(self, iface, parent=None):
        super().__init__("Plant Pixel Extractor", parent or iface.mainWindow())
        self.iface = iface
        self.settings = QSettings()
        self.curve_points = []
        self.result = {}
        self.hsi_grid_confirmed = False
        self.curve_dialog = None
        self._preview_key = None
        self._busy = False
        self.crop_rows = []
        self.zone_info = None
        self._draw_tool = None
        self._drawing_row = None
        self._previous_tool = None
        self.folder_bands = None
        self._folder_bands_for = None
        self._band_dialog = None
        self.batch = None  # {"manifest": ..., "choices": {name: {...}}, "open": name or None}
        self.setObjectName("PPEDockWidget")
        self.setMinimumWidth(390)
        self._build_ui()
        self._restore_settings()
        self._connect_ui()

    def _build_ui(self):
        host = QWidget()
        root = QVBoxLayout(host)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        header = QFrame()
        header.setObjectName("ppeHeader")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(14, 10, 14, 10)
        header_layout.setSpacing(2)
        title = QLabel("Plant Pixel Extractor")
        title.setObjectName("ppeTitle")
        subtitle = QLabel("Separate plant pixels from soil in drone imagery")
        subtitle.setObjectName("ppeSubtitle")
        subtitle.setWordWrap(True)
        subtitle.setMinimumWidth(1)
        header_layout.addWidget(title)
        header_layout.addWidget(subtitle)
        goal_row = QHBoxLayout()
        goal_row.setContentsMargins(0, 6, 0, 0)
        goal_row.setSpacing(8)
        goal_label = QLabel("Goal")
        goal_label.setObjectName("ppeSubtitle")
        self.goal = QComboBox()
        for text, key in (
            ("Plant mask", "mask"),
            ("Plant counter", "count"),
            ("Create labels", "labels"),
            ("Training data for a model", "training"),
        ):
            self.goal.addItem(text, key)
        self.goal.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.goal.setMinimumContentsLength(8)
        self.goal.setToolTip(
            "Plant mask: plant pixels, plant-only bands and plot statistics.\n"
            "Plant counter: count plants (early season) per image and per plot.\n"
            "Create labels: plant and soil label points (and buffers) for your own machine-learning model.\n"
            "Training data: image tiles with PPE labels to train a fast model, no hand labelling.\n"
            "Every goal starts with the same steps: image, run, review."
        )
        goal_row.addWidget(goal_label)
        goal_row.addWidget(self.goal, 1)
        # 4.12.0: help for the tab on screen, in the user guide
        self.help_button = QPushButton("?")
        self.help_button.setObjectName("helpButton")
        self.help_button.setFixedWidth(30)
        self.help_button.setToolTip("Open the user guide at this step")
        self.help_button.clicked.connect(self._open_help)
        goal_row.addWidget(self.help_button)
        header_layout.addLayout(goal_row)
        # 4.16.1: the steps of the chosen goal, so a goal change is seen on every tab
        self.goal_steps = QLabel("")
        self.goal_steps.setObjectName("ppeSubtitle")
        self.goal_steps.setWordWrap(True)
        self.goal_steps.setMinimumWidth(1)
        header_layout.addWidget(self.goal_steps)
        # 4.17.0: a busy line, seen on every tab while PPE works
        self.busy_label = QLabel("")
        self.busy_label.setObjectName("ppeBusy")
        self.busy_label.setWordWrap(True)
        self.busy_label.setMinimumWidth(1)
        self.busy_label.setVisible(False)
        header_layout.addWidget(self.busy_label)
        self._busy_dots = 0
        self._busy_text = ""
        self._busy_timer = QTimer(self)
        self._busy_timer.setInterval(450)
        self._busy_timer.timeout.connect(self._busy_tick)
        root.addWidget(header)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setUsesScrollButtons(True)  # 4.12.2: arrows only when the panel is narrower than the tabs
        self.tabs.tabBar().setExpanding(True)
        # Every page is built once; the goal decides which are shown (and their numbers).
        self._pages = {
            "image": (self._input_tab(), "Image", "Choose the image and check its bands"),
            "run": (self._generate_tab(), "Run", "Build the plant vote"),
            "review": (self._review_tab(), "Review", "Set the threshold and finalize the mask"),
            "export": (self._export_tab(), "Export", "Export plant-only bands and indices"),
            "plots": (self._aoi_export_tab(), "Plots", "Statistics for each plot polygon"),
            "count": (self._count_tab(), "Count", "Count the plants in the finalized mask, per image and per plot"),
            "training": (self._training_tab(), "Train data", "Image tiles with PPE labels for training a fast model"),
            "labels": (self._labels_tab(), "Labels", "Plant and soil label points for a machine-learning model"),
            "batch": (self._batch_tab(), "Batch", "Many images at once: run a folder, review each, finalize all"),
        }
        # 4.12.2: the background weed search is shown above the tabs, so it is seen on every tab
        self.weeds_status = QLabel("")
        self.weeds_status.setObjectName("weedsStatus")
        weeds_box = self._note(self.weeds_status, "accent")
        weeds_box.setVisible(False)
        root.addWidget(weeds_box)
        self._weeds_timer = QTimer(self)
        self._weeds_timer.setInterval(1000)
        self._weeds_timer.timeout.connect(self._weeds_tick)
        root.addWidget(self.tabs, 1)
        self.setWidget(host)
        # The sheet goes on the content widget. Set on the QDockWidget itself it has no effect
        # inside QGIS (the main window carries its own sheet), and the panel shows unstyled.
        self._apply_goal("mask")
        host.setObjectName("ppeHost")
        host.setStyleSheet(self._stylesheet())
        self.setStyleSheet(self._stylesheet())

    def _card(self, title=None):
        """A white rounded box with an optional title. Returns (card, body); put the layout on body."""
        card = QFrame()
        card.setObjectName("card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(12, 10, 12, 12)
        outer.setSpacing(8)
        if title:
            heading = QLabel(title)
            heading.setObjectName("cardTitle")
            outer.addWidget(heading)
        body = QWidget()
        body.setObjectName("cardBody")
        outer.addWidget(body)
        return card, body

    def _form(self, parent):
        """Labels above their fields: nothing can misalign and every field gets the full width."""
        form = QFormLayout(parent)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)
        return form

    def _keep_text_height(self, label):
        """A word-wrapped label in a form layout keeps the height Qt first gave it: when its text or the
        panel width changes it can end up shorter than one line (the clipped green box after an image
        was removed). This keeps its minimum height at what the text needs at its current width."""
        if not hasattr(self, "_height_keeper"):
            self._height_keeper = _TextHeightKeeper(self)
        label.installEventFilter(self._height_keeper)
        self._height_keeper.fit(label)

    def _note(self, label, kind="note"):
        """Put a message label in a box that grows with its text. (Padding set on a word-wrapped
        QLabel itself makes Qt miscount its height, which cut off the first and last lines.)"""
        frame = QFrame()
        frame.setObjectName("accentBox" if kind == "accent" else "noteBox")
        box = QVBoxLayout(frame)
        box.setContentsMargins(12, 10, 12, 10)
        label.setObjectName("accentText" if kind == "accent" else "noteText")
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setMinimumWidth(1)  # a long word (a file path) must never make the panel wider
        box.addWidget(label)
        self._keep_text_height(label)
        return frame

    @staticmethod
    def _plain_spin(spin):
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        return spin

    def _page(self):
        page = QWidget()
        page.setObjectName("ppePage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 12, 10, 12)
        layout.setSpacing(10)
        return page, layout

    def _fold_hints(self, root):
        """4.14.0: long hints show one sentence; the rest folds under ⓘ as bullet points."""
        for label in root.findChildren(QLabel):
            if label.objectName() != "ppeHint" or isinstance(label.parentWidget(), _InfoHint):
                continue
            text = label.text()
            if len(text) <= _InfoHint.LIMIT or label.textFormat() == Qt.TextFormat.RichText or "<" in text:
                continue
            lay = label.parentWidget().layout() if label.parentWidget() else None
            holder = _InfoHint()
            if lay is None or lay.replaceWidget(label, holder) is None:
                holder.deleteLater()
                continue
            holder.attach(label)

    def _fit_width(self, root):
        """4.12.2: nothing in the panel may keep it wider than the user made it. Long check box texts wrap,
        rows of buttons stack when the panel is narrow, long labels wrap."""
        for cb in root.findChildren(QCheckBox):
            if isinstance(cb.parentWidget(), _WrapCheck) or not cb.text() or cb.sizeHint().width() <= 230:
                continue
            lay = cb.parentWidget().layout() if cb.parentWidget() else None
            holder = _WrapCheck()
            if lay is None or lay.replaceWidget(cb, holder) is None:
                holder.deleteLater()
                continue
            holder.attach(cb, self._keep_text_height)
        layouts = []

        def collect(lay):
            for k in range(lay.count()):
                sub = lay.itemAt(k).layout()
                if sub is not None:
                    layouts.append((lay, k, sub))
                    collect(sub)

        for w in [root] + root.findChildren(QWidget):
            if w.layout() is not None and not isinstance(w, _AdaptiveRow):
                collect(w.layout())
        for parent, _k, sub in reversed(layouts):  # inner rows first; indexes stay valid from the end
            if not isinstance(sub, QHBoxLayout) or not isinstance(parent, QBoxLayout):
                continue
            items = [sub.itemAt(k) for k in range(sub.count())]
            widgets = [it.widget() for it in items if it.widget() is not None]
            if len(widgets) < 2 or any(it.layout() is not None for it in items):
                continue
            if not all(isinstance(w, QAbstractButton) and not isinstance(w, QCheckBox) for w in widgets):
                continue
            if sum(w.sizeHint().width() for w in widgets) + sub.spacing() * (len(widgets) - 1) <= 230:
                continue
            index = parent.indexOf(sub)
            if index < 0:
                continue
            row = _AdaptiveRow(max(0, sub.spacing()))
            plan = [(it.widget(), sub.stretch(k)) for k, it in enumerate(items)]
            parent.takeAt(index)
            for w, stretch in plan:
                if w is not None:
                    row.box.addWidget(w, stretch)
                else:
                    row.box.addStretch(max(stretch, 0))
            sub.deleteLater()
            parent.insertWidget(index, row)
        for label in root.findChildren(QLabel):
            if not label.wordWrap() and label.text() and label.sizeHint().width() > 230:
                label.setWordWrap(True)
                label.setMinimumWidth(1)
                self._keep_text_height(label)

    def _scroll_tab(self, content):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content.setMinimumWidth(0)
        self._fit_width(content)
        self._fold_hints(content)
        # Long combo entries and labels must never force the page wider than the dock.
        for combo in content.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
        scroll.setWidget(content)
        scroll.viewport().setObjectName("ppeViewport")
        # 4.12.2: the panel can be made as narrow as its narrowest tab still fits, never narrower (no clipping)
        bar = scroll.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        scroll.setMinimumWidth(content.minimumSizeHint().width() + bar + 2)
        return scroll

    def _collapsible(self, title, body, expanded=False):
        """A section that opens and closes from its header."""
        holder = QWidget()
        outer = QVBoxLayout(holder)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        toggle = QToolButton()
        toggle.setObjectName("sectionToggle")
        toggle.setText(title)
        toggle.setCheckable(True)
        toggle.setChecked(expanded)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        def _switch(opened):
            toggle.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow)

        toggle.toggled.connect(_switch)
        frame = QFrame()
        frame.setObjectName("card")
        inner = QVBoxLayout(frame)
        inner.setContentsMargins(12, 10, 12, 12)
        inner.addWidget(body)
        frame.setVisible(expanded)
        body.setVisible(True)
        toggle.toggled.connect(frame.setVisible)
        outer.addWidget(toggle)
        outer.addWidget(frame)
        return holder

    def _fit_source_stack(self, *_args):
        """Make the source box as tall as the page shown, not as tall as the biggest page: only
        the current page asks for space; the others are ignored by the layout."""
        current = self.source_stack.currentWidget()
        for index in range(self.source_stack.count()):
            page = self.source_stack.widget(index)
            policy = QSizePolicy.Policy.Preferred if page is current else QSizePolicy.Policy.Ignored
            page.setSizePolicy(QSizePolicy.Policy.Preferred, policy)
        self.source_stack.setMinimumHeight(0)
        self.source_stack.setMaximumHeight(16777215)
        if current is not None:
            current.adjustSize()
        self.source_stack.adjustSize()

    def _path_row(self, line_edit, directory=False, executable=False, removable=False):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        button = QPushButton("Browse…")
        button.setProperty("secondary", True)
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        line_edit.textChanged.connect(line_edit.setToolTip)
        if directory:
            button.clicked.connect(lambda: self._browse_directory(line_edit))
        else:
            button.clicked.connect(lambda: self._browse_file(line_edit, executable))
        layout.addWidget(line_edit, 1)
        layout.addWidget(button)
        if removable:
            remove = QPushButton("✕")
            remove.setObjectName("removeButton")
            remove.setToolTip("Remove this image from PPE and from the map")
            remove.setFixedWidth(32)
            remove.setEnabled(bool(line_edit.text().strip()))
            line_edit.textChanged.connect(lambda text, b=remove: b.setEnabled(bool(text.strip())))
            remove.clicked.connect(lambda: self._remove_source(line_edit))
            layout.addWidget(remove)
        return row

    def _input_tab(self):
        page, layout = self._page()

        intro = QLabel("Choose the image. It appears on the map straight away; check the bands PPE found.")
        intro.setWordWrap(True)
        intro.setObjectName("ppeHint")
        layout.addWidget(intro)

        source_box, source_body = self._card("Imagery source")
        source_layout = QVBoxLayout(source_body)
        source_layout.setContentsMargins(0, 0, 0, 0)
        source_layout.setSpacing(8)
        self.source_mode = QComboBox()
        self.source_mode.addItem("Stacked GeoTIFF", "stacked")
        self.source_mode.addItem("Folder containing bands", "folder")
        self.source_mode.addItem("Individual band files", "bands")
        source_layout.addWidget(self.source_mode)

        self.source_stack = QStackedWidget()
        stacked_page = QWidget()
        stacked_form = self._form(stacked_page)
        self.stacked_path = QLineEdit()
        self.stacked_path.setPlaceholderText("Select a multiband .tif/.tiff")
        stacked_form.addRow("Stacked raster", self._path_row(self.stacked_path, removable=True))

        folder_page = QWidget()
        folder_form = self._form(folder_page)
        self.folder_path = QLineEdit()
        self.folder_path.setPlaceholderText("Folder with blue/green/red/RE/NIR files")
        folder_form.addRow("Band folder", self._path_row(self.folder_path, directory=True, removable=True))
        self.folder_files_note = QLabel(
            "When you choose a folder, PPE lists its raster files so you can tick the band files."
        )
        self.folder_files_note.setWordWrap(True)
        self.folder_files_note.setObjectName("ppeHint")
        self.folder_files_button = QPushButton("Choose band files…")
        self.folder_files_button.setProperty("secondary", True)
        self.folder_files_button.setEnabled(False)
        self.folder_files_button.clicked.connect(self._reopen_folder_files)
        folder_form.addRow(self.folder_files_note)
        folder_form.addRow(self.folder_files_button)

        bands_page = QWidget()
        bands_form = self._form(bands_page)
        self.band_edits = {}
        for key, label in (
            ("blue", "Blue"),
            ("green", "Green"),
            ("red", "Red"),
            ("re", "Red edge"),
            ("nir", "NIR"),
        ):
            edit = QLineEdit()
            edit.setPlaceholderText("Optional" if key in ("re", "nir") else "Select raster")
            self.band_edits[key] = edit
            bands_form.addRow(label, self._path_row(edit, removable=True))
        self.source_stack.addWidget(stacked_page)
        self.source_stack.addWidget(folder_page)
        self.source_stack.addWidget(bands_page)
        source_layout.addWidget(self.source_stack)
        self.source_stack.currentChanged.connect(self._fit_source_stack)
        self._fit_source_stack()
        layout.addWidget(source_box)

        options_box, options_body = self._card("Image type and bands")
        options_form = self._form(options_body)
        self.options_form = options_form
        self.imagery_detection = QLabel("Choose an image to detect RGB, multispectral or hyperspectral input.")
        options_form.addRow(self._note(self.imagery_detection, "accent"))
        self.preview_status = QLabel("The image is shown on the map as soon as you choose it.")
        self.preview_status.setWordWrap(True)
        self.preview_status.setObjectName("ppeHint")
        options_form.addRow(self.preview_status)
        options_form.addRow(self._crs_fix_box())
        self.ortho_type = QComboBox()
        self.ortho_type.addItem("Auto-detect", "auto")
        self.ortho_type.addItem("RGB", "rgb")
        self.ortho_type.addItem("Multispectral", "ms")
        self.ortho_type.addItem("Hyperspectral", "hsi")
        self.rgb_order = QComboBox()
        self.rgb_order.addItem("Red, Green, Blue (camera RGB)", "rgb")
        self.rgb_order.addItem("Blue, Green, Red", "bgr")
        self.rgb_order.addItem("NIR, Red edge, Red", "nir_re_red")
        self.rgb_order.addItem("NIR, Red, Green (colour-infrared camera)", "nir_red_green")
        self.rgb_order.setToolTip("Only used when the file's three bands carry no names, colour tags or wavelengths.")
        self._detected = {"kind": "none", "bands": [], "count": 0, "named": False}
        logical_cpus = max(1, os.cpu_count() or 1)
        self.thread_count = max(1, min(16, logical_cpus - 1 if logical_cpus > 2 else logical_cpus))
        self.hsi_min_wavelength = QDoubleSpinBox()
        self.hsi_min_wavelength.setRange(0, 2500)
        self.hsi_min_wavelength.setValue(0)
        self.hsi_min_wavelength.setSuffix(" nm")
        self.hsi_min_wavelength.setSpecialValueText("Read metadata")
        self.hsi_max_wavelength = QDoubleSpinBox()
        self.hsi_max_wavelength.setRange(0, 2500)
        self.hsi_max_wavelength.setValue(0)
        self.hsi_max_wavelength.setSuffix(" nm")
        self.hsi_max_wavelength.setSpecialValueText("Read metadata")
        self.hsi_interval = QDoubleSpinBox()
        self.hsi_interval.setRange(0, 100)
        self.hsi_interval.setDecimals(3)
        self.hsi_interval.setValue(0)
        self.hsi_interval.setSuffix(" nm")
        self.hsi_interval.setSpecialValueText("Read metadata")
        for spin in (self.hsi_min_wavelength, self.hsi_max_wavelength, self.hsi_interval):
            self._plain_spin(spin)
        options_form.addRow("Image type", self.ortho_type)
        # Fields that only apply to some images sit in their own boxes, hidden whole, so they
        # leave no empty gap when they do not apply.
        self.rgb_box = QWidget()
        self._form(self.rgb_box).addRow("Band order (the file does not name its bands)", self.rgb_order)
        self.hsi_box = QWidget()
        hsi_form = self._form(self.hsi_box)
        hsi_form.addRow("First wavelength", self.hsi_min_wavelength)
        hsi_form.addRow("Last wavelength", self.hsi_max_wavelength)
        hsi_form.addRow("Wavelength step", self.hsi_interval)
        options_form.addRow(self.rgb_box)
        options_form.addRow(self.hsi_box)
        self.rgb_order_label = None
        self.hsi_field_labels = [None, None, None]
        self._update_imagery_options()
        layout.addWidget(options_box)

        layout.addWidget(self._collapsible("About this field (optional)", self._field_info_box()))

        output_box = QWidget()
        output_form = self._form(output_box)
        self.output_path = QLineEdit()
        self.output_path.setPlaceholderText("Internal mask and log workspace")
        output_form.addRow("Output folder", self._path_row(self.output_path, directory=True))
        self.work_path = QLineEdit()
        self.work_path.setPlaceholderText("Fast local folder for temporary files")
        output_form.addRow("Working cache", self._path_row(self.work_path, directory=True))
        cache_help = QLabel(
            "Keep the working cache on a local disk, not OneDrive, Dropbox or a network drive. "
            "PPE tidies it itself: only the last 5 runs are kept (about 100 MB each), plus the result on screen. "
            "Finalized masks go to the output folder and are never removed."
        )
        cache_help.setWordWrap(True)
        cache_help.setObjectName("ppeHint")
        output_form.addRow(cache_help)
        layout.addWidget(self._collapsible("Folders", output_box))

        self.quick_run_button = QPushButton("▶  Run PPE now")
        self.quick_run_button.setProperty("primary", True)
        self.quick_run_button.setToolTip("Go to Run and start PPE on this image")
        self.continue_button = QPushButton("Continue  →")
        self.continue_button.setProperty("secondary", True)
        image_actions = QHBoxLayout()
        image_actions.setSpacing(6)
        image_actions.addWidget(self.quick_run_button, 2)
        image_actions.addWidget(self.continue_button, 1)
        layout.addLayout(image_actions)
        # 4.16.1: the quick counter: run, finalize at PPE's suggested threshold and count, in one click
        self.count_now_button = QPushButton("⚡  Quick count: run, finalize and count")
        self.count_now_button.setProperty("secondary", True)
        self.count_now_button.setToolTip(
            "Runs PPE, finalizes the mask at PPE's suggested threshold and counts the plants, in one go. "
            "To check the threshold first, use Run PPE now and the Review tab instead."
        )
        self.count_now_button.setVisible(False)
        layout.addWidget(self.count_now_button)
        layout.addStretch()
        return self._scroll_tab(page)

    def _generate_tab(self):
        page, layout = self._page()

        title = QLabel("Find the plants")
        title.setObjectName("sectionTitle")
        self.run_title = title
        title.setWordWrap(True)  # goal titles differ in length (4.16.1)
        title.setMinimumWidth(1)
        detail = QLabel(
            "Press Run PPE. PPE finds plant and soil in the whole image on its own, with nothing to set, and gives "
            "every pixel a plant vote from 0 (soil) to 1 (plant). You choose the final mask in the next step."
        )
        detail.setWordWrap(True)
        detail.setObjectName("ppeHint")
        layout.addWidget(title)
        layout.addWidget(detail)

        how = QWidget()
        how_layout = QVBoxLayout(how)
        how_layout.setContentsMargins(0, 0, 0, 0)
        how_text = QLabel(
            "PPE ranks vegetation indices by how widely their values spread over the field and keeps the top three, one"
            " per spectral group. Each is split into soil and plant by Otsu, CDF, k-means and multi-Otsu, and the"
            " results are combined into a vote from 0 (soil) to 1 (plant). Guards then return pixels that are clearly"
            " soil, shadow or bright background to soil."
        )
        how_text.setWordWrap(True)
        how_text.setObjectName("ppeHint")
        flow = QLabel("Top 3 layers  →  4 methods  →  vote  →  guards")
        flow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        how_layout.addWidget(how_text)
        how_layout.addWidget(self._note(flow, "accent"))
        layout.addWidget(self._collapsible("How it works", how))

        # 4.14.0: optional plot boundaries. With them PPE fits every plot on its own; without them it finds
        # the areas that look different itself. Plots that look alike are grouped into 2 or 3 zones, and each
        # zone gets its own threshold slider on the Review tab.
        plots_box = QWidget()
        plots_line = QHBoxLayout(plots_box)
        plots_line.setContentsMargins(0, 0, 0, 0)
        plots_line.setSpacing(6)
        self.run_plots_label = QLabel("Plot boundaries (optional): none")
        self.run_plots_label.setWordWrap(True)
        self.run_plots_label.setMinimumWidth(1)
        run_plots_browse = QPushButton("Plot file…")
        run_plots_browse.setProperty("secondary", True)
        run_plots_browse.setToolTip("A GeoPackage, Shapefile or GeoJSON with one polygon per plot")
        run_plots_browse.clicked.connect(self._browse_aoi)
        self.run_plots_clear = QToolButton()
        self.run_plots_clear.setText("✕")
        self.run_plots_clear.setToolTip("Run without the plot file")
        self.run_plots_clear.setVisible(False)
        self.run_plots_clear.clicked.connect(self._clear_run_plots)
        plots_line.addWidget(self.run_plots_label, 1)
        plots_line.addWidget(run_plots_browse)
        plots_line.addWidget(self.run_plots_clear)
        layout.addWidget(plots_box)
        plots_hint = QLabel(
            "A plot file lets PPE fit each plot on its own (best for trials whose plots look very different). "
            "Without one, PPE finds the areas that look different itself. Either way, similar plots or areas are "
            "grouped into 2 or 3 zones, each with its own slider on the Review tab."
        )
        plots_hint.setWordWrap(True)
        plots_hint.setObjectName("ppeHint")
        layout.addWidget(plots_hint)

        self.generate_button = QPushButton("Run PPE")
        self.generate_button.setProperty("primary", True)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setProperty("danger", True)
        self.cancel_button.setVisible(False)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        actions.addWidget(self.generate_button, 1)
        actions.addWidget(self.cancel_button)
        layout.addLayout(actions)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("Ready")
        layout.addWidget(self.progress)

        self.run_summary = QLabel("No mask generated yet.")
        layout.addWidget(self._note(self.run_summary))

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        self.log_view.setPlaceholderText("Processing details will appear here.")
        self.log_view.setMinimumHeight(200)
        layout.addWidget(self._collapsible("Processing log", self.log_view))
        layout.addWidget(self._diagnostic_button())
        self.review_button = QPushButton("Review the mask  →")
        self.review_button.setProperty("secondary", True)
        self.review_button.setEnabled(False)
        layout.addWidget(self.review_button)
        layout.addStretch(1)
        return self._scroll_tab(page)

    def _review_tab(self):
        page, layout = self._page()

        title = QLabel("Review plant mask")
        title.setObjectName("sectionTitle")
        self.review_title = title
        title.setWordWrap(True)
        title.setMinimumWidth(1)
        help_text = QLabel(
            "Move the slider to preview the mask on the map. Nothing is written until you finalize the mask."
        )
        self.review_hint = help_text
        help_text.setWordWrap(True)
        help_text.setObjectName("ppeHint")
        layout.addWidget(title)
        layout.addWidget(help_text)
        # Shown while an image of a batch is open (tab 6): which one, and a quick way to the next.
        self.batch_banner = QFrame()
        self.batch_banner.setObjectName("accentBox")
        banner = QVBoxLayout(self.batch_banner)
        banner.setContentsMargins(12, 8, 12, 8)
        banner.setSpacing(6)
        self.batch_banner_text = QLabel("")
        self.batch_banner_text.setObjectName("accentText")
        self.batch_banner_text.setWordWrap(True)
        self.batch_banner_text.setMinimumWidth(1)
        banner.addWidget(self.batch_banner_text)
        banner_row = QHBoxLayout()
        banner_row.setSpacing(6)
        self.batch_back_button = QPushButton("←  Batch list")
        self.batch_back_button.setProperty("secondary", True)
        self.batch_next_button = QPushButton("Next image  →")
        self.batch_next_button.setProperty("secondary", True)
        banner_row.addWidget(self.batch_back_button)
        banner_row.addWidget(self.batch_next_button, 1)
        banner.addLayout(banner_row)
        self.batch_banner.setVisible(False)
        layout.addWidget(self.batch_banner)

        stats = QFrame()
        stats.setObjectName("card")
        grid = QGridLayout(stats)
        grid.setContentsMargins(14, 12, 14, 12)
        grid.setVerticalSpacing(2)
        for column, caption in enumerate(("Vote threshold", "Canopy cover")):
            label = QLabel(caption)
            label.setObjectName("statCaption")
            grid.addWidget(label, 0, column)
        self.threshold_value = QLabel("—")  # a value once PPE has run
        self.threshold_value.setObjectName("statValue")
        self.canopy_value = QLabel("—")
        self.canopy_value.setObjectName("statValue")
        grid.addWidget(self.threshold_value, 1, 0)
        grid.addWidget(self.canopy_value, 1, 1)
        layout.addWidget(stats)

        # 4.11.2: after Finalize the threshold is locked, so the counter, labels, training data and exports
        # all use the finalized mask; "Change threshold" unlocks it.
        self.lock_box = QFrame()
        self.lock_box.setObjectName("card")
        lb = QHBoxLayout(self.lock_box)
        lb.setContentsMargins(10, 6, 10, 6)
        self.lock_label = QLabel("")
        self.lock_label.setWordWrap(True)
        self.unlock_button = QPushButton("Change threshold")
        self.unlock_button.setProperty("secondary", True)
        self.unlock_button.clicked.connect(self._unlock_clicked)
        lb.addWidget(self.lock_label, 1)
        lb.addWidget(self.unlock_button)
        self.lock_box.setVisible(False)
        self._lock_saved = None
        layout.addWidget(self.lock_box)

        # 4.15.1: three sub-tabs, so each way of setting thresholds has its own clean page
        self.review_bar = QTabBar()
        self.review_bar.setObjectName("reviewBar")
        self.review_bar.setExpanding(True)
        self.review_bar.setDrawBase(False)
        for text, tip in (
            ("One threshold", "One slider for the whole image"),
            ("Zones", "PPE splits the field into zones that look alike, each with its own slider"),
            ("Crops", "Draw areas yourself (e.g. two crops), each with its own slider"),
        ):
            self.review_bar.setTabToolTip(self.review_bar.addTab(text), tip)
        layout.addWidget(self.review_bar)
        self.review_pages = []
        one_page = QWidget()
        one = QVBoxLayout(one_page)
        one.setContentsMargins(0, 0, 0, 0)
        one.setSpacing(10)
        self.review_pages.append(one_page)
        layout.addWidget(one_page)
        outer = layout
        layout = one

        # 4.17.0: while zones set the mask, the one slider folds away (a note says so, with the way back)
        self.one_folded = QFrame()
        self.one_folded.setObjectName("accentBox")
        folded = QVBoxLayout(self.one_folded)
        folded.setContentsMargins(12, 8, 12, 8)
        folded.setSpacing(6)
        self.one_folded_text = QLabel("")
        self.one_folded_text.setObjectName("accentText")
        self.one_folded_text.setWordWrap(True)
        self.one_folded_text.setMinimumWidth(1)
        folded.addWidget(self.one_folded_text)
        self.one_back_button = QPushButton("↺ Back to one threshold")
        self.one_back_button.setProperty("secondary", True)
        self.one_back_button.clicked.connect(self._back_to_one_threshold)
        folded.addWidget(self.one_back_button)
        self.one_folded.setVisible(False)
        layout.addWidget(self.one_folded)
        slider_box = QWidget()
        self.one_slider_box = slider_box
        one_outer = layout
        layout = QVBoxLayout(slider_box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        one_outer.addWidget(slider_box)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(15, 95)
        self.threshold_slider.setSingleStep(1)
        self.threshold_slider.setValue(50)
        self.threshold_slider.setEnabled(False)
        self._keyboard_slider(self.threshold_slider)
        layout.addWidget(self.threshold_slider)
        range_row = QHBoxLayout()
        for text in ("0.15 · more plant", "less plant · 0.95"):
            label = QLabel(text)
            label.setObjectName("ppeHint")
            label.setWordWrap(True)  # 4.12.2: the two ends wrap instead of keeping a narrow panel wide
            label.setMinimumWidth(1)
            if not text.startswith("0.15"):
                label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            range_row.addWidget(label, 1)
        layout.addLayout(range_row)

        # Suggested starting threshold (from the image itself; see suggest_threshold in native_engine).
        self.suggestion_label = QLabel("Run PPE to get a suggested threshold for this image.")
        self.suggestion_label.setWordWrap(True)
        self.suggestion_label.setObjectName("ppeHint")
        layout.addWidget(self.suggestion_label)
        self.suggestion_button = QPushButton("Back to suggested threshold")
        self.suggestion_button.setProperty("secondary", True)
        self.suggestion_button.setEnabled(False)
        self.suggestion_button.setVisible(False)
        self.suggestion_button.clicked.connect(self._use_suggestion)
        layout.addWidget(self.suggestion_button)

        self.curve_button = QPushButton("View threshold curve")
        self.curve_button.setProperty("secondary", True)
        self.curve_button.setEnabled(False)
        layout.addWidget(self.curve_button)
        # 4.17.0: one slider struggling? point to Zones
        tip = QFrame()
        tip.setObjectName("noteBox")
        tip_row = QHBoxLayout(tip)
        tip_row.setContentsMargins(10, 6, 10, 6)
        tip_row.setSpacing(8)
        tip_text = QLabel(
            "One slider not right everywhere, e.g. pale plots next to green ones?"
        )
        tip_text.setWordWrap(True)
        tip_text.setMinimumWidth(1)
        tip_text.setObjectName("ppeHint")
        self.try_zones_button = QPushButton("Try zones  →")
        self.try_zones_button.setProperty("secondary", True)
        self.try_zones_button.clicked.connect(lambda: self.review_bar.setCurrentIndex(1))
        tip_row.addWidget(tip_text, 1)
        tip_row.addWidget(self.try_zones_button)
        self.zones_tip = tip
        layout.addWidget(tip)
        layout = one_outer

        layout.addWidget(self._pale_card())

        zones_page = QWidget()
        self.zones_layout = QVBoxLayout(zones_page)
        self.zones_layout.setContentsMargins(0, 0, 0, 0)
        self.zones_layout.setSpacing(10)
        self.zones_layout.addWidget(self._zonal_box())
        self.review_pages.append(zones_page)
        outer.addWidget(zones_page)
        crops_page = QWidget()
        self.crops_layout = QVBoxLayout(crops_page)
        self.crops_layout.setContentsMargins(0, 0, 0, 0)
        self.crops_layout.setSpacing(10)
        self.crops_card = self._crops_box()
        self.crops_moved_note = QFrame()
        self.crops_moved_note.setObjectName("accentBox")
        moved = QVBoxLayout(self.crops_moved_note)
        moved.setContentsMargins(12, 8, 12, 8)
        moved.setSpacing(6)
        moved_text = QLabel("Zones are setting the mask now. Only one way is used at a time: to draw your own crop"
                            " areas, the zones are removed first.")
        moved_text.setObjectName("accentText")
        moved_text.setWordWrap(True)
        moved_text.setMinimumWidth(1)
        moved.addWidget(moved_text)
        self.crops_instead_button = QPushButton("Remove the zones and draw crops")
        self.crops_instead_button.setProperty("secondary", True)
        self.crops_instead_button.clicked.connect(self._back_to_one_threshold)
        moved.addWidget(self.crops_instead_button)
        self.crops_moved_note.setVisible(False)
        self.crops_layout.addWidget(self.crops_moved_note)
        self.crops_layout.addWidget(self.crops_card)
        self.review_pages.append(crops_page)
        outer.addWidget(crops_page)
        self.review_bar.currentChanged.connect(self._review_page)
        self._review_page(0)

        layout = outer
        # 4.17.0: 'Check with your own labels' is no longer shown (Anish: not clear, remove); the code stays
        self.check_frame = self._check_box()
        self.check_frame.setVisible(False)
        layout.addWidget(self.check_frame)

        self.applied_status = QLabel("Run PPE first; the mask can then be reviewed here.")
        layout.addWidget(self._note(self.applied_status))
        layout.addStretch()
        # 4.16.0: Finalize is pinned below the scrolling page, so it is always in view
        self.apply_button = QPushButton("Finalize mask")
        self.apply_button.setProperty("primary", True)
        self.apply_button.setEnabled(False)
        holder = QWidget()
        holder.setObjectName("ppePage")
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        scroll = self._scroll_tab(page)
        holder.setMinimumWidth(scroll.minimumWidth())  # the same narrowest width as the other tabs
        scroll.setMinimumWidth(0)
        column.addWidget(scroll, 1)
        footer = QFrame()
        footer.setObjectName("ppeFooter")
        foot = QVBoxLayout(footer)
        foot.setContentsMargins(12, 8, 12, 8)
        foot.addWidget(self.apply_button)
        column.addWidget(footer)
        return holder

    def _export_tab(self):
        page, layout = self._page()
        title = QLabel("Export plant-only rasters")
        title.setObjectName("sectionTitle")
        detail = QLabel(
            "Each band and vegetation index is written as its own GeoTIFF on the original pixel grid, with soil set to"
            " NoData."
        )
        detail.setWordWrap(True)
        detail.setObjectName("ppeHint")
        layout.addWidget(title)
        layout.addWidget(detail)
        destination, destination_body = self._card("Destination")
        form = self._form(destination_body)
        self.export_path = QLineEdit()
        self.export_path.setPlaceholderText("Beside the image, unless you choose")
        form.addRow("Export folder", self._path_row(self.export_path, directory=True))
        layout.addWidget(destination)
        self.export_bands_button = QPushButton("Export plant-only bands")
        self.export_bands_button.setToolTip(
            "For HSI cubes, this exports every original hyperspectral band—not only the five processing proxies."
        )
        self.export_bands_button.setProperty("secondary", True)
        self.export_bands_button.setEnabled(False)
        self.export_vis_button = QPushButton("Export plant-only indices")
        self.export_vis_button.setProperty("secondary", True)
        self.export_vis_button.setEnabled(False)
        self.export_all_button = QPushButton("Export bands and all indices")
        self.export_all_button.setProperty("primary", True)
        self.export_all_button.setEnabled(False)
        layout.addWidget(self.export_bands_button)
        layout.addWidget(self.export_vis_button)
        layout.addWidget(self.export_all_button)
        self.export_progress = QProgressBar()
        self.export_progress.setRange(0, 100)
        self.export_progress.setValue(0)
        self.export_progress.setFormat("Ready")
        layout.addWidget(self.export_progress)
        self.export_status = QLabel("Finalize the mask on tab 3 before exporting.")
        layout.addWidget(self._note(self.export_status))
        layout.addWidget(self._other_image_card())
        layout.addWidget(self._diagnostic_button())
        layout.addStretch()
        return self._scroll_tab(page)

    def _other_image_card(self):
        """4.17.0: use the finalized mask on another image of the same field (another sensor or flight)."""
        card, body = self._card("Use this mask on another image")
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        hint = QLabel(
            "Choose another image of the same field, e.g. a multispectral or thermal flight, and PPE writes its bands "
            "with soil set to NoData, using this mask. "
            "The mask is put on that image's own pixels: when the other image is coarser, a pixel counts as plant "
            "when at least half of it is plant, and ppe_plant_fraction.tif keeps each pixel's plant share. "
            "Both images must be georeferenced to the same place (check that they overlap on the map)."
        )
        hint.setWordWrap(True)
        hint.setObjectName("ppeHint")
        column.addWidget(hint)
        self.other_path = QLineEdit()
        self.other_path.setPlaceholderText("Other image of the same field (.tif)")
        column.addWidget(self._path_row(self.other_path))
        self.other_button = QPushButton("Mask the other image")
        self.other_button.setProperty("secondary", True)
        self.other_button.setEnabled(False)
        self.other_button.clicked.connect(self._emit_other)
        column.addWidget(self.other_button)
        self.other_status = QLabel("Finalize the mask first.")
        self.other_status.setWordWrap(True)
        self.other_status.setObjectName("ppeHint")
        column.addWidget(self.other_status)
        return card

    def _emit_other(self):
        other = self.other_path.text().strip()
        mask = (self.result or {}).get("mask_path")
        if not mask:
            QMessageBox.warning(self, "PPE export", "Finalize the mask on tab 3 first.")
            return
        if not other or not os.path.isfile(other):
            QMessageBox.warning(self, "PPE export", "Choose the other image first.")
            return
        config = self.build_config("export_other")
        config.update(other_path=other, mask_path=mask, export_dir=config.get("export_dir") or config["output_dir"])
        self.other_status.setText("Working…")
        self.export_requested.emit(config)

    def _aoi_export_tab(self):
        page, layout = self._page()
        title = QLabel("Plot statistics")
        title.setObjectName("sectionTitle")
        detail = QLabel(
            "Canopy cover of each plot, and statistics of its plant pixels for every band and vegetation index "
            "(for hyperspectral images, every original band)."
        )
        detail.setWordWrap(True)
        detail.setObjectName("ppeHint")
        layout.addWidget(title)
        layout.addWidget(detail)
        box, box_body = self._card("Plot boundaries")
        form = self._form(box_body)
        self.aoi_path = QLineEdit()
        self.aoi_path.setPlaceholderText("Shapefile (.shp or .zip), GeoPackage, GeoJSON, KML/KMZ …")
        form.addRow("Polygon file", self._aoi_path_row())
        self.aoi_layer = QComboBox()
        self.aoi_layer.setToolTip("The file holds several polygon layers: choose the one with the plots.")
        self.aoi_layer_label = QLabel("Layer")
        form.addRow(self.aoi_layer_label, self.aoi_layer)
        self.aoi_layer.setVisible(False)
        self.aoi_layer_label.setVisible(False)
        self.aoi_id_field = QComboBox()
        self.aoi_id_field.addItem("Automatic · feature ID", "")
        self.aoi_id_field.setToolTip("Choose the attribute that identifies each plot. Automatic uses the feature ID.")
        form.addRow("Plot identifier", self.aoi_id_field)
        self.aoi_labels = QCheckBox("Show plot IDs on the map")
        self.aoi_labels.setChecked(True)
        self.aoi_labels.setToolTip(
            "The plots are shown as the layer 'PPE · Plots'. Switch the layer off in the Layers panel, "
            "or change its style there like any QGIS layer."
        )
        form.addRow("", self.aoi_labels)
        layout.addWidget(box)
        self.aoi_info = QLabel(
            "Choose the plot file: the plots appear on the map with their IDs so you can check them."
        )
        layout.addWidget(self._note(self.aoi_info))
        output_note = QLabel(
            "Output, in the export folder of tab 4: ppe_plot_canopy.csv (one row per plot: crop and threshold used, "
            "plot and plant pixels, canopy %, plot and plant area in m², and the field information from tab 1) and "
            "ppe_plot_statistics.csv (one row per plot and variable: crop, threshold and canopy columns, then pixel "
            "count, mean, median, SD, CV %, min, P10, Q25, Q75, P90 and max of the plant pixels), with "
            "ppe_run_record.json."
        )
        output_note.setWordWrap(True)
        output_note.setObjectName("ppeHint")
        layout.addWidget(output_note)
        self.aoi_export_button = QPushButton("Export plot statistics")
        self.aoi_export_button.setProperty("primary", True)
        self.aoi_export_button.setEnabled(False)
        layout.addWidget(self.aoi_export_button)
        self.aoi_progress = QProgressBar()
        self.aoi_progress.setRange(0, 100)
        self.aoi_progress.setValue(0)
        self.aoi_progress.setFormat("Ready")
        layout.addWidget(self.aoi_progress)
        self.aoi_status = QLabel("Finalize the mask on tab 3 before exporting plot statistics.")
        layout.addWidget(self._note(self.aoi_status))
        self.aoi_id_field.currentIndexChanged.connect(self._plot_labels_changed)
        self.aoi_labels.toggled.connect(self._plot_labels_changed)
        self.aoi_layer.currentIndexChanged.connect(self._plot_layer_changed)
        self.aoi_path.editingFinished.connect(self._plot_path_typed)
        layout.addStretch()
        return self._scroll_tab(page)

    def _aoi_path_row(self):
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(6)
        button = QPushButton("Browse…")
        button.setProperty("secondary", True)
        button.clicked.connect(self._browse_aoi)
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.aoi_path.textChanged.connect(self.aoi_path.setToolTip)
        line.addWidget(self.aoi_path, 1)
        line.addWidget(button)
        return row

    def _browse_aoi(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select plot boundaries", self.aoi_path.text(), PLOT_FILE_FILTER)
        if not path:
            return
        self.aoi_path.setText(path)
        self._load_plots(path)

    def _plot_path_typed(self):
        path = self.aoi_path.text().strip()
        if path and path != getattr(self, "_plots_loaded_from", None):
            self._load_plots(path)

    def _plot_layer_changed(self):
        if getattr(self, "_filling_plots", False):
            return
        path = self.aoi_path.text().strip()
        if path:
            self._load_plots(path, self.aoi_layer.currentData())

    def _plot_labels_changed(self):
        if getattr(self, "_filling_plots", False):
            return
        try:
            set_plot_labels(plot_layer(), self.aoi_id_field.currentData() or "", self.aoi_labels.isChecked())
        except Exception as err:
            self.append_log("Could not label the plots: {}".format(err))

    def _sync_run_plots(self):
        if not hasattr(self, "run_plots_label"):
            return
        path = getattr(self, "_plots_loaded_from", None)
        self.run_plots_label.setText(
            "Plot boundaries: {}".format(os.path.basename(path)) if path else "Plot boundaries (optional): none"
        )
        self.run_plots_label.setToolTip(path or "")
        self.run_plots_clear.setVisible(bool(path))

    def _clear_run_plots(self):
        self.aoi_path.clear()
        self._clear_plots("Choose the plot file: the plots appear on the map with their IDs so you can check them.")

    def _add_zone_rows(self, zones):
        """4.14.0: one crop-area row per zone PPE found, so each zone has its own threshold slider."""
        if any(row["geometry"] is not None and not row.get("zone") for row in self.crop_rows):
            return  # crop areas the user drew stay as they are
        if any(row.get("zone") for row in self.crop_rows):
            self._clear_crops()  # zones of an earlier run
            self._zones_gone()
        if len(zones) < 2 or not self.result.get("vote_path"):
            return
        from qgis.core import QgsCoordinateReferenceSystem, QgsGeometry

        self._clear_crops()
        crs = QgsCoordinateReferenceSystem()
        crs.createFromWkt(self._image_wkt())
        self._crop_crs = crs
        for z in zones:
            geometry = QgsGeometry.fromWkt(z.get("wkt", ""))
            if geometry is None or geometry.isEmpty():
                continue
            name = "{} ({} plots)".format(z["name"], z["plots"]) if z.get("plots") else z["name"]
            row = self._add_crop_row(name)
            row["geometry"] = geometry
            row["zone"] = True
            row["bare"] = bool(z.get("bare"))
            row["status"].setText("✓ zone")
            row["fresh"] = True  # its slider moves to PPE's suggestion for it once the zone is ready
        # 4.16.0: zones come from PPE, so no Redraw or remove; a swatch in the zone's map colour instead
        zone_rows = [row for row in self.crop_rows if row.get("zone")]
        for row, color in zip(zone_rows, zone_colors([bool(row.get("bare")) for row in zone_rows])):
            row["draw"].setVisible(False)
            row["remove"].setVisible(False)
            row["status"].setVisible(False)
            row["swatch"].setStyleSheet("background: {};".format(color.name()))
            row["swatch"].setToolTip("This zone's colour on the map")
            row["swatch"].setVisible(True)
        self.add_crop_button.setEnabled(True)
        self._place_crop_card()
        if hasattr(self, "review_bar"):
            self.review_bar.setCurrentIndex(1)
        self.crops_note.setText(
            "One slider per zone; the colour square matches the zone on the map. PPE groups plots or areas by how"
            " green they are; bare ground is a zone of its own."
        )
        if self._drawn_rows():
            self._show_crop_layer()
            self._request_zones()
            self.append_log(
                "Zones: {} areas, each with its own threshold slider on the Zones tab.".format(
                    len(self._drawn_rows())
                )
            )

    def _clear_plots(self, message):
        self._filling_plots = True
        self.aoi_layer.clear()
        self.aoi_layer.setVisible(False)
        self.aoi_layer_label.setVisible(False)
        self.aoi_id_field.clear()
        self.aoi_id_field.addItem("Automatic · feature ID", "")
        self._filling_plots = False
        self._plots_loaded_from = None
        self._sync_run_plots()
        try:
            remove_role("plots")
        except Exception:
            _LOG.debug("PPE: ignored error", exc_info=True)
        self.aoi_info.setText(message)

    def _load_plots(self, path, layer_name=None):
        """Read the plot file, fill the layer and ID lists, check it against the image and show it on the map."""
        try:
            _, _, info = open_plot_file(path, layer_name)
        except Exception as err:
            self._clear_plots("This plot file cannot be used: {}".format(err))
            return
        self._filling_plots = True
        previous_id = self.aoi_id_field.currentData() if layer_name else None
        self.aoi_layer.clear()
        for name in info["layers"]:
            self.aoi_layer.addItem(name, name)
        self.aoi_layer.setCurrentIndex(max(0, self.aoi_layer.findData(info["layer"])))
        several = len(info["layers"]) > 1
        self.aoi_layer.setVisible(several)
        self.aoi_layer_label.setVisible(several)
        self.aoi_id_field.clear()
        self.aoi_id_field.addItem("Automatic · feature ID", "")
        for name in info["fields"]:
            self.aoi_id_field.addItem(name, name)
        wanted = previous_id if previous_id in info["fields"] else guess_plot_id_field(info["fields"])
        self.aoi_id_field.setCurrentIndex(max(0, self.aoi_id_field.findData(wanted)))
        self._filling_plots = False
        self._plots_loaded_from = path
        self._sync_run_plots()
        lines = [
            "{} plots in layer '{}'. Coordinate system: {}.".format(
                info["features"], info["layer"], info["crs_name"] or "none"
            )
        ]
        if info["note"]:
            lines.append("Note: {}.".format(info["note"][0].upper() + info["note"][1:]))
        image = getattr(self, "_image_grid_path", None)
        if image:
            try:
                over, total, note = plots_over_image(path, image, info["layer"])
                if over == 0:
                    lines.append(
                        "None of the plots lie over the image. Check that the file belongs to this field and that its "
                        "coordinate system is right (for a Shapefile, the .prj file)."
                    )
                elif over < total:
                    lines.append(
                        "{} of {} plots lie over the image; the others will be listed with 0 pixels.".format(
                            over, total
                        )
                    )
                else:
                    lines.append("All {} plots lie over the image.".format(total))
                if note:
                    lines.append("Note: {}.".format(note[0].upper() + note[1:]))
            except Exception as err:
                self.append_log("Could not check the plots against the image: {}".format(err))
        layer = None
        try:
            layer = load_plot_layer(
                info["uri"], info["layer"], self.aoi_id_field.currentData() or "", self.aoi_labels.isChecked()
            )
        except Exception as err:
            self.append_log("Could not add the plots to the map: {}".format(err))
        lines.append(
            "Shown on the map as 'PPE · Plots' with their IDs: check them before exporting."
            if layer is not None
            else "QGIS could not draw this file, but the statistics can still be exported."
        )
        self.aoi_info.setText("\n".join(lines))

    # ---- Tab 6 Batch (4.2): many images, each reviewed with the normal slider ------------------
    GOAL_TABS = {
        "mask": ("image", "run", "review", "export", "plots", "batch"),
        "count": ("image", "run", "review", "count", "batch"),
        "training": ("image", "run", "review", "training", "batch"),
        "labels": ("image", "labels"),
    }

    def _apply_goal(self, goal):
        """Show the tabs of one goal, numbered in order. The first three steps are the same for every
        goal, and the goal's own step is always tab 4 (where Finalize leads)."""
        goal = goal if goal in self.GOAL_TABS else "mask"
        current = self.tabs.currentWidget()
        self.tabs.blockSignals(True)
        while self.tabs.count():
            self.tabs.removeTab(0)
        for number, key in enumerate(self.GOAL_TABS[goal], 1):
            widget, name, tip = self._pages[key]
            index = self.tabs.addTab(widget, "{} {}".format(number, name))
            self.tabs.setTabToolTip(index, tip)
        self.tabs.blockSignals(False)
        if current is not None and self.tabs.indexOf(current) >= 0:
            self.tabs.setCurrentWidget(current)
        elif current is not None:
            self.tabs.setCurrentIndex(3)  # was on the old goal's own step: go to this goal's
        self._goal = goal
        self._goal_texts(goal)
        if hasattr(self, "quick_run_button"):  # Create labels has its own one-click step
            self.quick_run_button.setVisible("run" in self.GOAL_TABS[goal])
        if hasattr(self, "count_now_button"):
            self.count_now_button.setVisible(goal == "count")
        index = self.goal.findData(goal)
        if index >= 0 and self.goal.currentIndex() != index:
            self.goal.blockSignals(True)
            self.goal.setCurrentIndex(index)
            self.goal.blockSignals(False)

    GUIDE_URL = "https://github.com/Leoanish/ppe-qgis#"
    HELP_ANCHORS = {
        "image": "3-tab-1-image-choose-the-image",
        "run": "4-tab-2-run-build-the-plant-vote",
        "review": "5-tab-3-review-choose-the-threshold",
        "export": "9-tab-4-export-plant-only-rasters",
        "plots": "10-tab-5-plots-canopy-and-statistics-per-plot",
        "batch": "11-tab-6-batch-many-images-at-once",
        "count": "12-goal-plant-counter-count-plants",
        "training": "13-goal-training-data-tiles-and-labels-for-a-model",
        "labels": "14-goal-create-labels-plant-and-soil-points-for-your-own-model",
    }

    def _quick_count(self):
        """Run → Finalize (suggested threshold) → Count; the plugin starts each step when the last one ends."""
        if not self.generate_button.isEnabled():
            return
        self.chain = ["apply", "count"]
        self._quick_run()
        if not getattr(self, "_busy", False):
            self.chain = []  # the run did not start (a message said why)

    def _quick_run(self):
        if not self.generate_button.isEnabled():
            return
        self.show_tab("run")
        self.generate_button.click()

    def _open_help(self):
        key = next((k for k, page in self._pages.items() if page[0] is self.tabs.currentWidget()), "image")
        QDesktopServices.openUrl(QUrl(self.GUIDE_URL + self.HELP_ANCHORS.get(key, "")))

    def show_tab(self, key):
        """Go to a page by name (when the goal shows it)."""
        widget = self._pages.get(key, (None,))[0]
        if widget is not None and self.tabs.indexOf(widget) >= 0:
            self.tabs.setCurrentWidget(widget)

    def tab_number(self, key):
        widget = self._pages.get(key, (None,))[0]
        index = self.tabs.indexOf(widget) if widget is not None else -1
        return index + 1 if index >= 0 else None

    # 4.16.1: tabs 1-3 are shared, but their titles and the Finalize button say what the goal is for
    GOAL_TEXTS = {
        "mask": (
            "Find the plants",
            "Review plant mask",
            "Move the slider to preview the mask on the map. Nothing is written until you finalize the mask.",
            "Finalize mask",
        ),
        "count": (
            "Find the plants to count",
            "Review the mask to count from",
            "Move the slider until every crop plant is in the mask. Plants are counted from the finalized mask on"
            " tab 4 (Count).",
            "Finalize mask, then count  →",
        ),
        "training": (
            "Find the plants for training",
            "Review the mask for training",
            "Move the slider to preview the mask on the map. Training tiles on tab 4 take their labels from it.",
            "Finalize mask, then make tiles  →",
        ),
    }

    def _goal_texts(self, goal):
        if not hasattr(self, "goal_steps"):
            return
        names = [self._pages[k][1] for k in self.GOAL_TABS.get(goal, ())]
        self.goal_steps.setText("Steps: " + "  →  ".join(names))
        texts = self.GOAL_TEXTS.get(goal)
        if texts is None:
            return
        for attr, text in zip(("run_title", "review_title", "review_hint", "apply_button"), texts):
            widget = getattr(self, attr, None)
            if widget is not None:
                widget.setText(text)

    def _goal_changed(self):
        old = getattr(self, "_goal", None)
        on_shared_step = self.tabs.currentIndex() < 3
        self._apply_goal(self.goal.currentData())
        if (
            old != self._goal
            and on_shared_step
            and self._goal != "labels"
            and (self.result or {}).get("mask_path")
            and self.tabs.count() > 3
        ):
            self.tabs.setCurrentIndex(3)  # the mask is finalized: go straight to the new goal's own step
        self.settings.setValue("ppe_qgis/goal", self._goal)
        self._refresh_goal_buttons()
        if old != self._goal:
            if old == "labels":
                self._label_edit_done()
            if old in getattr(self, "_areas", {}):
                self._area_end(old)
            if old == "count" and getattr(self, "_plant_tool", None) is not None:
                self._plant_edit_done()
            try:
                from .layer_utils import switch_goal_layers

                switch_goal_layers(old, self._goal)
            except Exception as err:
                self.append_log("Could not switch the layers to the new goal: {}".format(err))

    # ---- goal: plant counter -------------------------------------------------------------------
    def _count_tab(self):
        page, layout = self._page()
        title = QLabel("Count plants")
        title.setObjectName("sectionTitle")
        stage = QLabel(
            "🌱  Early season only: count while plants stand apart, before the leaves of neighbouring plants touch."
            " Plants that overlap merge into one patch and are counted as one, so later in the season counts are too"
            " low."
        )
        stage.setWordWrap(True)
        stage.setObjectName("stageWarning")
        hint = QLabel(
            "Press Count plants: each plant in the finalized mask gets one point on the map. "
            "PPE joins leaves of one plant, finds the crop rows and the plant spacing itself, splits patches of "
            "touching plants by that spacing, and marks plants between the rows as possible weeds (grey, not counted). "
            "Orange points are patches to check. Fix anything on the map with the tools below. "
            "The settings below suit most fields; open them only to change the smallest plant, the area or plots."
        )
        hint.setWordWrap(True)
        hint.setObjectName("ppeHint")
        layout.addWidget(title)
        layout.addWidget(stage)
        layout.addWidget(hint)
        body = QWidget()  # 4.17.0: the settings fold away; the defaults suit most early-season fields
        body.setObjectName("cardBody")
        card = self._collapsible("Settings (optional)", body)
        self.count_settings = card
        form = self._form(body)
        self.count_min = self._plain_spin(QDoubleSpinBox())
        self.count_min.setRange(0.01, 10000)
        self.count_min.setDecimals(2)
        self.count_min.setValue(1.0)
        self.count_min.setSuffix(" cm²")
        self.count_min.setToolTip(
            "Groups smaller than this are specks, not plants. Set it a little below your smallest seedling."
        )
        form.addRow("Smallest plant", self.count_min)
        self.count_join = self._plain_spin(QDoubleSpinBox())
        self.count_join.setRange(0, 20)
        self.count_join.setDecimals(1)
        self.count_join.setValue(1.0)
        self.count_join.setSuffix(" cm")
        self.count_join.setSpecialValueText("Off · every piece is a plant")
        self.count_join.setToolTip(
            "Leaves of one plant often show as separate pieces (the stem or petiole between them is thin). "
            "Pieces closer than this are one plant. Keep it smaller than the gap between neighbouring plants."
        )
        form.addRow("Join leaves closer than", self.count_join)
        self.count_find_rows = QCheckBox("Find crop rows: plants between rows are possible weeds")
        self.count_find_rows.setChecked(True)
        self.count_find_rows.setToolTip(
            "PPE finds the direction and spacing of the crop rows itself (15 to 150 cm apart, any crop), "
            "from the plant pixels, separately for each 4 m patch so shifted plots fit. Plants between the rows "
            "are marked as possible weeds (grey) and not counted; switch any back with Plant ↔ weed. "
            "Where rows are not clear (closed canopy, no rows), nothing is marked."
        )
        form.addRow("", self.count_find_rows)
        self.count_auto_split = QCheckBox("Split touching plants by the plant spacing")
        self.count_auto_split.setChecked(True)
        self.count_auto_split.setToolTip(
            "Needs crop rows. PPE measures the spacing between plants along the rows and splits each orange "
            "'check' patch into (its length along the row ÷ plant spacing) plants, shown in green with an orange "
            "ring ('split by PPE'). Check them: ✂ Split again or ⊕ Merge any that are wrong. Works best early in "
            "the season; it does nothing where no rows are found."
        )
        form.addRow("", self.count_auto_split)
        self.count_spacing = self._plain_spin(QDoubleSpinBox())
        self.count_spacing.setRange(0, 200)
        self.count_spacing.setDecimals(1)
        self.count_spacing.setValue(0)
        self.count_spacing.setSuffix(" cm")
        self.count_spacing.setSpecialValueText("Measure it from the plants")
        self.count_spacing.setToolTip(
            "Distance between plants along the row. Leave it at 'Measure' and PPE measures it (needs at least 20 gaps "
            "between plants); type your seeding distance if you know it or the image is small."
        )
        form.addRow("Plant spacing in the row", self.count_spacing)
        self.count_row_weeds = QCheckBox("Mark small plants crowding a crop plant in the row as weed?")
        self.count_row_weeds.setChecked(True)
        self.count_row_weeds.setToolTip(
            "Needs crop rows and the plant spacing. A plant closer than half the plant spacing to its neighbour in "
            "the row, and smaller than a typical plant and than that neighbour, is most likely a weed or a stray "
            "leaf: it becomes weed? (grey, not counted). Switch any that are crop back to plant."
        )
        form.addRow("", self.count_row_weeds)
        self.count_find_rows.toggled.connect(
            lambda on: (
                self.count_auto_split.setEnabled(on),
                self.count_row_weeds.setEnabled(on),
                self.count_spacing.setEnabled(on and self.count_auto_split.isChecked()),
            )
        )
        self.count_auto_split.toggled.connect(
            lambda on: self.count_spacing.setEnabled(on and self.count_find_rows.isChecked())
        )
        form.addRow(
            "Area",
            self._area_widget(
                "count",
                "Plants counted only inside ",
                "Whole image. Draw an area (or choose a field boundary) to count only there.",
            ),
        )
        self.count_plots = QLineEdit()
        self.count_plots.setPlaceholderText("Optional: plot polygons for counts per plot")
        form.addRow("Plot file", self._path_row(self.count_plots))
        self.count_plot_id = QLineEdit()
        self.count_plot_id.setPlaceholderText("Attribute with the plot ID (empty: feature ID)")
        form.addRow("Plot identifier", self.count_plot_id)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.count_button = QPushButton("Count plants")
        self.count_button.setProperty("primary", True)
        self.count_button.setEnabled(False)
        self.count_batch_button = QPushButton("Count all batch masks")
        self.count_batch_button.setProperty("secondary", True)
        self.count_batch_button.setEnabled(False)
        row.addWidget(self.count_button, 1)
        row.addWidget(self.count_batch_button, 1)
        layout.addLayout(row)
        self.count_progress = QProgressBar()
        self.count_progress.setRange(0, 100)
        self.count_progress.setValue(0)
        self.count_progress.setFormat("Ready")
        layout.addWidget(self.count_progress)
        self.count_status = QLabel("Finalize the mask on tab 3, then count.")
        layout.addWidget(self._note(self.count_status))
        fix, fix_body = self._card("Correct the count on the map")
        fb = QVBoxLayout(fix_body)
        fb.setContentsMargins(0, 0, 0, 0)
        fb.setSpacing(6)
        fix_hint = QLabel(
            "PPE's points are a fast first count. Check them on the map and fix what is wrong: each click is saved and"
            " the count updates. Counted: yellow (plant), orange (check: counted as ONE plant, but it may be several"
            " touching plants; use ✂ Split), green with an orange ring (split by PPE from the plant spacing: check"
            " them; ✂ Split again or ⊕ Merge), light green (split by you) and blue (added by you). Not counted: grey"
            " with a red ring (possible weeds between rows)."
        )
        fix_hint.setWordWrap(True)
        fix_hint.setObjectName("ppeHint")
        fb.addWidget(fix_hint)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.plant_add_button = QPushButton("＋ Add plant")
        self.plant_remove_button = QPushButton("－ Remove point")
        self.plant_switch_button = QPushButton("Plant ↔ weed")
        self.plant_split_button = QPushButton("✂ Split")
        self.plant_merge_button = QPushButton("⊕ Merge")
        self.plant_merge_button.setToolTip(
            "Click a point that was split (by PPE or by you): its group becomes one plant again. "
            "Or click two separate points to make them one plant."
        )
        self.plant_split_button.setToolTip(
            "Click a point that holds several touching plants (orange 'check' points usually do), "
            "type how many plants you see, and PPE puts one point on each."
        )
        self.plant_add_button.setToolTip("Click on the map where a plant was missed.")
        self.plant_remove_button.setToolTip("Click on a point that is not a plant (soil, a leaf counted twice).")
        self.plant_switch_button.setToolTip(
            "Click on a point to switch it between plant (counted) and weed (not counted)."
        )
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        for b, r in (
            (self.plant_add_button, row),
            (self.plant_remove_button, row),
            (self.plant_switch_button, row2),
            (self.plant_split_button, row2),
            (self.plant_merge_button, row2),
        ):
            b.setCheckable(True)
            b.setProperty("secondary", True)
            b.setEnabled(False)
            r.addWidget(b, 1)
        fb.addLayout(row)
        fb.addLayout(row2)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.plant_undo_button = QPushButton("Undo last")
        self.plant_undo_button.setProperty("secondary", True)
        self.plant_undo_button.setEnabled(False)
        self.plant_done_button = QPushButton("Done")
        self.plant_done_button.setProperty("secondary", True)
        self.plant_done_button.setEnabled(False)
        row.addWidget(self.plant_undo_button, 1)
        row.addWidget(self.plant_done_button, 1)
        fb.addLayout(row)
        self.plant_edit_status = QLabel("Count the plants first.")
        self.plant_edit_status.setObjectName("findingTitle")
        self.plant_edit_status.setWordWrap(True)
        fb.addWidget(self.plant_edit_status)
        # 4.9.0: a plant mask without the weeds, as the points are after your review
        self.crop_mask_button = QPushButton("Crop-only mask (no weeds)")
        self.crop_mask_button.setProperty("secondary", True)
        self.crop_mask_button.setEnabled(False)
        self.crop_mask_button.setToolTip(
            "Writes a copy of the plant mask without every plant piece whose points are all weed? "
            "(PPE's or switched by you) or that you removed. Pieces with a counted point stay whole."
        )
        fb.addWidget(self.crop_mask_button)
        self.crop_mask_status = QLabel(
            "Check the weed? points first (switch any that are crop with Plant ↔ weed, and crop points on "
            "weeds to weed). On PhenoBench, after such a check, weeds fell from 14.0 to 6.5 percent of the "
            "mask and crop IoU rose from 68.3 to 73.6; without the check it did not help (67.7)."
        )
        self.crop_mask_status.setWordWrap(True)
        self.crop_mask_status.setObjectName("ppeHint")
        fb.addWidget(self.crop_mask_status)
        self.crop_mask_button.clicked.connect(self._crop_only_mask)
        layout.addWidget(fix)
        layout.addWidget(card)
        self.plant_add_button.clicked.connect(lambda: self._plant_edit("add"))
        self.plant_remove_button.clicked.connect(lambda: self._plant_edit("remove"))
        self.plant_switch_button.clicked.connect(lambda: self._plant_edit("switch"))
        self.plant_split_button.clicked.connect(lambda: self._plant_edit("split"))
        self.plant_merge_button.clicked.connect(lambda: self._plant_edit("merge"))
        self.plant_undo_button.clicked.connect(self._plant_undo)
        self.plant_done_button.clicked.connect(self._plant_edit_done)
        out = QLabel(
            "Output, in the image's output folder: ppe_count/ppe_plants.gpkg (one point per plant: area, 'check' flag,"
            " on a row), ppe_count_summary.csv and, with plots, ppe_plot_counts.csv (plants and plants per m² per"
            " plot). A batch also writes ppe_batch_counts.csv."
        )
        out.setWordWrap(True)
        out.setObjectName("ppeHint")
        layout.addWidget(out)
        self.count_button.clicked.connect(lambda: self._emit_count(False))
        self.count_batch_button.clicked.connect(lambda: self._emit_count(True))
        layout.addStretch()
        return self._scroll_tab(page)

    # ---- correcting the count on the map ---------------------------------------------------------
    def _plant_edit(self, mode):
        from .plant_edit import PlantEditTool, plants_layer

        layer = plants_layer()
        if layer is None:
            self._plant_edit_buttons(None)
            self.plant_edit_status.setText("Count the plants first.")
            return
        canvas = self.iface.mapCanvas()
        old = getattr(self, "_plant_tool", None)
        if old is None:
            self._plant_prev_tool = canvas.mapTool()
        undo = old.undo if old is not None else []
        tool = PlantEditTool(canvas, layer, mode)
        tool.undo = undo
        tool.changed.connect(self._plant_changed)
        tool.done.connect(self._plant_edit_done)
        self._plant_tool = tool
        canvas.setMapTool(tool)
        canvas.setFocus()
        self._plant_edit_buttons(mode)
        self.plant_edit_status.setText(
            {
                "add": "Click on the map where a plant was missed.",
                "remove": "Click on a point to remove it.",
                "switch": "Click on a point to switch it between plant and weed.",
                "split": (
                    "Click a point of touching plants (orange 'check', or a split point: then only its part is split),"
                    " then type how many plants you see."
                ),
                "merge": (
                    "Click a point split by PPE or by you to make its group one plant again, or click two points to"
                    " merge them."
                ),
            }[mode]
            + " Esc or Done to stop."
        )

    def _plant_edit_buttons(self, mode):
        for b, m in (
            (self.plant_add_button, "add"),
            (self.plant_remove_button, "remove"),
            (self.plant_switch_button, "switch"),
            (self.plant_split_button, "split"),
            (self.plant_merge_button, "merge"),
        ):
            b.setChecked(mode == m)
        tool = getattr(self, "_plant_tool", None)
        self.plant_undo_button.setEnabled(tool is not None)
        self.plant_done_button.setEnabled(tool is not None)

    def _plant_undo(self):
        tool = getattr(self, "_plant_tool", None)
        if tool is None or not tool.undo_last():
            self.plant_edit_status.setText("Nothing to undo.")

    def _plant_edit_done(self):
        tool = getattr(self, "_plant_tool", None)
        self._plant_tool = None
        canvas = self.iface.mapCanvas()
        if tool is not None and canvas.mapTool() is tool:
            prev = getattr(self, "_plant_prev_tool", None)
            if prev is not None:
                canvas.setMapTool(prev)
            else:
                self.iface.actionPan().trigger()
        self._plant_edit_buttons(None)
        self._plant_changed("Corrections saved.")

    def _plant_changed(self, message):
        from .plant_edit import plants_layer
        from .plant_count import summarize_points

        layer = plants_layer()
        if layer is None:
            return
        try:
            r = summarize_points(layer.source().split("|")[0])
        except Exception as exc:
            self.plant_edit_status.setText("Could not update the totals: {}".format(exc))
            return
        self.plant_edit_status.setText("{}  {}".format(message, self._count_line(r)))

    @staticmethod
    def _count_line(r):
        """What is counted and what is not, in one line."""
        parts = ["{} plant".format(r.get("plain_plants", r["plants"]))]
        if r.get("flagged_big"):
            parts.append("{} check (each as 1)".format(r["flagged_big"]))
        if r.get("split_by_ppe"):
            parts.append("{} split by PPE".format(r["split_by_ppe"]))
        if r.get("split_by_user"):
            parts.append("{} split by you".format(r["split_by_user"]))
        if r.get("added_by_user"):
            parts.append("{} added by you".format(r["added_by_user"]))
        return "Counted: {} plants = {}{}. Not counted: {} possible weeds{}.".format(
            r["plants"],
            " + ".join(parts),
            " · {:.2f} per m²".format(r["plants_per_m2"]) if r.get("plants_per_m2") else "",
            r.get("weeds_not_counted", 0),
            " ({} of them inside the rows)".format(r["weeds_in_row"]) if r.get("weeds_in_row") else "",
        )

    def _crop_only_mask(self):
        from .plant_edit import plants_layer
        from .plant_count import crop_only_mask
        from .layer_utils import show_crop_only_mask, remove_crop_only_mask

        layer = plants_layer()
        if layer is None:
            self.crop_mask_status.setText("Count the plants first.")
            return
        if getattr(self, "_plant_tool", None) is not None:
            self._plant_edit_done()
        remove_crop_only_mask()
        try:
            r = crop_only_mask(layer.source().split("|")[0])
        except Exception as exc:
            self.crop_mask_status.setText("Could not make the crop-only mask: {}".format(exc))
            return
        show_crop_only_mask(r["mask_path"])
        self.crop_mask_status.setText(
            "✔ {}. Saved as {}. Fix more points and press the button again to update it.".format(
                r["note"], os.path.basename(r["mask_path"])
            )
        )

    def plants_shown(self):
        """The plant points are on the map: correcting is possible."""
        for b in (
            self.plant_add_button,
            self.plant_remove_button,
            self.plant_switch_button,
            self.plant_split_button,
            self.plant_merge_button,
            self.crop_mask_button,
        ):
            b.setEnabled(True)
        self.plant_edit_status.setText("Check the points on the map; correct any with the buttons above.")

    def _count_settings(self):
        return dict(
            {
                "action": "count",
                "min_plant_cm2": self.count_min.value(),
                "join_cm": self.count_join.value(),
                "find_rows": self.count_find_rows.isChecked(),
                "auto_split": self.count_auto_split.isChecked(),
                "plant_spacing_cm": self.count_spacing.value() or None,
                "row_weeds": self.count_row_weeds.isChecked(),
                "aoi_path": self.count_plots.text().strip(),
                "aoi_id_field": self.count_plot_id.text().strip(),
            },
            **(self._area_config("count") or {})
        )

    def _emit_count(self, batch):
        cfg = self._count_settings()
        if self._area_config("count") is None:
            QMessageBox.warning(self, "PPE count", "The area file does not exist.")
            return
        if cfg["aoi_path"] and not os.path.isfile(cfg["aoi_path"]):
            QMessageBox.warning(self, "PPE count", "The plot file does not exist.")
            return
        if batch:
            items = []
            for n, p in getattr(self, "_batch_masks", None) or []:
                vote = ""
                try:
                    entry = self._batch_entry(n) or {}
                    with open(entry.get("result_path", ""), encoding="utf-8") as f:
                        vote = json.load(f).get("vote_path", "")
                except Exception:
                    _LOG.debug("PPE: ignored error", exc_info=True)
                items.append({"name": n, "mask_path": p, "vote_path": vote})
            if not items:
                QMessageBox.warning(self, "PPE count", "Write the batch masks first (Batch tab).")
                return
            cfg.update(
                count_items=items,
                output_dir=(self.batch or {}).get("manifest", {}).get("output_dir")
                or os.path.dirname(os.path.dirname(items[0]["mask_path"])),
            )
        else:
            mask = (self.result or {}).get("mask_path", "")
            if not os.path.isfile(mask):
                QMessageBox.warning(self, "PPE count", "Finalize the mask on tab 3 first.")
                return
            cfg.update(
                mask_path=mask,
                vote_path=(self.result or {}).get("vote_path", ""),
                output_dir=os.path.join(os.path.dirname(mask), "ppe_count"),
            )
        self.count_requested.emit(cfg)

    def set_counted(self, result):
        self.count_progress.setValue(100)
        self.count_progress.setFormat("Complete")
        if result.get("batch_counts_csv"):
            text = "{} plants in {} images.\n{}".format(result["plants"], result["images"], result["batch_counts_csv"])
            self.count_status.setTextFormat(Qt.TextFormat.PlainText)
            self.count_status.setText(text + "\n" + result.get("note", ""))
            return
        self.count_status.setTextFormat(Qt.TextFormat.RichText)
        self.count_status.setText(self.count_summary_html(result))

    @staticmethod
    def count_summary_html(r):
        """4.12.1: the count in short sections with bullets: counted, not counted, check first, how PPE
        measured, files. Every number is the count's own."""
        from html import escape as esc

        def n(v):
            return "{:,}".format(int(v or 0))

        def ul(items):
            items = [i for i in items if i]
            return (
                "<ul style='margin-top:2px; margin-bottom:6px; -qt-list-indent:1;'>"
                + "".join("<li>{}</li>".format(i) for i in items)
                + "</ul>"
                if items
                else ""
            )

        auto = r.get("auto_split") or {}
        rw = r.get("row_weeds") or {}
        rows = r.get("rows") or {}
        weeds = int(r.get("weeds_not_counted") or 0)
        in_row = int(r.get("weeds_in_row") or 0)
        head = "<p style='margin-bottom:4px;'><b style='font-size:14px;'>{} plants counted</b>{}</p>".format(
            n(r.get("plants")), " · {:.2f} per m²".format(r["plants_per_m2"]) if r.get("plants_per_m2") else ""
        )
        counted = ul(
            [
                "{} single plants".format(n(r.get("plain_plants", r.get("plants")))),
                (
                    "{} from {} touching patches split by PPE".format(n(r["split_by_ppe"]), n(auto.get("groups_split")))
                    if r.get("split_by_ppe")
                    else ""
                ),
                (
                    "{} orange <i>check</i> points, one plant each (may be several touching plants: ✂ Split)".format(
                        n(r["flagged_big"])
                    )
                    if r.get("flagged_big")
                    else ""
                ),
                "{} split by you".format(n(r["split_by_user"])) if r.get("split_by_user") else "",
                "{} added by you".format(n(r["added_by_user"])) if r.get("added_by_user") else "",
            ]
        )
        not_counted = ul(
            [
                (
                    "{} possible weeds: {} between the rows, {} inside the rows (switch any crop back to plant)".format(
                        n(weeds), n(weeds - in_row), n(in_row)
                    )
                    if weeds
                    else ""
                ),
                (
                    "{} spots with no sure plant pixel (soil let in by the threshold)".format(n(r["no_core_left_out"]))
                    if r.get("no_core_left_out")
                    else ""
                ),
            ]
        )
        patches = sorted(auto.get("patches") or [], key=lambda p: -float(p.get("plants") or 0))
        long_ones = [p for p in patches if int(p.get("plants") or 0) >= 6]
        check = ul(
            [
                (
                    "{} long patch{} split into 6 or more plants: {}{}. "
                    "Long strips can be weeds or canopy that has closed; "
                    "check them on the map".format(
                        len(long_ones),
                        "" if len(long_ones) == 1 else "es",
                        ", ".join("{:.0f} cm → {}".format(float(p["length_cm"]), p["plants"]) for p in long_ones[:5]),
                        ", …" if len(long_ones) > 5 else "",
                    )
                    if long_ones
                    else ""
                ),
                (
                    "the other split patches: '2/3' next to a point means part 2 of a patch split into 3"
                    if patches
                    else ""
                ),
            ]
        )
        sp = auto.get("plant_spacing_cm")
        how = ul(
            [
                (
                    "crop rows {:.0f} cm apart".format(rows.get("spacing_cm", 0))
                    if rows.get("rows")
                    else ("no clear crop rows, so nothing was marked as weed" if rows else "")
                ),
                (
                    "plant spacing in the row {:.1f} cm ({})".format(sp, esc(str(auto.get("spacing_from", ""))))
                    if sp
                    else ""
                ),
                (
                    "patches longer than {:.1f} cm (1.5 × spacing) are split, one plant per {:.1f} cm".format(
                        float(r.get("split_longer_than_cm") or auto.get("split_longer_than_cm") or 1.5 * sp), sp
                    )
                    if sp
                    else ""
                ),
                (
                    "weeds inside the rows: closer than {:.1f} cm to a plant and smaller than a typical plant "
                    "({:.0f} cm²)".format(rw["close_cm"], rw["typical_cm2"])
                    if rw.get("flagged") is not None and rw.get("close_cm")
                    else ""
                ),
            ]
        )
        files = ul(
            [
                "points: {}".format(esc(r.get("points_path", ""))),
                "per plot: {}".format(esc(r["plot_counts_path"])) if r.get("plot_counts_path") else "",
            ]
        )
        parts = [head, "<b>Counted</b>" + counted]
        if not_counted:
            parts.append("<b>Not counted</b>" + not_counted)
        if check:
            parts.append("<b>⚠ Check first</b>" + check)
        if how:
            parts.append("<b>How PPE measured</b>" + how)
        parts.append("<b>Files</b>" + files)
        parts.append(
            "<span style='color:#5b6b63;'>Early season only: plants whose leaves already overlap are counted as "
            "one.</span>"
        )
        return "".join(parts)

    # ---- goal: training data ---------------------------------------------------------------
    def _training_tab(self):
        page, layout = self._page()
        title = QLabel("Training data for a model")
        title.setObjectName("sectionTitle")
        hint = QLabel(
            "Cuts the image and PPE's sure labels into tiles to train a fast plant/soil model, with no hand labelling. "
            "Plant = every PPE vote says plant; soil = no vote says plant, or too dark to tell; the rest is 'unsure' "
            "and the model skips it. The labels do not depend on the slider."
        )
        hint.setWordWrap(True)
        hint.setObjectName("ppeHint")
        layout.addWidget(title)
        layout.addWidget(hint)
        card, body = self._card("Settings")
        form = self._form(body)
        self.train_tile = QComboBox()
        for t in (256, 512):
            self.train_tile.addItem("{} × {} pixels".format(t, t), t)
        self.train_tile.setToolTip("256 trains fastest and was as accurate as 512 on PhenoBench.")
        form.addRow("Tile size", self.train_tile)
        self.train_folder = QLineEdit()
        self.train_folder.setPlaceholderText("Empty: ppe_training_data in the output folder")
        form.addRow("Folder", self._path_row(self.train_folder, directory=True))
        layout.addWidget(card)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.train_button = QPushButton("From this image")
        self.train_button.setProperty("primary", True)
        self.train_button.setEnabled(False)
        self.train_batch_button = QPushButton("From all batch images")
        self.train_batch_button.setProperty("secondary", True)
        self.train_batch_button.setEnabled(False)
        row.addWidget(self.train_button, 1)
        row.addWidget(self.train_batch_button, 1)
        layout.addLayout(row)
        self.train_progress = QProgressBar()
        self.train_progress.setRange(0, 100)
        self.train_progress.setValue(0)
        self.train_progress.setFormat("Ready")
        layout.addWidget(self.train_progress)
        self.train_status = QLabel("Run PPE on tab 2 first (or a batch).")
        layout.addWidget(self._note(self.train_status))
        tools = os.path.join(os.path.dirname(__file__), "tools")
        how, how_body = self._card("Train and keep the model up to date")
        hb = QVBoxLayout(how_body)
        hb.setContentsMargins(0, 0, 0, 0)
        hb.setSpacing(6)
        steps = QLabel(
            "Outside QGIS, with Python and PyTorch (pip install torch), using ppe_train.py from the plugin's tools"
            " folder:\n• train:  python ppe_train.py train <folder>   (about 2 minutes on a laptop CPU, faster on a GPU"
            " or Apple chip)\n• use:  python ppe_train.py predict model.pt <image.tif>\n• each new flight: run PPE,"
            " then  python ppe_train.py check model.pt <image.tif> <PPE run folder>\n• if check says it drifted: make"
            " training data from the new flight here, then\n   python ppe_train.py update model.pt <new folder> <old"
            " folder>   (new + old: it keeps what it knew)"
        )
        steps.setWordWrap(True)
        steps.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        steps.setObjectName("ppeHint")
        hb.addWidget(steps)
        open_tools = QPushButton("Open the tools folder")
        open_tools.setProperty("secondary", True)
        open_tools.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(tools)))
        hb.addWidget(open_tools)
        layout.addWidget(how)
        self.train_button.clicked.connect(lambda: self._emit_training(False))
        self.train_batch_button.clicked.connect(lambda: self._emit_training(True))
        layout.addStretch()
        return self._scroll_tab(page)

    def _emit_training(self, batch):
        base = self.output_path.text().strip()
        out = self.train_folder.text().strip() or os.path.join(base, "ppe_training_data")
        cfg = {"action": "training", "output_dir": out, "tile": self.train_tile.currentData()}
        if batch:
            m = (self.batch or {}).get("manifest") or {}
            path = m.get("manifest_path") or os.path.join(m.get("output_dir", ""), "ppe_batch.json")
            if not os.path.isfile(path):
                QMessageBox.warning(self, "PPE training data", "Run a batch first (Batch tab).")
                return
            cfg["batch_manifest"] = path
        else:
            r = self.result or {}
            if not os.path.isfile(r.get("vote_path", "")):
                QMessageBox.warning(self, "PPE training data", "Run PPE on tab 2 first.")
                return
            src = self.build_config("run")
            source = {
                k: src[k]
                for k in (
                    "source_mode",
                    "stacked_path",
                    "folder_path",
                    "folder_bands",
                    "bands",
                    "ortho_type",
                    "rgb_order",
                    "hsi_min_wavelength",
                    "hsi_max_wavelength",
                    "hsi_interval",
                    "hsi_grid_confirmed",
                )
                if k in src
            }
            name = os.path.splitext(
                os.path.basename((src.get("stacked_path") or src.get("folder_path") or "image").rstrip("/\\"))
            )[0]
            cfg["items"] = [
                {
                    "name": name,
                    "source": source,
                    "vote_path": r["vote_path"],
                    "findings_path": r.get("findings_path", ""),
                }
            ]
        if os.path.isfile(os.path.join(out, "manifest.json")):
            if (
                QMessageBox.question(
                    self,
                    "PPE training data",
                    "The folder already holds training data. Add to it (tiles with the same names are replaced)?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
        self.training_requested.emit(cfg)

    def set_training_done(self, result):
        self.train_progress.setValue(100)
        self.train_progress.setFormat("Complete")
        shares = result.get("pixel_shares") or {}
        self.train_status.setText(
            "{} tiles ({} train, {} validation) · plant {:.0f} %, soil {:.0f} %, unsure {:.0f} %\n{}".format(
                len(result.get("tiles", [])),
                result.get("train", 0),
                result.get("val", 0),
                100 * shares.get("plant", 0),
                100 * shares.get("soil", 0),
                100 * shares.get("unsure", 0),
                result.get("output_dir", ""),
            )
        )

    # ---- goal: create labels (4.6) -----------------------------------------------------------
    def _labels_tab(self):
        page, layout = self._page()
        title = QLabel("Create labels")
        title.setObjectName("sectionTitle")
        hint = QLabel(
            "Plant and soil label points for your own machine-learning model. Choose the image on tab 1, then Create"
            " labels: PPE runs, keeps its suggested threshold and places the points, all in one go. Only clear pixels"
            " can become a point (sure plant or sure soil, nothing unusual found there, not on an edge), spread over"
            " every band, NDVI and the whole field by conditioned Latin hypercube sampling."
        )
        hint.setWordWrap(True)
        hint.setObjectName("ppeHint")
        layout.addWidget(title)
        layout.addWidget(hint)
        card, body = self._card("1  Points")
        form = self._form(body)
        self.label_count = self._plain_spin(QSpinBox())
        self.label_count.setRange(10, 100000)
        self.label_count.setSingleStep(100)
        self.label_count.setValue(500)
        self.label_count.setToolTip("How many label points in total (plant + soil).")
        form.addRow("Number of points", self.label_count)
        self.label_share = self._plain_spin(QSpinBox())
        self.label_share.setRange(5, 95)
        self.label_share.setValue(50)
        self.label_share.setSuffix(" % plant")
        self.label_share.setToolTip(
            "Share of plant points; the rest are soil. 50 % gives the model both classes equally."
        )
        form.addRow("Plant / soil", self.label_share)
        self.label_weeds = QCheckBox("Label weeds as a third class (2)")
        self.label_weeds.setChecked(True)
        self.label_weeds.setToolTip(
            "Weeds PPE found (What PPE found, between and inside the rows) are never plant labels. Ticked, they get"
            " weed points of their own (about a tenth of the points, on top), so a model can learn crop, weed and soil."
            " Untick for a plant / soil model: weeds then get no label at all."
        )
        form.addRow("Weeds", self.label_weeds)
        self.label_use_result = QCheckBox("Use the finalized mask on the map (with your weed review)")
        self.label_use_result.setToolTip(
            "Ticked: the points come from the mask you finalized in the Plant mask goal, with the weeds you "
            "reviewed in What PPE found, instead of a new PPE run at the suggested threshold."
        )
        self.label_use_result.setEnabled(False)
        form.addRow("PPE result", self.label_use_result)
        form.addRow(
            "Area",
            self._area_widget(
                "labels",
                "Points and buffers only inside ",
                "Whole image. Draw an area to leave out field edges, headlands or weedy corners.",
            ),
        )
        buf = QWidget()
        bl = QVBoxLayout(buf)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.label_radius = QSlider(Qt.Orientation.Horizontal)
        self.label_radius.setRange(0, 100)
        self.label_radius.setSingleStep(1)
        self.label_radius.setPageStep(2)
        self.label_radius.setValue(0)
        self.label_radius.setToolTip(
            "Buffer radius, 0 to 50 cm in 0.5 cm steps (arrow keys for single steps). "
            "Each point grows into a disc cut to the clear pixels of its own class, so a buffer "
            "stops at the edge of a leaf (or of the soil) and never takes in the other class."
        )
        self.label_radius_text = QLabel("0.0 cm · points only")
        self.label_radius_text.setMinimumWidth(120)
        row.addWidget(self.label_radius, 1)
        row.addWidget(self.label_radius_text)
        bl.addLayout(row)
        buf_hint = QLabel("Grows each point into its own class only: it stops at the edge of a leaf or of the soil.")
        buf_hint.setWordWrap(True)
        buf_hint.setObjectName("ppeHint")
        bl.addWidget(buf_hint)
        form.addRow("Buffer", buf)
        self.label_buffer_mode = QComboBox()
        self.label_buffer_mode.addItem("Sure pixels only (most accurate)", "sure")
        self.label_buffer_mode.addItem("All pixels of its class (fuller)", "class")
        self.label_buffer_mode.setToolTip(
            "Which pixels a buffer may take in. Both grow out from the point and stop at the other class.\nSure pixels"
            " only: where every PPE vote agrees and nothing unusual was found. Gaps stay where PPE is unsure.\nAll"
            " pixels of its class: every pixel PPE's mask puts in that class (1 pixel away from the other class)."
            " Fuller, less exact.\nAgainst hand-checked points, sure pixels were right 88-98 % of the time, all pixels"
            " 77-94 %; the difference is largest on blurry images."
        )
        form.addRow("Buffer takes in", self.label_buffer_mode)
        self.label_cap = self._plain_spin(QSpinBox())
        self.label_cap.setRange(0, 1000000)
        self.label_cap.setSingleStep(50)
        self.label_cap.setValue(0)
        self.label_cap.setSpecialValueText("No limit")
        self.label_cap.setToolTip(
            "At most this many pixels per point (the nearest ones), so one big leaf cannot dominate."
        )
        form.addRow("Pixels per point", self.label_cap)
        self.label_preview = QLabel("")
        self.label_preview.setObjectName("findingTitle")
        self.label_preview.setWordWrap(True)
        form.addRow("", self.label_preview)
        layout.addWidget(card)
        self.label_create_button = QPushButton("Create labels")
        self.label_create_button.setProperty("primary", True)
        layout.addWidget(self.label_create_button)
        self.label_progress = QProgressBar()
        self.label_progress.setRange(0, 100)
        self.label_progress.setValue(0)
        self.label_progress.setFormat("Ready")
        layout.addWidget(self.label_progress)
        self.label_status = QLabel("Choose the image on tab 1, then Create labels.")
        layout.addWidget(self._note(self.label_status))
        fix, fix_body = self._card("2  Check the points on the map")
        fb = QVBoxLayout(fix_body)
        fb.setContentsMargins(0, 0, 0, 0)
        fb.setSpacing(6)
        fix_hint = QLabel(
            "Green = plant, orange = soil, violet = weed. Zoom in and fix any point that is wrong; each click is saved."
            " A point you switch keeps only its own pixel (no buffer), because PPE's mask disagrees with you there."
        )
        fix_hint.setWordWrap(True)
        fix_hint.setObjectName("ppeHint")
        fb.addWidget(fix_hint)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.label_switch_button = QPushButton("Plant ↔ soil")
        self.label_remove_button = QPushButton("－ Remove")
        self.label_add_plant_button = QPushButton("＋ Plant")
        self.label_add_soil_button = QPushButton("＋ Soil")
        self.label_weed_button = QPushButton("Weed ↔ plant")
        self.label_add_weed_button = QPushButton("＋ Weed")
        self.label_weed_button.setToolTip(
            "Click on a point to switch it between weed and plant (a soil point becomes weed). PPE's weeds are a "
            "guess: a weed point on a crop plant switches the whole plant to crop, with its buffer and every "
            "other point on it."
        )
        self.label_add_weed_button.setToolTip("Click on the map to add a weed point.")
        self.label_switch_button.setToolTip("Click on a point to switch it between plant and soil.")
        self.label_remove_button.setToolTip("Click on a point to remove it.")
        self.label_add_plant_button.setToolTip("Click on the map to add a plant point.")
        self.label_add_soil_button.setToolTip("Click on the map to add a soil point.")
        self._label_edit_buttons = (
            (self.label_switch_button, "switch"),
            (self.label_remove_button, "remove"),
            (self.label_add_plant_button, "add_plant"),
            (self.label_add_soil_button, "add_soil"),
            (self.label_weed_button, "weed"),
            (self.label_add_weed_button, "add_weed"),
        )
        row_w = QHBoxLayout()
        row_w.setSpacing(6)
        for b, m in self._label_edit_buttons:
            b.setCheckable(True)
            b.setProperty("secondary", True)
            b.setEnabled(False)
            (row_w if m in ("weed", "add_weed") else row).addWidget(b, 1)
        fb.addLayout(row)
        fb.addLayout(row_w)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.label_undo_button = QPushButton("Undo last")
        self.label_undo_button.setProperty("secondary", True)
        self.label_undo_button.setEnabled(False)
        self.label_done_button = QPushButton("Done")
        self.label_done_button.setProperty("secondary", True)
        self.label_done_button.setEnabled(False)
        row.addWidget(self.label_undo_button, 1)
        row.addWidget(self.label_done_button, 1)
        fb.addLayout(row)
        self.label_edit_status = QLabel("Create the points first.")
        self.label_edit_status.setObjectName("findingTitle")
        self.label_edit_status.setWordWrap(True)
        fb.addWidget(self.label_edit_status)
        layout.addWidget(fix)
        exp, exp_body = self._card("3  Export")
        eb = QVBoxLayout(exp_body)
        eb.setContentsMargins(0, 0, 0, 0)
        eb.setSpacing(6)
        self.label_export_folder = QLineEdit()
        self.label_export_folder.setPlaceholderText("Choose a folder (asked when you export)")
        eb.addWidget(self._path_row(self.label_export_folder, directory=True))
        self.label_write_button = QPushButton("Export labels")
        self.label_write_button.setProperty("primary", True)
        self.label_write_button.setEnabled(False)
        self.label_write_button.setToolTip(
            "Writes the checked points with the buffer of step 1 to the folder: points, buffers, label raster and pixel"
            " table."
        )
        eb.addWidget(self.label_write_button)
        self.label_write_status = QLabel("")
        self.label_write_status.setWordWrap(True)
        self.label_write_status.setObjectName("ppeHint")
        eb.addWidget(self.label_write_status)
        out = QLabel(
            "Exported: ppe_labels.gpkg (points: label, PPE's label, status, band values), ppe_label_buffers.gpkg (one"
            " polygon per point), ppe_label_raster.tif (1 plant, 0 soil, 2 weed, 255 no label, aligned with the image),"
            " ppe_label_pixels.csv (every labelled pixel with its band values and NDVI, ready for a model) and the"
            " area, when one was used. Pixels of one buffer are alike: test a model on whole points (column point_id),"
            " not on single pixels."
        )
        out.setWordWrap(True)
        out.setObjectName("ppeHint")
        eb.addWidget(out)
        layout.addWidget(exp)
        self.label_create_button.clicked.connect(self._emit_labels_create)
        self.label_write_button.clicked.connect(self._emit_labels_write)
        self.label_radius.valueChanged.connect(self._label_preview_update)
        self.label_cap.valueChanged.connect(self._label_preview_update)
        # 4.6.8: the buffers follow the slider on the map at once (only the colours of a prepared raster change);
        # after the points are checked, the raster is rebuilt in the background a moment later.
        self._buffer_timer = QTimer(self)
        self._buffer_timer.setSingleShot(True)
        self._buffer_timer.setInterval(800)
        self._buffer_timer.timeout.connect(self._emit_buffers)
        self.label_radius.valueChanged.connect(lambda *_: self._restyle_buffers())
        self.label_buffer_mode.currentIndexChanged.connect(self._label_preview_update)
        self.label_buffer_mode.currentIndexChanged.connect(lambda *_: self.show_buffers())
        for b, mode in self._label_edit_buttons:
            b.clicked.connect(lambda _=False, m=mode: self._label_edit(m))
        self.label_undo_button.clicked.connect(self._label_undo)
        self.label_done_button.clicked.connect(self._label_edit_done)
        layout.addStretch()
        return self._scroll_tab(page)

    def _label_dir(self):
        """Labels of this image: <output folder>/<image>/ppe_labels, so images never share labels."""
        return os.path.join(self.output_path.text().strip(), self.image_name() or "image", "ppe_labels")

    def _emit_labels_create(self):
        config = self.build_config("run")
        error = self.validate_config(config)
        if error:
            QMessageBox.warning(self, "PPE input", error)
            return
        self._save_settings()
        out = self._label_dir()
        if os.path.isfile(os.path.join(out, "ppe_labels.gpkg")):
            if (
                QMessageBox.question(
                    self,
                    "PPE labels",
                    "Labels were already created for this image ({}), maybe with your checks. Replace them with new"
                    " points?".format(self.image_name()),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
        self._label_edit_done()
        area = self._area_config("labels")
        if area is None:
            QMessageBox.warning(self, "PPE labels", "The area file does not exist.")
            return
        self._label_info = None
        self.label_write_status.setText("")
        self.label_preview.setText("")
        use = {}
        if self.label_use_result.isChecked() and (self.result or {}).get("mask_path"):
            r = self.result or {}
            use = {
                "use_result": True,
                "mask_path": r["mask_path"],
                "vote_path": r["vote_path"],
                "findings_path": r.get("findings_path", ""),
                "threshold": r.get("threshold"),
                "weeds": r.get("weeds") if isinstance(r.get("weeds"), dict) else None,
            }
        self.labels_requested.emit(
            {
                "action": "labels_create",
                "labels_dir": out,
                "n_points": self.label_count.value(),
                "plant_share": self.label_share.value() / 100.0,
                "label_weeds": self.label_weeds.isChecked(),
                **area,
                **use,
            }
        )

    def _update_label_source(self):
        """'Use the finalized mask on the map' is possible once a mask of this image is finalized."""
        if not hasattr(self, "label_use_result"):
            return
        r = self.result or {}
        ok = all(r.get(k) and os.path.isfile(r[k]) for k in ("mask_path", "vote_path"))
        self.label_use_result.setEnabled(False)  # 4.11.2: a finalized mask is always used (no second threshold)
        self.label_use_result.setChecked(ok)
        self.label_use_result.setText(
            "Uses the finalized mask ({}, threshold {:.2f}, with your weed review)".format(
                os.path.basename(r["mask_path"]), float(r.get("applied_threshold") or r.get("threshold") or 0)
            )
            if ok
            else "No finalized mask yet: PPE runs at its suggested threshold (or finalize one in the Plant mask goal)"
        )

    # ---- an area drawn on the map or a polygon file (labels 4.6, plant counter 4.6.4) --------------
    AREA_ROLES = {"labels": ("label_area", "PPE · Label area"), "count": ("count_area", "PPE · Count area")}

    def _area_widget(self, key, inside_text, whole_text):
        area = QWidget()
        ar = QVBoxLayout(area)
        ar.setContentsMargins(0, 0, 0, 0)
        ar.setSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(6)
        draw = QPushButton("✎ Draw area")
        draw.setProperty("secondary", True)
        draw.setToolTip(
            "Click the corners of an area on the map, right-click to finish. Draw several to add them together."
        )
        clear = QPushButton("Clear")
        clear.setProperty("secondary", True)
        row.addWidget(draw, 1)
        row.addWidget(clear)
        ar.addLayout(row)
        f = QLineEdit()
        f.setPlaceholderText("or a polygon file (field boundary, plots…)")
        ar.addWidget(self._path_row(f))
        status = QLabel(whole_text)
        status.setObjectName("ppeHint")
        status.setWordWrap(True)
        ar.addWidget(status)
        if not hasattr(self, "_areas"):
            self._areas = {}
        self._areas[key] = {
            "geoms": [],
            "crs": None,
            "tool": None,
            "prev": None,
            "draw": draw,
            "file": f,
            "status": status,
            "inside": inside_text,
            "whole": whole_text,
        }
        draw.clicked.connect(lambda: self._area_draw(key))
        clear.clicked.connect(lambda: self._area_clear(key))
        f.textChanged.connect(lambda *_: self._area_text(key))
        return area

    def _area_draw(self, key):
        if self._busy:
            self._busy_warning()
            return
        a = self._areas[key]
        if a["tool"] is not None:
            return
        if key == "labels":
            self._label_edit_done()
        elif getattr(self, "_plant_tool", None) is not None:
            self._plant_edit_done()
        canvas = self.iface.mapCanvas()
        a["prev"] = canvas.mapTool()
        tool = PolygonDrawTool(canvas)
        tool.finished.connect(lambda g: self._area_drawn(key, g))
        tool.cancelled.connect(lambda: self._area_end(key))
        a["tool"] = tool
        canvas.setMapTool(tool)
        canvas.setFocus()
        a["draw"].setText("● Drawing…")
        a["status"].setText(
            "● Drawing: click the corners on the map; right-click (or double-click) to finish, Esc to cancel, Backspace"
            " undoes a corner."
        )
        self._set_state(a["status"], "drawing")

    def _area_drawn(self, key, geometry):
        a = self._areas[key]
        copy, crs = to_crs(geometry, self.iface.mapCanvas().mapSettings().destinationCrs(), self._image_wkt())
        a["geoms"].append(copy)
        a["crs"] = crs
        self._area_end(key)
        self._area_show(key)
        try:
            what = {"labels": "label points and buffers", "count": "plants counted"}.get(key, "results")
            self.iface.messageBar().pushMessage(
                "Plant Pixel Extractor",
                "✓ Area drawn (red outline). Only {} inside it.".format(what),
                Qgis.MessageLevel.Success,
                5,
            )
        except Exception:
            _LOG.debug("PPE: ignored error", exc_info=True)

    @staticmethod
    def _set_state(label, state):
        """'drawn' (green, bold), 'drawing' (amber, bold) or '' (hint): the same look for every area in PPE."""
        label.setProperty("areaState", state)
        label.style().unpolish(label)
        label.style().polish(label)

    def _area_end(self, key):
        a = self._areas.get(key)
        if a is None:
            return
        tool = a["tool"]
        a["tool"] = None
        canvas = self.iface.mapCanvas() if self.iface is not None else None
        if (
            tool is not None
            and canvas is not None
            and canvas.mapTool() is tool
            and not getattr(tool, "switched_away", False)
        ):
            if a["prev"] is not None:
                canvas.setMapTool(a["prev"])
            else:
                self.iface.actionPan().trigger()
        self._area_text(key)

    def _area_clear(self, key):
        a = self._areas[key]
        a["geoms"] = []
        a["file"].clear()
        self._area_show(key)
        self._area_text(key)

    def _area_show(self, key):
        try:
            from .layer_utils import show_area_layer

            role, name = self.AREA_ROLES[key]
            a = self._areas[key]
            show_area_layer(a["geoms"], a["crs"], role, name)
        except Exception as err:
            self.append_log("Could not show the area: {}".format(err))

    def _area_text(self, key):
        a = self._areas[key]
        n = len(a["geoms"])
        f = a["file"].text().strip()
        parts = (["{} drawn area{}".format(n, "s" if n > 1 else "")] if n else []) + (
            ["the polygons in {}".format(os.path.basename(f))] if f else []
        )
        if a["tool"] is not None:
            return
        if parts:
            a["status"].setText(
                "✓ Area set (red outline on the map): "
                + " + ".join(parts)
                + ". "
                + a["inside"].strip().rstrip(":")
                + " it."
            )
        else:
            a["status"].setText(a["whole"])
        a["draw"].setText("✎ Draw another area" if n else "✎ Draw area")
        self._set_state(a["status"], "drawn" if parts else "")

    def _area_config(self, key):
        """area_wkts / area_path for a job, or None when the chosen file is missing."""
        a = self._areas[key]
        f = a["file"].text().strip()
        if f and not os.path.isfile(f):
            return None
        return {"area_wkts": [g.asWkt() for g in a["geoms"]], "area_path": f}

    def _emit_labels_write(self):
        info = getattr(self, "_label_info", None)
        if not info:
            QMessageBox.warning(self, "PPE labels", "Create the labels first.")
            return
        folder = self.label_export_folder.text().strip()
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Export the labels to", self.output_path.text().strip())
            if not folder:
                return
            self.label_export_folder.setText(folder)
        self._label_edit_done()
        self.labels_requested.emit(
            {
                "action": "labels_write",
                "points_path": info["points_path"],
                "radius_cm": self.label_radius.value() / 2.0,
                "max_px": self.label_cap.value(),
                "export_dir": folder,
                "buffer_mode": self.label_buffer_mode.currentData(),
            }
        )

    def set_labels_created(self, info):
        self._label_info = info
        self.label_progress.setValue(100)
        self.label_progress.setFormat("Complete")
        weeds = (
            " and {} weed points from {:,} clear weed pixels (PPE's weeds are a guess: check them; Weed ↔ plant on a "
            "weed point that sits on a crop plant makes the whole plant crop)".format(
                info["weed_points"], info.get("clear_weed_pixels", 0)
            )
            if info.get("weed_points")
            else (
                " (no weeds found to label)"
                if info.get("label_weeds") is False and self.label_weeds.isChecked()
                else ""
            )
        )
        self.label_status.setText(
            "{} plant and {} soil points, chosen from {:,} clear plant and {:,} clear soil pixels{}; weeds are never"
            " plant ({:.1f} cm pixels){}.\n{}".format(
                info.get("plant_points", 0),
                info.get("soil_points", 0),
                info.get("clear_plant_pixels", 0),
                info.get("clear_soil_pixels", 0),
                weeds,
                info.get("pixel_cm", 0),
                " · PPE threshold {:.2f}".format(info["threshold"]) if info.get("threshold") is not None else "",
                info.get("points_path", ""),
            )
        )
        self.label_write_status.setText("")
        self._label_preview_update()
        self._refresh_goal_buttons()

    def buffer_raster(self):
        """The prepared buffer raster of the chosen mode (None before the points exist)."""
        info = getattr(self, "_label_info", None)
        if not info:
            return None
        from .label_points import buffer_raster_path

        path = buffer_raster_path(os.path.dirname(info["points_path"]), self.label_buffer_mode.currentData())
        return path if os.path.isfile(path) else None

    def show_buffers(self):
        """Put the filled buffers of the current radius and mode on the map (under the points)."""
        path = self.buffer_raster()
        if not path:
            return
        try:
            from .layer_utils import show_label_buffer_raster

            show_label_buffer_raster(path, self.label_radius.value() / 2.0)
        except Exception as err:
            self.append_log("Could not show the buffers: {}".format(err))
        self._label_preview_update()

    def _restyle_buffers(self):
        """Slider moved: recolour the buffer layer for the new radius (instant)."""
        try:
            from .layer_utils import label_buffer_layer, style_label_buffers

            layer = label_buffer_layer()
            if layer is None:
                self.show_buffers()
            else:
                style_label_buffers(layer, self.label_radius.value() / 2.0)
        except Exception as err:
            self.append_log("Could not update the buffers: {}".format(err))

    def _schedule_buffers(self):
        if getattr(self, "_label_info", None) and hasattr(self, "_buffer_timer"):
            self._buffer_timer.start()

    def _emit_buffers(self):
        """Points were checked: rebuild the buffers from the points as they are now (in the background)."""
        info = getattr(self, "_label_info", None)
        if not info:
            return
        if self._busy:
            self._buffers_pending = True
            return
        self._buffers_pending = False
        self.labels_requested.emit({"action": "labels_buffers", "points_path": info["points_path"]})

    def set_buffers_shown(self, info):
        """The buffers were rebuilt after checks."""
        if info.get("buffer_pixels") is not None and getattr(self, "_label_info", None):
            self._label_info.update(buffer_pixels=info["buffer_pixels"], buffer_ids=info.get("buffer_ids"))
        self.label_progress.setValue(100)
        self.label_progress.setFormat("Buffers updated")
        self.show_buffers()

    def labels_shown(self):
        for b, _ in self._label_edit_buttons:
            b.setEnabled(True)
        self.label_edit_status.setText("Check the points on the map; fix any with the buttons above.")

    def set_labels_written(self, result):
        self.label_progress.setValue(100)
        self.label_progress.setFormat("Complete")
        self.label_write_status.setText(
            "Exported {:,} plant, {:,} soil and {:,} weed pixels from {} points (buffer {:.1f} cm){} to\n{}".format(
                result.get("plant_pixels", 0),
                result.get("soil_pixels", 0),
                result.get("weed_pixels", 0),
                result.get("points", 0),
                result.get("radius_cm", 0),
                (
                    "; {} points you changed keep only their own pixel".format(result["point_only"])
                    if result.get("point_only")
                    else ""
                ),
                result.get("export_dir", ""),
            )
        )

    def _label_preview_update(self, *_):
        cm = self.label_radius.value() / 2.0
        self.label_radius_text.setText("{:.1f} cm{}".format(cm, " · points only" if cm == 0 else ""))
        info = getattr(self, "_label_info", None)
        if not info:
            self.label_preview.setText("")
            return
        try:
            from .label_points import buffer_preview, read_points

            t = buffer_preview(
                info, read_points(info["points_path"]), cm, self.label_cap.value(), self.label_buffer_mode.currentData()
            )
            self.label_preview.setText(
                "About {:,} plant, {:,} soil{} pixels labelled at {:.1f} cm (filled on the map).".format(
                    t["plant"], t["soil"], " and {:,} weed".format(t["weed"]) if t.get("weed") else "", cm
                )
            )
        except Exception as exc:
            self.label_preview.setText("Could not count the pixels: {}".format(exc))

    def _label_edit(self, mode):
        from .plant_edit import LabelEditTool, labels_layer

        layer = labels_layer()
        if layer is None:
            for b, _ in self._label_edit_buttons:
                b.setChecked(False)
            self.label_edit_status.setText("Create the points first.")
            return
        canvas = self.iface.mapCanvas()
        old = getattr(self, "_label_tool", None)
        if old is None:
            self._label_prev_tool = canvas.mapTool()
        tool = LabelEditTool(canvas, layer, mode)
        tool.undo = old.undo if old is not None else []
        info = getattr(self, "_label_info", None) or {}
        if info.get("weeds"):  # 4.12.3: a weed <-> plant fix switches the whole plant and the points on it
            from .label_points import switch_piece

            tool.piece_switch = lambda x, y, lab, pts: switch_piece(info, x, y, lab, pts)
            tool.on_piece_switched = self._label_piece_switched
        tool.changed.connect(self._label_changed)
        tool.done.connect(self._label_edit_done)
        self._label_tool = tool
        canvas.setMapTool(tool)
        canvas.setFocus()
        for b, m in self._label_edit_buttons:
            b.setChecked(m == mode)
        self.label_undo_button.setEnabled(True)
        self.label_done_button.setEnabled(True)
        self.label_edit_status.setText(
            {
                "switch": "Click on a point to switch it between plant and soil.",
                "remove": "Click on a point to remove it.",
                "add_plant": "Click on the map to add a plant point.",
                "add_soil": "Click on the map to add a soil point.",
                "weed": "Click on a point to switch it between weed and plant. PPE's weeds are a guess: the whole "
                "plant under the point follows, with its buffer and every other point on it.",
                "add_weed": "Click on the map to add a weed point.",
            }[mode]
            + " Esc or Done to stop."
        )

    def _label_undo(self):
        tool = getattr(self, "_label_tool", None)
        if tool is None or not tool.undo_last():
            self.label_edit_status.setText("Nothing to undo.")

    def _label_edit_done(self):
        tool = getattr(self, "_label_tool", None)
        self._label_tool = None
        canvas = self.iface.mapCanvas() if self.iface is not None else None
        if tool is not None and canvas is not None and canvas.mapTool() is tool:
            prev = getattr(self, "_label_prev_tool", None)
            if prev is not None:
                canvas.setMapTool(prev)
            else:
                self.iface.actionPan().trigger()
        if hasattr(self, "_label_edit_buttons"):
            for b, _ in self._label_edit_buttons:
                b.setChecked(False)
            self.label_undo_button.setEnabled(False)
            self.label_done_button.setEnabled(False)
        if tool is not None:
            self._label_changed("Checks saved.")

    def _label_piece_switched(self, res):
        """A label fix switched a whole plant between weed and crop in What PPE found."""
        info = getattr(self, "_label_info", None) or {}
        r = self.result or {}
        if r.get("findings_path") and os.path.abspath(r["findings_path"]) == os.path.abspath(
            info.get("findings_path") or ""
        ):
            if hasattr(self, "weed_review_status"):
                self._weed_reviewed(res)  # the same findings as the mask on the map: its card and layers follow
                return
            hist = r.get("findings_hist")
            for code, levels in (res.get("hist_delta") or {}).items() if hist else ():
                while code >= len(hist):
                    hist.append([0] * len(hist[0]))
                for lv, n in levels.items():
                    hist[code][lv] += n
            from .layer_utils import reload_findings_layers

            reload_findings_layers()
            self._update_pale_card()
        else:
            from .layer_utils import reload_findings_layers

            reload_findings_layers()

    def _label_changed(self, message):
        info = getattr(self, "_label_info", None)
        if not info:
            return
        try:
            from .label_points import read_points

            pts = read_points(info["points_path"])
        except Exception as exc:
            self.label_edit_status.setText("Could not read the points: {}".format(exc))
            return
        plant = sum(1 for p in pts if p["label"] == 1)
        changed = sum(1 for p in pts if p["status"] in ("changed", "added"))
        if message != "Checks saved.":
            self._schedule_buffers()  # a fixed point: its buffer is rebuilt a moment later
        weed = sum(1 for p in pts if p["label"] == 2)
        self.label_edit_status.setText(
            "{}  Now {} plant, {} soil{} points{}.".format(
                message,
                plant,
                len(pts) - plant - weed,
                " and {} weed".format(weed) if weed else "",
                " · {} changed or added by you".format(changed) if changed else "",
            )
        )
        self._label_preview_update()

    def _refresh_goal_buttons(self):
        busy = getattr(self, "_busy", False)
        r = self.result or {}
        if hasattr(self, "count_button"):
            self.count_button.setEnabled(not busy and bool(r.get("mask_path")))
            self.count_batch_button.setEnabled(not busy and bool(getattr(self, "_batch_masks", None)))
            self.train_button.setEnabled(not busy and bool(r.get("vote_path")))
            self.train_batch_button.setEnabled(not busy and bool(self.batch))
        if hasattr(self, "label_create_button"):
            self.label_create_button.setEnabled(not busy)
            self.label_write_button.setEnabled(not busy and bool(getattr(self, "_label_info", None)))

    def _batch_tab(self):
        page, layout = self._page()
        title = QLabel("Many images at once")
        title.setObjectName("sectionTitle")
        hint = QLabel(
            "Choose a folder: every raster file in it is one image, and every sub-folder with band files is one image."
            " PPE runs them one after another, exactly as on tab 2. Then open each image here to check it with the"
            " slider on tab 3, and write all masks at once. Results go to the output folder of tab 1, one sub-folder"
            " per image."
        )
        hint.setWordWrap(True)
        hint.setObjectName("ppeHint")
        layout.addWidget(title)
        layout.addWidget(hint)
        card, body_widget = self._card("Images")
        body = QVBoxLayout(body_widget)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)
        self.batch_folder = QLineEdit()
        self.batch_folder.setPlaceholderText("Folder with the images")
        body.addWidget(self._path_row(self.batch_folder, directory=True))
        self.batch_found = QLabel("No folder chosen.")
        self.batch_found.setObjectName("ppeHint")
        self.batch_found.setWordWrap(True)
        body.addWidget(self.batch_found)
        layout.addWidget(card)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.batch_run_button = QPushButton("Run all")
        self.batch_run_button.setProperty("primary", True)
        self.batch_run_button.setEnabled(False)
        self.batch_cancel_button = QPushButton("Cancel")
        self.batch_cancel_button.setProperty("danger", True)
        self.batch_cancel_button.setVisible(False)
        row.addWidget(self.batch_run_button, 1)
        row.addWidget(self.batch_cancel_button)
        layout.addLayout(row)
        self.batch_progress = QProgressBar()
        self.batch_progress.setRange(0, 100)
        self.batch_progress.setValue(0)
        self.batch_progress.setFormat("Ready")
        layout.addWidget(self.batch_progress)
        self.batch_load_button = QPushButton("Open a previous batch…")
        self.batch_load_button.setProperty("secondary", True)
        layout.addWidget(self.batch_load_button)
        self.batch_table = QTableWidget(0, 4)
        self.batch_table.setHorizontalHeaderLabels(["Image", "Threshold", "Plant", "Check"])
        self.batch_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.batch_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.batch_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.batch_table.verticalHeader().setVisible(False)
        head = self.batch_table.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            head.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.batch_table.setMinimumHeight(230)
        layout.addWidget(self.batch_table)
        self.batch_status = QLabel("Run a folder to fill this list. Images to check first (⚠, red) are listed on top.")
        layout.addWidget(self._note(self.batch_status))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.batch_review_button = QPushButton("Review selected  ↓")
        self.batch_review_button.setProperty("secondary", True)
        self.batch_same_button = QPushButton("Same settings for all")
        self.batch_same_button.setProperty("secondary", True)
        self.batch_same_button.setToolTip(
            "Give every image the threshold (and the kinds left out) of the image open on tab 3"
        )
        row.addWidget(self.batch_review_button, 1)
        row.addWidget(self.batch_same_button, 1)
        layout.addLayout(row)
        # Review right here: the image opens on the map and this box holds its slider and Finalize.
        self.batch_review_box, review_body = self._card("Review")
        rb = QVBoxLayout(review_body)
        rb.setContentsMargins(0, 0, 0, 0)
        rb.setSpacing(6)
        self.batch_review_name = QLabel("")
        self.batch_review_name.setObjectName("findingTitle")
        self.batch_review_name.setWordWrap(True)
        self.batch_review_name.setTextFormat(Qt.TextFormat.RichText)
        self.batch_review_name.setMinimumWidth(1)
        rb.addWidget(self.batch_review_name)
        nums = QGridLayout()
        nums.setVerticalSpacing(0)
        for column, caption in enumerate(("Vote threshold", "Canopy cover")):
            label = QLabel(caption)
            label.setObjectName("statCaption")
            nums.addWidget(label, 0, column)
        self.batch_threshold_value = QLabel("—")
        self.batch_threshold_value.setObjectName("statValue")
        self.batch_canopy_value = QLabel("—")
        self.batch_canopy_value.setObjectName("statValue")
        nums.addWidget(self.batch_threshold_value, 1, 0)
        nums.addWidget(self.batch_canopy_value, 1, 1)
        rb.addLayout(nums)
        self.batch_slider = QSlider(Qt.Orientation.Horizontal)
        self.batch_slider.setRange(15, 95)
        self.batch_slider.setSingleStep(1)
        rb.addWidget(self.batch_slider)
        ends = QHBoxLayout()
        for text in ("0.15 · more plant", "less plant · 0.95"):
            label = QLabel(text)
            label.setObjectName("ppeHint")
            label.setWordWrap(True)  # 4.12.2: the two ends wrap instead of keeping a narrow panel wide
            label.setMinimumWidth(1)
            if not text.startswith("0.15"):
                label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            ends.addWidget(label, 1)
        rb.addLayout(ends)
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self.batch_suggest_button = QPushButton("Suggested")
        self.batch_suggest_button.setProperty("secondary", True)
        self.batch_more_button = QPushButton("More on tab 3")
        self.batch_more_button.setProperty("secondary", True)
        self.batch_more_button.setToolTip("What PPE found (leave kinds out) and crops: on tab 3, for this same image")
        row2.addWidget(self.batch_suggest_button, 1)
        row2.addWidget(self.batch_more_button, 1)
        rb.addLayout(row2)
        row3 = QHBoxLayout()
        row3.setSpacing(6)
        self.batch_finalize_one = QPushButton("✓  Finalize this mask")
        self.batch_finalize_one.setProperty("primary", True)
        self.batch_next_inline = QPushButton("Next image  →")
        self.batch_next_inline.setProperty("secondary", True)
        row3.addWidget(self.batch_finalize_one, 1)
        row3.addWidget(self.batch_next_inline, 1)
        rb.addLayout(row3)
        self.batch_review_note = QLabel("")
        self.batch_review_note.setObjectName("ppeHint")
        self.batch_review_note.setWordWrap(True)
        rb.addWidget(self.batch_review_note)
        self.batch_review_box.setVisible(False)
        layout.addWidget(self.batch_review_box)
        self.batch_finalize_button = QPushButton("✓  Finalize all masks")
        self.batch_finalize_button.setProperty("primary", True)
        layout.addWidget(self.batch_finalize_button)
        for b in (self.batch_review_button, self.batch_same_button, self.batch_finalize_button):
            b.setEnabled(False)
        layout.addStretch(1)
        return self._scroll_tab(page)

    def _batch_scan(self, *_args):
        path = self.batch_folder.text().strip()
        items = list_batch_images(path) if path else []
        if not path:
            self.batch_found.setText("No folder chosen.")
        elif not items:
            self.batch_found.setText(
                "No images found here: PPE needs raster files (.tif) or sub-folders with band files."
            )
        else:
            files = sum(1 for i in items if i["source_mode"] == "stacked")
            self.batch_found.setText(
                "{} image(s): {} single file(s), {} band folder(s).".format(len(items), files, len(items) - files)
            )
        self.batch_run_button.setEnabled(bool(items) and not self._busy)
        self._batch_items_found = items

    def _emit_batch_run(self):
        items = getattr(self, "_batch_items_found", None) or []
        config = self.build_config("batch_run")
        for key in ("stacked_path", "folder_path", "folder_bands", "bands", "source_mode", "field_info"):
            config.pop(key, None)
        config["ortho_type"] = "auto"  # every image is detected on its own
        config["batch_folder"] = self.batch_folder.text().strip()
        config["batch_items"] = items
        if not config["output_dir"] or not config["work_dir"]:
            QMessageBox.warning(self, "PPE batch", "Set the output and working folders on tab 1 first.")
            return
        if not items:
            QMessageBox.warning(self, "PPE batch", "No images found in this folder.")
            return
        if os.path.isfile(os.path.join(config["output_dir"], "ppe_batch.json")):
            answer = QMessageBox.question(
                self,
                "PPE batch",
                "The output folder already holds a batch. Run again and replace its list?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.batch_run_requested.emit(config)

    def _batch_choices_path(self):
        return os.path.join(os.path.dirname(self.batch["manifest"]["manifest_path"]), "ppe_batch_choices.json")

    def set_batch(self, manifest, choices=None):
        manifest = dict(manifest)
        manifest.setdefault("manifest_path", os.path.join(manifest.get("output_dir", ""), "ppe_batch.json"))
        self.batch = {"manifest": manifest, "choices": dict(choices or {}), "open": None}
        self._batch_masks = [
            (n, c["finalized_mask"])
            for n, c in self.batch["choices"].items()
            if isinstance(c, dict) and c.get("finalized_mask") and os.path.isfile(c["finalized_mask"])
        ]
        QTimer.singleShot(0, self._refresh_goal_buttons)
        self.batch_progress.setValue(100)
        self.batch_progress.setFormat("Done")
        self._fill_batch_table()

    def _batch_entries(self):
        """Images in list order: to check first, then the rest, then failed ones."""
        items = list((self.batch or {}).get("manifest", {}).get("items") or [])

        def rank(e):
            return 2 if e.get("status") != "done" else (0 if e.get("warnings") else 1)

        return sorted(items, key=lambda e: (rank(e), e["name"].lower()))

    def _fill_batch_table(self):
        entries = self._batch_entries()
        choices = (self.batch or {}).get("choices", {})
        self.batch_table.setRowCount(len(entries))
        for r, e in enumerate(entries):
            c = choices.get(e["name"]) or {}
            done = e.get("status") == "done"
            t = c.get("threshold", e.get("threshold"))
            plant = c.get("canopy_text") or (
                "{:.1f} %".format(e["canopy_pct"]) if e.get("canopy_pct") is not None else "—"
            )
            if not done:
                check = "failed"
                tip = "Failed: " + str(e.get("error", ""))
            else:
                warns = "; ".join(e.get("warnings") or [])
                check = (
                    "✓ mask"
                    if c.get("finalized_mask")
                    else ("✓ reviewed" if c.get("reviewed") else ("⚠ check" if warns else "—"))
                )
                tip = (
                    "; ".join(
                        x
                        for x in (
                            "Check: " + warns if warns else "",
                            "reviewed" if c.get("reviewed") else "",
                            "kinds left out or added" if (c.get("clip_codes") or c.get("add_codes")) else "",
                            "mask written: " + c["finalized_mask"] if c.get("finalized_mask") else "",
                        )
                        if x
                    )
                    or "nothing to check"
                )
            cells = [e["name"], "{:.2f}".format(t) if done and t is not None else "—", plant if done else "—", check]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(e["name"] + " · " + tip)
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, e["name"])
                item.setForeground(QBrush(QColor("#1f3a30")))
                if done and e.get("warnings") and not c.get("reviewed"):
                    item.setForeground(QBrush(QColor("#b3261e")))
                if not done:
                    item.setForeground(QBrush(QColor("#8a8f8c")))
                if (self.batch or {}).get("open") == e["name"]:
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                self.batch_table.setItem(r, col, item)
        n = len(entries)
        ok = sum(1 for e in entries if e.get("status") == "done")
        warned = sum(1 for e in entries if e.get("status") == "done" and e.get("warnings"))
        seen = sum(1 for e in entries if (choices.get(e["name"]) or {}).get("reviewed"))
        self.batch_status.setText(
            "{} of {} image(s) done; {} to check first (⚠, red, on top); {} reviewed. Select one and press Review "
            "selected (or double-click it); hover a row for its checks. Images you do not review are written "
            "at their suggested or starting threshold.".format(ok, n, warned, seen)
            if n
            else "No images in this batch."
        )
        if (self.batch or {}).get("final_note"):
            self.batch_status.setText(self.batch_status.text() + "\n\n" + self.batch["final_note"])
        for b in (self.batch_review_button, self.batch_finalize_button):
            b.setEnabled(bool(ok) and not self._busy)
        self.batch_same_button.setEnabled(bool(ok) and bool((self.batch or {}).get("open")) and not self._busy)

    def _batch_selected_name(self):
        row = self.batch_table.currentRow()
        item = self.batch_table.item(row, 0) if row >= 0 else None
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _batch_entry(self, name):
        return next((e for e in (self.batch or {}).get("manifest", {}).get("items", []) if e["name"] == name), None)

    def _batch_open(self, name=None):
        if self._busy or not self.batch:
            return
        name = name or self._batch_selected_name()
        entry = self._batch_entry(name) if name else None
        if entry is None:
            return
        if entry.get("status") != "done":
            QMessageBox.information(self, "PPE batch", "This image failed: {}".format(entry.get("error", "")))
            return
        self._batch_save_open()
        self.batch_open_requested.emit({"entry": entry, "choice": self.batch["choices"].get(name)})

    def batch_opened(self, entry, choice):
        """The plugin has loaded a batch image as the current result: restore what was chosen for it."""
        self.batch["open"] = entry["name"]
        if choice:
            self.threshold_slider.setValue(round(float(choice["threshold"]) * 100))
            for code in self.finding_rows:
                self.set_finding_state(
                    code,
                    (
                        "out"
                        if code in (choice.get("clip_codes") or [])
                        else ("in" if code in (choice.get("add_codes") or []) else None)
                    ),
                )
            self._clip_toggled(0, False)
        names = [e["name"] for e in self._batch_entries() if e.get("status") == "done"]
        i = names.index(entry["name"]) + 1 if entry["name"] in names else 0
        warn = "; ".join(entry.get("warnings") or [])
        self.batch_banner_text.setText(
            "Batch image {} of {}: <b>{}</b>{}. Your slider setting is kept for it when you open another "
            "image or finalize all.".format(i, len(names), entry["name"], " · check: " + warn if warn else "")
        )
        self.batch_banner_text.setTextFormat(Qt.TextFormat.RichText)
        self.batch_next_button.setEnabled(i < len(names))
        self.batch_banner.setVisible(True)
        self.batch_review_name.setText(
            "Image {} of {}: <b>{}</b>{}".format(i, len(names), entry["name"], "<br>Check: " + warn if warn else "")
        )
        self.batch_next_inline.setEnabled(i < len(names))
        self.batch_suggest_button.setEnabled(self.suggestion_button.isEnabled())
        self.batch_review_note.setText(
            "The map shows this image and its live mask. The setting is kept for this image; "
            "Finalize this mask writes it now, or Finalize all masks writes every image at the end."
        )
        self.batch_review_box.setVisible(True)
        self._batch_sync_from_main()
        self._fill_batch_table()
        for r in range(self.batch_table.rowCount()):
            item = self.batch_table.item(r, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == entry["name"]:
                self.batch_table.selectRow(r)
                break

    def _batch_sync_from_main(self, *_args):
        """The Batch tab's slider and numbers follow the main slider (tab 3), and the other way round."""
        if not hasattr(self, "batch_slider"):
            return
        self.batch_slider.blockSignals(True)
        self.batch_slider.setValue(self.threshold_slider.value())
        self.batch_slider.blockSignals(False)
        self.batch_slider.setEnabled(self.threshold_slider.isEnabled())
        self.batch_threshold_value.setText(self.threshold_value.text())
        self.batch_canopy_value.setText(self.canopy_value.text())

    def _batch_finalize_open(self):
        self._batch_save_open()
        self._emit_apply()

    def batch_mask_written(self, result):
        """Finalize this mask finished for the open batch image."""
        if not self.batch or not self.batch.get("open"):
            return
        c = self.batch["choices"].setdefault(self.batch["open"], {})
        c["finalized_mask"] = result.get("mask_path", "")
        self._batch_write_choices()
        self._fill_batch_table()
        masks = dict(getattr(self, "_batch_masks", None) or [])
        masks[self.batch["open"]] = c["finalized_mask"]
        self._batch_masks = sorted(masks.items())
        self._refresh_goal_buttons()
        self.batch_review_note.setText("Mask written: {}".format(result.get("mask_path", "")))

    def _batch_save_open(self):
        """Keep the threshold and kinds of the batch image open on tab 3."""
        if not self.batch or not self.batch.get("open") or (self.result or {}).get("vote_path") is None:
            return
        self.batch["choices"][self.batch["open"]] = {
            "threshold": self.threshold(),
            "clip_codes": self.clip_codes(),
            "add_codes": self.add_codes(),
            "reviewed": True,
            "canopy_text": self.canopy_value.text().replace("%", " %"),
        }
        self._batch_write_choices()

    def _batch_write_choices(self):
        try:
            with open(self._batch_choices_path(), "w", encoding="utf-8") as f:
                json.dump(self.batch["choices"], f, indent=1)
        except (OSError, KeyError):
            pass

    def _batch_next(self):
        names = [e["name"] for e in self._batch_entries() if e.get("status") == "done"]
        cur = (self.batch or {}).get("open")
        if cur in names and names.index(cur) + 1 < len(names):
            self._batch_open(names[names.index(cur) + 1])

    def _batch_back(self):
        self._batch_save_open()
        self._fill_batch_table()
        self.show_tab("batch")

    def _batch_same_for_all(self):
        if not self.batch or not self.batch.get("open"):
            return
        t = self.threshold()
        clip = self.clip_codes()
        add = self.add_codes()
        answer = QMessageBox.question(
            self,
            "PPE batch",
            "Give every image threshold {:.2f}{}? Images you reviewed get it too.".format(
                t, " and the same kinds left out or added" if (clip or add) else ""
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._batch_save_open()
        for e in self.batch["manifest"]["items"]:
            if e.get("status") != "done" or e["name"] == self.batch["open"]:
                continue
            old = self.batch["choices"].get(e["name"]) or {}
            self.batch["choices"][e["name"]] = {
                "threshold": t,
                "clip_codes": clip,
                "add_codes": add,
                "reviewed": bool(old.get("reviewed")),
            }
        self._batch_write_choices()
        self._fill_batch_table()

    def _emit_batch_finalize(self):
        if not self.batch:
            return
        self._batch_save_open()
        m = self.batch["manifest"]
        self.batch_finalize_requested.emit(
            {
                "action": "batch_finalize",
                "manifest_path": m["manifest_path"],
                "choices": self.batch["choices"],
                "output_dir": m.get("output_dir") or os.path.dirname(m["manifest_path"]),
                "threads": self.thread_count,
            }
        )

    def set_batch_finalized(self, result):
        rows = result.get("rows") or []
        self._batch_masks = [(r["image"], r["mask_path"]) for r in rows if r.get("mask_path")]
        self._refresh_goal_buttons()
        self.batch_progress.setValue(100)
        self.batch_progress.setFormat("{} masks written".format(len(rows)))
        if self.batch is not None:
            self.batch["final_note"] = (
                "{} masks written, one per image folder. Summary table (threshold, plant cover, what was left "
                "out, checks): {}".format(len(rows), result.get("summary_csv", ""))
            )
        self._fill_batch_table()

    def _batch_load_previous(self):
        start = self.output_path.text().strip() if hasattr(self, "output_path") else ""
        path, _f = QFileDialog.getOpenFileName(self, "Open a previous batch", start, "PPE batch (ppe_batch.json)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                manifest = json.load(f)
            manifest["manifest_path"] = path
            choices = {}
            cp = os.path.join(os.path.dirname(path), "ppe_batch_choices.json")
            if os.path.isfile(cp):
                with open(cp, encoding="utf-8") as f:
                    choices = json.load(f)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "PPE batch", "Could not read this batch: {}".format(exc))
            return
        self.set_batch(manifest, choices)
        self.batch_progress.setFormat("Opened")

    def _connect_ui(self):
        self._mode_index = self.source_mode.currentIndex()
        self.source_mode.currentIndexChanged.connect(self._source_mode_changed)
        self.stacked_path.editingFinished.connect(self._on_stacked_path_edited)
        self.folder_path.editingFinished.connect(self._on_folder_path_edited)
        for edit in self.band_edits.values():
            edit.editingFinished.connect(self._refresh_source_detection)
        self.ortho_type.currentIndexChanged.connect(lambda _index: self._update_imagery_options())
        self.ortho_type.currentIndexChanged.connect(lambda _index: self._request_preview())
        self.rgb_order.currentIndexChanged.connect(lambda _index: self._request_preview())
        self.tabs.currentChanged.connect(lambda index: self._request_preview() if index == 1 else None)
        self.continue_button.clicked.connect(
            lambda: self.show_tab(self.GOAL_TABS.get(getattr(self, "_goal", "mask"), ("image", "run"))[1])
        )
        self.review_button.clicked.connect(lambda: self.show_tab("review"))
        self.quick_run_button.clicked.connect(self._quick_run)
        self.count_now_button.clicked.connect(self._quick_count)
        self.goal.currentIndexChanged.connect(self._goal_changed)
        self.generate_button.clicked.connect(self._emit_generate)
        self.cancel_button.clicked.connect(self.cancel_requested)
        self.threshold_slider.valueChanged.connect(self._threshold_changed)
        self.curve_button.clicked.connect(self._show_curve)
        self.apply_button.clicked.connect(self._emit_apply)
        self.export_bands_button.clicked.connect(lambda: self._emit_export("export_bands"))
        self.export_vis_button.clicked.connect(lambda: self._emit_export("export_vis"))
        self.export_all_button.clicked.connect(lambda: self._emit_export("export_all"))
        self.aoi_export_button.clicked.connect(lambda: self._emit_export("export_aoi"))
        self.add_crop_button.clicked.connect(lambda: self._add_crop_row())
        self.same_threshold.toggled.connect(self._same_threshold_toggled)
        self.field_stage.currentIndexChanged.connect(lambda _index: self._update_stage_tip())
        self.batch_folder.textChanged.connect(self._batch_scan)
        self.batch_run_button.clicked.connect(self._emit_batch_run)
        self.batch_cancel_button.clicked.connect(self.cancel_requested)
        self.batch_load_button.clicked.connect(self._batch_load_previous)
        self.batch_review_button.clicked.connect(lambda: self._batch_open())
        self.batch_table.cellDoubleClicked.connect(lambda _r, _c: self._batch_open())
        self.batch_same_button.clicked.connect(self._batch_same_for_all)
        self.batch_finalize_button.clicked.connect(self._emit_batch_finalize)
        self.batch_next_button.clicked.connect(self._batch_next)
        self.batch_next_inline.clicked.connect(self._batch_next)
        self.batch_slider.valueChanged.connect(self.threshold_slider.setValue)
        self.threshold_slider.valueChanged.connect(self._batch_sync_from_main)
        self.batch_suggest_button.clicked.connect(self._use_suggestion)
        self.batch_more_button.clicked.connect(lambda: self.show_tab("review"))
        self.batch_finalize_one.clicked.connect(self._batch_finalize_open)
        self.batch_back_button.clicked.connect(self._batch_back)

    def _on_stacked_path_edited(self):
        path = self.stacked_path.text().strip()
        if os.path.isfile(path):
            self._set_export_default(os.path.dirname(path))
            try:
                self._configure_hsi_if_needed(path)
            except Exception as err:
                self.append_log("Could not read the image's wavelengths: {}".format(err))
        self._refresh_source_detection()

    def _on_folder_path_edited(self):
        path = self.folder_path.text().strip()
        if os.path.isdir(path):
            self._set_export_default(path)
            if not self._folder_bands_for or os.path.normpath(path) != os.path.normpath(self._folder_bands_for):
                self._choose_folder_files(path)
        else:
            self._forget_folder_bands()
        self._refresh_source_detection()

    def _reopen_folder_files(self):
        if self._busy:
            self._busy_warning()
            return
        before = self._current_folder_bands()
        self._choose_folder_files()
        if self._current_folder_bands() != before:
            self._refresh_source_detection()

    def _is_source_field(self, target):
        return target is self.stacked_path or target is self.folder_path or target in self.band_edits.values()

    def _browse_file(self, target, executable=False):
        if self._is_source_field(target) and not self._allow_source_change(target):
            return
        caption = "Select Rscript" if executable else "Select raster"
        filter_text = "All files (*)" if executable else "Raster files (*.tif *.tiff *.vrt);;All files (*)"
        path, _ = QFileDialog.getOpenFileName(self, caption, target.text(), filter_text)
        if (
            path
            and self._is_source_field(target)
            and os.path.normpath(path) == os.path.normpath(target.text().strip() or ".")
        ):
            return  # the same file again: nothing changes
        if path:
            target.setText(path)
            if target is self.stacked_path:
                try:
                    self._configure_hsi_if_needed(path)
                except Exception as err:
                    self.append_log("Could not read the image's wavelengths: {}".format(err))
            if target is self.stacked_path or target in self.band_edits.values():
                self._set_export_default(os.path.dirname(path))
            if target in self.band_edits.values():
                self._refresh_source_detection()
            elif target is self.stacked_path:
                self._request_preview()

    def _set_field_visible(self, field, label, visible):
        field.setVisible(visible)
        if label is not None:
            label.setVisible(visible)

    KIND_NAMES = {
        "rgb": "RGB",
        "ms": "Multispectral",
        "hsi": "Hyperspectral",
        "limited": "Few bands",
        "unnamed3": "3 unnamed bands",
        "unnamed": "Unnamed bands",
    }

    def _band_list(self, bands):
        return ", ".join(BAND_LABELS.get(b, b) for b in reversed(bands))

    def _update_imagery_options(self, *_ignored):
        """Show what was found in the image and only the options that apply to it."""
        found = self._detected
        kind = found.get("kind", "none")
        chosen = self.ortho_type.currentData()
        # The Auto-detect entry names what was found, so the closed list already says it.
        auto_text = "Auto-detect" if kind == "none" else "Auto-detect · {}".format(self.KIND_NAMES.get(kind, kind))
        if found.get("bands") and kind in ("ms", "limited"):
            auto_text += " · {} bands".format(len(found["bands"]))
        self.ortho_type.setItemText(0, auto_text)
        self.ortho_type.setToolTip("" if not found.get("bands") else "Bands found: " + self._band_list(found["bands"]))
        unnamed3 = kind == "unnamed3" or (chosen == "rgb" and found.get("count") == 3 and not found.get("named"))
        self.rgb_box.setVisible(unnamed3)
        self.hsi_box.setVisible(chosen == "hsi" or kind == "hsi")
        for widget in (
            self.rgb_box.parentWidget(),
            self.rgb_box.parentWidget().parentWidget() if self.rgb_box.parentWidget() else None,
        ):
            if widget is not None and widget.layout() is not None:
                widget.layout().invalidate()
                widget.layout().activate()
                widget.updateGeometry()
        bands = self._band_list(found.get("bands", []))
        if kind == "none":
            text = "Choose an image to detect RGB, multispectral or hyperspectral input."
        elif kind == "rgb":
            text = "RGB image: red, green and blue found."
        elif kind == "ms":
            missing = [BAND_LABELS[b] for b in ("blue", "green", "red", "re", "nir") if b not in found["bands"]]
            text = "Multispectral image: {} found.".format(bands)
            if missing:
                text += " No {} band, so PPE uses the indices these bands allow.".format(
                    " or ".join(missing) if len(missing) <= 2 else ", ".join(missing[:-1]) + " or " + missing[-1]
                )
                if not all(b in found["bands"] for b in ("red", "green", "blue")):
                    text += " Shown on the map as {}.".format(display_channels(found["bands"])[0])
            if not found.get("named"):
                text += " The file has no band names, so the standard order blue, green, red, red edge, NIR is assumed."
        elif kind == "hsi":
            text = "Hyperspectral image ({} bands). Check the wavelength range below.".format(found.get("count"))
        elif kind == "unnamed3":
            text = (
                "3 bands without names, colour tags or wavelengths. Choose their order below (camera RGB is the usual"
                " case)."
            )
        elif kind == "limited":
            text = "Only {} found. PPE uses the indices these bands allow.".format(bands)
        else:
            text = (
                "{} bands without names or wavelengths: PPE cannot tell which is which. Use a folder of named band"
                " files or add band names.".format(found.get("count"))
            )
        if chosen not in ("auto", None) and kind in ("rgb", "ms", "hsi") and chosen != kind:
            text += "\nYou chose {}; band names in the file still take precedence.".format(self.KIND_NAMES[chosen])
        self.imagery_detection.setText(text)
        self._height_keeper.fit(self.imagery_detection)

    def _detect_config(self):
        return {
            "source_mode": self.source_mode.currentData(),
            "stacked_path": self.stacked_path.text().strip(),
            "folder_path": self.folder_path.text().strip(),
            "folder_bands": self._current_folder_bands(),
            "bands": {k: e.text().strip() for k, e in self.band_edits.items() if e.text().strip()},
        }

    def _refresh_source_detection(self):
        cfg = self._detect_config()
        mode = cfg["source_mode"]
        ready = (
            (mode == "stacked" and os.path.isfile(cfg["stacked_path"]))
            or (mode == "folder" and os.path.isdir(cfg["folder_path"]))
            or (mode == "bands" and cfg["bands"])
        )
        self._detected = describe_image(cfg) if ready else {"kind": "none", "bands": [], "count": 0, "named": False}
        kind = self._detected["kind"]
        if kind != "hsi":
            self.hsi_grid_confirmed = False
        # Auto-detect stays selected and names what it found; HSI switches once its grid is confirmed.
        target = "hsi" if kind == "hsi" and self.hsi_grid_confirmed else "auto"
        self.ortho_type.blockSignals(True)
        self.ortho_type.setCurrentIndex(max(0, self.ortho_type.findData(target)))
        self.ortho_type.blockSignals(False)
        self._update_imagery_options()
        self._request_preview()

    # ---- changing, removing and resetting the image -------------------------------------
    def _confirm(self, title, text, action="Continue"):
        """Ask before something that discards work. Returns True to go ahead."""
        box = QMessageBox(QMessageBox.Icon.Question, title, text, QMessageBox.StandardButton.NoButton, self)
        go = box.addButton(action, QMessageBox.ButtonRole.AcceptRole)
        go.setProperty("primary", True)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setStyleSheet(self._stylesheet())
        go.setStyleSheet(
            "QPushButton { background: #1d7550; color: #ffffff; border: 1px solid #1d7550; border-radius: 6px;"
            " min-height: 30px; padding: 0px 14px; font-weight: 600; } QPushButton:hover { background: #17613f; }"
        )
        box.setDefaultButton(go)
        box.exec()
        return box.clickedButton() is go

    def _has_source(self):
        return bool(
            self.stacked_path.text().strip()
            or self.folder_path.text().strip()
            or any(edit.text().strip() for edit in self.band_edits.values())
        )

    def _busy_warning(self):
        QMessageBox.information(
            self,
            "Plant Pixel Extractor",
            "PPE is still working. Wait for it to finish, or cancel it on the Run tab, before changing the image.",
        )

    def _allow_source_change(self, target=None):
        """Ask before replacing an image that is already chosen. Choosing the first image, or
        filling an empty band slot before any results exist, needs no question."""
        if self._busy:
            self._busy_warning()
            return False
        replacing = (target is not None and bool(target.text().strip())) or bool(self.result)
        if not replacing:
            return True
        return self._confirm(
            "Replace the image?",
            "Choosing another image starts PPE afresh: the current results, the review settings and "
            "the PPE layers on the map are cleared.",
            "Replace image",
        )

    def _source_mode_changed(self, index):
        if index == self._mode_index:
            return
        if self._busy or (
            self._has_source()
            and not self._confirm(
                "Change the image source?",
                "Switching to another kind of source removes the current image and clears all PPE results "
                "and PPE layers on the map.",
                "Change source",
            )
        ):
            if self._busy:
                self._busy_warning()
            self.source_mode.blockSignals(True)
            self.source_mode.setCurrentIndex(self._mode_index)
            self.source_mode.blockSignals(False)
            return
        self._mode_index = index
        self.stacked_path.clear()
        self.folder_path.clear()
        self._forget_folder_bands()
        for edit in self.band_edits.values():
            edit.clear()
        self.source_stack.setCurrentIndex(index)
        self._image_gone()
        self._refresh_source_detection()

    # ---- band folder: the user ticks which files are bands ---------------------------------
    def _current_folder_bands(self):
        folder = self.folder_path.text().strip()
        if (
            self.folder_bands
            and self._folder_bands_for
            and os.path.normpath(folder) == os.path.normpath(self._folder_bands_for)
        ):
            return dict(self.folder_bands)
        return None

    def _forget_folder_bands(self):
        self.folder_bands = None
        self._folder_bands_for = None
        if hasattr(self, "folder_files_note"):
            self.folder_files_note.setText(
                "When you choose a folder, PPE lists its raster files so you can tick the band files."
            )
            self.folder_files_button.setEnabled(False)

    def _choose_folder_files(self, folder=None):
        """Show the band files of the folder; the ticked files are what PPE imports."""
        folder = folder or self.folder_path.text().strip()
        if not os.path.isdir(folder):
            return
        try:
            scan = scan_band_folder(folder)
        except Exception as err:
            self.folder_files_note.setText("The folder could not be read: {}".format(err))
            return
        self.folder_files_button.setEnabled(True)
        if not scan["files"]:
            self._forget_folder_bands()
            self.folder_files_button.setEnabled(True)
            self.folder_files_note.setText("⚠ No GeoTIFF (.tif) files in this folder.")
            return
        dialog = BandFilesDialog(folder, scan, self)
        self._band_dialog = dialog
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self._band_dialog = None
        if accepted:
            self.folder_bands = dialog.chosen()
            self._folder_bands_for = folder
        elif self._folder_bands_for != folder:
            self.folder_bands = None
            self._folder_bands_for = None
        chosen = self._current_folder_bands()
        if chosen:
            names = {"blue": "blue", "green": "green", "red": "red", "re": "red edge", "nir": "NIR"}
            self.folder_files_note.setText(
                "Using {} ticked file(s): {}.".format(
                    len(chosen), ", ".join(names[b] for b in ("blue", "green", "red", "re", "nir") if b in chosen)
                )
            )
        else:
            self.folder_files_note.setText("No files ticked: PPE reads the bands from the file names.")

    def _remove_source(self, target):
        """The ✕ next to an image path."""
        if self._busy:
            self._busy_warning()
            return
        if not target.text().strip():
            return
        if target in self.band_edits.values() and sum(bool(e.text().strip()) for e in self.band_edits.values()) > 1:
            question = (
                "Remove this band? The image changes, so the current results and PPE layers on the map are cleared."
            )
        else:
            question = "Remove the image from PPE? Its results and the PPE layers on the map are cleared."
        if not self._confirm("Remove the image?", question, "Remove"):
            return
        target.clear()
        if target is self.folder_path:
            self._forget_folder_bands()
        if self._has_source():
            self._refresh_source_detection()  # the remaining bands form a new image
        else:
            self._image_gone()

    def image_layer_removed(self):
        """The PPE image layer was deleted in the QGIS Layers panel: forget the image too, so the
        panel never refers to something that is no longer on the map."""
        self.stacked_path.clear()
        self.folder_path.clear()
        self._forget_folder_bands()
        for edit in self.band_edits.values():
            edit.clear()
        self._image_gone(emit=False)
        self.preview_status.setText("The image was removed from the map. Choose an image to start again.")

    def _image_gone(self, emit=True):
        self._preview_key = None
        self.reset_results()
        self._detected = {"kind": "none", "bands": [], "count": 0, "named": False}
        self.ortho_type.blockSignals(True)
        self.ortho_type.setCurrentIndex(0)
        self.ortho_type.blockSignals(False)
        self._update_imagery_options()
        self.preview_status.setText("The image is shown on the map as soon as you choose it.")
        if emit:
            self.reset_requested.emit()

    def reset_results(self):
        """Back to a clean start: nothing from the previous image is left in the panel."""
        if self.curve_dialog is not None:
            self.curve_dialog.close()
            self.curve_dialog = None
        if self._locked():
            self._set_locked(False)
        self._show_weeds_status("")
        self.result = {}
        self._one_threshold_result = None
        self.curve_points = []
        self._update_label_source()
        self.pale_frame.setVisible(False)
        self.pale_layer_removed()
        self._close_pale_card()
        if hasattr(self, "label_status"):  # the labels belong to the previous image: start the Labels tab afresh
            self._label_edit_done()
            self._label_info = None
            for b, _ in self._label_edit_buttons:
                b.setEnabled(False)
            self.label_progress.setValue(0)
            self.label_progress.setFormat("Ready")
            self.label_status.setText("Choose the image on tab 1, then Create labels.")
            self.label_preview.setText("")
            self.label_write_status.setText("")
            self.label_edit_status.setText("Create the points first.")
            self._refresh_goal_buttons()
        self.threshold_slider.blockSignals(True)
        self.threshold_slider.setValue(50)
        self.threshold_slider.blockSignals(False)
        self.threshold_slider.setEnabled(False)
        self.threshold_value.setText("—")
        self.canopy_value.setText("—")
        self.suggestion_label.setText("Run PPE to get a suggested threshold for this image.")
        self.suggestion_button.setVisible(False)
        self.suggestion_button.setEnabled(False)
        for button in (
            self.curve_button,
            self.apply_button,
            self.review_button,
            self.export_bands_button,
            self.export_vis_button,
            self.export_all_button,
            self.aoi_export_button,
            self.other_button,
        ):
            button.setEnabled(False)
        self.progress.setValue(0)
        self.progress.setFormat("Ready")
        self.export_progress.setValue(0)
        self.export_progress.setFormat("Ready")
        self.aoi_progress.setValue(0)
        self.aoi_progress.setFormat("Ready")
        self._clear_crops(remove_layer=True)
        self._reset_field_info()
        self.run_summary.setText("No mask generated yet.")
        self.applied_status.setText("Run PPE first; the mask can then be reviewed here.")
        self.export_status.setText("Finalize the mask on tab 3 before exporting.")
        self.other_status.setText("Finalize the mask first.")
        self.aoi_status.setText("Finalize the mask on tab 3 before exporting plot statistics.")
        self.aoi_path.clear()
        self._clear_plots("Choose the plot file: the plots appear on the map with their IDs so you can check them.")
        self.export_path.clear()
        self.log_view.clear()
        self.hsi_grid_confirmed = False
        self.tabs.setCurrentIndex(0)

    def mask_layers_removed(self, vote_removed):
        """PPE result layers were deleted in the Layers panel."""
        if vote_removed and self.result:
            self.threshold_slider.setEnabled(False)
            self.applied_status.setText(
                "The live preview layer was removed from the map. Run PPE again to review the mask."
            )

    def _source_error(self, config):
        mode = config["source_mode"]
        if mode == "stacked" and not os.path.isfile(config["stacked_path"]):
            return "no file"
        if mode == "folder" and not os.path.isdir(config["folder_path"]):
            return "no folder"
        if mode == "bands" and (
            not config["bands"] or any(not os.path.isfile(path) for path in config["bands"].values())
        ):
            return "no band files"
        return ""

    def _request_preview(self):
        """Ask for the chosen image to be shown on the map. Called whenever the source or the way
        its bands are read changes; does nothing if that image is already shown."""
        config = self.build_config("preview")
        if self._source_error(config):
            if self._preview_key is not None and not self._has_source():
                self._image_gone()
            return
        key = repr(
            [
                config[k]
                for k in (
                    "source_mode",
                    "stacked_path",
                    "folder_path",
                    "ortho_type",
                    "rgb_order",
                    "hsi_min_wavelength",
                    "hsi_max_wavelength",
                    "hsi_interval",
                )
            ]
            + [sorted(config["bands"].items()), sorted((config.get("folder_bands") or {}).items())]
        )
        if key == self._preview_key or self.receivers(self.preview_requested) == 0:
            return
        if self._preview_key is not None or self.result:
            # A different image (or the same file read another way): start afresh.
            self._preview_key = None
            self.reset_results()
            self.reset_requested.emit()
            self._set_export_default_from_source()
        self._preview_key = key
        config["preview_key"] = key
        self.preview_status.setText("Reading the image…")
        if not self._busy:
            self.show_busy("preview")
        self.preview_requested.emit(config)

    # ---- 4.16.1: images with a local (Pix4D) coordinate system ---------------------------------------
    def _crs_fix_box(self):
        box = QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 4, 0, 0)
        column.setSpacing(4)
        self.crs_note = QLabel("")
        self.crs_note.setWordWrap(True)
        self.crs_note.setMinimumWidth(1)
        column.addWidget(self._note(self.crs_note))
        self.crs_zone = QComboBox()
        for hemi, base in (("N", 32600), ("S", 32700)):
            for zone in range(1, 61):
                self.crs_zone.addItem("WGS 84 / UTM zone {}{}".format(zone, hemi), base + zone)
        last = int(self.settings.value("ppe_qgis/utm_epsg", 32617) or 32617)
        self.crs_zone.setCurrentIndex(max(0, self.crs_zone.findData(last)))
        self.crs_zone.setToolTip("The UTM zone the field lies in (most of Georgia, USA: 17N; west Georgia: 16N).")
        self.crs_use = QPushButton("Use this zone")
        self.crs_use.setProperty("secondary", True)
        self.crs_undo = QPushButton("Back to the file's own system")
        self.crs_undo.setProperty("secondary", True)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.crs_zone, 1)
        row.addWidget(self.crs_use)
        column.addLayout(row)
        column.addWidget(self.crs_undo)
        self.crs_use.clicked.connect(self._use_utm_zone)
        self.crs_undo.clicked.connect(self._undo_utm_zone)
        self.crs_box = box
        box.setVisible(False)
        return box

    def _georefs(self):
        try:
            return json.loads(self.settings.value("ppe_qgis/georef", "{}") or "{}")
        except Exception:
            return {}

    def _georef_for(self, path):
        entry = self._georefs().get(os.path.abspath(path)) if path else None
        if entry and os.path.isfile(entry.get("vrt", "")) and os.path.isfile(path):
            return entry
        return None

    @staticmethod
    def local_crs_info(path):
        """(is_local, looks_like_utm) for a raster: a local/engineering CRS has no datum, so it cannot be placed on
        the earth; UTM-like numbers (easting 100-900 km, northing 0-10 000 km) suggest it is UTM without the label."""
        try:
            ds = gdal.Open(path)
        except Exception:
            return False, False
        if ds is None:
            return False, False
        wkt = ds.GetProjection() or ""
        upper = wkt.lstrip().upper()
        is_local = upper.startswith(("ENGCRS", "ENGINEERINGCRS", "LOCAL_CS", "LOCALCS"))
        gt = ds.GetGeoTransform()
        x, y = gt[0] + gt[1] * ds.RasterXSize / 2.0, gt[3] + gt[5] * ds.RasterYSize / 2.0
        return is_local, (100000 <= x <= 900000 and 0 <= y <= 10000000)

    def _show_crs_fix(self):
        path = self.stacked_path.text().strip() if self.source_mode.currentData() == "stacked" else ""
        is_local, utm_like = self.local_crs_info(path) if path and os.path.isfile(path) else (False, False)
        georef = self._georef_for(path) if path else None
        self.crs_box.setVisible(bool(is_local or georef))
        if not (is_local or georef):
            return
        if georef:
            index = self.crs_zone.findData(int(georef["epsg"]))
            self.crs_note.setText(
                "Read as {} (EPSG:{}). The original file is not changed; masks and exports get this coordinate "
                "system, so they line up with basemaps and plot files.".format(
                    self.crs_zone.itemText(index) if index >= 0 else "UTM", georef["epsg"]
                )
            )
        else:
            self.crs_note.setText(
                "This image has no real coordinate system (a local one, as Pix4D writes), so QGIS cannot place it on"
                " the earth or line it up with basemaps and plot files."
                + (
                    " Its coordinates look like UTM metres: choose the UTM zone it was flown in."
                    if utm_like
                    else " Its coordinates do not look like UTM; assign the right system in QGIS (Raster > Projections"
                    " > Assign Projection) if you know it."
                )
            )
        for w in (self.crs_zone, self.crs_use):
            w.setVisible(not georef and utm_like)
        self.crs_undo.setVisible(bool(georef))

    def _use_utm_zone(self):
        path = self.stacked_path.text().strip()
        if not path or not os.path.isfile(path):
            return
        epsg = int(self.crs_zone.currentData())
        folder = self.work_path.text().strip() or self.output_path.text().strip() or os.path.dirname(path)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(os.path.basename(path))[0])
        vrt = os.path.join(folder, "ppe_georef", "{}_epsg{}.vrt".format(stem, epsg))
        try:
            os.makedirs(os.path.dirname(vrt), exist_ok=True)
            out = gdal.Translate(vrt, path, format="VRT", outputSRS="EPSG:{}".format(epsg))
            if out is None:
                raise RuntimeError("GDAL could not write {}".format(vrt))
            out = None
        except Exception as err:
            QMessageBox.warning(self, "Plant Pixel Extractor", "The UTM zone could not be used: {}".format(err))
            return
        georefs = self._georefs()
        georefs[os.path.abspath(path)] = {"vrt": vrt, "epsg": epsg}
        self.settings.setValue("ppe_qgis/georef", json.dumps(georefs))
        self.settings.setValue("ppe_qgis/utm_epsg", epsg)
        self.append_log("Coordinate system: {} read as EPSG:{} (through {}).".format(path, epsg, vrt))
        self._show_crs_fix()
        self._request_preview()

    def _undo_utm_zone(self):
        path = self.stacked_path.text().strip()
        georefs = self._georefs()
        georefs.pop(os.path.abspath(path), None)
        self.settings.setValue("ppe_qgis/georef", json.dumps(georefs))
        self._show_crs_fix()
        self._request_preview()

    def set_preview(self, result):
        if not self._busy:
            self.show_busy("preview", False)
        if hasattr(self, "crs_box"):
            self._show_crs_fix()
        sources = [p for p in result.get("rgb_sources") or [] if p] or [result.get("rgb_path")]
        self._image_grid_path = sources[0] if sources and sources[0] else None
        if self.aoi_path.text().strip():
            self._load_plots(self.aoi_path.text().strip(), self.aoi_layer.currentData())
        names = {"blue": "blue", "green": "green", "red": "red", "re": "red edge", "nir": "NIR"}
        found = ", ".join(names.get(b, b) for b in result.get("source_bands", []))
        mode = result.get("display_mode", "true colour")
        hint = {"true colour": "", "false colour (NIR, red, green)": " Plants look red, soil grey-blue."}.get(
            mode, " Plants look bright, soil darker."
        )
        self.preview_status.setText("On the map now: {}.{}\nBands found: {}.".format(mode, hint, found))

    def set_preview_failed(self, message):
        if not self._busy:
            self.show_busy("preview", False)
        self._preview_key = None
        self.preview_status.setText("The image could not be shown yet: {}".format(message))

    def _configure_hsi_if_needed(self, path):
        if not path or not os.path.isfile(path):
            return True
        try:
            with open(path, "rb") as h:
                _ = h.read(16)
        except (TimeoutError, OSError) as err:
            if getattr(err, "errno", None) == 60 or "timed out" in str(err).lower():
                fname = os.path.basename(path)
                parent = os.path.dirname(os.path.abspath(path))
                QMessageBox.warning(
                    self,
                    "Cloud File Needs Local Download",
                    "'{fname}' is an online-only placeholder managed by OneDrive or iCloud Files On-Demand, "
                    "and macOS timed out waiting to download it.\n\n"
                    "To fix this in 10 seconds:\n"
                    "1. Open Finder at: {parent}\n"
                    "2. Right-click on '{fname}'\n"
                    "3. Click 'Always Keep on This Device' and wait for the download to complete.\n"
                    "4. Then select it again in PPE.".format(fname=fname, parent=parent),
                )
                return False
        try:
            ds = gdal.Open(path)
        except Exception:
            ds = None
        if ds is None:
            QMessageBox.warning(self, "Unreadable raster", "QGIS/GDAL could not open the selected raster.")
            return False
        is_hsi = ds.RasterCount > 15
        if not is_hsi:
            self.hsi_grid_confirmed = False
            return True
        values = dataset_wavelengths(ds, {})
        known = sorted(value for value in values if value is not None)
        minimum = known[0] if len(known) == ds.RasterCount else self.hsi_min_wavelength.value()
        maximum = known[-1] if len(known) == ds.RasterCount else self.hsi_max_wavelength.value()
        differences = [b - a for a, b in zip(known, known[1:]) if b > a]
        interval = median(differences) if len(known) == ds.RasterCount and differences else self.hsi_interval.value()
        dialog = HSIWavelengthDialog(ds.RasterCount, minimum, maximum, interval, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        self.hsi_min_wavelength.setValue(dialog.minimum.value())
        self.hsi_max_wavelength.setValue(dialog.maximum.value())
        self.hsi_interval.setValue(dialog.interval.value())
        self.hsi_grid_confirmed = True
        return True

    def _browse_directory(self, target):
        if target is self.folder_path and not self._allow_source_change(target):
            return
        path = QFileDialog.getExistingDirectory(self, "Select folder", target.text())
        if (
            path
            and target is self.folder_path
            and os.path.normpath(path) == os.path.normpath(target.text().strip() or ".")
        ):
            return
        if path:
            target.setText(path)
            if target is self.folder_path:
                self._set_export_default(path)
                self._choose_folder_files(path)
                self._refresh_source_detection()

    def _set_export_default_from_source(self):
        mode = self.source_mode.currentData()
        if mode == "stacked":
            base = os.path.dirname(self.stacked_path.text().strip())
        elif mode == "folder":
            base = self.folder_path.text().strip()
        else:
            paths = [e.text().strip() for e in self.band_edits.values() if e.text().strip()]
            base = os.path.dirname(paths[0]) if paths else ""
        if base:
            self._set_export_default(base)

    def _set_export_default(self, source_directory):
        if source_directory and not self.export_path.text().strip():
            self.export_path.setText(os.path.join(source_directory, "PPE_exports"))

    def _ensure_export_default(self):
        if self.export_path.text().strip():
            return
        mode = self.source_mode.currentData()
        if mode == "stacked":
            base = os.path.dirname(self.stacked_path.text().strip())
        elif mode == "folder":
            base = self.folder_path.text().strip()
        else:
            paths = [edit.text().strip() for edit in self.band_edits.values() if edit.text().strip()]
            base = os.path.dirname(paths[0]) if paths else ""
        self._set_export_default(base)

    def _default_output(self):
        project_home = QgsProject.instance().homePath()
        base = project_home if project_home else os.path.expanduser("~/Documents")
        return os.path.join(base, "PPE-QGIS")

    def _default_work(self):
        base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
        if not base:
            base = os.path.expanduser("~/Library/Caches")
        return os.path.join(base, "PPE-QGIS")

    def _restore_settings(self):
        prefix = "ppe_qgis/"
        self.output_path.setText(self.settings.value(prefix + "output", self._default_output(), type=str))
        self.work_path.setText(self.settings.value(prefix + "work", self._default_work(), type=str))
        self.rgb_order.setCurrentIndex(
            max(0, self.rgb_order.findData(self.settings.value(prefix + "rgb_order", "rgb", type=str)))
        )
        self.hsi_min_wavelength.setValue(self.settings.value(prefix + "hsi_min_wavelength", 0.0, type=float))
        self.hsi_max_wavelength.setValue(self.settings.value(prefix + "hsi_max_wavelength", 0.0, type=float))
        self.hsi_interval.setValue(self.settings.value(prefix + "hsi_interval", 0.0, type=float))
        self.export_path.setText("")
        self._apply_goal("mask")  # PPE always opens on the Plant mask goal; the user changes it when needed

    def _save_settings(self):
        prefix = "ppe_qgis/"
        self.settings.setValue(prefix + "output", self.output_path.text().strip())
        self.settings.setValue(prefix + "work", self.work_path.text().strip())
        self.settings.setValue(prefix + "rgb_order", self.rgb_order.currentData())
        self.settings.setValue(prefix + "hsi_min_wavelength", self.hsi_min_wavelength.value())
        self.settings.setValue(prefix + "hsi_max_wavelength", self.hsi_max_wavelength.value())
        self.settings.setValue(prefix + "hsi_interval", self.hsi_interval.value())
        self.settings.setValue(prefix + "goal", getattr(self, "_goal", "mask"))

    def build_config(self, action="run"):
        self._ensure_export_default()
        mode = self.source_mode.currentData()
        bands = {key: edit.text().strip() for key, edit in self.band_edits.items() if edit.text().strip()}
        ortho_type = self.ortho_type.currentData()
        is_hsi_selected = ortho_type == "hsi"
        config = {
            "action": action,
            "source_mode": mode,
            "stacked_path": self.stacked_path.text().strip(),
            "folder_path": self.folder_path.text().strip(),
            "folder_bands": self._current_folder_bands() if mode == "folder" else None,
            "bands": bands,
            "output_dir": self.output_path.text().strip(),
            "work_dir": self.work_path.text().strip(),
            "ortho_type": ortho_type,
            "rgb_order": self.rgb_order.currentData(),
            "hsi_min_wavelength": self.hsi_min_wavelength.value() if is_hsi_selected else 0.0,
            "hsi_max_wavelength": self.hsi_max_wavelength.value() if is_hsi_selected else 0.0,
            "hsi_interval": self.hsi_interval.value() if is_hsi_selected else 0.0,
            "hsi_grid_confirmed": self.hsi_grid_confirmed if is_hsi_selected else False,
            # Fixed settings (there is no Advanced settings card): threads are chosen by the
            # engine from the computer's cores and free memory, thresholds follow local
            # conditions, the four original methods vote, and the shadow and algae guards are
            # always on (the colour guard switches itself on for camera RGB images).
            "threads": self.thread_count,
            "adaptation_mode": "adaptive",
            "half_mixture": False,
            "sample_size": 100000,
            "initial_threshold": 0.5,
            "bright_guard": False,
            "shadow_guard": True,
            "biofilm_guard": True,
        }
        if hasattr(self, "zonal_check") and self.zonal_check.isChecked():  # 4.14.0: zones, the user's choice
            config["zones"] = self.zone_count.value()
        if getattr(self, "_plots_loaded_from", None):  # 4.14.0: the plot file of the Run / Plots tab
            config["plot_path"] = self._plots_loaded_from
            config["plot_layer"] = self.aoi_layer.currentData()
        config["field_info"] = self.field_info()
        # 4.6.6: each image gets its own folder in the output folder (as a batch image does), so two
        # images never overwrite each other's mask, count or labels. The batch keeps its own layout.
        name = self.image_name()
        georef = self._georef_for(config["stacked_path"]) if mode == "stacked" else None
        if georef:  # 4.16.1: a local-CRS image read through a VRT with the UTM zone the user chose
            config["georef_from"] = config["stacked_path"]
            config["assigned_crs"] = "EPSG:{}".format(georef["epsg"])
            config["stacked_path"] = georef["vrt"]
        if name and config["output_dir"] and not action.startswith("batch"):
            config["output_root"] = config["output_dir"]
            config["output_dir"] = os.path.join(config["output_dir"], name)
        if action == "apply":
            config.update(
                {
                    "vote_path": self.result.get("vote_path", ""),
                    "threshold": self.threshold(),
                    "run_dir": self.result.get("run_dir", config["output_dir"]),
                    "suggestion": self.result.get("suggestion") or {},
                    "chosen_layers": self.result.get("chosen_layers") or [],
                    "pale_plant_pct": self.result.get("pale_plant_pct"),
                    "findings_path": self.result.get("findings_path", ""),
                    "clip_codes": self.clip_codes(),
                    "add_codes": self.add_codes(),
                    "findings_shares": {
                        self.FINDING_TEXT[k][1]: round(v, 3) for k, v in self.finding_shares_now().items()
                    },
                    "pale_path": self.result.get("pale_plant_path", ""),
                }
            )
            if self.batch and self.batch.get("open"):
                entry = self._batch_entry(self.batch["open"])
                if entry:
                    config["output_dir"] = entry["output_dir"]  # a batch image's mask goes to its own folder
            if self.zone_info:
                config.update(
                    {
                        "zone_path": self.zone_info["zone_path"],
                        "zone_thresholds": self.zone_thresholds(),
                        "zone_names": [
                            row["name"].text().strip() or "crop {}".format(i + 1)
                            for i, row in enumerate(self.zone_info["rows"])
                        ],
                        # 4.15.0: smooth borders between PPE's crop zones; row-aware zones
                        "zone_bare": [bool(row.get("bare")) for row in self.zone_info["rows"]],
                        "zone_blend_m": (
                            ZONE_BLEND_M if self._zones_shown() and self.zone_blend_check.isChecked() else 0.0
                        ),
                        "follow_rows": bool(self.zone_info.get("rows_path")),
                        "rows_path": self.zone_info.get("rows_path", ""),
                    }
                )
        elif action.startswith("export"):
            config.update(
                {
                    "mask_path": self.result.get("mask_path", ""),
                    "export_dir": self.export_path.text().strip(),
                    "aoi_path": self.aoi_path.text().strip(),
                    "aoi_id_field": self.aoi_id_field.currentData(),
                    "aoi_layer": self.aoi_layer.currentData() or "",
                    "threshold": self.result.get("applied_threshold"),
                    "run_record": self.result.get("run_record", ""),
                    "zone_path": self.result.get("zone_path", "") if self.result.get("crops") else "",
                    "zone_names": [c["crop"] for c in self.result.get("crops") or []],
                    "zone_thresholds": self.result.get("zone_thresholds") or [],
                    "pale_path": self.result.get("pale_plant_path", ""),
                    "left_out": list((self.result.get("left_out") or {}).keys()),
                    "added": list((self.result.get("added") or {}).keys()) if self.result.get("added_pixels") else [],
                }
            )
        return config

    def image_name(self):
        """A short, file-safe name of the chosen image: the file name without extension (one file), or
        the folder name (a folder of band files, or separate band files)."""
        mode = self.source_mode.currentData()
        if mode == "stacked":
            path = self.stacked_path.text().strip()
            name = os.path.splitext(os.path.basename(path))[0] if path else ""
        elif mode == "folder":
            name = os.path.basename(self.folder_path.text().strip().rstrip("/\\"))
        else:
            paths = [e.text().strip() for e in self.band_edits.values() if e.text().strip()]
            name = os.path.basename(os.path.dirname(paths[0])) if paths else ""
        import re

        return re.sub(r"[^A-Za-z0-9._ -]+", "_", name).strip(" .") or ""

    def validate_config(self, config):
        if not config["output_dir"]:
            return "Select an output folder."
        if not config["work_dir"]:
            return "Select a fast local working-cache folder."
        if config["action"] == "apply":
            if not os.path.isfile(config.get("vote_path", "")):
                return "The vote-fraction raster is missing. Generate the mask again."
            return ""
        if config["action"].startswith("export"):
            if not os.path.isfile(config.get("mask_path", "")):
                return "Finalize the reviewed mask before exporting plant-only rasters."
            if not config.get("export_dir"):
                return "Select an export folder."
            if config["action"] == "export_aoi" and not os.path.isfile(config.get("aoi_path", "")):
                return "Select the plot boundary file on tab 5."
            return ""
        mode = config["source_mode"]
        if mode == "stacked" and not os.path.isfile(config["stacked_path"]):
            return "Select a valid stacked GeoTIFF."
        if mode == "folder" and not os.path.isdir(config["folder_path"]):
            return "Select a valid folder containing band rasters."
        if mode == "bands":
            missing_files = [key for key, path in config["bands"].items() if not os.path.isfile(path)]
            if missing_files:
                return "These band paths are invalid: {}.".format(", ".join(missing_files))
            if len(config["bands"]) < 1:
                return "Select at least one individual band raster."
        return ""

    # ---- optional information about the field (tab 1) --------------------------------------
    STAGES = ("Not given", "Early / vegetative", "Closed canopy", "Flowering / tasselling", "Drying down / senescence")

    def _field_info_box(self):
        box = QWidget()
        form = self._form(box)
        hint = QLabel(
            "Optional. Saved with the results (ppe_run_record.json and the plot CSV files) so runs can be "
            "compared later. The growth stage also gives a tip on the Review tab. List the crops on the "
            "Review tab, where each can get its own area and slider."
        )
        hint.setWordWrap(True)
        hint.setObjectName("ppeHint")
        form.addRow(hint)
        self.field_stage = QComboBox()
        for text in self.STAGES:
            self.field_stage.addItem(text)
        form.addRow("Growth stage", self.field_stage)
        self.field_planting = QLineEdit()
        self.field_planting.setPlaceholderText("YYYY-MM-DD")
        form.addRow("Planting date", self.field_planting)
        self.field_flight = QLineEdit()
        self.field_flight.setPlaceholderText("YYYY-MM-DD")
        form.addRow("Flight date", self.field_flight)
        self.field_irrigation = QComboBox()
        for text in ("Not given", "Irrigated or wet soil", "Dry soil"):
            self.field_irrigation.addItem(text)
        form.addRow("Soil moisture", self.field_irrigation)
        self.field_weeds = QComboBox()
        for text in ("Not given", "Few weeds", "Some weeds", "Many weeds"):
            self.field_weeds.addItem(text)
        form.addRow("Weeds", self.field_weeds)
        self.field_notes = QLineEdit()
        self.field_notes.setPlaceholderText("Variety, row spacing, anything else")
        form.addRow("Notes", self.field_notes)
        return box

    def field_info(self):
        def pick(combo):
            return "" if combo.currentIndex() == 0 else combo.currentText()

        crops = [row["name"].text().strip() for row in self.crop_rows if row["name"].text().strip()]
        info = {
            "crops": crops,
            "growth_stage": pick(self.field_stage),
            "planting_date": self.field_planting.text().strip(),
            "flight_date": self.field_flight.text().strip(),
            "irrigation": pick(self.field_irrigation),
            "weeds": pick(self.field_weeds),
            "notes": self.field_notes.text().strip(),
        }
        return {key: value for key, value in info.items() if value}

    def _reset_field_info(self):
        for combo in (self.field_stage, self.field_irrigation, self.field_weeds):
            combo.setCurrentIndex(0)
        for edit in (self.field_planting, self.field_flight, self.field_notes):
            edit.clear()

    def _update_stage_tip(self):
        stage = self.field_stage.currentText()
        if "Flowering" in stage:
            self.stage_tip.setText(
                "Flowering / tasselling: tassels and flowers are plant material but not green, so many get "
                "few plant votes. On a corn field at tasselling a threshold near 0.30 kept them without "
                "letting soil in. Check on the map."
            )
            self.stage_tip.setVisible(True)
        elif "Drying" in stage:
            self.stage_tip.setText(
                "Drying down: yellow and brown leaves get fewer plant votes; a lower threshold keeps more "
                "of them. Check on the map."
            )
            self.stage_tip.setVisible(True)
        else:
            self.stage_tip.setVisible(False)
        self._update_pale_card()
        if self.pale_frame.isVisible():
            self.stage_tip.setVisible(False)

    # ---- pale plant parts (tassels, flowers, heads...): information only (Review tab) ----------
    # ---- What PPE found (4.1): simple notes, each can be left out of the mask and put back -------
    FINDING_SHOW = 0.2  # a category is listed from this percent of the plant on
    FINDING_TEXT = {
        1: (
            "✿",
            "Plant parts that are not green",
            "Probably {parts}. They are plant; they drop out if you raise the slider.",
        ),
        2: (
            "◌",
            "Leaf edges over soil",
            "Edges of leaves where a little soil shows through, so they look paler. They are plant.",
        ),
        3: (
            "●",
            "Shaded leaves",
            (
                "Darker leaves under the top of the canopy or in shadow. They are plant: their NDVI is a leaf's (and,"
                " with a good NIR band, they reflect more near-infrared light than bare soil can). Without NIR: dark"
                " pixels whose strongest colour is still green."
            ),
        ),
        4: (
            "?",
            "Unclear",
            (
                "Too dark to tell soil from leaf (without NIR: dark and not green, mostly soil in shadow). You can"
                " leave them out of the mask."
            ),
        ),
        5: (
            "❧",
            "Dry or yellowing plant parts",
            (
                "Leaves inside the canopy that are drying or turning yellow-brown. They are plant; "
                "leave them out if you want only green plant."
            ),
        ),
        6: (
            "✚",
            "Faint plants in sparse spots",
            (
                "Where the canopy is thin (under 25 % plant in 3 m squares at the suggested threshold), small and pale"
                " plants get fewer votes. These are the pixels a threshold 0.20 lower adds there. On a field with a"
                " reference mask, adding them matched it better in the thin parts and over the whole field."
            ),
        ),
        7: (
            "✕",
            "Weeds between the rows",
            (
                "Plants between the crop rows, smaller than a typical crop plant. PPE found the rows and the plants"
                " behind the scenes, as the plant counter does. Check them with Review weeds on the map, then press −"
                " to take them out of the mask."
            ),
        ),
        8: (
            "✕",
            "Weeds inside the rows",
            (
                "Small plants crowding a crop plant in the row (closer than half the plant spacing "
                "and smaller than it). Some can be crop: check them with Review weeds on the map before you press −."
            ),
        ),
    }
    WEED_CODES = (7, 8)
    ADD_CODES = (6,)  # kinds PPE finds below the threshold on purpose; their share is what adding brings in
    # 4.6.5: every kind has both buttons, − Leave out of the mask and + Add to the mask

    def _pale_card(self):
        frame = QFrame()
        frame.setObjectName("paleCard")
        box = QVBoxLayout(frame)
        box.setContentsMargins(12, 8, 12, 8)
        box.setSpacing(6)
        # The header opens and closes the card; it starts closed, so only the header shows.
        self.pale_title = QToolButton()
        self.pale_title.setObjectName("paleTitle")
        self.pale_title.setCheckable(True)
        self.pale_title.setChecked(False)
        self.pale_title.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.pale_title.setArrowType(Qt.ArrowType.RightArrow)
        self.pale_title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.pale_title.setToolTip("Click to open or close the details")
        box.addWidget(self.pale_title)
        self.pale_body = QWidget()
        body = QVBoxLayout(self.pale_body)
        body.setContentsMargins(0, 2, 0, 2)
        body.setSpacing(8)
        intro = QLabel(
            "Nothing here changes the mask until you press <b>− Leave out</b> (takes that kind out of the mask) or <b>+"
            " Add</b> (puts in the pixels of that kind the slider leaves out). The live preview changes at once and"
            " keeps it so whatever the slider; <b>Finalize mask</b> writes the mask that way. Press the button again to"
            " undo."
        )
        intro.setObjectName("paleText")
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.TextFormat.RichText)
        body.addWidget(intro)
        self.finding_rows = {}
        for code in sorted(self.FINDING_TEXT):
            holder = QWidget()
            line = QVBoxLayout(holder)
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(2)
            title = QLabel("")
            title.setObjectName("findingTitle")
            title.setWordWrap(True)
            title.setTextFormat(Qt.TextFormat.RichText)
            note = QLabel("")
            note.setObjectName("paleText")
            note.setWordWrap(True)
            buttons_row = QHBoxLayout()
            buttons_row.setSpacing(6)
            minus = QPushButton("−  Leave out")
            plus = QPushButton("+  Add")
            minus.setToolTip("Take this kind out of the mask (the pixels of it the slider keeps).")
            plus.setToolTip("Put this kind into the mask (the pixels of it the slider leaves out).")
            for b, state in ((minus, "out"), (plus, "in")):
                b.setCheckable(True)
                b.setProperty("secondary", True)
                b.clicked.connect(lambda on, code=code, state=state: self._finding_choice(code, state if on else None))
                buttons_row.addWidget(b, 1)
            if code in self.ADD_CODES:
                minus.setVisible(False)  # faint plants sit below the threshold: nothing to leave out
            if code in self.WEED_CODES:
                plus.setVisible(False)  # weeds are already in the mask: nothing to add
            line.addWidget(title)
            line.addWidget(note)
            line.addLayout(buttons_row)
            body.addWidget(holder)
            holder.setVisible(False)
            self.finding_rows[code] = {"holder": holder, "title": title, "note": note, "minus": minus, "plus": plus}
            if code == max(self.WEED_CODES):  # 4.10.0: review the weeds piece by piece
                self.weed_review_box = QWidget()
                wl = QVBoxLayout(self.weed_review_box)
                wl.setContentsMargins(0, 0, 0, 0)
                wl.setSpacing(4)
                self.weed_review_button = QPushButton("✎  Review weeds on the map (click a plant: weed ↔ crop)")
                self.weed_review_button.setCheckable(True)
                self.weed_review_button.setProperty("secondary", True)
                self.weed_review_button.setToolTip(
                    "Click any plant piece on the map: a weed becomes crop again, a crop plant becomes a weed. "
                    "Click again to undo. Esc or this button to stop."
                )
                self.weed_review_button.toggled.connect(self._weed_review)
                self.weed_review_status = QLabel("")
                self.weed_review_status.setObjectName("paleText")
                self.weed_review_status.setWordWrap(True)
                wl.addWidget(self.weed_review_button)
                wl.addWidget(self.weed_review_status)
                body.addWidget(self.weed_review_box)
                self.weed_review_box.setVisible(False)
        self.clip_status = QLabel("")
        self.clip_status.setObjectName("paleText")
        self.clip_status.setWordWrap(True)
        self.clip_status.setVisible(False)
        body.addWidget(self.clip_status)
        # which checks could not run on this image, and why (a weak NIR band, missing bands, ...)
        self.findings_scope = QLabel("")
        self.findings_scope.setObjectName("paleText")
        self.findings_scope.setWordWrap(True)
        self.findings_scope.setVisible(False)
        body.addWidget(self.findings_scope)
        buttons = QHBoxLayout()
        self.pale_button = QPushButton("Show them on the map")
        self.pale_button.setCheckable(True)
        self.pale_button.setProperty("secondary", True)
        self.pale_button.toggled.connect(self._pale_button_toggled)
        self.put_back_button = QPushButton("Put all back")
        self.put_back_button.setProperty("secondary", True)
        self.put_back_button.setVisible(False)
        self.put_back_button.clicked.connect(self._put_all_back)
        buttons.addWidget(self.pale_button)
        buttons.addWidget(self.put_back_button)
        body.addLayout(buttons)
        box.addWidget(self.pale_body)
        self.pale_body.setVisible(False)
        self.pale_title.toggled.connect(self._pale_opened)
        frame.setVisible(False)
        self.pale_frame = frame
        return frame

    def _pale_opened(self, opened):
        self.pale_title.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow)
        self.pale_body.setVisible(bool(opened))

    def _close_pale_card(self):
        self.pale_title.setChecked(False)

    def _set_pale_style(self, full):
        self.pale_frame.setProperty("compact", not full)
        for widget in (self.pale_frame, self.pale_title):
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def _pale_button_toggled(self, on):
        self.pale_button.setText("Hide them from the map" if on else "Show them on the map")
        self.pale_layer_toggled.emit(bool(on))

    def pale_layer_removed(self):
        """The findings layer was deleted in the Layers panel (or by a new run)."""
        self.pale_button.blockSignals(True)
        self.pale_button.setChecked(False)
        self.pale_button.blockSignals(False)
        self.pale_button.setText("Show them on the map")

    def _early_stage(self):
        return self.field_stage.currentIndex() > 0 and "Early" in self.field_stage.currentText()

    def finding_shares_now(self):
        """Percent of the plant in each finding at the current threshold ({} without findings). Early in
        the season nothing pale is a flower or tassel, so plant parts count as leaf edges."""
        hist = (self.result or {}).get("findings_hist")
        if not hist:
            return {}
        shares = finding_shares(hist, self.threshold())
        import numpy as np

        h = np.asarray(hist)
        levels = h.shape[1] - 1
        start = int(np.ceil(max(0.0, self.threshold() - 0.05) * levels - 1e-9))
        plant = h[:, start:].sum()
        for code in self.ADD_CODES:  # what adding would bring in, as a share of the plant now
            shares[code] = 100.0 * h[code, :start].sum() / plant if code < h.shape[0] and plant else 0.0
        if self._early_stage():
            shares[2] += shares[1]
            shares[1] = 0.0
        return shares

    def finding_kinds(self):
        """The kinds listed on the card, for the map: [(code, [codes drawn])]. Early in the season
        plant parts are counted as leaf edges, so the leaf-edge layer draws both."""
        early = self._early_stage()
        kinds = []
        for code, row in self.finding_rows.items():
            if row["holder"].isHidden() or (early and code == 1):
                continue
            kinds.append((code, [1, 2] if (early and code == 2) else [code]))
        return kinds

    def finding_state(self, code):
        """'out' (left out of the mask), 'in' (added to the mask) or None for one kind."""
        row = self.finding_rows.get(code)
        if row is None:
            return None
        return "out" if row["minus"].isChecked() else ("in" if row["plus"].isChecked() else None)

    def set_finding_state(self, code, state):
        row = self.finding_rows.get(code)
        if row is None:
            return
        for b, st in ((row["minus"], "out"), (row["plus"], "in")):
            b.blockSignals(True)
            b.setChecked(state == st)
            b.blockSignals(False)

    def _finding_choice(self, code, state):
        """− or + pressed (or pressed again to undo): the two buttons of a kind exclude each other."""
        self.set_finding_state(code, state)
        self._clip_toggled(code, state is not None)

    def clip_codes(self):
        """Finding codes left out of the mask (leaf edges include plant parts early in the season)."""
        codes = [code for code in self.finding_rows if self.finding_state(code) == "out"]
        if 2 in codes and self._early_stage():
            codes.append(1)
        return sorted(set(codes))

    def add_codes(self):
        """Kinds added to the mask (4.6.5: any kind). Not with crop areas, which set their own thresholds."""
        if not hasattr(self, "finding_rows") or self.zone_info:
            return []
        codes = [code for code in self.finding_rows if self.finding_state(code) == "in"]
        if 2 in codes and self._early_stage():
            codes.append(1)
        return sorted(set(codes) - set(self.clip_codes()))

    def finding_below_now(self):
        """Percent more plant each kind would add: its pixels below the threshold, as a share of the plant now."""
        hist = (self.result or {}).get("findings_hist")
        if not hist:
            return {}
        import numpy as np

        h = np.asarray(hist)
        levels = h.shape[1] - 1
        start = int(np.ceil(max(0.0, self.threshold() - 0.05) * levels - 1e-9))
        plant = h[:, start:].sum()
        out = {c: 100.0 * h[c, :start].sum() / plant if c < h.shape[0] and plant else 0.0 for c in self.FINDING_TEXT}
        if self._early_stage():
            out[2] += out.get(1, 0.0)
            out[1] = 0.0
        return out

    def added_pixels_now(self):
        hist = (self.result or {}).get("findings_hist")
        if not hist or not self.add_codes():
            return 0
        import numpy as np

        hist = np.asarray(hist)
        levels = hist.shape[1] - 1
        start = int(np.ceil(max(0.0, self.threshold() - 0.05) * levels - 1e-9))
        return int(sum(hist[c, :start].sum() for c in self.add_codes() if c < hist.shape[0]))

    def _clip_toggled(self, code, on):
        """A kind was ticked or unticked: the live preview drops (or takes back) those pixels at once,
        at every threshold. Nothing is written until Finalize mask."""
        self._threshold_changed(self.threshold_slider.value())
        self._update_clip_status()
        if self.result.get("vote_path"):
            self.crop_preview_changed.emit()

    def _put_all_back(self):
        for code in self.finding_rows:
            self.set_finding_state(code, None)
        self._clip_toggled(0, False)

    def _show_clip_result(self, result):
        """After Finalize: what was left out, counted in the mask file itself."""
        if not hasattr(self, "clip_status"):
            return
        left = result.get("left_out") or {}
        added = int(result.get("added_pixels") or 0)
        if left or added:
            parts = []
            if added:
                parts.append("{:,} pixels added ({})".format(added, ", ".join(result.get("added") or {})))
            if left:
                parts.append(
                    "{:,} pixels left out ({})".format(
                        int(result.get("left_out_pixels") or 0),
                        ", ".join("{} {:,}".format(name, int(px)) for name, px in left.items()),
                    )
                )
            self.clip_status.setText(
                "✔ Finalized at {:.2f}: {}.\nCanopy {:.1f} % → {:.1f} %.".format(
                    float(result.get("threshold") or self.threshold()),
                    "; ".join(parts),
                    float(result.get("canopy_before_clip_pct") or 0.0),
                    float(result.get("canopy_pct") or 0.0),
                )
            )
            self.clip_status.setVisible(True)

    def left_out_pixels_now(self):
        """Exact number of plant pixels the ticked kinds take out at the current threshold
        (None with crop areas, where each area has its own threshold)."""
        hist = (self.result or {}).get("findings_hist")
        if not hist or self.zone_info:
            return None
        import numpy as np

        hist = np.asarray(hist)
        levels = hist.shape[1] - 1
        start = int(np.ceil(max(0.0, self.threshold() - 0.05) * levels - 1e-9))
        return int(sum(hist[c, start:].sum() for c in self.clip_codes() if c < hist.shape[0]))

    def _update_clip_status(self):
        names = [self.FINDING_TEXT[c][1].lower() for c in self.clip_codes() if c in self.FINDING_TEXT]
        added = [self.FINDING_TEXT[c][1].lower() for c in self.add_codes()]
        lines = []
        if added:
            below = self.finding_below_now()
            lines.append(
                "Added to the live preview: {} ({:,} pixels, {:.1f} % more plant at {:.2f}). They stay in whatever the"
                " slider; Finalize mask writes them into the mask.".format(
                    ", ".join(added),
                    self.added_pixels_now(),
                    sum(below.get(c, 0.0) for c in self.add_codes()),
                    self.threshold(),
                )
            )
        if names:
            shares = self.finding_shares_now()
            left = sum(shares.get(c, 0.0) for c in self.clip_codes())
            pixels = self.left_out_pixels_now()
            text = (
                "Left out of the live preview: {} ({}{:.1f} % of the plant at {:.2f}). Move the slider: they stay out. "
                "Finalize mask writes them out of the mask.".format(
                    ", ".join(names),
                    "{:,} pixels, ".format(pixels) if pixels is not None else "about ",
                    left,
                    self.threshold(),
                )
            )
            lines.append(text)
        self.clip_status.setText("\n".join(lines))
        self.clip_status.setVisible(bool(lines))
        self.put_back_button.setVisible(bool(lines))

    def _weeds_found(self):
        w = (self.result or {}).get("weeds") or {}
        return bool(w.get("rows_found") and w.get("groups_path") and os.path.isfile(w["groups_path"]))

    def _locked(self):
        return getattr(self, "_lock_saved", None) is not None

    def _lockables(self):
        widgets = [self.threshold_slider, self.suggestion_button, self.apply_button]
        for name in (
            "same_threshold",
            "add_crop_button",
            "weed_review_button",
            "field_stage",
            "zonal_check",
            "zone_count",
            "zone_button",
            "zone_undo_button",
            "zone_blend_check",
            "zone_rows_check",
            "zone_fix_button",
            "zone_load_button",
        ):
            if hasattr(self, name):
                widgets.append(getattr(self, name))
        for row in (self.zone_info or {}).get("rows", []) if getattr(self, "zone_info", None) else []:
            if row.get("slider") is not None:
                widgets.append(row["slider"])
            if row.get("suggest") is not None:
                widgets.append(row["suggest"])
        for row in getattr(self, "finding_rows", {}).values():
            widgets += [row["minus"], row["plus"]]
        return widgets

    def _set_locked(self, on, threshold=None):
        """Lock (after Finalize) or unlock everything on the Review tab that changes the mask."""
        if on:
            if self._locked():
                self._set_locked(False)
            if hasattr(self, "weed_review_button") and self.weed_review_button.isChecked():
                self.weed_review_button.setChecked(False)
            self._lock_saved = [(w, w.isEnabled()) for w in self._lockables()]
            for w, _ in self._lock_saved:
                w.setEnabled(False)
            self.lock_label.setText(
                "🔒 Mask finalized at {:.2f}. The threshold is locked, so the plant counter, labels, training data and "
                "exports all use this mask.".format(float(threshold if threshold is not None else self.threshold()))
            )
            self.lock_box.setVisible(True)
        else:
            for w, was in self._lock_saved or []:
                try:
                    w.setEnabled(was)
                except RuntimeError:  # a crop row was removed meanwhile
                    pass
            self._lock_saved = None
            self.lock_box.setVisible(False)
            r = self.result or {}
            idle = not getattr(self, "_busy", False)
            self.threshold_slider.setEnabled(bool(r.get("vote_path")))
            self.apply_button.setEnabled(idle and bool(r))
            self.suggestion_button.setEnabled(bool(r.get("suggestion")))
            if hasattr(self, "add_crop_button"):
                self.add_crop_button.setEnabled(idle and bool(r.get("vote_path")))
            if hasattr(self, "weed_review_button"):
                self.weed_review_button.setEnabled(self._weeds_found())
        self._update_label_source()

    def _unlock_clicked(self):
        answer = QMessageBox.question(
            self,
            "Change threshold",
            "Unlock the threshold to change the mask?\n\nThe finalized mask stays as it is until you press "
            "Finalize mask again. Plant counts, labels and exports already made from it are not changed.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._set_locked(False)

    def _weeds_pending(self):
        return bool(((self.result or {}).get("weeds") or {}).get("pending"))

    def _refresh_weeds_status(self):
        """The line at the top of Review: looking for weeds (background), what was found, or why not."""
        w = (self.result or {}).get("weeds")
        if not w:
            text = ""
        elif w.get("pending"):
            text = "PENDING"
        elif self._weeds_found():
            nb, ni = int(w.get("between") or 0), int(w.get("in_row") or 0)
            text = (
                "✓ Weeds found: {} between and {} inside the crop rows. Review them under What PPE found "
                "(tab 3 Review) and leave them out of the mask.".format(nb, ni)
                if nb + ni
                else "✓ Weeds checked: none found between or inside the crop rows."
            )
        else:
            note = str(w.get("note") or "no clear crop rows")
            text = (
                (note[0].upper() + note[1:] + ".")
                if note.startswith("weeds not")
                else "Weeds not marked: {}.".format(note)
            )
        self._show_weeds_status(text)

    def _show_weeds_status(self, text):
        holder = self.weeds_status.parentWidget()
        if text == "PENDING":
            self._weeds_started = time.monotonic()
            self._weeds_tick()
            self._weeds_timer.start()
        else:
            self._weeds_timer.stop()
            self.weeds_status.setText(text)
        self.weeds_status.setVisible(bool(text))
        holder.setVisible(bool(text))

    def _weeds_tick(self):
        """While the background weed search runs: the line moves, so it is clearly still working."""
        seconds = int(time.monotonic() - getattr(self, "_weeds_started", time.monotonic()))
        self.weeds_status.setText(
            "⏳ Looking for weeds between and inside the crop rows… {} s. You can keep working; the result "
            "shows here and under What PPE found.".format(seconds)
        )

    def set_weeds(self, result):
        """4.11.2: the weeds found in the background after the run join What PPE found."""
        r = self.result or {}
        if result.get("findings_path"):
            r.update(
                findings_path=result["findings_path"],
                pale_plant_path=result["findings_path"],
                findings_hist=result.get("findings_hist") or r.get("findings_hist"),
            )
        r["weeds"] = result.get("weeds") or {}
        if hasattr(self, "finding_rows"):
            self._update_pale_card()
            self._update_clip_status()
        w = r["weeds"]
        self._refresh_weeds_status()
        if hasattr(self, "weed_review_status") and not self._weeds_found():
            self.weed_review_status.setText("No weeds marked: {}.".format(w.get("note", "no clear crop rows")))

    def pale_shown(self):
        return hasattr(self, "pale_button") and self.pale_button.isChecked()

    def _weed_review(self, on):
        """Turn the weed review tool on or off (the map tool lives on the canvas)."""
        canvas = self.iface.mapCanvas() if self.iface is not None else None
        if not on:
            tool = getattr(self, "_weed_tool", None)
            self._weed_tool = None
            if canvas is not None and tool is not None and canvas.mapTool() is tool:
                prev = getattr(self, "_weed_prev_tool", None)
                if prev is not None:
                    canvas.setMapTool(prev)
                else:
                    canvas.unsetMapTool(tool)
            return
        r = self.result or {}
        if not self._weeds_found() or canvas is None:
            self.weed_review_button.blockSignals(True)
            self.weed_review_button.setChecked(False)
            self.weed_review_button.blockSignals(False)
            self.weed_review_status.setText("No weeds to review: PPE found no clear crop rows in this image.")
            return
        from .plant_edit import WeedReviewTool

        self._weed_prev_tool = canvas.mapTool()
        tool = WeedReviewTool(canvas, r["weeds"], r["findings_path"], r["vote_path"])
        tool.reviewed.connect(self._weed_reviewed)
        tool.done.connect(lambda: self.weed_review_button.setChecked(False))
        self._weed_tool = tool
        canvas.setMapTool(tool)
        canvas.setFocus()
        self.weed_review_status.setText(
            "Click a plant on the map: weed ↔ crop. Show them on the map first to see the weeds in colour."
        )

    def _weed_reviewed(self, r):
        """A piece was switched: the card's shares, the live preview and the found layers follow at once."""
        self.weed_review_status.setText(r.get("message", ""))
        if r.get("state") is None:
            return
        hist = (self.result or {}).get("findings_hist")
        if hist:
            for code, levels in r["hist_delta"].items():
                while code >= len(hist):
                    hist.append([0] * len(hist[0]))
                for lv, n in levels.items():
                    hist[code][lv] += n
        rev = self.result.setdefault("weeds_reviewed", {"to_crop": 0, "to_weed": 0})
        rev["to_crop" if r["state"] == "crop" else "to_weed"] += 1
        self.weed_review_status.setText(
            "{} Reviewed so far: {} weeds put back as crop, {} plants marked weed.".format(
                r["message"], rev["to_crop"], rev["to_weed"]
            )
        )
        from .layer_utils import reload_findings_layers

        reload_findings_layers()
        self._update_pale_card()
        self._update_clip_status()
        if self.result.get("vote_path"):
            self.crop_preview_changed.emit()

    def _update_pale_card(self):
        """The 'What PPE found' card: one short note per kind of pixel worth pointing out."""
        if hasattr(self, "weed_review_box"):
            pending = self._weeds_pending()
            self.weed_review_box.setVisible(self._weeds_found() or pending)
            self.weed_review_button.setEnabled(self._weeds_found() and not self._locked())
            if pending:
                self.weed_review_status.setText(
                    "Looking for weeds between and inside the crop rows… (in the background; "
                    "the weed kinds appear here in a few seconds)"
                )
        shares = self.finding_shares_now()
        if not shares:
            self.pale_frame.setVisible(False)
            return
        stage = self.field_stage.currentText() if self.field_stage.currentIndex() > 0 else ""
        crops = [row["name"].text().strip() for row in self.crop_rows if row["name"].text().strip()]
        parts = likely_parts(crops[0] if len(crops) == 1 else None, stage)[0]
        shown = []
        below = self.finding_below_now()
        for code, row in self.finding_rows.items():
            share = shares.get(code, 0.0)
            visible = share >= self.FINDING_SHOW or self.finding_state(code) is not None
            if code in self.WEED_CODES and self._weeds_found():
                visible = True  # always listed once rows were found
            row["holder"].setVisible(bool(visible))
            if visible:
                mark, name, note = self.FINDING_TEXT[code]
                rgb = {c: col for c, col, _n in FINDING_COLOURS}[code]
                # the square has the colour of this kind on the map (Show them on the map)
                row["title"].setText(
                    '<span style="color:#{:02x}{:02x}{:02x}; font-size:15px;">■</span>&nbsp;{}&nbsp;&nbsp;{}'
                    " — {}".format(
                        rgb[0],
                        rgb[1],
                        rgb[2],
                        mark,
                        name,
                        (
                            "adds {:.1f} % more plant".format(share)
                            if code in self.ADD_CODES
                            else (
                                "{:.2f} % of the plant".format(share)
                                if code in self.WEED_CODES
                                else "{:.1f} % of the plant · + would add {:.1f} %".format(share, below.get(code, 0.0))
                            )
                        ),
                    )
                )
                if self.zone_info:
                    note = note + " + Add is not available with crop areas: lower that crop's slider instead."
                row["plus"].setEnabled(not self.zone_info)
                row["note"].setText(note.format(parts=parts))
                shown.append(name)
        r = self.result or {}
        scope = []
        if r.get("findings_note"):
            scope.append(r["findings_note"][0].upper() + r["findings_note"][1:] + ".")
        for what, why in (r.get("findings_not_checked") or {}).items():
            scope.append("Not checked: {} ({}).".format(what, why))
        if r.get("weak_split_warning"):
            scope.insert(0, r["weak_split_warning"])
        if (r.get("sparse_spots") or {}).get("whole_field_thin"):
            scope.append(
                "Faint plants in sparse spots: not marked, because {:.0f} % of the 3 m squares are thin, so the whole"
                " field is thin: move the slider instead.".format(r["sparse_spots"]["squares_pct"])
            )
        self.findings_scope.setText("\n".join(scope))
        self.findings_scope.setVisible(bool(scope))
        self.findings_scope.setToolTip(
            "Each check runs when this image has the bands it needs; its references are measured on this image."
        )
        if not shown and not scope:
            self.pale_frame.setVisible(False)
            if self.pale_button.isChecked():
                self.pale_button.setChecked(False)
            return
        self._set_pale_style(True)
        self.pale_button.setVisible(bool(shown))
        self.pale_title.setText(
            "✿  What PPE found: {}".format(
                "{} thing{} to look at".format(len(shown), "" if len(shown) == 1 else "s")
                if shown
                else "nothing to look at"
            )
        )
        self.pale_title.setToolTip("; ".join(shown) + ". Click to open or close.")
        self._update_clip_status()
        self.pale_frame.setVisible(True)

    # ---- crops in this image: one outline and one slider per crop (Review tab) ------------------
    def _crops_hint(self):
        if not self.result.get("vote_path"):
            return (
                "Run PPE first. Then, for an image with more than one crop, add each crop and draw a rough outline"
                " around it."
            )
        return (
            "More than one crop in the image? Add each crop and draw a rough outline around it on the map "
            "(click the corners, right-click to finish, Esc to cancel). Each crop then gets its own slider; "
            "the slider above sets the rest of the image."
        )

    def _zonal_box(self):
        """4.14.0: zonal thresholds, the user's choice. PPE groups plots (or, without plots, areas) that look
        alike into N zones, fits each zone on its own and gives every zone its own slider."""
        frame = QFrame()
        frame.setObjectName("card")
        box = QVBoxLayout(frame)
        box.setContentsMargins(14, 12, 14, 12)
        box.setSpacing(6)
        title = QLabel("Zonal thresholds")
        title.setObjectName("cardTitle")
        box.addWidget(title)
        hint = QLabel(
            "For fields where one slider is not right everywhere, e.g. pale plots next to green ones. "
            "PPE splits the field into zones that look alike (palest to greenest; bare ground is one of them) and "
            "gives each zone its own slider, starting at PPE's suggestion for it. "
            "To change them: move a zone's slider, use Click to fix on a wrong spot, or set another number of zones "
            "and press Remake. "
            "Show zones on the map colours each zone, so you see which slider moves which part. "
            "↺ Back to one threshold undoes the zones at once."
        )
        hint.setWordWrap(True)
        hint.setObjectName("ppeHint")
        box.addWidget(hint)
        line = QHBoxLayout()
        line.setSpacing(6)
        self.zonal_check = QCheckBox("Use zones")
        self.zone_count = QSpinBox()
        self.zone_count.setRange(2, 12)
        self.zone_count.setValue(4)
        self.zone_count.setSuffix(" zones")
        self.zone_count.setToolTip(
            "How many zones on the map, bare ground (roads, alleys, edges) included: 4 to start; more for finer control"
        )
        self.zone_button = QPushButton("Make zones")
        self.zone_button.setProperty("secondary", True)
        self.zonal_check.setVisible(False)  # 4.17.0: Make zones is the switch; ↺ Back to one threshold undoes
        line.addWidget(self.zonal_check)
        line.addWidget(self.zone_count)
        line.addStretch(1)
        line.addWidget(self.zone_button)
        box.addLayout(line)
        self.zone_undo_button = QPushButton("↺ Back to one threshold")
        self.zone_undo_button.setProperty("secondary", True)
        self.zone_undo_button.setToolTip("Undo the zones: the result from before them comes back at once")
        self.zone_undo_button.setVisible(False)
        box.addWidget(self.zone_undo_button)
        self.zone_show_check = QCheckBox("Show zones on the map")
        self.zone_show_check.setChecked(True)
        self.zone_show_check.setToolTip(
            "Colour each zone on the map: yellow = palest, then green, teal, blue = greenest; grey = bare ground"
        )
        self.zone_show_check.setVisible(False)
        self.zone_show_check.toggled.connect(self._show_zone_layer)
        box.addWidget(self.zone_show_check)
        # 4.15.0: smooth borders, row-aware zones, click to fix, save and load
        self.zone_blend_check = QCheckBox("Smooth zone borders")
        self.zone_blend_check.setChecked(True)
        self.zone_blend_check.setToolTip(
            "Where two crop zones meet, their thresholds blend over {:.1f} m, so the finalized mask has no hard step"
            " at the border. Bare ground keeps its own threshold. The live preview shows hard borders.".format(
                ZONE_BLEND_M
            )
        )
        self.zone_blend_check.setVisible(False)
        self.zone_blend_check.toggled.connect(lambda _on: self._update_stale_note())
        box.addWidget(self.zone_blend_check)
        self.zone_rows_check = QCheckBox("Follow the crop rows")
        self.zone_rows_check.setToolTip(
            "PPE finds the row direction and spacing. Faint pixels on a row line count a little more, pixels between"
            " rows a little less. Where no rows show (closed canopy, roads) nothing changes. Takes a few seconds."
        )
        self.zone_rows_check.setVisible(False)
        self.zone_rows_check.toggled.connect(self._zone_rows_toggled)
        box.addWidget(self.zone_rows_check)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self.zone_fix_button = QPushButton("Click to fix")
        self.zone_fix_button.setProperty("secondary", True)
        self.zone_fix_button.setCheckable(True)
        self.zone_fix_button.setToolTip(
            "Click a spot on the map that PPE got wrong. Left click: it is a plant. Right click: it is soil. PPE moves"
            " only that zone's slider, just enough. Esc or click the button again to stop."
        )
        self.zone_fix_button.toggled.connect(self._zone_fix_toggled)
        self.zone_save_button = QPushButton("Save zones…")
        self.zone_save_button.setProperty("secondary", True)
        self.zone_save_button.setToolTip("Save the number of zones and every zone's slider, for the next flight")
        self.zone_save_button.clicked.connect(self._save_zone_settings)
        self.zone_load_button = QPushButton("Load zones…")
        self.zone_load_button.setProperty("secondary", True)
        self.zone_load_button.setToolTip("Use saved zone settings as the starting point for this image")
        self.zone_load_button.clicked.connect(self._load_zone_settings)
        tools.addWidget(self.zone_fix_button)
        tools.addWidget(self.zone_save_button)
        tools.addWidget(self.zone_load_button)
        box.addLayout(tools)
        self.zone_fix_status = QLabel("")
        self.zone_fix_status.setWordWrap(True)
        self.zone_fix_status.setObjectName("ppeHint")
        self.zone_fix_status.setVisible(False)
        box.addWidget(self.zone_fix_status)
        self.zonal_status = QLabel("")
        self.zonal_status.setWordWrap(True)
        self.zonal_status.setObjectName("ppeHint")
        self.zonal_status.setVisible(False)
        box.addWidget(self.zonal_status)
        self.zonal_check.toggled.connect(self._zonal_toggled)
        self.zone_count.valueChanged.connect(self._zonal_controls)
        self.zone_button.clicked.connect(self._make_zones_clicked)
        self.zone_undo_button.clicked.connect(self._undo_zones)
        self._zonal_controls()
        return frame

    def _zones_in_result(self):
        return len((self.result or {}).get("zones") or [])

    def _make_zones_clicked(self):
        """Make (or remake) the zones. Drawn crop areas are replaced: one way at a time."""
        if self.crop_rows and not any(row.get("zone") for row in self.crop_rows):
            answer = QMessageBox.question(
                self,
                "Make zones",
                "Zones replace the crop areas you drew (only one way is used at a time). Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.zonal_check.blockSignals(True)
        self.zonal_check.setChecked(True)
        self.zonal_check.blockSignals(False)
        self._make_zones()

    def _zonal_controls(self, *_args):
        on = True  # 4.17.0: no separate tick
        have = self._zones_in_result()
        ready = bool((self.result or {}).get("vote_path")) and not self._busy and not self._locked()
        self.zone_count.setEnabled(on and ready)
        self.zone_button.setText(("Remake with {} zones" if have else "Make {} zones").format(self.zone_count.value()))
        self.zone_button.setVisible(on)
        self.zone_button.setEnabled(on and ready and have != self.zone_count.value())
        # 4.14.1: undo is always one visible click while zones are on the map
        self.zone_undo_button.setVisible(bool(have))
        self.zone_undo_button.setEnabled(bool(have) and ready)
        self.zone_show_check.setVisible(bool(have))
        self.zonal_check.setEnabled(ready)
        self._zone_options_visible()

    def _zones_shown(self):
        return bool(getattr(self, "zone_info", None)) and any(row.get("zone") for row in self.crop_rows)

    def _zone_options_visible(self):
        """The zone options show while zones are on the map; Click to fix and Load also work without zones."""
        if not hasattr(self, "zone_blend_check"):
            return
        have = bool(self._zones_in_result())
        ready = bool((self.result or {}).get("vote_path")) and not self._busy and not self._locked()
        for w in (self.zone_blend_check, self.zone_rows_check, self.zone_save_button):
            w.setVisible(have)
        self.zone_save_button.setEnabled(have and self._zones_shown())
        self.zone_rows_check.setEnabled(have and ready)
        self.zone_fix_button.setEnabled(ready)
        self.zone_load_button.setEnabled(ready)
        if hasattr(self, "check_make_button"):
            done = bool((self.result or {}).get("vote_path")) and not self._busy
            self.check_make_button.setEnabled(done)
            self.check_score_button.setEnabled(done)
        if not ready and self.zone_fix_button.isChecked():
            self.zone_fix_button.setChecked(False)

    def _zone_rows_toggled(self, _on):
        """Row-aware zones: the zone areas are prepared again (rows found, preview and curves follow)."""
        if self._zones_shown() or any(row.get("zone") for row in self.crop_rows):
            self._request_zones()

    def _use_zone_suggestion(self, row):
        s = row.get("suggested")
        if s is None or self._locked():
            return
        row["slider"].setValue(int(round(100 * s)))

    # 4.15.0: click to fix --------------------------------------------------------------------------------------
    def _zone_fix_toggled(self, on):
        canvas = self.iface.mapCanvas() if self.iface is not None else None
        tool = getattr(self, "_fix_tool", None)
        if not on:
            self._fix_tool = None
            if canvas is not None and tool is not None and canvas.mapTool() is tool:
                prev = getattr(self, "_fix_prev_tool", None)
                if prev is not None:
                    canvas.setMapTool(prev)
                else:
                    canvas.unsetMapTool(tool)
            self.zone_fix_status.setVisible(bool(self.zone_fix_status.text()))
            return
        if canvas is None or not (self.result or {}).get("vote_path"):
            self.zone_fix_button.setChecked(False)
            return
        from .plant_edit import SpotFixTool

        self._fix_prev_tool = canvas.mapTool()
        tool = SpotFixTool(canvas, self.result["vote_path"])
        tool.clicked.connect(self._spot_fixed)
        tool.done.connect(lambda: self.zone_fix_button.setChecked(False))
        self._fix_tool = tool
        canvas.setMapTool(tool)
        canvas.setFocus()
        self.zone_fix_status.setText(
            "Click a spot PPE got wrong. Left click: it is a plant. Right click: it is soil."
        )
        self.zone_fix_status.setVisible(True)

    def _spot_fixed(self, x, y, want_plant):
        """Move the slider of the zone under the click (or the main slider) just enough to fix that spot."""
        info = self.zone_info if self._zones_shown() else None
        path = (info or {}).get("preview_path") or self.result.get("vote_path")
        spot = read_spot(path, x, y, by_zone=bool(info))
        if spot is None:
            self.zone_fix_status.setText("That spot is outside the image.")
            return
        zone, vote = spot
        rows = (info or {}).get("rows") or []
        row = rows[zone - 1] if info and 1 <= zone <= len(rows) else None
        slider = row["slider"] if row is not None and not self.same_threshold.isChecked() else self.threshold_slider
        now = slider.value() / 100.0
        new = threshold_to_fix(vote, now, want_plant)
        what = "plant" if want_plant else "soil"
        where = row["name"].text().strip() if row is not None else "the image"
        if new is None:
            self.zone_fix_status.setText(
                "This spot is already {} at {:.2f} in {}.".format(what, now, where)
                if (vote >= now - 0.05) == want_plant
                else "This spot cannot be made {} with the slider alone (its vote is {:.2f}).".format(what, vote)
            )
            return
        before = self.canopy_value.text()
        slider.setValue(int(round(100 * new)))
        self.zone_fix_status.setText(
            "{}: {:.2f} → {:.2f}, so this spot is {} now. Every similar spot in {} changes with it (plant cover"
            " {} → {}).".format(where, now, new, what, "that zone" if row is not None else "the image", before,
                                self.canopy_value.text())
        )

    # 4.15.0: save and load zone settings ---------------------------------------------------------------------
    def zone_settings(self):
        rows = (self.zone_info or {}).get("rows") or []
        return {
            "ppe_zone_settings": 1,
            "plugin_version": PLUGIN_VERSION,
            "zones": len(rows),
            "crop_zones": sum(1 for row in rows if not row.get("bare")),
            "threshold": self.threshold(),
            "names": self.zone_names(),
            "thresholds": self.zone_thresholds()[1:],
            "bare": [bool(row.get("bare")) for row in rows],
            "smooth_borders": self.zone_blend_check.isChecked(),
            "follow_rows": self.zone_rows_check.isChecked(),
            "image": self.image_name(),
        }

    def _save_zone_settings(self):
        if not self._zones_shown():
            return
        start = os.path.join(self.output_path.text().strip() or os.path.expanduser("~"), "ppe_zones.json")
        path, _ = QFileDialog.getSaveFileName(self, "Save zone settings", start, "PPE zone settings (*.json)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.zone_settings(), f, indent=2)
        except OSError as err:
            QMessageBox.warning(self, "PPE", "Could not save the zone settings: {}".format(err))
            return
        self.zone_fix_status.setText("Zone settings saved: {}".format(os.path.basename(path)))
        self.zone_fix_status.setVisible(True)

    def _load_zone_settings(self):
        start = self.output_path.text().strip() or os.path.expanduser("~")
        path, _ = QFileDialog.getOpenFileName(self, "Load zone settings", start, "PPE zone settings (*.json)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or not data.get("ppe_zone_settings"):
                raise ValueError("not a PPE zone settings file")
        except (OSError, ValueError) as err:
            QMessageBox.warning(self, "PPE", "Could not load the zone settings: {}".format(err))
            return
        self.zone_blend_check.setChecked(bool(data.get("smooth_borders", True)))
        n = int(data.get("zones") or 0)  # 4.15.1: zones on the map, bare ground included
        have = (self.zone_info or {}).get("rows") or []
        if self._zones_shown() and len(have) == n:
            self.zone_rows_check.blockSignals(True)
            self.zone_rows_check.setChecked(bool(data.get("follow_rows")))
            self.zone_rows_check.blockSignals(False)
            self._apply_zone_settings(data)
            if bool(data.get("follow_rows")) != bool(self.zone_info.get("rows_path")):
                self._pending_zone_settings = data
                self._request_zones()
            return
        if not 2 <= n <= 12:
            QMessageBox.warning(self, "PPE", "The file holds no zones to load.")
            return
        # make the same number of zones first; the sliders follow once they are ready
        self._pending_zone_settings = data
        self.zone_rows_check.blockSignals(True)
        self.zone_rows_check.setChecked(bool(data.get("follow_rows")))
        self.zone_rows_check.blockSignals(False)
        self.zonal_check.blockSignals(True)
        self.zonal_check.setChecked(True)
        self.zonal_check.blockSignals(False)
        self.zone_count.setValue(n)
        self.zone_fix_status.setText(
            "Making {} zones as in {}; their sliders follow when the zones are ready.".format(n, os.path.basename(path))
        )
        self.zone_fix_status.setVisible(True)
        self._make_zones()

    def _apply_zone_settings(self, data):
        """Zones are matched by order (palest to greenest), bare ground with bare ground."""
        rows = (self.zone_info or {}).get("rows") or []
        crops = [row for row in rows if not row.get("bare")]
        bares = [row for row in rows if row.get("bare")]
        flags = list(data.get("bare") or [])
        values = list(data.get("thresholds") or [])
        saved_crop = [t for t, b in zip(values, flags + [False] * len(values)) if not b]
        saved_bare = [t for t, b in zip(values, flags + [False] * len(values)) if b]
        self.same_threshold.setChecked(False)
        for group, saved in ((crops, saved_crop), (bares, saved_bare)):
            for row, t in zip(group, saved):
                row.pop("fresh", None)
                row["slider"].setValue(int(round(100 * float(t))))
        self.append_log("Zone settings loaded: {} sliders set.".format(min(len(crops), len(saved_crop))
                                                                       + min(len(bares), len(saved_bare))))
        self.zone_fix_status.setText("Zone settings loaded: every zone starts at its saved slider.")
        self.zone_fix_status.setVisible(True)

    def _zonal_toggled(self, on):
        """Ticking only shows the zone controls; unticking while zones are shown undoes them."""
        if not on and self._zones_in_result() and not self._busy:
            self._undo_zones()
            return
        self._zonal_controls()

    def _undo_zones(self):
        """4.14.1: back to one threshold. The result from before the zones is shown again at once (no rerun);
        if it is gone (another image, files deleted), PPE runs once more without zones."""
        if self._busy:
            return
        self.zonal_check.blockSignals(True)
        self.zonal_check.setChecked(False)
        self.zonal_check.blockSignals(False)
        before = getattr(self, "_one_threshold_result", None) or {}
        if before.get("vote_path") and os.path.exists(before["vote_path"]):
            self.append_log("Zones undone: back to one threshold (the result from before the zones).")
            self._zones_run = True
            self.restore_requested.emit(dict(before))
            return
        self._make_zones()

    def restore_failed(self):
        """The earlier result could not be shown again: run PPE once more without zones."""
        self._one_threshold_result = None
        self._make_zones()

    def _make_zones(self):
        """Run PPE again with (or without) zones; the result comes back to this tab."""
        self._zones_run = True
        self._emit_generate()

    def _review_page(self, index):
        """Show one Review sub-tab (the others are hidden, so the page is as tall as what it shows)."""
        for k, page in enumerate(self.review_pages):
            page.setVisible(k == index)
        self._place_crop_card()

    def _place_crop_card(self):
        """The sliders of PPE's zones show on the Zones sub-tab, the areas you draw on the Crops sub-tab (they are
        the same list underneath: zones replace drawn crops and the other way round)."""
        if not hasattr(self, "crops_card"):
            return
        zones = any(row.get("zone") for row in self.crop_rows)
        target = self.zones_layout if zones else self.crops_layout
        if self.crops_card.parentWidget() is not target.parentWidget():
            target.addWidget(self.crops_card)
        self.crops_card_title.setText("Zone sliders" if zones else "Crops in this image (optional)")
        self.add_crop_button.setVisible(not zones)
        if hasattr(self, "crops_moved_note"):
            self.crops_moved_note.setVisible(zones)
        self._one_page_mode()

    def review_mode(self):
        """4.17.0: which way of setting thresholds is in use: 'one', 'zones' or 'crops' (only one at a time)."""
        if any(row.get("zone") for row in self.crop_rows):
            return "zones"
        if self.crop_rows:
            return "crops"
        return "one"

    def _one_page_mode(self):
        if not hasattr(self, "one_slider_box"):
            return
        mode = self.review_mode()
        self.one_slider_box.setVisible(mode != "zones")
        self.one_folded.setVisible(mode == "zones")
        self.one_folded_text.setText(
            "Zones are setting the mask now: each zone has its own slider on the Zones tab, so this slider is folded"
            " away. Only one way is used at a time."
        )
        self.zones_tip.setVisible(mode == "one" and bool((self.result or {}).get("vote_path")))

    def _back_to_one_threshold(self):
        """Leave zones (or drawn crops) and go back to the one slider."""
        if self._busy:
            return
        if self.review_mode() == "zones":
            self._undo_zones()
        self.review_bar.setCurrentIndex(0 if self.sender() is self.one_back_button else 2)

    # 4.15.0: check the mask with hand labels ------------------------------------------------------------------
    def _check_box(self):
        frame = QFrame()
        frame.setObjectName("card")
        box = QVBoxLayout(frame)
        box.setContentsMargins(14, 12, 14, 12)
        box.setSpacing(6)
        # 4.16.0: folded by default; the header opens it
        self.check_toggle = QToolButton()
        self.check_toggle.setObjectName("cardToggle")
        self.check_toggle.setText("Check with your own labels")
        self.check_toggle.setCheckable(True)
        self.check_toggle.setChecked(False)
        self.check_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.check_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.check_toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.check_toggle.setMinimumWidth(120)  # the title may be cut in a very narrow panel, never the panel widened
        box.addWidget(self.check_toggle)
        self.check_body = QWidget()
        body = QVBoxLayout(self.check_body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)
        box.addWidget(self.check_body)
        self.check_body.setVisible(False)

        def _open(opened):
            self.check_toggle.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow)
            self.check_body.setVisible(opened)

        self.check_toggle.toggled.connect(_open)
        box = body
        hint = QLabel(
            "Judge the mask with numbers instead of by eye. "
            "Make points: PPE scatters {} points evenly over the zones (or the image) and shows them on the map. "
            "Zoom to each point and type plant or soil in its label field (attribute table, or the Identify tool), "
            "then save the layer. "
            "Score: you see how often the mask agrees with you, zone by zone, and which slider value your labels "
            "favour. "
            "The points are saved in the image's output folder, so you can label them over several sessions.".format(
                CHECK_POINTS
            )
        )
        hint.setWordWrap(True)
        hint.setObjectName("ppeHint")
        box.addWidget(hint)
        line = QHBoxLayout()
        line.setSpacing(6)
        self.check_make_button = QPushButton("Make {} points".format(CHECK_POINTS))
        self.check_make_button.setProperty("secondary", True)
        self.check_make_button.clicked.connect(self._make_check_points)
        self.check_score_button = QPushButton("Score my labels")
        self.check_score_button.setProperty("secondary", True)
        self.check_score_button.clicked.connect(self._score_check_points)
        line.addWidget(self.check_make_button)
        line.addWidget(self.check_score_button)
        box.addLayout(line)
        self.check_status = QLabel("")
        self.check_status.setWordWrap(True)
        self.check_status.setObjectName("ppeHint")
        self.check_status.setTextFormat(Qt.TextFormat.RichText)
        self.check_status.setVisible(False)
        box.addWidget(self.check_status)
        self.check_apply_button = QPushButton("Use the sliders your labels favour")
        self.check_apply_button.setProperty("secondary", True)
        self.check_apply_button.setVisible(False)
        self.check_apply_button.clicked.connect(self._use_label_thresholds)
        box.addWidget(self.check_apply_button)
        return frame

    def _check_points_path(self):
        out = self.output_path.text().strip()
        name = self.image_name()
        return os.path.join(out, name, "ppe_check_points.gpkg") if out and name else ""

    def _check_source(self):
        """(raster to read, by zone, thresholds): the zone preview with the zone sliders, or the vote."""
        if self._zones_shown() and self.zone_info.get("preview_path"):
            return self.zone_info["preview_path"], True, self.zone_thresholds()
        return (self.result or {}).get("vote_path", ""), False, [self.threshold()]

    def _make_check_points(self):
        path = self._check_points_path()
        source, by_zone, _t = self._check_source()
        if not path or not source:
            return
        if os.path.exists(path):
            try:
                labelled = len(read_labels(path)[0])
            except Exception:
                labelled = 0
            if labelled:
                answer = QMessageBox.question(
                    self,
                    "PPE",
                    "{} already holds {} labelled points. Replace them with new points?".format(
                        os.path.basename(path), labelled
                    ),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    self._show_check_layer(path)
                    return
        try:
            from .layer_utils import remove_role

            remove_role("check_points")  # the file is replaced: let go of it first
            os.makedirs(os.path.dirname(path), exist_ok=True)
            made = make_check_points(source, path, by_zone=by_zone)
        except Exception as err:
            QMessageBox.warning(self, "PPE", "Could not make the points: {}".format(err))
            return
        self._show_check_layer(path)
        self.check_status.setText(
            "{} points made{}. Type plant or soil in each point's label, save the layer, then Score.".format(
                made["points"], ", spread evenly over the {} zones".format(len(made["per_zone"])) if by_zone else ""
            )
        )
        self.check_status.setVisible(True)
        self.check_toggle.setChecked(True)
        self.check_apply_button.setVisible(False)

    def _show_check_layer(self, path):
        try:
            from .layer_utils import show_check_points

            layer = show_check_points(path)
            if layer is not None:
                layer.startEditing()
        except Exception as err:
            self.append_log("Could not show the points: {}".format(err))

    def _score_check_points(self):
        from qgis.core import QgsProject

        path = self._check_points_path()
        for layer in QgsProject.instance().mapLayers().values():
            if layer.customProperty(ROLE_KEY, "") == "check_points":
                if layer.isEditable() and layer.isModified():
                    layer.commitChanges(False)  # keep editing on: labelling goes on after a score
                path = layer.source().split("|")[0]
        if not path or not os.path.exists(path):
            start = self.output_path.text().strip() or os.path.expanduser("~")
            path, _ = QFileDialog.getOpenFileName(
                self, "Labelled points (field label: plant or soil)", start, PLOT_FILE_FILTER
            )
            if not path:
                return
        source, by_zone, thresholds = self._check_source()
        try:
            r = score_labels(path, source, thresholds, by_zone=by_zone)
        except Exception as err:
            self.check_status.setText(html_escape(str(err)))
            self.check_status.setVisible(True)
            self.check_toggle.setChecked(True)
            return
        self._label_score = r
        names = self.zone_names() if by_zone else []
        items = []
        for z in r["zones"]:
            name = names[z["zone"] - 1] if by_zone and 1 <= z["zone"] <= len(names) else "Image"
            if by_zone and z["zone"] == 0:
                name = "Outside the zones"
            found = "—" if z["plants_found"] is None else "{:.0f} %".format(z["plants_found"])
            right = "—" if z["plant_calls_right"] is None else "{:.0f} %".format(z["plant_calls_right"])
            better = (
                "; your labels favour {:.2f} ({:.0f} %)".format(z["best_threshold"], z["best_agreement"])
                if z["best_agreement"] > z["agreement"] + 1e-9
                else ""
            )
            items.append(
                "<li><b>{}</b>: {:.0f} % of {} points agree at {:.2f} · plants found {} · plant calls right {}{}</li>"
                .format(html_escape(name), z["agreement"], z["points"], z["threshold"], found, right, better)
            )
        few = " Label more points for firmer numbers (about 20 per zone)." if r["points"] < 20 * len(r["zones"]) else ""
        self.check_status.setText(
            "<b>{:.0f} % of your {} labelled points agree with the mask.</b>{}"
            "<ul style='margin-top:2px; margin-bottom:0px; -qt-list-indent:1;'>{}</ul>".format(
                r["agreement"], r["points"], html_escape(few), "".join(items)
            )
        )
        self.check_status.setVisible(True)
        self.check_toggle.setChecked(True)
        self.check_apply_button.setVisible(
            any(z["best_agreement"] > z["agreement"] + 1e-9 for z in r["zones"]) and not self._locked()
        )
        self.append_log(
            "Hand labels: {} points, {:.1f} % agree with the mask.".format(r["points"], r["agreement"])
        )

    def _use_label_thresholds(self):
        r = getattr(self, "_label_score", None)
        if not r or self._locked():
            return
        rows = (self.zone_info or {}).get("rows") or [] if self._zones_shown() else []
        for z in r["zones"]:
            if z["best_agreement"] <= z["agreement"] + 1e-9:
                continue
            if rows and 1 <= z["zone"] <= len(rows):
                rows[z["zone"] - 1]["slider"].setValue(int(round(100 * z["best_threshold"])))
            elif not rows:
                self.threshold_slider.setValue(int(round(100 * z["best_threshold"])))
        self.check_apply_button.setVisible(False)
        self._score_check_points()

    def _crops_box(self):
        frame = QFrame()
        frame.setObjectName("card")
        box = QVBoxLayout(frame)
        box.setContentsMargins(14, 12, 14, 12)
        box.setSpacing(6)
        title = QLabel("Crops in this image (optional)")
        title.setObjectName("cardTitle")
        self.crops_card_title = title
        box.addWidget(title)
        self.crops_note = QLabel(self._crops_hint())
        self.crops_note.setWordWrap(True)
        self.crops_note.setObjectName("ppeHint")
        box.addWidget(self.crops_note)
        self.stage_tip = QLabel("")
        self.stage_tip.setWordWrap(True)
        self.stage_tip.setObjectName("ppeHint")
        self.stage_tip.setVisible(False)
        box.addWidget(self.stage_tip)
        self.crop_list = QVBoxLayout()
        self.crop_list.setSpacing(8)
        box.addLayout(self.crop_list)
        buttons = QHBoxLayout()
        self.add_crop_button = QPushButton("+ Add crop")
        self.add_crop_button.setProperty("secondary", True)
        self.add_crop_button.setEnabled(False)
        buttons.addWidget(self.add_crop_button)
        buttons.addStretch()
        box.addLayout(buttons)
        self.same_threshold = QCheckBox("Use the One threshold slider for every crop")
        self.same_threshold.setVisible(False)
        box.addWidget(self.same_threshold)
        self.crop_progress = QProgressBar()
        self.crop_progress.setRange(0, 100)
        self.crop_progress.setValue(0)
        self.crop_progress.setFormat("Ready")
        self.crop_progress.setVisible(False)
        box.addWidget(self.crop_progress)
        return frame

    def _add_crop_row(self, name=""):
        frame = QFrame()
        grid = QGridLayout(frame)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(2)
        edit = QLineEdit(name)
        edit.setPlaceholderText("Crop, e.g. corn")
        draw = QPushButton("Draw area")
        draw.setProperty("secondary", True)
        draw.setEnabled(self._draw_allowed())
        status = QLabel("not drawn")
        status.setObjectName("ppeHint")
        remove = QToolButton()
        remove.setText("✕")
        remove.setToolTip("Remove this crop and its outline")
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(15, 95)
        slider.setValue(self.threshold_slider.value())
        slider.setEnabled(False)
        self._keyboard_slider(slider)
        value = QLabel("{:.2f}".format(slider.value() / 100.0))
        canopy = QLabel("—")
        canopy.setObjectName("ppeHint")
        # 4.15.0: a zone's one-line summary (share of the field, plant now, PPE's suggestion) and a way back to it
        summary = QLabel("")
        summary.setObjectName("ppeHint")
        summary.setWordWrap(True)
        summary.setVisible(False)
        suggest = QToolButton()
        suggest.setText("↺")
        suggest.setVisible(False)
        # 4.16.0: a zone shows its map colour here instead of Draw area
        swatch = QLabel("")
        swatch.setObjectName("zoneSwatch")
        swatch.setFixedSize(18, 18)
        swatch.setVisible(False)
        grid.addWidget(edit, 0, 0)
        grid.addWidget(draw, 0, 1)
        grid.addWidget(swatch, 0, 1, Qt.AlignmentFlag.AlignCenter)
        grid.addWidget(status, 0, 2)
        grid.addWidget(remove, 0, 3)
        grid.addWidget(slider, 1, 0, 1, 2)
        grid.addWidget(value, 1, 2)
        grid.addWidget(canopy, 1, 3)
        grid.addWidget(summary, 2, 0, 1, 3)
        grid.addWidget(suggest, 2, 3)
        grid.setColumnStretch(0, 1)
        row = {
            "frame": frame,
            "name": edit,
            "draw": draw,
            "status": status,
            "remove": remove,
            "slider": slider,
            "value": value,
            "canopy": canopy,
            "summary": summary,
            "suggest": suggest,
            "swatch": swatch,
            "suggested": None,
            "geometry": None,
        }
        self.crop_rows.append(row)
        suggest.clicked.connect(lambda: self._use_zone_suggestion(row))
        self.crop_list.addWidget(frame)
        draw.clicked.connect(lambda: self._draw_crop(row))
        remove.clicked.connect(lambda: self._remove_crop(row))
        edit.editingFinished.connect(self._crop_names_changed)
        slider.valueChanged.connect(lambda v: self._crop_slider_moved(row, v))
        self.same_threshold.setVisible(len(self.crop_rows) > 1 and not any(r.get("zone") for r in self.crop_rows))
        edit.setFocus()
        return row

    @staticmethod
    def _keyboard_slider(slider):
        """4.16.0: click a slider, then fine-tune it from the keyboard (also on macOS, where sliders
        otherwise take no focus from a click)."""
        slider.setSingleStep(1)
        slider.setPageStep(5)
        slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        slider.setToolTip("Click it, then ← → nudge by 0.01 and Page Up / Page Down by 0.05.")

    def _crop_slider_moved(self, row, value):
        row["value"].setText("{:.2f}".format(value / 100.0))
        self._threshold_changed(self.threshold_slider.value())
        self.crop_preview_changed.emit()

    def _drawn_rows(self):
        return [row for row in self.crop_rows if row["geometry"] is not None]

    def _image_wkt(self):
        ds = gdal.Open(self.result.get("vote_path", "")) if self.result.get("vote_path") else None
        return ds.GetProjection() if ds is not None else ""

    def _draw_allowed(self):
        return bool(self.result.get("vote_path")) and not self._busy and self._drawing_row is None

    def _refresh_draw_buttons(self):
        """While an outline is being drawn its button is greyed out and says so, and the other
        crops cannot start drawing; afterwards every button returns to Draw area / Redraw."""
        allowed = self._draw_allowed()
        for row in self.crop_rows:
            button = row["draw"]
            drawing = row is self._drawing_row
            button.setText("✎ Drawing…" if drawing else ("Redraw" if row["geometry"] is not None else "Draw area"))
            button.setEnabled(allowed and not drawing)
            button.setProperty("drawing", drawing)
            button.setToolTip(
                "Click the corners of the area on the map. Right-click to finish, Esc to cancel." if drawing else ""
            )
            row["remove"].setEnabled(not drawing and not self._busy)
            row["status"].setProperty("drawing", drawing)
            row["status"].setProperty(
                "areaState", "drawing" if drawing else ("drawn" if row["geometry"] is not None else "")
            )
            for widget in (button, row["status"]):
                widget.style().unpolish(widget)
                widget.style().polish(widget)
        self.crops_note.setProperty("drawing", self._drawing_row is not None)
        self.crops_note.style().unpolish(self.crops_note)
        self.crops_note.style().polish(self.crops_note)

    def _draw_crop(self, row):
        if self._busy:
            self._busy_warning()
            return
        if self._drawing_row is not None:
            return
        canvas = self.iface.mapCanvas()
        self._previous_tool = canvas.mapTool()
        tool = PolygonDrawTool(canvas)
        tool.finished.connect(lambda geometry: self._crop_drawn(row, geometry))
        tool.cancelled.connect(lambda: self._drawing_done(row, cancelled=True))
        self._draw_tool = tool
        self._drawing_row = row
        canvas.setMapTool(tool)
        name = row["name"].text().strip() or "this crop"
        row["status"].setText("● drawing")
        self.crops_note.setText(
            "✎ Drawing the area of {}: click its corners on the map, right-click (or double-click) to finish. "
            "Esc cancels, Backspace undoes the last corner.".format(name)
        )
        self._refresh_draw_buttons()
        bar = self.iface.messageBar()
        self._draw_message = bar.createMessage(
            "Plant Pixel Extractor",
            "Drawing the area of {}: click its corners on the map, right-click to finish, Esc to cancel.".format(name),
        )
        bar.pushWidget(self._draw_message, Qgis.MessageLevel.Info)
        canvas.setFocus()

    def _drawing_done(self, row, cancelled=False):
        canvas = self.iface.mapCanvas()
        tool = self._draw_tool
        self._draw_tool = None
        self._drawing_row = None
        message, self._draw_message = getattr(self, "_draw_message", None), None
        if message is not None:
            try:
                self.iface.messageBar().popWidget(message)
            except RuntimeError:
                pass  # already closed by the user
        if tool is not None and canvas.mapTool() is tool and not getattr(tool, "switched_away", False):
            if self._previous_tool is not None:
                canvas.setMapTool(self._previous_tool)
            else:
                self.iface.actionPan().trigger()  # no tool before drawing: leave the map on Pan
        if cancelled and row is not None and row in self.crop_rows:
            row["status"].setText("✓ drawn" if row["geometry"] is not None else "not drawn")
        self.crops_note.setText(self._crops_hint())
        self._refresh_draw_buttons()

    def _crop_drawn(self, row, geometry):
        if row not in self.crop_rows:
            return
        copy, crs = to_crs(geometry, self.iface.mapCanvas().mapSettings().destinationCrs(), self._image_wkt())
        row["geometry"] = copy
        self._crop_crs = crs
        row["status"].setText("✓ drawn")
        self._drawing_done(row)
        self._show_crop_layer()
        self._request_zones()

    def _remove_crop(self, row):
        if self._busy:
            self._busy_warning()
            return
        had_area = row["geometry"] is not None
        self.crop_rows.remove(row)
        row["frame"].setParent(None)
        row["frame"].deleteLater()
        self.same_threshold.setVisible(len(self.crop_rows) > 1 and not any(r.get("zone") for r in self.crop_rows))
        self._show_crop_layer()
        if had_area:
            if self._drawn_rows():
                self._request_zones()
            else:
                self._zones_gone()

    def _crop_names_changed(self):
        self._update_stage_tip()
        self._show_crop_layer()
        self.crop_preview_changed.emit()  # legend names follow the crop names

    def _show_crop_layer(self):
        crs = getattr(self, "_crop_crs", None)
        if crs is None:
            return
        zones = bool(self.crop_rows) and all(row.get("zone") for row in self.crop_rows)
        try:
            layer = show_crop_areas(
                [
                    (row["name"].text().strip() or "crop {}".format(i + 1), row["geometry"])
                    for i, row in enumerate(self.crop_rows)
                ],
                crs,
                colors=zone_colors([bool(row.get("bare")) for row in self.crop_rows]) if zones else None,
            )
            if zones and layer is not None:
                self._show_zone_layer(self.zone_show_check.isChecked())
        except Exception as err:
            self.append_log("Could not show the crop areas: {}".format(err))

    def _show_zone_layer(self, on):
        """4.14.2: the coloured zones on the map, on or off (the sliders keep working either way)."""
        from qgis.core import QgsProject

        project = QgsProject.instance()
        for layer in project.mapLayers().values():
            if layer.customProperty(ROLE_KEY, "") == "crops":
                node = project.layerTreeRoot().findLayer(layer.id())
                if node is not None:
                    node.setItemVisibilityChecked(bool(on))

    def _request_zones(self):
        rows = self._drawn_rows()
        if not rows or not self.result.get("vote_path"):
            return
        for row in self.crop_rows:
            row["slider"].setEnabled(False)
        self.crop_progress.setVisible(True)
        self.zone_info = None
        self._pending_zone_rows = rows
        self.zones_requested.emit(
            {
                "action": "zones",
                "vote_path": self.result["vote_path"],
                "pale_path": self.result.get("pale_plant_path", ""),
                "output_dir": self.result.get("run_dir") or os.path.dirname(self.result["vote_path"]),
                "crop_areas": [
                    {
                        "name": row["name"].text().strip() or "crop {}".format(i + 1),
                        "wkt": row["geometry"].asWkt(),
                        "bare": bool(row.get("bare")),
                    }
                    for i, row in enumerate(rows)
                ],
                "follow_rows": bool(self.zone_rows_check.isChecked() and any(row.get("zone") for row in rows)),
                "threshold": self.threshold(),
            }
        )

    def set_zones(self, result):
        # The crop areas are ready: switch on one slider per drawn crop.
        rows = [
            row
            for row in getattr(self, "_pending_zone_rows", [])
            if row in self.crop_rows and row["geometry"] is not None
        ]
        if len(rows) != len(result.get("zone_curves", [])) - 1:
            self._request_zones()
            return  # the outlines changed while preparing
        self.zone_info = dict(result)
        self.zone_info["rows"] = rows
        suggested = list(result.get("zone_suggested") or [])
        pending = getattr(self, "_pending_zone_settings", None)
        for k, row in enumerate(rows, start=1):
            row["slider"].setEnabled(not self.same_threshold.isChecked())
            s = suggested[k] if k < len(suggested) else None
            row["suggested"] = s
            if row.get("zone") and s is not None:
                row["suggest"].setToolTip("Back to PPE's suggestion for this zone ({:.2f})".format(s))
            if row.pop("fresh", False) and s is not None and pending is None:
                row["slider"].blockSignals(True)
                row["slider"].setValue(int(round(100 * s)))
                row["slider"].blockSignals(False)
                row["value"].setText("{:.2f}".format(s))
        if pending is not None:
            self._pending_zone_settings = None
            self._apply_zone_settings(pending)
        self._zone_options_visible()
        self.crop_progress.setValue(100)
        self.crop_progress.setFormat("Crop areas ready")
        self._threshold_changed(self.threshold_slider.value())
        self._update_stage_tip()

    def _zones_gone(self):
        self.zone_info = None
        self.crop_progress.setVisible(False)
        self.zones_cleared.emit()
        self._threshold_changed(self.threshold_slider.value())
        self._update_stage_tip()

    def _clear_crops(self, remove_layer=False):
        if self._draw_tool is not None:
            self._drawing_done(None)
        for row in list(self.crop_rows):
            row["frame"].setParent(None)
            row["frame"].deleteLater()
        self.crop_rows = []
        self.zone_info = None
        self.same_threshold.setChecked(False)
        self.same_threshold.setVisible(False)
        self.crop_progress.setVisible(False)
        self.add_crop_button.setEnabled(bool((self.result or {}).get("vote_path")) and not self._busy)
        self.crops_note.setText(self._crops_hint())
        self._place_crop_card()
        if remove_layer:
            try:
                remove_role("crops")
            except Exception:
                _LOG.debug("PPE: ignored error", exc_info=True)

    def _same_threshold_toggled(self, on):
        for row in self.crop_rows:
            if on:
                row["slider"].blockSignals(True)
                row["slider"].setValue(self.threshold_slider.value())
                row["slider"].blockSignals(False)
                row["value"].setText("{:.2f}".format(self.threshold()))
            row["slider"].setEnabled(not on and self.zone_info is not None and row in self.zone_info["rows"])
        self._threshold_changed(self.threshold_slider.value())
        self.crop_preview_changed.emit()

    def zone_thresholds(self):
        # Thresholds for the preview and the final mask: [rest of image, crop 1, crop 2, ...].
        if not self.zone_info:
            return [self.threshold()]
        main = self.threshold()
        return [main] + [
            main if self.same_threshold.isChecked() else row["slider"].value() / 100.0 for row in self.zone_info["rows"]
        ]

    def zone_names(self):
        if not self.zone_info:
            return []
        return [row["name"].text().strip() or "crop {}".format(i + 1) for i, row in enumerate(self.zone_info["rows"])]

    def _update_crop_labels(self):
        if not self.zone_info:
            for row in self.crop_rows:
                row["canopy"].setText("—")
            return
        curves = self.zone_info["zone_curves"]
        thresholds = self.zone_thresholds()
        pixels = self.zone_info.get("zone_pixels") or []
        total = float(sum(pixels[1:])) if len(pixels) > 1 else 0.0
        for k, row in enumerate(self.zone_info["rows"], start=1):
            value = canopy_at([(t, c) for t, c in curves[k] if c is not None], thresholds[k])
            row["canopy"].setText("—" if value is None else "{:.1f} %".format(value))
            if row.get("zone"):
                share = 100.0 * pixels[k] / total if total and k < len(pixels) else None
                s = row.get("suggested")
                parts = []
                if share is not None:
                    parts.append("{:.0f} % of the field".format(share))
                if value is not None:
                    parts.append("{:.1f} % plant".format(value))
                if s is not None:
                    parts.append("suggested {:.2f}".format(s) if abs(s - thresholds[k]) > 1e-6 else "✓ suggested")
                row["canopy"].setVisible(False)  # the summary says it
                row["summary"].setText(" · ".join(parts))
                row["summary"].setVisible(bool(parts))
                row["suggest"].setVisible(s is not None and abs(s - thresholds[k]) > 1e-6)

    def _whole_canopy(self, main_threshold):
        curves = self.zone_info["zone_curves"]
        pixels = self.zone_info["zone_pixels"]
        thresholds = self.zone_thresholds()
        thresholds[0] = main_threshold
        total = sum(pixels)
        if not total:
            return None
        plant = 0.0
        for k, (curve, count) in enumerate(zip(curves, pixels)):
            value = canopy_at([(t, c) for t, c in curve if c is not None], thresholds[k]) if count else 0.0
            plant += (value or 0.0) * count
        return plant / total

    def _emit_generate(self):
        config = self.build_config("run")
        error = self.validate_config(config)
        if error:
            QMessageBox.warning(self, "PPE input", error)
            return
        self._save_settings()
        self.generate_requested.emit(config)

    def _emit_apply(self):
        config = self.build_config("apply")
        error = self.validate_config(config)
        if error:
            QMessageBox.warning(self, "PPE export", error)
            return
        self.apply_requested.emit(config)

    def _emit_export(self, action):
        if action in ("export_vis", "export_all"):
            answer = QMessageBox.question(
                self,
                "Export all vegetation indices",
                "This can write many full-resolution GeoTIFFs and may require substantial time and disk space."
                " Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        config = self.build_config(action)
        error = self.validate_config(config)
        if error:
            QMessageBox.warning(self, "PPE export", error)
            return
        self._save_settings()
        self.export_requested.emit(config)

    def threshold(self):
        return self.threshold_slider.value() / 100.0

    def _threshold_changed(self, value):
        threshold = value / 100.0
        self.threshold_value.setText("{:.2f}".format(threshold))
        if self.same_threshold.isChecked():
            for row in self.crop_rows:
                row["slider"].blockSignals(True)
                row["slider"].setValue(value)
                row["slider"].blockSignals(False)
                row["value"].setText("{:.2f}".format(threshold))
        self._update_crop_labels()
        canopy = self._whole_canopy(threshold) if self.zone_info else canopy_at(self.curve_points, threshold)
        shares_now = self.finding_shares_now() if hasattr(self, "finding_rows") else {}
        left = sum(shares_now.get(c, 0.0) for c in self.clip_codes()) if hasattr(self, "finding_rows") else 0.0
        below_now = self.finding_below_now() if hasattr(self, "finding_rows") else {}
        more = sum(below_now.get(c, 0.0) for c in self.add_codes()) if hasattr(self, "finding_rows") else 0.0
        if canopy is not None and (left or more):
            canopy = canopy * (1.0 - left / 100.0 + more / 100.0)  # both shares are shares of the plant
        self.canopy_value.setText("—" if canopy is None else "{:.1f}%".format(canopy))
        if hasattr(self, "finding_rows") and self.pale_frame.isVisible():
            self._update_pale_card()
        if self.curve_dialog is not None:
            self.curve_dialog.set_threshold(threshold)
        self._update_stale_note()

    def _update_stale_note(self):
        """The Export tab exports the finalized mask: say so when the Review tab has moved on."""
        r = self.result or {}
        if not r.get("mask_path") or not hasattr(self, "export_status") or not hasattr(self, "finding_rows"):
            return
        same = r.get("applied_threshold") is not None and abs(float(r["applied_threshold"]) - self.threshold()) < 1e-6
        same = (
            same
            and sorted(r.get("clip_codes") or []) == self.clip_codes()
            and sorted(r.get("add_codes") or []) == self.add_codes()
        )
        if self.zone_info:
            same = same and [round(t, 2) for t in (r.get("zone_thresholds") or [])[1:]] == [
                round(t, 2) for t in self.zone_thresholds()[1:]
            ]
        if same:
            self.export_status.setText("Mask finalized. Choose what to export.")
            self.other_status.setText("Choose the other image, then Mask the other image.")
        else:
            left = r.get("left_out") or {}
            added = r.get("added") or {} if r.get("added_pixels") else {}
            self.export_status.setText(
                "These exports use the mask finalized at {:.2f}{}{}. The Review tab shows other settings now: "
                "press Finalize mask there to export those.".format(
                    float(r.get("applied_threshold") or 0),
                    " without " + ", ".join(left) if left else "",
                    " with " + ", ".join(added) if added else "",
                )
            )

    def _show_curve(self):
        if not self.curve_points:
            return
        dialog = ThresholdCurveDialog(self.curve_points, self.threshold(), self)
        dialog.set_suggestion((self.result or {}).get("suggestion") or {})
        dialog.threshold_selected.connect(
            lambda threshold: None if self._locked() else self.threshold_slider.setValue(round(threshold * 100))
        )
        dialog.finished.connect(lambda _result: setattr(self, "curve_dialog", None))
        self.curve_dialog = dialog
        dialog.show()

    BUSY_WORDS = {
        "run": "Running PPE",
        "apply": "Finalizing the mask",
        "zones": "Preparing the zones",
        "count": "Counting plants",
        "training": "Writing training data",
        "labels_create": "Creating labels",
        "labels_write": "Writing labels",
        "labels_buffers": "Updating the buffers",
        "export_aoi": "Writing plot statistics",
        "export_other": "Masking the other image",
        "preview": "Reading the image",
    }

    def show_busy(self, action, on=True):
        """4.17.0: '⏳ Running PPE…' under the goal while a job runs, and a busy cursor over the panel."""
        if on:
            action = str(action or "")
            self._busy_text = self.BUSY_WORDS.get(action) or (
                "Exporting" if action.startswith("export") else "Batch" if action.startswith("batch") else "Working"
            )
            self._busy_dots = 0
            self._busy_tick()
            self.busy_label.setVisible(True)
            self._busy_timer.start()
            self.widget().setCursor(Qt.CursorShape.BusyCursor)
        else:
            self._busy_timer.stop()
            self.busy_label.setVisible(False)
            self.widget().unsetCursor()

    def _busy_tick(self, percent=None):
        if percent is not None:
            self._busy_percent = percent
        else:
            self._busy_dots = (self._busy_dots + 1) % 4
        pct = getattr(self, "_busy_percent", None)
        self.busy_label.setText(
            "⏳ {}{}{}".format(self._busy_text, "." * self._busy_dots + " " * (3 - self._busy_dots),
                              "  {} %".format(pct) if pct else "")
        )

    def set_running(self, running, action="run"):
        self._busy = bool(running)
        if running != getattr(self, "_busy_shown", False):
            self._busy_shown = bool(running)
            self._busy_percent = None
            self.show_busy(action, running)
        if hasattr(self, "zonal_check"):
            self._zonal_controls()
        if running:
            self._action = action
            bar = self._bar_for(action)
            bar.setProperty("ppeStart", None)  # a new job: the time-left estimate starts again
            bar.setProperty("ppeLast", 0)
        self.generate_button.setEnabled(not running)
        self.apply_button.setEnabled(not running and bool(self.result))
        self.cancel_button.setVisible(running and not str(action).startswith("batch"))
        self.continue_button.setEnabled(not running)
        for button in (
            self.export_bands_button,
            self.export_vis_button,
            self.export_all_button,
            self.aoi_export_button,
            self.other_button,
        ):
            button.setEnabled(not running and bool(self.result.get("mask_path")))
        self._refresh_goal_buttons()
        self._refresh_draw_buttons()
        if not running and getattr(self, "_buffers_pending", False):
            self._schedule_buffers()
        self.add_crop_button.setEnabled(not running and bool(self.result.get("vote_path")))
        batch_action = str(getattr(self, "_action", "")).startswith("batch")
        self.batch_cancel_button.setVisible(running and batch_action)
        self.batch_run_button.setEnabled(not running and bool(getattr(self, "_batch_items_found", None)))
        self.batch_load_button.setEnabled(not running)
        for b in (self.batch_finalize_one, self.batch_next_inline, self.batch_slider):
            b.setEnabled(not running)
        if self.batch:
            self._fill_batch_table()
        if running and (
            action in ("zones", "count", "training", "labels_create", "labels_write", "labels_buffers")
            or str(action).startswith("export")
            or str(action).startswith("batch")
        ):
            bar = self._bar_for(action)
            bar.setValue(0)
            bar.setFormat("Starting…")
        elif running:
            self.progress.setValue(0)
            self.progress.setFormat("Starting…")
            if action == "run":
                self.run_summary.setText("PPE is processing the imagery in the background.")

        if hasattr(self, "one_slider_box"):
            self._one_page_mode()
        if self._locked():  # a finalized mask stays locked whatever job ends (4.11.2)
            for w in self._lockables():
                w.setEnabled(False)

    def _bar_for(self, action):
        action = str(action)
        if action.startswith("batch"):
            return self.batch_progress
        if action == "count":
            return self.count_progress
        if action == "training":
            return self.train_progress
        if action.startswith("labels"):
            return self.label_progress
        if action == "export_aoi":
            return self.aoi_progress
        if action == "zones":
            return self.crop_progress
        if action.startswith("export"):
            return self.export_progress
        return self.progress

    def set_progress(self, percent, message):
        bar = self._bar_for(getattr(self, "_action", "run"))
        if getattr(self, "_busy_shown", False):
            self._busy_tick(int(percent))
        bar.setValue(percent)
        bar.setFormat("{}% · {}{}".format(percent, message, self._time_left(bar, percent)))

    def _time_left(self, bar, percent):
        """' · about 40 s left', from the pace so far (4.12.0); nothing until the pace is known."""
        now = time.monotonic()
        start = bar.property("ppeStart")
        if start is None or percent <= 1 or percent < (bar.property("ppeLast") or 0):
            bar.setProperty("ppeStart", now)
            bar.setProperty("ppeLast", percent)
            return ""
        bar.setProperty("ppeLast", percent)
        elapsed = now - float(start)
        if percent < 5 or elapsed < 3 or percent >= 100:
            return ""
        left = elapsed * (100 - percent) / percent
        if left < 5:
            return " · almost done"
        if left < 90:
            return " · about {:.0f} s left".format(5 * round(left / 5))
        return " · about {:.0f} min left".format(max(2, round(left / 60)))

    def append_log(self, message):
        if message:
            self.log_view.appendPlainText(message)

    def set_results(self, result, curve_points):
        if self.batch and self.batch.get("open"):
            self._batch_save_open()
            self.batch["open"] = None
        if hasattr(self, "batch_banner"):
            self.batch_banner.setVisible(False)
        if hasattr(self, "batch_review_box"):
            self.batch_review_box.setVisible(False)
        self.pale_layer_removed()  # a new run removes the old findings layer
        self._close_pale_card()
        if self._locked():
            self._set_locked(False)  # a new run: the threshold is free again
        for code in self.finding_rows:
            self.set_finding_state(code, None)
        self.result = dict(result)
        if not result.get("zones"):  # 4.14.1: kept so zones can be undone at once
            self._one_threshold_result = dict(result)
        self._refresh_weeds_status()
        self._update_label_source()
        self.curve_points = list(curve_points)
        threshold = float(result.get("threshold", 0.5))
        self.threshold_slider.blockSignals(True)
        self.threshold_slider.setValue(round(threshold * 100))
        self.threshold_slider.blockSignals(False)
        self.threshold_slider.setEnabled(True)
        self.curve_button.setEnabled(bool(curve_points))
        suggestion = result.get("suggestion") or {}
        if suggestion:
            self.suggestion_label.setText(
                "Suggested threshold {:.2f} (good range {:.2f}–{:.2f}). The slider starts here: it is the value whose "
                "mask best matches the pixels that are at least half plant in this image. Check it on the map and "
                "adjust if needed.".format(suggestion["threshold"], suggestion["low"], suggestion["high"])
            )
            self.suggestion_button.setText("Back to suggested threshold ({:.2f})".format(suggestion["threshold"]))
            self.suggestion_button.setVisible(True)
            self.suggestion_button.setEnabled(True)
        else:
            note = result.get("suggestion_note") or "not enough clearly plant and clearly soil pixels"
            self.suggestion_label.setText(
                "No suggested threshold for this image ({}). The slider starts at 0.50.".format(note)
            )
            self.suggestion_button.setVisible(False)
            self.suggestion_button.setEnabled(False)
        self.apply_button.setEnabled(True)
        self.review_button.setEnabled(True)
        self.progress.setValue(100)
        self.progress.setFormat("Complete")
        self.threshold_value.setText("{:.2f}".format(threshold))
        canopy = canopy_at(curve_points, threshold)
        self.canopy_value.setText("—" if canopy is None else "{:.1f}%".format(canopy))
        timing_values = result.get("timings", {}) or {}
        timing_note = ""
        if timing_values:
            timing_note = "\nTiming: " + " · ".join(
                "{} {:.1f}s".format(name, float(seconds)) for name, seconds in timing_values.items()
            )
        timing_note += "\nProcessing threads: {} (automatically detected)".format(
            result.get("processing_threads", self.thread_count)
        )
        guards = []
        if result.get("shadow_guard", False):
            guards.append("shadows {:.1f}%".format(float(result.get("shadow_rejected_pct", 0.0))))
        if result.get("biofilm_guard", False):
            guards.append("algae {:.1f}%".format(float(result.get("biofilm_rejected_pct", 0.0))))
        if result.get("colour_guard", False):
            guards.append("grey/neutral objects {:.1f}%".format(float(result.get("colour_rejected_pct", 0.0))))
        if result.get("bright_guard", False):
            guards.append("bright soil {:.1f}%".format(float(result.get("bright_rejected_pct", 0.0))))
        proxy_note = ""
        if result.get("hsi_proxies"):
            proxy_note = "\nBands used: " + ", ".join(
                "{} {:.0f} nm".format(item["name"], float(item["wavelength"])) for item in result["hsi_proxies"]
            )
        warning = ""
        if result.get("one_class_warning") == "soil":
            warning = "Check the mask: this image looks like bare soil only.\n"
        elif result.get("one_class_warning") == "plant":
            warning = "Check the mask: this image looks like closed canopy only.\n"
        if result.get("weak_green_warning"):
            warning += "Check the mask: plants are barely greener than soil in this image.\n"
        if result.get("weak_split_warning"):
            warning += "Check the mask: plants and ground do not separate clearly (separation {:.2f}).\n".format(
                float(result.get("split_separability", 0.0))
            )
        names = {
            "ndvi": "NDVI",
            "ndre": "NDRE",
            "gndvi": "GNDVI",
            "ndrer": "NDRER",
            "arvi": "ARVI",
            "gli": "GLI",
            "ngrdi": "NGRDI",
            "vari": "VARI",
            "ldark": "darker than ground",
        }
        layers = ", ".join(names.get(n, n.upper()) for n in result.get("selected_layers", [])) or "—"
        if result.get("plots_fitted"):  # 4.13.0 / 4.14.0
            layers += (
                " · fitted zone by zone ({} zones)".format(len(result.get("zones") or []))
                if result.get("plot_source") == "zones"
                else " · fitted plot by plot ({} plots)".format(result["plots_fitted"])
            )
        seconds = float((result.get("timings", {}) or {}).get("total", 0.0))
        self.run_summary.setText(
            "{}Canopy at {:.2f}{}: {}\nLayers: {} · {} votes\nMap: {}{}\nGuards removed: {}\nPPE {} · {}".format(
                warning,
                threshold,
                " (suggested)" if result.get("suggestion") else "",
                "—" if canopy is None else "{:.1f} %".format(canopy),
                layers,
                result.get("n_voters", "—"),
                result.get("display_mode") or ("true colour" if result.get("true_rgb", False) else "single band"),
                proxy_note.replace("\nBands used:", "\nBands:"),
                ", ".join(guards) if guards else "none",
                str(result.get("ppe_version", "—")).replace("native-", ""),
                ("{:.1f} s".format(seconds) if seconds < 10 else "{:.0f} s".format(seconds)),
            )
        )
        self.append_log("Run folder: {}".format(result.get("run_dir", "")))
        self.zone_info = None
        self.add_crop_button.setEnabled(True)
        self._refresh_draw_buttons()
        for row in self.crop_rows:
            row["slider"].blockSignals(True)
            row["slider"].setValue(round(threshold * 100))
            row["slider"].blockSignals(False)
            row["value"].setText("{:.2f}".format(threshold))
        self.crops_note.setText(self._crops_hint())
        self._update_stage_tip()
        if self._drawn_rows() and not any(row.get("zone") for row in self.crop_rows):
            QTimer.singleShot(300, self._request_zones)  # the vote changed: rebuild the crop preview
        self._add_zone_rows(result.get("zones") or [])
        if hasattr(self, "zonal_status"):
            zones = result.get("zones") or []
            self.zonal_status.setVisible(bool(zones) or self.zonal_check.isChecked())
            source = result.get("plot_source")
            found = {
                "plot grid": "PPE found {} plots from the alleys".format(result.get("plots_fitted", 0)),
                "plot file": "{} plots from your plot file".format(result.get("plots_fitted", 0)),
                "plots": "{} plots (image cut into plots)".format(result.get("plots_fitted", 0)),
            }.get(source, "")
            bare = any(z.get("bare") for z in zones)
            self.zonal_status.setText(
                "✓ {}{} zones, palest to greenest{}.".format(
                    found + " → " if found else "", len(zones), " (last one: bare ground)" if bare else ""
                )
                if zones
                else ("No zones: the field looks the same everywhere." if self.zonal_check.isChecked() else "")
            )
            self._zonal_controls()
        if getattr(self, "_zones_run", False):
            self._zones_run = False
            QTimer.singleShot(0, lambda: self.show_tab("review"))
        self.applied_status.setText(
            ("⚠ " + warning.strip().replace("\n", "\n⚠ ") + "\n\n" if warning else "")
            + "Move the slider and watch the map. When the mask looks right, finalize it."
        )
        self._refresh_goal_buttons()

    def _use_suggestion(self):
        suggestion = (self.result or {}).get("suggestion") or {}
        if suggestion and not self._locked():
            self.threshold_slider.setValue(round(float(suggestion["threshold"]) * 100))

    def set_applied(self, result):
        for key in (
            "zone_path",
            "zone_thresholds",
            "crops",
            "rest_canopy_pct",
            "run_record",
            "added",
            "add_codes",
            "left_out",
            "clip_codes",
        ):
            self.result.pop(key, None)
        self.result.update(result)
        self.result["applied_threshold"] = result.get("threshold")
        self._set_locked(True, result.get("threshold"))
        if result.get("crops"):
            lines = ["Mask finalized · canopy {:.1f} % of the image".format(float(result.get("canopy_pct", 0.0)))]
            for crop in result["crops"]:
                lines.append(
                    "  {} at {:.2f}: {}".format(
                        crop["crop"],
                        crop["threshold"],
                        "no pixels" if crop["canopy_pct"] is None else "{:.1f} % canopy".format(crop["canopy_pct"]),
                    )
                )
            if result.get("rest_canopy_pct") is not None:
                lines.append(
                    "  rest of the image at {:.2f}: {:.1f} % canopy".format(
                        float(result.get("threshold", 0.5)), result["rest_canopy_pct"]
                    )
                )
        else:
            lines = [
                "Mask finalized at {:.2f} · canopy {:.1f} %".format(
                    float(result.get("threshold", self.threshold())), float(result.get("canopy_pct", 0.0))
                )
            ]
        if result.get("left_out"):
            lines.append(
                "  left out of the mask: {} ({:.2f} % of the image; untick and finalize again to put them back)".format(
                    ", ".join(result["left_out"]), float(result.get("left_out_pct") or 0.0)
                )
            )
        if result.get("added_pixels"):
            lines.append(
                "  added to the mask: {} ({:,} pixels; untick and finalize again to take them out)".format(
                    ", ".join(result.get("added") or {}), int(result["added_pixels"])
                )
            )
        # a zero-width space after each / and _ lets a long path wrap instead of widening the panel
        lines.append(
            result.get("mask_path", "").replace("/", "/\u200b").replace("\\", "\\\u200b").replace("_", "_\u200b")
        )
        self.applied_status.setText("\n".join(lines))
        self._show_clip_result(result)
        for button in (
            self.export_bands_button,
            self.export_vis_button,
            self.export_all_button,
            self.aoi_export_button,
            self.other_button,
        ):
            button.setEnabled(True)
        self.export_status.setText("Mask finalized. Choose what to export.")
        self.other_status.setText("Choose the other image, then Mask the other image.")
        self._refresh_goal_buttons()

    def set_exported(self, result):
        bar = self.aoi_progress if result.get("aoi_csv") else self.export_progress
        bar.setValue(100)
        bar.setFormat("Complete")
        if result.get("aoi_csv"):
            outside = result.get("plots_outside", 0)
            self.aoi_status.setText(
                "Plot statistics written · {} plots{} · {} rows\n{}\n{}".format(
                    result.get("plot_count", 0),
                    " ({} outside the image)".format(outside) if outside else "",
                    result.get("row_count", 0),
                    result.get("canopy_csv", ""),
                    result["aoi_csv"],
                )
            )
        elif result.get("other_path"):
            self.other_status.setText(
                "Done · {} band(s), {:.1f} % plant{}.\n{}".format(
                    len(result.get("bands") or []),
                    result.get("plant_pct", 0.0),
                    " · coarser image: ppe_plant_fraction.tif holds each pixel's plant share"
                    if result.get("fraction_path")
                    else "",
                    result.get("export_dir", ""),
                )
            )
        else:
            self.export_status.setText(
                "Export complete · {} GeoTIFFs\n{}".format(result.get("export_count", 0), result.get("export_dir", ""))
            )

    def show_error(self, message):
        """The error, with a button that saves the diagnostic log at once (4.16.1)."""
        self._last_error = str(message or "")
        diagnostics.record("Error shown: " + self._last_error)
        self._bar_for(getattr(self, "_action", "run")).setFormat("Failed")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Plant Pixel Extractor")
        box.setText(self._last_error)
        box.setInformativeText("To report it, save the diagnostic log and send it with a short note.")
        save = box.addButton("Save diagnostic log…", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is save:
            self.save_diagnostic_log()

    def _diagnostic_button(self):
        """'Save diagnostic log…' (Run and Export tabs, and the error message)."""
        button = QPushButton("Save diagnostic log…")
        button.setProperty("secondary", True)
        button.setToolTip(
            "Save one text file with the PPE and QGIS versions, the image and mask details (size, CRS, pixel grid),"
            " the settings, recent errors and the processing logs, to send when something goes wrong."
        )
        button.clicked.connect(lambda _checked=False: self.save_diagnostic_log())
        self.diagnostic_buttons = getattr(self, "diagnostic_buttons", []) + [button]
        return button

    def diagnostic_state(self):
        try:
            config = self.build_config("run")
        except Exception as err:
            config = {"note": "settings could not be read: {}".format(err)}
        return {
            "config": config,
            "result": dict(self.result or {}),
            "log_text": self.log_view.toPlainText(),
            "goal": self.goal.currentText(),
            "tab": self.tabs.tabText(self.tabs.currentIndex()) if hasattr(self, "tabs") else "",
            "last_error": getattr(self, "_last_error", ""),
        }

    def save_diagnostic_log(self, path=None):
        """Ask where to save the diagnostic log (beside the outputs by default) and write it. Returns the path."""
        state = self.diagnostic_state()
        if path is None:
            folder = (state["config"] or {}).get("output_dir") or QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.DocumentsLocation
            )
            if not os.path.isdir(folder):
                folder = os.path.expanduser("~")
            path, _ = QFileDialog.getSaveFileName(
                self, "Save the PPE diagnostic log", os.path.join(folder, diagnostics.default_name()),
                "Text file (*.txt)"
            )
            if not path:
                return ""
        try:
            diagnostics.write_report(path, state)
        except Exception as err:
            QMessageBox.warning(self, "Plant Pixel Extractor", "The diagnostic log could not be saved: {}".format(err))
            return ""
        self.append_log("Diagnostic log saved: {}".format(path))
        try:
            from qgis.utils import iface as _iface

            _iface.messageBar().pushMessage(
                "Plant Pixel Extractor", "Diagnostic log saved: {}".format(path), level=Qgis.MessageLevel.Success,
                duration=8
            )
        except (ImportError, AttributeError, RuntimeError) as err:  # no QGIS message bar: the log line is enough
            self.append_log("(Message bar not available: {})".format(err))
        return path

    def closeEvent(self, event):
        self._save_settings()
        self.closing.emit()
        super().closeEvent(event)

    @staticmethod
    def _stylesheet():
        """Panel style. Every control that is styled at all is styled completely (frame, padding,
        arrow, indicator): a half-styled Qt control falls back to drawing parts of itself natively
        and comes out clipped or overlapping."""
        icons = os.path.join(os.path.dirname(__file__), "icons").replace("\\", "/")
        sheet = """
            QWidget { color: #1f3a30; font-size: 12px; }
            QWidget#ppeHost, QWidget#ppePage, QWidget#ppeViewport, QScrollArea { background: #f3f6f4; }
            QWidget#cardBody, QStackedWidget, QStackedWidget > QWidget { background: transparent; }

            QFrame#ppeHeader { background: #17473a; border-radius: 8px; }
            QLabel#ppeTitle { color: #ffffff; font-size: 15px; font-weight: 700; background: transparent; }
            QLabel#ppeSubtitle { color: #cfe2d8; font-size: 11px; background: transparent; }
            QLabel#ppeBusy { color: #17473a; background: #e8f3c8; border-radius: 6px; padding: 3px 8px;
                             font-size: 11px; font-weight: 600; }

            QLabel#sectionTitle { color: #143d30; font-size: 15px; font-weight: 700; }
            QLabel#ppeHint { color: #5d7268; }
            QLabel#cardTitle { color: #17473a; font-weight: 700; font-size: 12px; background: transparent; }

            QFrame#card { background: #ffffff; border: 1px solid #d9e3dd; border-radius: 8px; }
            QFrame#card QLabel { background: transparent; }
            QFrame#noteBox { background: #ffffff; border: 1px solid #d9e3dd; border-radius: 8px; }
            QFrame#accentBox { background: #e7f2ec; border: 1px solid #cfe4d8; border-radius: 8px; }
            QLabel#noteText { color: #23392f; background: transparent; }
            QLabel#accentText { color: #1d5a42; font-weight: 600; background: transparent; }
            QLabel#statCaption { color: #5d7268; font-size: 11px; font-weight: 600; }
            QLabel#statValue { color: #17734c; font-size: 24px; font-weight: 700; }
            QLabel#autoValue {
                color: #1d5a42;
                background: #eef5f1;
                border: 1px solid #d0e2d7;
                border-radius: 6px;
                padding: 6px 8px;
            }

            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                color: #172d25; background: #ffffff; border: 1px solid #b9c9c0; border-radius: 6px;
                padding: 0px 8px; min-height: 28px; selection-background-color: #267b59; selection-color: #ffffff;
            }
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border: 1px solid #2b8560; }
            QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
                color: #8a9a92;
                background: #f1f4f2;
            }
            QComboBox { padding-right: 28px; }
            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: center right;
                width: 26px;
                border: none;
                background: transparent;
            }
            QComboBox::down-arrow { image: url(@ICONS@/chevron_down.svg); width: 12px; height: 12px; }
            QComboBox QAbstractItemView {
                color: #172d25;
                background: #ffffff;
                border: 1px solid #b9c9c0;
                selection-background-color: #267b59;
                selection-color: #ffffff;
                outline: 0;
            }

            QCheckBox { spacing: 8px; padding: 3px 0px; background: transparent; }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border: 1px solid #8ea69a;
                border-radius: 4px;
                background: #ffffff;
            }
            QCheckBox::indicator:hover { border-color: #2b8560; }
            QCheckBox::indicator:checked { background: #1d7550; border-color: #1d7550; image: url(@ICONS@/check.svg); }
            QCheckBox::indicator:disabled { background: #eef2f0; border-color: #c9d4ce; }
            QCheckBox::indicator:checked:disabled {
                background: #a9c3b6;
                border-color: #a9c3b6;
                image: url(@ICONS@/check_disabled.svg);
            }

            QPushButton {
                min-height: 30px;
                padding: 0px 14px;
                border-radius: 6px;
                border: 1px solid #c3d3ca;
                background: #ffffff;
                color: #1f4d3b;
                font-weight: 600;
            }
            QPushButton:hover { border-color: #2b8560; background: #f4f9f6; }
            QPushButton[primary="true"] { background: #1d7550; color: #ffffff; border-color: #1d7550; }
            QPushButton[primary="true"]:hover { background: #17613f; }
            QPushButton[secondary="true"] { background: #eaf3ee; color: #1f5a42; border-color: #c9ddd1; }
            QPushButton[secondary="true"]:checked { background: #1d7550; color: #ffffff; border-color: #1d7550; }
            QPushButton[danger="true"] { color: #a13c3c; background: #fff5f5; border-color: #e8c3c3; }
            QPushButton#removeButton {
                padding: 0px;
                color: #8a4040;
                background: #ffffff;
                border-color: #e3caca;
                font-size: 13px;
            }
            QPushButton#removeButton:hover { background: #fff3f3; border-color: #c46a6a; }
            QPushButton#removeButton:disabled { color: #c3cbc7; background: #f4f6f5; border-color: #e1e7e4; }
            QPushButton:disabled, QPushButton[primary="true"]:disabled, QPushButton[secondary="true"]:disabled {
                color: #97a69e; background: #edf1ef; border-color: #dde5e0;
            }
            QPushButton[drawing="true"]:disabled {
                color: #3f4d47; background: #d5dcd8; border: 1px dashed #7d8f86; font-style: italic; font-weight: 600;
            }
            QLabel[drawing="true"], QLabel#ppeHint[drawing="true"] { color: #9a5b00; font-weight: 700; }
            QLabel[areaState="drawn"], QLabel#ppeHint[areaState="drawn"] { color: #1d7550; font-weight: 700; }
            QLabel#stageWarning {
                color: #7a4a00;
                background: #fff4dc;
                border: 1px solid #f0c36d;
                border-radius: 6px;
                padding: 6px 8px;
                font-weight: 600;
            }
            QLabel[areaState="drawing"], QLabel#ppeHint[areaState="drawing"] { color: #9a5b00; font-weight: 700; }
            QFrame#paleCard {
                background: #fff6dd;
                border: 1px solid #f0c35a;
                border-left: 5px solid #e6a100;
                border-radius: 8px;
            }
            QFrame#paleCard QLabel { background: transparent; }
            QToolButton#paleTitle {
                text-align: left;
                border: none;
                background: transparent;
                color: #7a4e00;
                font-weight: 700;
                font-size: 13px;
                padding: 3px 0px;
            }
            QToolButton#paleTitle:hover { color: #a86b00; }
            QFrame#paleCard[compact="true"] {
                background: #fffaf0;
                border: 1px solid #f1dcae;
                border-left: 3px solid #e9c46a;
            }
            QFrame#paleCard[compact="true"] QToolButton#paleTitle { font-size: 12px; }
            QLabel#paleText { color: #4a3a12; }
            QLabel#findingTitle { color: #6b4500; font-weight: 700; }

            QToolButton#cardToggle {
                text-align: left; border: none; background: transparent; padding: 0;
                color: #17473a; font-weight: 700; font-size: 12px;
            }
            QToolButton#cardToggle:hover { color: #1d7550; }
            QFrame#ppeFooter { background: #f3f6f4; border-top: 1px solid #d9e3dd; }
            QLabel#zoneSwatch { border: 1px solid rgba(0, 0, 0, 60); border-radius: 4px; }

            QToolButton#sectionToggle {
                text-align: left;
                padding: 7px 10px;
                border: 1px solid #d9e3dd;
                border-radius: 8px;
                background: #ffffff;
                color: #17473a;
                font-weight: 700;
            }
            QToolButton#sectionToggle:hover { border-color: #2b8560; }
            QToolButton#sectionToggle:checked { background: #f7faf8; }

            QProgressBar {
                border: 1px solid #d3dfd8;
                border-radius: 6px;
                background: #e8eeeb;
                text-align: center;
                color: #1f3a30;
                min-height: 20px;
                max-height: 20px;
                font-size: 11px;
            }
            QProgressBar::chunk { background: #8fcfae; border-radius: 5px; }

            QTableWidget {
                color: #1f3a30;
                background: #ffffff;
                alternate-background-color: #f6f9f7;
                gridline-color: #e3ebe6;
                border: 1px solid #d9e3dd;
                border-radius: 6px;
                selection-background-color: #cfe5da;
                selection-color: #17473a;
            }
            QTableWidget::item { padding: 2px 4px; }
            QTableWidget::item:selected { background: #cfe5da; color: #17473a; }
            QHeaderView::section {
                color: #1f3a30;
                background: #e8eeeb;
                border: none;
                border-right: 1px solid #d9e3dd;
                border-bottom: 1px solid #d9e3dd;
                padding: 4px 6px;
                font-weight: 600;
            }
            QTableCornerButton::section { background: #e8eeeb; border: none; }
            QPlainTextEdit {
                color: #23392f;
                background: #ffffff;
                border: 1px solid #d9e3dd;
                border-radius: 6px;
                padding: 4px;
                font-family: Menlo, Consolas, monospace;
                font-size: 10px;
            }

            QTabWidget::pane { border: none; }
            QTabBar { background: transparent; }
            QTabBar::tab {
                padding: 7px 4px;
                margin: 0px;
                color: #5d7268;
                background: transparent;
                border: none;
                border-bottom: 2px solid #dbe4df;
            }
            QTabBar::tab:hover { color: #17473a; }
            QTabBar::tab:selected { color: #17613f; border-bottom: 2px solid #1d7550; font-weight: 700; }
            QTabBar#reviewBar { background: #e8efeb; border-radius: 8px; }
            QTabBar#reviewBar::tab {
                padding: 6px 6px;
                margin: 3px;
                border: none;
                border-radius: 6px;
                color: #4f665b;
                background: transparent;
            }
            QTabBar#reviewBar::tab:selected { background: #ffffff; color: #17613f; font-weight: 700; border: none; }
            QTabBar#reviewBar::tab:hover:!selected { color: #17473a; }

            QSlider::groove:horizontal { height: 6px; border-radius: 3px; background: #dbe5df; }
            QSlider::sub-page:horizontal { background: #2c9367; border-radius: 3px; }
            QSlider::handle:horizontal {
                background: #ffffff;
                border: 2px solid #1d7550;
                width: 16px;
                height: 16px;
                margin: -7px 0px;
                border-radius: 9px;
            }
            QSlider::handle:horizontal:disabled { border-color: #c9d3ce; background: #f1f4f2; }
            QSlider::sub-page:horizontal:disabled { background: #c9d3ce; }
            QSlider::groove:horizontal:disabled { background: #e6ebe8; }
            QPushButton#helpButton { padding: 2px 0px; font-weight: 700; border-radius: 15px; min-height: 26px; }

            QScrollBar:vertical { background: transparent; width: 8px; margin: 0px; }
            QScrollBar::handle:vertical { background: #c4d2ca; border-radius: 4px; min-height: 30px; }
            QScrollBar::handle:vertical:hover { background: #9fb5a9; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
                height: 0px;
                background: transparent;
            }

            QToolTip { color: #ffffff; background-color: #17473a; border: 1px solid #4e806b; padding: 6px; }
            QDialog, QMessageBox { background-color: #f7faf8; }
            QDialog QLabel, QMessageBox QLabel { color: #172d25; background: transparent; }
        """
        return sheet.replace("@ICONS@", icons)
