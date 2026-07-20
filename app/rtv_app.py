from __future__ import annotations

"""RTV-FaceTraining desktop interface.

The interface is implemented with PyQt6 so the trainer carries no Tk dependency.
Harvesting and training remain separate engine processes; this file owns only the
desktop workflow, progress display, previews, and user settings.
"""

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QIcon, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


APP = Path(__file__).resolve().parent
ROOT = APP.parent
ENGINE = ROOT / "engine"
DEFAULT_DATA = ROOT / "data"
SETTINGS = APP / "settings.json"
BASE_DIR = ROOT / "models"
DEFAULT_RTV_OUT = BASE_DIR
PY = next(
    (
        p
        for p in (
            ROOT / ".venv" / "Scripts" / "python.exe",
            ROOT / ".venv" / "bin" / "python",
        )
        if p.exists()
    ),
    Path(sys.executable),
)

BG = "#070b12"
PANEL = "#0d1420"
CARD = "#111b29"
LINE = "#26374a"
INK = "#eef6ff"
DIM = "#91a5ba"
ACCENT = "#66d9ff"
ACCENT_2 = "#8b7bff"
OK = "#55e6a5"
WARN = "#ffc767"
BAD = "#ff738a"

_NOISE = (
    "clearcut",
    "FAILED_PRECONDITION",
    "Source Location Trace",
    "playlog/cplusplus",
    "XNNPACK",
    "feedback_manager",
    "face_landmarker_graph",
    "FaceBlendshapesGraph",
    "Created TensorFlow Lite",
    "gl_context",
    "landmark_projection_calculator",
    "Feedback manager",
)


def _is_noise(line: str) -> bool:
    text = line.strip()
    if len(text) > 6 and text[0] in "WIEF" and text[1:5].isdigit():
        return True
    return any(token in text for token in _NOISE)


class Value:
    """Tiny value adapter preserving the engine-facing get/set API."""

    def __init__(self, value):
        self.value = value
        self.widgets = []

    def get(self):
        return self.value

    def set(self, value):
        self.value = value
        for widget in self.widgets:
            if isinstance(widget, QLineEdit) and widget.text() != str(value):
                widget.setText(str(value))
            elif isinstance(widget, QComboBox):
                index = widget.findText(str(value))
                if index >= 0 and widget.currentIndex() != index:
                    widget.setCurrentIndex(index)
            elif isinstance(widget, QCheckBox) and widget.isChecked() != bool(value):
                widget.setChecked(bool(value))

    def bind(self, widget):
        self.widgets.append(widget)
        self.set(self.value)
        if isinstance(widget, QLineEdit):
            widget.textChanged.connect(self.set)
        elif isinstance(widget, QComboBox):
            widget.currentTextChanged.connect(self.set)
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(self.set)
        return widget


class StatusLabel(QLabel):
    def config(self, text=None, fg=None, **_kwargs):
        if text is not None:
            self.setText(str(text))
        if fg is not None:
            self.setStyleSheet(f"color: {fg}; background: transparent;")


class ActionButton(QPushButton):
    def config(self, state=None, **_kwargs):
        if state is not None:
            self.setEnabled(state not in ("disabled", False))


class ChoiceBox(QComboBox):
    def config(self, state=None, **_kwargs):
        if state is not None:
            self.setEnabled(state not in ("disabled", False))

    def showPopup(self):
        palette = self.view().palette()
        palette.setColor(QPalette.ColorRole.Base, QColor("#101a28"))
        palette.setColor(QPalette.ColorRole.Window, QColor("#101a28"))
        palette.setColor(QPalette.ColorRole.Text, QColor(INK))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#06121d"))
        self.view().setPalette(palette)
        self.view().viewport().setAutoFillBackground(True)
        popup = self.view().window()
        popup.setPalette(palette)
        popup.setAutoFillBackground(True)
        popup.setStyleSheet("background-color:#101a28; border:1px solid #31546c;")
        super().showPopup()


def add_shadow(widget: QWidget, blur: int = 28, y: int = 8, alpha: int = 115):
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(blur)
    shadow.setOffset(0, y)
    shadow.setColor(QColor(0, 0, 0, alpha))
    widget.setGraphicsEffect(shadow)


class GlassCard(QFrame):
    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("glassCard")
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(18, 16, 18, 18)
        self.layout.setSpacing(10)
        if title:
            heading = QLabel(title.upper())
            heading.setObjectName("sectionTitle")
            self.layout.addWidget(heading)
        add_shadow(self)


class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RTV-FaceTraining")
        self.resize(1480, 900)
        self.setMinimumSize(1120, 720)
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue = queue.Queue()
        self._preview_path: Path | None = None
        self._preview_pixmap: QPixmap | None = None
        self._preview_seen = None
        self.active_btn = None
        self._pending_character = None
        self._stop_file: Path | None = None
        self._graceful_stop = False
        self._stop_pending = False
        self._harvest_video_index = 0
        self._harvest_video_count = 1
        self._training_total_steps = 1

        saved = {}
        if SETTINGS.exists():
            try:
                saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
            except Exception:
                saved = {}

        self.data_dir = Value(saved.get("data_dir") or str(DEFAULT_DATA))
        self.videos = Value(saved.get("videos", ""))
        self.name = Value(saved.get("name", ""))
        self.harvest_size = Value(saved.get("size", "768"))
        self.rate = Value(saved.get("rate", "6 / sec"))
        self.blur = Value(saved.get("blur", "Normal"))
        self.multi_people = Value(saved.get("multi_people", False))
        self.max_people = Value(saved.get("max_people", "5"))
        self.resume = Value(True)
        self.rtv_out = Value(saved.get("rtv_out") or str(DEFAULT_RTV_OUT))
        self.t_size = Value(saved.get("t_size", "768"))
        self.t_batch = Value(saved.get("t_batch", "4"))
        self.t_epochs = Value(saved.get("t_epochs", "12"))
        self.pass_trainer = Value(True)
        self.t_resume = Value(True)
        self.device = Value(saved.get("device", "CPU"))
        self._rates = {
            "1 / sec": 1.0,
            "2 / sec": 2.0,
            "3 / sec": 3.0,
            "6 / sec": 6.0,
            "12 / sec": 12.0,
            "Every frame": 999.0,
        }
        self._blurs = {"Off": 0.0, "Light": 10.0, "Normal": 20.0, "Strict": 35.0}

        self._build()
        self.refresh()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._drain)
        self.timer.start(120)
        threading.Thread(target=self._detect_gpu, daemon=True).start()

    # ---- interface -----------------------------------------------------

    def _build(self):
        shell = QWidget()
        shell.setObjectName("shell")
        self.setCentralWidget(shell)
        outer = QVBoxLayout(shell)
        outer.setContentsMargins(22, 18, 22, 22)
        outer.setSpacing(16)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title = QLabel("RTV-FaceTraining")
        title.setObjectName("appTitle")
        subtitle = QLabel("Source texture  •  neutral material  •  identity training")
        subtitle.setObjectName("appSubtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)
        self.device_lbl = StatusLabel("Checking GPU…")
        self.device_lbl.setObjectName("deviceBadge")
        header.addWidget(self.device_lbl, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(10)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setSizes([430, 1000])
        splitter.setStretchFactor(1, 1)
        outer.addWidget(splitter, 1)

        self.setStyleSheet(self._stylesheet())

    def _build_left(self):
        scroll = QScrollArea()
        scroll.setObjectName("leftScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(395)
        content = QWidget()
        content.setObjectName("leftContent")
        content.setMinimumWidth(0)
        content.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        stack = QVBoxLayout(content)
        stack.setContentsMargins(8, 8, 18, 18)
        stack.setSpacing(14)

        source = GlassCard("Source")
        source.layout.addLayout(self._path_row("Videos folder (.mp4)", self.videos, self.pick_videos))
        stack.addWidget(source)

        characters = GlassCard("Characters")
        self.chars = QListWidget()
        self.chars.setMinimumHeight(142)
        self.chars.itemSelectionChanged.connect(self._character_selected)
        characters.layout.addWidget(self.chars)
        row = QHBoxLayout()
        row.addWidget(self._button("Refresh", self.refresh))
        row.addWidget(self._button("Inspect", self.inspect))
        row.addWidget(self._button("Delete", self.delete, danger=True))
        characters.layout.addLayout(row)
        self.sep_btn = self._button("Separate existing mixed folder", self.separate_people)
        characters.layout.addWidget(self.sep_btn)
        stack.addWidget(characters)

        work = GlassCard("Workflow")
        tabs = QHBoxLayout()
        self.harvest_tab = self._button("1  HARVEST", lambda: self._tab("harvest"))
        self.train_tab = self._button("2  TRAIN", lambda: self._tab("train"))
        tabs.addWidget(self.harvest_tab)
        tabs.addWidget(self.train_tab)
        work.layout.addLayout(tabs)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_harvest())
        self.pages.addWidget(self._build_train())
        work.layout.addWidget(self.pages)
        stack.addWidget(work)
        stack.addStretch(1)
        scroll.setWidget(content)
        self._tab("harvest")
        return scroll

    def _build_harvest(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(10)
        layout.addLayout(self._path_row("Crops folder (output)", self.data_dir, self.pick_data, self.open_data))
        layout.addLayout(self._line_row("Character name", self.name))

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.addLayout(self._combo_column("Face size", self.harvest_size, ["512", "768", "1024"]), 0, 0)
        grid.addLayout(self._combo_column("Faces/sec", self.rate, list(self._rates)), 0, 1)
        grid.addLayout(self._combo_column("Reject blur", self.blur, list(self._blurs)), 0, 2)
        layout.addLayout(grid)

        layout.addWidget(self._check("Resume — skip completed videos", self.resume))
        multi = QHBoxLayout()
        multi.addWidget(self._check("Separate multiple people automatically", self.multi_people), 1)
        multi.addWidget(QLabel("Maximum"))
        multi.addWidget(self._combo(self.max_people, ["2", "3", "5", "8"]))
        layout.addLayout(multi)
        hint = QLabel(
            "Harvest at the largest useful face size. Downscaling is safe; "
            "upscaling a soft source cannot restore detail."
        )
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        layout.addWidget(hint)

        actions = QHBoxLayout()
        self.go = self._button("Harvest", self.harvest, primary=True)
        self.stop_btn = self._button("Stop", self.stop, danger=True)
        self.stop_btn.setEnabled(False)
        actions.addWidget(self.go, 1)
        actions.addWidget(self.stop_btn)
        layout.addLayout(actions)

        self.harvest_progress = self._progress_bar("Harvest ready")
        layout.addWidget(self.harvest_progress)

        stats = QHBoxLayout()
        self.kept_lbl = self._status("kept 0", OK, True)
        self.rej_lbl = self._status("rejected 0", WARN)
        stats.addWidget(self.kept_lbl)
        stats.addWidget(self.rej_lbl)
        stats.addStretch(1)
        layout.addLayout(stats)
        self.vid_lbl = self._status("", DIM)
        self.track_lbl = self._status("", OK, True)
        self.verdict = self._status("", DIM)
        layout.addWidget(self.vid_lbl)
        layout.addWidget(self.track_lbl)
        layout.addWidget(self.verdict)
        return page

    def _build_train(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(10)
        layout.addLayout(self._path_row("Crops folder (input)", self.data_dir, self.pick_data))
        layout.addLayout(self._path_row("Where the .rtv is saved", self.rtv_out, self.pick_out))
        layout.addLayout(self._line_row("Character name (.rtv filename)", self.name))

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.addLayout(self._combo_column("Face size", self.t_size, ["256", "512", "768", "1024"]), 0, 0)
        grid.addLayout(self._combo_column("Batch", self.t_batch, ["1", "2", "4", "6", "8"]), 0, 1)
        grid.addLayout(self._combo_column("Full epochs", self.t_epochs, ["8", "12", "20", "40", "80", "200"]), 0, 2)
        layout.addLayout(grid)

        device_row = QHBoxLayout()
        device_row.addWidget(QLabel("Run on"))
        self.device_menu = self._combo(self.device, ["CPU", "GPU"])
        device_row.addWidget(self.device_menu)
        self.gpu_hint = self._status("Checking hardware…", DIM)
        device_row.addWidget(self.gpu_hint, 1)
        layout.addLayout(device_row)
        layout.addWidget(self._check("Lighting-neutral material trainer — real skin, age, eyes", self.pass_trainer))
        hint = QLabel(
            "The app locks training to the harvested resolution. At 768px or higher, "
            "the engine may lower the requested batch to fit GPU memory."
        )
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        layout.addWidget(hint)

        actions = QHBoxLayout()
        self.train_go = self._button("Train Character (.rtv)", self.train_character, primary=True)
        self.train_stop = self._button("Stop & Export .rtv", self.stop, danger=True)
        self.train_stop.setEnabled(False)
        actions.addWidget(self.train_go, 1)
        actions.addWidget(self.train_stop)
        layout.addLayout(actions)

        self.train_progress = self._progress_bar("Training ready")
        layout.addWidget(self.train_progress)

        stats = QHBoxLayout()
        self.ep_lbl = self._status("epoch 0", INK, True)
        self.step_lbl = self._status("", DIM)
        stats.addWidget(self.ep_lbl)
        stats.addWidget(self.step_lbl)
        stats.addStretch(1)
        layout.addLayout(stats)
        self.id_lbl = self._status("", DIM, True)
        self.id_verdict = self._status("", DIM)
        self.loss_lbl = self._status("", DIM)
        layout.addWidget(self.id_lbl)
        layout.addWidget(self.id_verdict)
        layout.addWidget(self.loss_lbl)
        return page

    def _build_right(self):
        right = QWidget()
        layout = QVBoxLayout(right)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(14)

        preview_card = GlassCard("What the scan sees")
        self.canvas = QLabel("Harvest a character and the diagnostics appear here.")
        self.canvas.setObjectName("preview")
        self.canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.setMinimumHeight(430)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        preview_card.layout.addWidget(self.canvas, 1)
        layout.addWidget(preview_card, 3)

        log_card = GlassCard("Live log")
        self.log = QTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        log_card.layout.addWidget(self.log)
        layout.addWidget(log_card, 2)
        return right

    def _tab(self, key: str):
        harvest = key == "harvest"
        self.pages.setCurrentIndex(0 if harvest else 1)
        self.harvest_tab.setProperty("selected", harvest)
        self.train_tab.setProperty("selected", not harvest)
        for button in (self.harvest_tab, self.train_tab):
            button.style().unpolish(button)
            button.style().polish(button)

    def _button(self, text, callback, primary=False, danger=False):
        button = ActionButton(text)
        button.setProperty("primary", primary)
        button.setProperty("danger", danger)
        button.clicked.connect(callback)
        return button

    def _status(self, text, colour=DIM, bold=False):
        label = StatusLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet(
            f"color:{colour}; background:transparent; font-weight:{700 if bold else 500};"
        )
        return label

    def _progress_bar(self, phase):
        bar = QProgressBar()
        bar.setObjectName("glowProgress")
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(True)
        bar.setFormat(f"{phase}  %p%")
        bar.setMinimumHeight(22)
        glow = QGraphicsDropShadowEffect(bar)
        glow.setBlurRadius(18)
        glow.setOffset(0, 0)
        glow.setColor(QColor(75, 220, 255, 145))
        bar.setGraphicsEffect(glow)
        return bar

    @staticmethod
    def _set_progress(bar, value=None, phase=None, busy=False):
        if busy:
            bar.setRange(0, 0)
            bar.setFormat(phase or "Working")
            return
        if bar.minimum() == 0 and bar.maximum() == 0:
            bar.setRange(0, 100)
        if value is not None:
            bar.setValue(max(0, min(100, int(round(value)))))
        bar.setFormat(f"{phase or 'Progress'}  %p%")

    def _line(self, var: Value):
        edit = QLineEdit()
        edit.setMinimumWidth(0)
        var.bind(edit)
        return edit

    def _combo(self, var: Value, options):
        combo = ChoiceBox()
        combo.addItems([str(item) for item in options])
        var.bind(combo)
        return combo

    def _check(self, text, var: Value):
        check = QCheckBox(text)
        var.bind(check)
        return check

    def _line_row(self, label, var):
        box = QVBoxLayout()
        box.setSpacing(4)
        box.addWidget(QLabel(label))
        box.addWidget(self._line(var))
        return box

    def _path_row(self, label, var, browse, secondary=None):
        box = QVBoxLayout()
        box.setSpacing(4)
        box.addWidget(QLabel(label))
        row = QHBoxLayout()
        row.setSpacing(7)
        row.addWidget(self._line(var), 1)
        if secondary:
            row.addWidget(self._button("Open", secondary))
        row.addWidget(self._button("Browse", browse))
        box.addLayout(row)
        return box

    def _combo_column(self, label, var, options):
        box = QVBoxLayout()
        box.setSpacing(4)
        box.addWidget(QLabel(label))
        box.addWidget(self._combo(var, options))
        return box

    @staticmethod
    def _stylesheet():
        return f"""
        * {{
            font-family: 'Segoe UI Variable', 'Segoe UI';
            font-size: 13px;
            color: {INK};
        }}
        QWidget#shell {{
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                        stop:0 #070b12, stop:0.45 #0c1422, stop:1 #12102a);
        }}
        QScrollArea#leftScroll, QWidget#leftContent {{ background: transparent; }}
        QFrame#glassCard {{
            background-color: rgba(20, 31, 47, 218);
            border: 1px solid rgba(120, 177, 220, 52);
            border-radius: 18px;
        }}
        QLabel#appTitle {{
            font-size: 25px; font-weight: 750;
            color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                   stop:0 {ACCENT}, stop:1 #b4a7ff);
        }}
        QLabel#appSubtitle {{ color: {DIM}; font-size: 12px; }}
        QLabel#sectionTitle {{ color: {ACCENT}; font-size: 11px; font-weight: 750; letter-spacing: 1px; }}
        QLabel#hint {{ color: {DIM}; font-size: 12px; line-height: 1.3; }}
        QLabel#deviceBadge {{
            color: {DIM}; background: rgba(17, 28, 43, 220);
            border: 1px solid rgba(102, 217, 255, 65);
            border-radius: 13px; padding: 8px 14px; font-weight: 650;
        }}
        QLabel#preview {{
            color: {DIM}; background: rgba(3, 8, 15, 155);
            border: 1px solid rgba(112, 166, 206, 45);
            border-radius: 14px; padding: 8px;
        }}
        QLineEdit, QComboBox, QListWidget, QTextEdit {{
            background: rgba(3, 9, 16, 180);
            border: 1px solid rgba(115, 166, 205, 56);
            border-radius: 10px;
            padding: 8px 10px;
            selection-background-color: #246586;
        }}
        QLineEdit:focus, QComboBox:focus, QListWidget:focus {{
            border: 1px solid rgba(102, 217, 255, 175);
        }}
        QListWidget::item {{ padding: 8px; border-radius: 7px; }}
        QListWidget::item:selected {{ background: rgba(67, 156, 207, 100); }}
        QTextEdit#log {{
            font-family: 'Cascadia Mono', Consolas; font-size: 12px;
            color: #cfe0ee; padding: 10px;
        }}
        QPushButton {{
            color: {INK}; background: rgba(43, 58, 75, 220);
            border: 1px solid rgba(134, 183, 219, 42);
            border-radius: 10px; padding: 9px 13px; font-weight: 600;
        }}
        QPushButton:hover {{ background: rgba(58, 78, 99, 235); border-color: rgba(102,217,255,105); }}
        QPushButton:pressed {{ background: rgba(31, 47, 64, 245); }}
        QPushButton[primary='true'], QPushButton[selected='true'] {{
            color: #06121d;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 {ACCENT}, stop:1 {ACCENT_2});
            border: 0; font-weight: 750;
        }}
        QPushButton[danger='true'] {{ color: {BAD}; background: rgba(91, 35, 52, 170); }}
        QPushButton:disabled {{ color: #607083; background: rgba(25, 33, 43, 145); }}
        QCheckBox {{ spacing: 8px; color: #dbe8f2; }}
        QCheckBox::indicator {{ width: 17px; height: 17px; border-radius: 5px;
                               border: 1px solid #60788e; background: #08101a; }}
        QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
        QComboBox::drop-down {{ border: 0; width: 24px; }}
        QComboBox QAbstractItemView {{
            color: {INK};
            background-color: #101a28;
            border: 1px solid rgba(102, 217, 255, 105);
            selection-color: #06121d;
            selection-background-color: {ACCENT};
            outline: 0;
            padding: 5px;
        }}
        QComboBox QAbstractItemView::item {{ min-height: 27px; padding: 4px 8px; }}
        QMessageBox {{ background-color: #111b29; }}
        QMessageBox QLabel {{ color: {INK}; background: transparent; min-width: 250px; }}
        QMessageBox QPushButton {{ min-width: 76px; color: {INK}; background: #26384c; }}
        QProgressBar#glowProgress {{
            color: #eaffff;
            background: rgba(3, 9, 16, 210);
            border: 1px solid rgba(102, 217, 255, 90);
            border-radius: 8px;
            text-align: center;
            font-size: 11px;
            font-weight: 750;
            padding: 1px;
        }}
        QProgressBar#glowProgress::chunk {{
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #42e8b4, stop:0.52 #55d8ff, stop:1 #8878ff);
            border-radius: 7px;
        }}
        QSplitter::handle {{ background: transparent; }}
        QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
        QScrollBar::handle:vertical {{ background: rgba(116, 151, 180, 85); border-radius: 4px; min-height: 28px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        """

    # ---- data ----------------------------------------------------------

    def _detect_gpu(self):
        try:
            result = subprocess.run(
                [
                    str(PY),
                    "-c",
                    "import torch;print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')",
                ],
                capture_output=True,
                text=True,
                timeout=40,
            )
            name = result.stdout.strip()
        except Exception:
            name = ""
        self.q.put(json.dumps({"ev": "device_found", "name": name}))

    def _data(self) -> Path:
        raw = self.data_dir.get().strip()
        directory = Path(raw) if raw else DEFAULT_DATA
        if (directory / "landmarks.npz").exists():
            return directory.parent
        return directory

    def _faceset_size(self, directory: Path) -> int | None:
        state = directory / "_harvest.json"
        if state.exists():
            try:
                value = json.loads(state.read_text(encoding="utf-8")).get("size")
                if value:
                    return int(value)
            except (OSError, ValueError, TypeError):
                pass
        first = next(iter(sorted(directory.glob("*.jpg"))), None)
        if first is not None:
            try:
                from PIL import Image

                with Image.open(first) as image:
                    return int(image.height)
            except Exception:
                pass
        return None

    @staticmethod
    def _safe_character_name(value: str, fallback: str = "character") -> str:
        value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value.strip())
        value = re.sub(r"\s+", " ", value).strip(" .")
        return value or fallback

    def _write(self, text):
        self.log.append(str(text))
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def _clear_log(self):
        self.log.clear()

    def _empty(self, message):
        self._preview_path = None
        self._preview_pixmap = None
        self.canvas.clear()
        self.canvas.setText(message)

    def _character_selected(self):
        selected = self._selected()
        if selected is None:
            return
        self.name.set(selected.name)
        size = self._faceset_size(selected)
        if size:
            self.t_size.set(str(size))

    def refresh(self):
        current = self._selected()
        current_name = current.name if current else None
        self.chars.clear()
        if not self._data().exists():
            return
        select_row = -1
        for directory in sorted(path for path in self._data().iterdir() if path.is_dir()):
            count = len([path for path in directory.glob("*.jpg") if not path.name.startswith("_")])
            if not count:
                continue
            size = "?"
            state = directory / "_harvest.json"
            if state.exists():
                try:
                    size = json.loads(state.read_text(encoding="utf-8")).get("size", "?")
                except Exception:
                    pass
            self.chars.addItem(f"{directory.name}   {count} crops @ {size}")
            if directory.name == current_name:
                select_row = self.chars.count() - 1
        if select_row >= 0:
            self.chars.setCurrentRow(select_row)

    def _selected(self) -> Path | None:
        item = self.chars.currentItem()
        if item is None:
            return None
        return self._data() / item.text().split("   ")[0]

    def inspect(self):
        directory = self._selected()
        if directory is None:
            QMessageBox.information(self, "Pick a character", "Select a character first.")
            return
        preview = directory / "_preview.jpg"
        if preview.exists():
            self._show(preview)
            self._write(f"\nshowing the last scan preview for {directory.name}")
        else:
            self._write(f"\n{directory.name} has no preview yet. Harvest it to build one.")
        state = directory / "_harvest.json"
        if state.exists():
            data = json.loads(state.read_text(encoding="utf-8"))
            self._write(json.dumps({k: v for k, v in data.items() if k != "videos_done"}, indent=2))

    def delete(self):
        directory = self._selected()
        if directory is None:
            return
        count = len(list(directory.glob("*.jpg")))
        answer = QMessageBox.question(
            self,
            "Delete character",
            f"Delete {directory.name} and its {count} crops?\n\n{directory}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            shutil.rmtree(directory, ignore_errors=True)
            self._write(f"deleted {directory.name}")
            self.refresh()

    def separate_people(self):
        if self.proc and self.proc.poll() is None:
            QMessageBox.information(self, "Busy", "A job is already running. Stop it first.")
            return
        directory = self._selected()
        if directory is None:
            QMessageBox.information(self, "Pick a folder", "Select the harvested folder first.")
            return
        answer = QMessageBox.question(
            self,
            "Separate people",
            f"Split {directory.name} into one folder per person? Crops are moved, none are lost.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        command = [str(PY), str(ENGINE / "cluster.py"), "--dir", str(directory)]
        self._clear_log()
        self._write(f"separating people in {directory.name}...\n")
        self._empty("Recognising faces…")
        self.go.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._graceful_stop = False
        self._stop_file = None
        threading.Thread(target=self._run, args=(command,), daemon=True).start()

    # ---- pickers -------------------------------------------------------

    def pick_data(self):
        path = QFileDialog.getExistingDirectory(
            self, "Where crops are kept", self.data_dir.get() or str(DEFAULT_DATA)
        )
        if path:
            self.data_dir.set(path)
            self._save()
            self.refresh()
            self._write(f"crops folder -> {path}")

    def open_data(self):
        directory = self._data()
        directory.mkdir(parents=True, exist_ok=True)
        os.startfile(str(directory))

    def pick_videos(self):
        path = QFileDialog.getExistingDirectory(self, "Folder of .mp4 for one character")
        if path:
            self.videos.set(path)
            if not self.name.get().strip():
                self.name.set(Path(path).name)

    def pick_out(self):
        path = QFileDialog.getExistingDirectory(
            self, "Where the .rtv is saved", self.rtv_out.get() or str(DEFAULT_RTV_OUT)
        )
        if path:
            self.rtv_out.set(path)
            self._save()

    def _save(self):
        try:
            SETTINGS.write_text(
                json.dumps(
                    {
                        "data_dir": self.data_dir.get(),
                        "videos": self.videos.get(),
                        "name": self.name.get(),
                        "size": self.harvest_size.get(),
                        "rate": self.rate.get(),
                        "blur": self.blur.get(),
                        "multi_people": self.multi_people.get(),
                        "max_people": self.max_people.get(),
                        "rtv_out": self.rtv_out.get(),
                        "t_size": self.t_size.get(),
                        "t_batch": self.t_batch.get(),
                        "t_epochs": self.t_epochs.get(),
                        "pass_trainer": self.pass_trainer.get(),
                        "device": self.device.get(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ---- jobs ----------------------------------------------------------

    def harvest(self):
        if self.proc and self.proc.poll() is None:
            return
        videos = self.videos.get().strip()
        if not videos or not Path(videos).exists():
            QMessageBox.warning(self, "Videos", "Pick a folder of .mp4 first.")
            return
        name = self._safe_character_name(self.name.get(), Path(videos).name)
        output = self._data() / name
        self._save()
        command = [
            str(PY),
            str(ENGINE / "harvest.py"),
            "--videos",
            videos,
            "--out",
            str(output),
            "--name",
            name,
            "--size",
            self.harvest_size.get(),
            "--fps",
            str(self._rates.get(self.rate.get(), 6.0)),
            "--min-sharp",
            str(self._blurs.get(self.blur.get(), 20.0)),
            "--preview-every",
            "25",
        ]
        if self.pass_trainer.get():
            command.append("--raw-material")
            self._write("material v3 harvest: raw aligned RGB, no baked colour-mask patch\n")
        if self.multi_people.get():
            command += ["--cluster", "--max-faces", self.max_people.get()]
            self._write(f"multi-person mode: up to {self.max_people.get()} faces\n")
        elif self.resume.get():
            command.append("--resume")
        self._clear_log()
        self._write(f"harvesting {name}\n")
        self._harvest_video_index = 0
        self._harvest_video_count = 1
        self._set_progress(self.harvest_progress, 0, "Harvest")
        self._empty("Scanning…")
        self.go.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._preview_seen = None
        self.active_btn = self.go
        self._graceful_stop = False
        self._stop_file = None
        threading.Thread(target=self._run, args=(command,), daemon=True).start()

    def train_character(self):
        if self.proc and self.proc.poll() is None:
            QMessageBox.information(self, "Busy", "A job is already running. Stop it first.")
            return
        directory = self._selected()
        if directory is None:
            QMessageBox.information(self, "Pick a character", "Select a character to train.")
            return
        harvest_size = self._faceset_size(directory)
        if harvest_size is None:
            QMessageBox.warning(self, "Harvest size unknown", "Inspect the crops first.")
            return
        self.t_size.set(str(harvest_size))
        name = self._safe_character_name(self.name.get(), directory.name)
        self.name.set(name)
        self._save()
        rtv_dir = self.rtv_out.get().strip() or str(BASE_DIR / "Model")
        trainer = "train_char_passes.py" if self.pass_trainer.get() else "train_char.py"
        stop_file = ROOT / "models" / f".{name}.{os.getpid()}.stop-request"
        self._stop_file = stop_file
        command = [
            str(PY),
            str(ENGINE / trainer),
            "--dir",
            str(directory),
            "--out",
            rtv_dir,
            "--name",
            name,
            "--size",
            self.t_size.get(),
            "--batch",
            self.t_batch.get(),
            "--epochs",
            self.t_epochs.get(),
            "--preview-every",
            "100",
            "--device",
            "cuda" if self.device.get() == "GPU" else "cpu",
            "--stop-file",
            str(stop_file),
        ]
        self._clear_log()
        mode = "lighting-neutral material v3" if self.pass_trainer.get() else "standard"
        self._write(
            f"training {directory.name} as {name} -> {name}.rtv [{mode}]  "
            f"({harvest_size}px, {self.t_epochs.get()} full epochs)\n"
        )
        self._launch_train(command)

    def _start_character(self, name, output):
        self._save()
        rtv_dir = self.rtv_out.get().strip() or str(BASE_DIR)
        command = [
            str(PY), str(ENGINE / "train.py"), "--data", str(self._data()),
            "--out", str(output), "--only", name, "--rtv-out", rtv_dir,
            "--size", self.t_size.get(), "--batch", self.t_batch.get(),
            "--epochs", self.t_epochs.get(), "--preview-every", "100",
            "--device", "cuda" if self.device.get() == "GPU" else "cpu",
        ]
        self._clear_log()
        self._write(f"fitting {name} -> {name}.rtv  (saved to {rtv_dir})\n")
        self._launch_train(command)

    def _start_base(self, output):
        self._save()
        command = [
            str(PY), str(ENGINE / "train.py"), "--data", str(self._data()),
            "--out", str(output), "--size", self.t_size.get(),
            "--batch", self.t_batch.get(), "--epochs", self.t_epochs.get(),
            "--preview-every", "100",
            "--device", "cuda" if self.device.get() == "GPU" else "cpu",
        ]
        if self.t_resume.get():
            command.append("--resume")
        self._clear_log()
        self._write("building the base (one time)\n")
        self._launch_train(command)

    def _launch_train(self, command):
        if "--stop-file" in command:
            self._graceful_stop = True
            self._stop_pending = False
            if self._stop_file:
                self._stop_file.parent.mkdir(parents=True, exist_ok=True)
                self._stop_file.unlink(missing_ok=True)
        self._write(" ".join(command) + "\n")
        self._training_total_steps = 1
        self._set_progress(self.train_progress, 0, "Starting training")
        self._empty("Starting…")
        self.train_go.setEnabled(False)
        self.train_stop.setEnabled(True)
        self.active_btn = self.train_go
        threading.Thread(target=self._run, args=(command,), daemon=True).start()

    def _identity(self, moved: float, accuracy: float, step: int):
        self.id_lbl.config(text=f"identity moved {moved:.1f}/255   critic reads it right {accuracy * 100:.0f}%")
        if step < 400:
            self.id_verdict.config(text="too early to judge. Give it a few hundred steps.", fg=DIM)
        elif moved < 3.0:
            self.id_lbl.config(fg=BAD)
            self.id_verdict.config(text="STOP. Identity is not landing.", fg=BAD)
        elif moved < 8.0 or accuracy < 0.5:
            self.id_lbl.config(fg=WARN)
            self.id_verdict.config(text="weak but moving. Watch the preview.", fg=WARN)
        else:
            self.id_lbl.config(fg=OK)
            self.id_verdict.config(text="identity is landing. Let it run.", fg=OK)

    def _run(self, command):
        try:
            self.proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=str(ENGINE),
            )
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                self.q.put(line.rstrip("\n"))
        except Exception as error:
            self.q.put(json.dumps({"ev": "error", "message": str(error)}))
        finally:
            self.q.put("__DONE__")

    def stop(self):
        self._pending_character = None
        if self.proc and self.proc.poll() is None:
            if self._graceful_stop and self._stop_file:
                if self._stop_pending:
                    return
                try:
                    self._stop_file.parent.mkdir(parents=True, exist_ok=True)
                    self._stop_file.write_text("export", encoding="utf-8")
                except OSError as error:
                    QMessageBox.critical(self, "Cannot request export", str(error))
                    return
                self._stop_pending = True
                self.train_stop.setText("Saving .rtv…")
                self.train_stop.setEnabled(False)
                self._write("\nStop requested. Finishing the current batch and exporting a safe .rtv…")
            else:
                self.proc.terminate()
                self._write("\nstopped.")

    # ---- events --------------------------------------------------------

    def _drain(self):
        try:
            while True:
                self._handle(self.q.get_nowait())
        except queue.Empty:
            pass

    def _show(self, path: Path):
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            return
        self._preview_path = path
        self._preview_pixmap = pixmap
        self._fit_preview()

    def _fit_preview(self):
        if not self._preview_pixmap:
            return
        size = self.canvas.contentsRect().size()
        scaled = self._preview_pixmap.scaled(
            max(1, size.width() - 12),
            max(1, size.height() - 12),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.canvas.setText("")
        self.canvas.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self._fit_preview)

    def _tracking(self, rate: float, count: int):
        percent = rate * 100
        if rate < 0.10:
            self.track_lbl.config(text=f"tracking OK   {count} dropped  ({percent:.0f}%)", fg=OK)
            self.verdict.config(text="let it run", fg=DIM)
        elif rate < 0.25:
            self.track_lbl.config(text=f"tracking POOR   {count} dropped  ({percent:.0f}%)", fg=WARN)
            self.verdict.config(text="watch profiles and fast turns", fg=WARN)
        else:
            self.track_lbl.config(text=f"tracking BAD   {count} dropped  ({percent:.0f}%)", fg=BAD)
            self.verdict.config(text="STOP. More than a quarter is being rejected.", fg=BAD)

    def _handle(self, line: str):
        if line == "__DONE__":
            self.go.setEnabled(True)
            self.train_go.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.train_stop.setEnabled(False)
            self.train_stop.setText("Stop & Export .rtv")
            if self._stop_file:
                self._stop_file.unlink(missing_ok=True)
            self._stop_file = None
            self._graceful_stop = False
            self._stop_pending = False
            self.proc = None
            self.refresh()
            if self._pending_character:
                name = self._pending_character
                self._pending_character = None
                output = BASE_DIR
                if (output / "base.pt").exists():
                    self._write(f"\nbase ready. Now making {name}.rtv...\n")
                    self._start_character(name, output)
                else:
                    self._write("\nbase did not finish; character was not made.")
            return
        if not line.startswith("{"):
            if line.strip() and not _is_noise(line):
                self._write(line)
            return
        try:
            event = json.loads(line)
        except Exception:
            self._write(line)
            return

        kind = event.get("ev")
        if kind == "stop_requested":
            self._write(event.get("message", "Stop received. Exporting .rtv…"))
            self._empty("Saving a valid .rtv…")
            self._set_progress(self.train_progress, phase="Exporting safe .rtv", busy=True)
            return
        if kind == "prepare_start":
            self._empty("Preparing lighting-neutral skin materials…")
            self._write("preparing the harvested skin materials before epoch 0...")
            self._set_progress(self.train_progress, phase="Preparing skin materials", busy=True)
            return
        if kind == "passes_start":
            self._empty(f"Building material passes: 0 / {event.get('missing', '?')}")
            self._write(f"building {event.get('missing', '?')} missing material passes...")
            self._set_progress(self.train_progress, 0, "Material passes")
            return
        if kind == "passes_progress":
            done, total = event.get("done", 0), event.get("of", "?")
            self._empty(f"Building material passes: {done} / {total}")
            self._write(f"  material passes {done}/{total}")
            if isinstance(total, (int, float)) and total:
                self._set_progress(self.train_progress, done * 100 / total, "Material passes")
            return
        if kind == "fuse_start":
            self._empty(f"Fusing clean skin references: 0 / {event.get('candidates', '?')}")
            self._write("selecting and fusing clean neutral skin references...")
            self._set_progress(self.train_progress, 0, "Fusing skin references")
            return
        if kind == "fuse_progress":
            done, total = event.get("done", 0), event.get("of", "?")
            self._empty(f"Fusing clean skin references: {done} / {total}")
            if isinstance(total, (int, float)) and total:
                self._set_progress(self.train_progress, done * 100 / total, "Fusing skin references")
            return
        if kind == "fuse_ready":
            self._write(f"  neutral reference ready from {event.get('references', '?')} clean views")
            return
        if kind == "bank_start":
            self._empty(f"Building pose bank: 0 / {event.get('candidates', '?')}")
            self._write(f"building pose bank from {event.get('candidates', '?')} sampled crops...")
            self._set_progress(self.train_progress, 0, "Building pose bank")
            return
        if kind == "bank_progress":
            done, total = event.get("done", 0), event.get("of", "?")
            self._empty(f"Building pose bank: {done} / {total}")
            if isinstance(total, (int, float)) and total:
                self._set_progress(self.train_progress, done * 100 / total, "Building pose bank")
            return
        if kind == "bank_ready":
            self._write(f"  pose bank ready: {event.get('views', '?')} views")
            return
        if kind == "clustering":
            self._write(f"recognising {event['faces']} faces...")
            return
        if kind == "clusters":
            self._write(f"found {event['found']} people, keeping {event['kept']}  sizes {event.get('sizes')}")
            return
        if kind == "person":
            self._write(f"  {event['name']}: {event['crops']} crops")
            return
        if kind == "finish" and "people" in event:
            self._write(f"\ndone. Separated into {event['people']} people.")
            self.refresh()
            return
        if kind == "finish" and "refs" in event:
            self._write(f"\n{event.get('message', '')}")
            self.train_go.setEnabled(True)
            self.train_stop.setEnabled(False)
            return
        if kind == "device_found":
            name = event.get("name", "")
            if name:
                self.device_lbl.config(text=f"GPU available  •  {name}", fg=OK)
                self.gpu_hint.config(text=f"GPU: {name}")
                self.device.set("GPU")
            else:
                self.device_lbl.config(text="CPU mode  •  no GPU found", fg=WARN)
                self.gpu_hint.config(text="CPU only")
                self.device.set("CPU")
                self.device_menu.setEnabled(False)
            return
        if kind == "device":
            on_gpu = event.get("device") == "cuda"
            self._write(f"running on: {event.get('name', event.get('device'))}")
            self.device_lbl.config(
                text=f"GPU  •  {event.get('name')}" if on_gpu else event.get("name", "CPU"),
                fg=OK if on_gpu else WARN,
            )
            return
        if kind == "start" and "characters" in event:
            self._write(
                f"{event['n']} characters, {event['crops']} crops, {event['size']}px, "
                f"batch {event['batch']} on {event['device']}"
            )
            self._write("  " + ", ".join(event["characters"]))
            self._write(f"  model {event['model']}\n")
        elif kind == "batch":
            self._write(event["message"])
        elif kind == "resumed":
            self._write(f"continuing from epoch {event['epoch']}\n")
        elif kind == "step":
            self.ep_lbl.config(text=f"epoch {event['epoch']}")
            self.step_lbl.config(text=f"step {event['step']}   {event['mins']} min")
            self._set_progress(
                self.train_progress,
                event.get("step", 0) * 100 / max(1, self._training_total_steps),
                f"Training epoch {event['epoch']} / {self.t_epochs.get()}",
            )
            if "moved" in event and "id_acc" in event:
                self._identity(event["moved"], event["id_acc"], event["step"])
                detail = (
                    f"critic {event.get('d', 0)}   gen {event.get('g', 0)}   "
                    f"recon {event.get('recon', 0)}   who {event.get('who', 0)}   "
                    f"texture {event.get('fm', 0)}"
                )
            else:
                self.id_lbl.config(text="character identity training active", fg=OK)
                self.id_verdict.config(text="watch the preview; export includes pipeline metadata", fg=DIM)
                detail = (
                    f"critic {event.get('d', 0)}   gen {event.get('g', 0)}   "
                    f"recon {event.get('recon', 0)}"
                )
            self.loss_lbl.config(text=detail)
        elif kind == "epoch_done":
            self._write(f"  epoch {event['epoch']} saved")
        elif kind == "finish" and "epochs" in event:
            self._write("\n" + event.get("message", f"training done: {event['out']}"))
            self._set_progress(self.train_progress, 100, "Training complete")
        elif kind == "saved":
            self._write(f"checkpoint exported at step {event.get('step')}: {event.get('path')}")
        elif kind == "start" and "name" in event:
            crops = max(1, int(event.get("crops", 1)))
            batch = max(1, int(event.get("batch", 1)))
            epochs = max(1, int(self.t_epochs.get()))
            self._training_total_steps = ((crops + batch - 1) // batch) * epochs
            self._set_progress(self.train_progress, 0, "Training")
            self._write(
                f"training character {event['name']}: {event['crops']} crops, "
                f"{event['size']}px, batch {event['batch']} on {event['device']}\n"
            )
        elif kind == "start":
            self._harvest_video_count = max(1, int(event.get("todo", event.get("videos", 1)) or 1))
            self._harvest_video_index = 0
            self._set_progress(self.harvest_progress, 0, "Harvest")
            self._write(
                f"{event.get('character', event.get('name', 'harvest'))}: "
                f"{event.get('todo', '?')} of {event.get('videos', '?')} videos to do"
            )
            self._write(
                f"  alignment {event.get('alignment', '?')}   detector {event.get('detector', '?')}"
            )
            self._write(
                f"  colour {event.get('colour', '?')}   anatomy {event.get('anatomy', '?')}   "
                f"size {event.get('size', '?')}\n"
            )
        elif kind == "refused":
            self._write("\n" + "=" * 58)
            self._write("REFUSED. " + event["message"])
            self._write("=" * 58)
        elif kind == "reconciled":
            self._write("\n" + event["message"] + "\n")
        elif kind == "video":
            self._harvest_video_index = max(1, int(event.get("index", 1)))
            self._harvest_video_count = max(1, int(event.get("of", self._harvest_video_count)))
            self.vid_lbl.config(
                text=f"video {event['index']}/{event['of']}  {event['name']}  "
                f"({event['fps']}fps, every {event['stride']} frames)"
            )
        elif kind == "progress":
            self.kept_lbl.config(text=f"kept {event['kept']}")
            self.rej_lbl.config(text=f"rejected {event['rejected']}")
            self._tracking(event.get("tracking_rate", 0.0), event.get("bad_tracking", 0))
            frame = max(0, int(event.get("frame", 0)))
            frame_total = max(1, int(event.get("of", 1)))
            overall = (
                max(0, self._harvest_video_index - 1) + min(1.0, frame / frame_total)
            ) / max(1, self._harvest_video_count)
            self._set_progress(
                self.harvest_progress,
                overall * 100,
                f"Harvest video {self._harvest_video_index}/{self._harvest_video_count}",
            )
        elif kind == "preview":
            self._show(Path(event["path"]))
        elif kind == "video_done":
            self._write(f"  {event['name']}: +{event['kept']}  (total {event['total']})")
            self._set_progress(
                self.harvest_progress,
                self._harvest_video_index * 100 / max(1, self._harvest_video_count),
                f"Harvest video {self._harvest_video_index}/{self._harvest_video_count}",
            )
        elif kind == "finish":
            self._write("\n" + event.get("message", "done"))
            self._set_progress(self.harvest_progress, 100, "Harvest complete")
            if "breakdown" in event:
                self._write("  " + json.dumps(event["breakdown"]))
        elif kind == "error":
            self._write("ERROR: " + event.get("message", ""))
            target = self.train_progress if self.active_btn is self.train_go else self.harvest_progress
            self._set_progress(target, target.value(), "Error")

    def closeEvent(self, event):
        self._save()
        if self.proc and self.proc.poll() is None:
            if self._graceful_stop:
                answer = QMessageBox.question(
                    self,
                    "Training is active",
                    "Export the current progress as a valid .rtv before closing?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if answer == QMessageBox.StandardButton.Yes:
                    self.stop()
                event.ignore()
                return
            answer = QMessageBox.question(
                self,
                "Training is active",
                "A job is still running. Stop it and close the app?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.proc.terminate()
        event.accept()


def main():
    application = QApplication(sys.argv)
    application.setApplicationName("RTV-FaceTraining")
    application.setStyle("Fusion")
    window = App()
    window.show()
    raise SystemExit(application.exec())


if __name__ == "__main__":
    main()
