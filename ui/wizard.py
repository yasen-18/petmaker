"""The "make a pet" window: drop -> cut out -> preview (or touch up) -> name -> create."""
from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QStackedWidget, QVBoxLayout, QWidget

from appinfo import APP_NAME, FriendlyError
from imaging import cutout, loader
from ui import theme, widgets
from ui.editor import EditorPage
from ui.personality import PersonalityPage
from ui.preview import PreviewPage
from ui.processing import ProcessingPage
from ui.welcome import WelcomePage

log = logging.getLogger(__name__)

MIN_WAIT = 0.7  # seconds the "working" page stays up, so it never just flickers
UNCLEAR = ("Hmm, I couldn't find the character clearly. Want to touch it up? "
           "Paint with Keep over your character, and Erase over everything else.")
PASTE_NOTHING = "There's no picture to paste right now. Copy a picture first, then press Ctrl+V."


class CutJob(QObject):
    """Loads and cuts out one picture on a worker thread; reports back on the UI thread."""

    finished = Signal(int, object, object)  # job id, LoadedImage, CutoutResult
    failed = Signal(int, str)

    def start(self, job_id: int, source: Path | QImage) -> None:
        threading.Thread(target=self._run, args=(job_id, source), name=f"cutout-{job_id}", daemon=True).start()

    def _run(self, job_id: int, source: Path | QImage) -> None:
        try:
            loaded = loader.load_path(source) if isinstance(source, Path) else loader.load_qimage(source)
            result = cutout.cut_out(loaded.image)
        except FriendlyError as exc:
            log.info("picture refused: %s", exc)
            self._report_failure(job_id, exc.message)
            return
        except Exception as exc:  # noqa: BLE001 - never a traceback for the user
            log.exception("cutting out failed")
            self._report_failure(job_id, widgets.friendly_load_error(exc))
            return
        try:
            self.finished.emit(job_id, loaded, result)
        except RuntimeError:  # the wizard was closed while we worked
            log.debug("cut-out finished after the wizard closed")


    def _report_failure(self, job_id: int, message: str) -> None:
        try:
            self.failed.emit(job_id, message)
        except RuntimeError:
            log.debug("cut-out failed after the wizard closed")


class WizardWindow(QWidget):
    libraryRequested = Signal()
    petFileChosen = Signal(Path)

    def __init__(self, create_pet: Callable[..., object], has_pets: Callable[[], bool] = lambda: False,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._create_pet = create_pet
        self._has_pets = has_pets
        self.setObjectName("window")
        self.setWindowTitle(f"{APP_NAME} – Make a pet")
        self.setWindowIcon(theme.app_icon())
        self.setMinimumSize(880, 640)
        self.resize(960, 680)
        self.setAcceptDrops(True)

        self.stack = QStackedWidget()
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self.stack)
        self.welcome = WelcomePage()
        self.processing = ProcessingPage()
        self.preview = PreviewPage()
        self.editor = EditorPage()
        self.personality = PersonalityPage()
        for page in (self.welcome, self.processing, self.preview, self.editor, self.personality):
            self.stack.addWidget(page)

        self.welcome.fileChosen.connect(self.load_path)
        self.welcome.imageChosen.connect(self.load_image)
        self.welcome.libraryRequested.connect(self.libraryRequested)
        self.preview.accepted.connect(self._to_personality)
        self.preview.fixRequested.connect(lambda: self._open_editor(None))
        self.preview.anotherRequested.connect(self.restart)
        self.editor.done.connect(self._editor_done)
        self.editor.cancelled.connect(self._editor_cancelled)
        self.personality.back.connect(lambda: self.stack.setCurrentWidget(self.preview))
        self.personality.createRequested.connect(self._create)
        QShortcut(QKeySequence(QKeySequence.StandardKey.Paste), self).activated.connect(self.paste)

        self._job = CutJob(self)
        self._job.finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        self._job.failed.connect(self._on_failed, Qt.ConnectionType.QueuedConnection)
        self._ids = itertools.count(1)
        self._current = 0
        self._started_at = 0.0
        self.loaded: loader.LoadedImage | None = None
        self.cut: Image.Image | None = None
        self._editor_from_problem = False
        self.restart()

    # ------------------------------------------------------------------ input

    def restart(self) -> None:
        self._current = 0  # forget any picture still being cut out
        self.processing.stop()
        self.loaded, self.cut = None, None
        self.welcome.clear_problem()
        self.welcome.set_has_pets(self._has_pets())
        self.preview.reset_choices()
        self.stack.setCurrentWidget(self.welcome)

    def load_path(self, path: Path) -> None:
        path = Path(path)
        if path.suffix.lower() == ".pet":
            self.petFileChosen.emit(path)
            return
        self._start(path)

    def load_image(self, image: QImage) -> None:
        self._start(QImage(image))

    def paste(self) -> None:
        if self.stack.currentWidget() not in (self.welcome, self.preview):
            return
        mime = QApplication.clipboard().mimeData()
        if mime is None or not widgets.take_picture_from_mime(mime, self.load_path, self.load_image):
            self.stack.setCurrentWidget(self.welcome)
            self.welcome.show_problem(PASTE_NOTHING)

    def _start(self, source: Path | QImage) -> None:
        self._current = next(self._ids)
        self._started_at = time.monotonic()
        self.welcome.clear_problem()
        self.processing.start()
        self.stack.setCurrentWidget(self.processing)
        self._job.start(self._current, source)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self.stack.currentWidget() in (self.welcome, self.preview) and (
                event.mimeData().hasUrls() or event.mimeData().hasImage()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        if widgets.take_picture_from_mime(event.mimeData(), self.load_path, self.load_image):
            event.acceptProposedAction()

    # ------------------------------------------------------------------ results

    def _later(self, fn: Callable[[], None]) -> None:
        wait = MIN_WAIT - (time.monotonic() - self._started_at)
        if wait > 0:
            QTimer.singleShot(int(wait * 1000), self, fn)  # dropped if the window is gone
        else:
            fn()

    def _on_finished(self, job_id: int, loaded: loader.LoadedImage, result: cutout.CutoutResult) -> None:
        if job_id != self._current:
            return

        def show() -> None:
            if job_id != self._current:
                return
            self.processing.stop()
            self.loaded, self.cut = loaded, result.image
            self.preview.reset_choices()  # the pixel-art look is the default; the toggle turns it off
            log.info("cut out %s: %s, kept %.1f%%, ok=%s", loaded.name, result.method,
                     100 * result.kept_fraction, result.looks_ok)
            if result.looks_ok:
                self._show_preview()
            else:
                self._open_editor(UNCLEAR)

        self._later(show)

    def _on_failed(self, job_id: int, message: str) -> None:
        if job_id != self._current:
            return

        def show() -> None:
            if job_id != self._current:
                return
            self.processing.stop()
            self.stack.setCurrentWidget(self.welcome)
            self.welcome.show_problem(message)

        self._later(show)

    def _show_preview(self) -> None:
        if self.cut is None or self.loaded is None:
            self.restart()
            return
        self.preview.set_pet(self.cut, list(self.loaded.notes))
        self.stack.setCurrentWidget(self.preview)

    # ------------------------------------------------------------------ touch-up

    def _open_editor(self, message: str | None) -> None:
        if self.loaded is None or self.cut is None:
            return
        self._editor_from_problem = message is not None
        self.editor.load(self.loaded.image, self.cut, message)
        self.stack.setCurrentWidget(self.editor)

    def _editor_done(self, img: Image.Image) -> None:
        # The editor works at <= 1024 px; keep the picture the same size so they line up.
        if self.loaded is not None and self.loaded.image.size != img.size:
            self.loaded.image = self.loaded.image.convert("RGBa").resize(img.size, Image.Resampling.LANCZOS).convert("RGBA")
        self.cut = img
        self._show_preview()

    def _editor_cancelled(self) -> None:
        self._show_preview()

    # ------------------------------------------------------------------ create

    def _to_personality(self) -> None:
        if self.loaded is None:
            return
        self.personality.prepare(self.loaded.name)
        self.stack.setCurrentWidget(self.personality)

    def _create(self) -> None:
        if self.loaded is None or self.cut is None or not self.personality.create_button.isEnabled():
            return
        self.personality.create_button.setEnabled(False)
        try:
            self._create_pet(
                name=self.personality.pet_name(),
                personality=self.personality.personality(),
                size=self.preview.size_key(),
                pixel_art=self.preview.pixel_art(),
                pixel_detail=self.preview.pixel_detail(),
                cutout=self.cut,
                source=self.loaded.image,
            )
        except FriendlyError as exc:
            self.personality.banner.show_message(exc.message, "warn")
            self.personality.create_button.setEnabled(True)
            return
        except Exception:  # noqa: BLE001
            log.exception("could not create the pet")
            self.personality.banner.show_message("Something went wrong while making your pet. Please try once more.", "warn")
            self.personality.create_button.setEnabled(True)
            return
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._current = 0
        self.processing.stop()
        super().closeEvent(event)
