"""Wizard step 4: a name and a personality, then "Create my pet"."""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QButtonGroup, QGridLayout, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from engine.personality import PERSONALITIES
from storage.library import NAME_LENGTH
from ui import theme, widgets

ORDER = ("calm", "playful", "sleepy", "curious")
ICONS = {"calm": ("leaf", theme.SUCCESS), "playful": ("sparkle", theme.CORAL), "sleepy": ("moon", theme.VIOLET),
         "curious": ("eye", "#E0A100")}


class PersonalityCard(QAbstractButton):
    def __init__(self, key: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        p = PERSONALITIES[key]
        self.key = key
        self.title, self.blurb = p.title, p.blurb
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumSize(250, 106)
        self.setAccessibleName(f"{p.title}: {p.blurb}")
        self.setText(p.title)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(280, 106)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        on = self.isChecked()
        hover = self.underMouse()
        p.setPen(QPen(QColor(theme.VIOLET if on else ("#D8CCBE" if hover else theme.BORDER)), 2.5 if on else 1.5))
        p.setBrush(QColor(theme.VIOLET_TINT if on else theme.SURFACE))
        p.drawRoundedRect(r, 18, 18)
        name, color = ICONS[self.key]
        circle = QRectF(r.x() + 16, r.y() + (r.height() - 48) / 2, 48, 48)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("white") if on else QColor(theme.CREAM))
        p.drawEllipse(circle)
        theme.paint_icon(p, name, circle.adjusted(12, 12, -12, -12), color)
        text_x = circle.right() + 14
        p.setPen(QColor(theme.INK))
        p.setFont(theme.font(16, QFont.Weight.DemiBold))
        p.drawText(QRectF(text_x, r.y() + 14, r.right() - text_x - 12, 24), Qt.AlignmentFlag.AlignLeft, self.title)
        p.setPen(QColor(theme.MUTED))
        p.setFont(theme.font(13))
        p.drawText(QRectF(text_x, r.y() + 40, r.right() - text_x - 12, r.height() - 46),
                   Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap, self.blurb)
        if on:
            badge = QRectF(r.right() - 30, r.y() + 10, 20, 20)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.VIOLET))
            p.drawEllipse(badge)
            theme.paint_icon(p, "check", badge.adjusted(3, 3, -3, -3), "white")

    def enterEvent(self, e) -> None:  # noqa: N802
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:  # noqa: N802
        self.update()
        super().leaveEvent(e)


class PersonalityPicker(QWidget):
    """The four cards in a 2 x 2 grid; exactly one is chosen."""

    changed = Signal(str)

    def __init__(self, current: str = "calm", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(12)
        self._group = QButtonGroup(self)
        self.cards: dict[str, PersonalityCard] = {}
        for i, key in enumerate(ORDER):
            card = PersonalityCard(key)
            card.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
            self._group.addButton(card)
            self.cards[key] = card
            grid.addWidget(card, i // 2, i % 2)
        self.set_value(current)

    def value(self) -> str:
        for key, card in self.cards.items():
            if card.isChecked():
                return key
        return "calm"

    def set_value(self, key: str) -> None:
        self.cards.get(key, self.cards["calm"]).setChecked(True)


class PersonalityPage(QWidget):
    createRequested = Signal()
    back = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        col = QVBoxLayout(self)
        col.setContentsMargins(48, 36, 48, 28)
        col.setSpacing(8)
        col.addWidget(widgets.label("Almost done!", "title"))
        col.addWidget(widgets.label("Give your pet a name and pick how it behaves. You can change this later.", "subtitle"))
        col.addSpacing(14)
        col.addWidget(widgets.label("Name", "section"))
        self.name = QLineEdit()
        self.name.setMaxLength(NAME_LENGTH)
        self.name.setPlaceholderText("My pet")
        self.name.setAccessibleName("Your pet's name")
        self.name.returnPressed.connect(self.createRequested)
        col.addWidget(self.name)
        col.addSpacing(12)
        col.addWidget(widgets.label("Personality", "section"))
        self.picker = PersonalityPicker()
        col.addWidget(self.picker)
        self.banner = widgets.Banner(kind="warn")
        self.banner.hide()
        col.addWidget(self.banner)
        col.addStretch(1)
        row = QHBoxLayout()
        self.back_button = widgets.SecondaryButton("Back", icon="back")
        self.back_button.clicked.connect(self.back)
        row.addWidget(self.back_button)
        row.addStretch(1)
        self.create_button = widgets.PrimaryButton("Create my pet")
        self.create_button.clicked.connect(self.createRequested)
        row.addWidget(self.create_button)
        col.addLayout(row)

    def prepare(self, suggested_name: str) -> None:
        self.banner.hide()
        self.create_button.setEnabled(True)
        self.name.setText("" if suggested_name in ("", "My pet") else suggested_name)
        self.create_button.setFocus()

    def pet_name(self) -> str:
        return self.name.text().strip()

    def personality(self) -> str:
        return self.picker.value()
