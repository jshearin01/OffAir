"""Live segmented studio VU level meter widget — no audio dependencies.

Custom-painted 28-segment rounded-capsule LED meter with smooth emerald ->
amber -> crimson color progression and a decaying peak-hold capsule.
Preserves the exact ``LevelMeter`` API (``set_level``, ``set_theme``,
``level``, ``theme``, ``_THEME_COLORS``) and degrades cleanly when PyQt6
is absent.
"""
from __future__ import annotations

try:
    from PyQt6.QtCore import QRectF, Qt
    from PyQt6.QtGui import QBrush, QColor, QPainter
    from PyQt6.QtWidgets import QWidget

    QT_AVAILABLE = True
except Exception:  # ImportError on machines without PyQt6 — by design.
    QT_AVAILABLE = False
    QRectF = None  # type: ignore[assignment]
    Qt = None  # type: ignore[assignment]
    QBrush = None  # type: ignore[assignment]
    QColor = None  # type: ignore[assignment]
    QPainter = None  # type: ignore[assignment]
    QWidget = object  # type: ignore[assignment,misc]

# Track + border colours synced with app/ui/theme.py palettes.
_THEME_COLORS = {
    "light": {"track": "#E2E5F0", "border": "#CBD5E1"},
    "dark": {"track": "#282C3C", "border": "#363B50"},
}

_SEGMENTS = 28


class LevelMeter(QWidget):  # type: ignore[misc]
    """A modern segmented studio VU meter driven by a 0..1 float."""

    def __init__(self, orientation: str = "horizontal",
                 parent=None) -> None:
        if not QT_AVAILABLE:
            raise RuntimeError(
                "PyQt6 is not installed — install it with "
                "`pip install -r requirements.txt` to use the GUI.")
        super().__init__(parent)
        self._level = 0.0
        self._peak = 0.0
        self._orientation = orientation
        self._theme = "light"
        if orientation == "vertical":
            self.setMinimumSize(14, 120)
        else:
            self.setMinimumSize(120, 14)
            self.setMaximumHeight(16)

    def set_theme(self, theme: str) -> None:
        """Track/border colours follow ``theme`` ("light" or "dark")."""
        self._theme = theme if theme in _THEME_COLORS else "light"
        self.update()

    @property
    def theme(self) -> str:
        return self._theme

    def set_level(self, level: float) -> None:
        val = max(0.0, min(1.0, float(level)))
        self._level = val
        if val >= self._peak:
            self._peak = val
        else:
            # Gentle peak-hold decay
            self._peak = max(val, self._peak - 0.03)
        self.update()

    @property
    def level(self) -> float:
        return self._level

    @staticmethod
    def _segment_color(frac: float) -> str:
        if frac < 0.58:
            return "#10B981"  # emerald
        if frac < 0.82:
            return "#F59E0B"  # amber
        return "#F43F5E"      # crimson

    def _colour_for_level(self) -> str:
        return self._segment_color(self._level)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if not QT_AVAILABLE:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)

        rect = self.rect()
        colours = _THEME_COLORS[self._theme]
        unlit = QColor(colours["track"])
        n = _SEGMENTS
        gap = 2.0

        lit_count = int(round(self._level * n)) if self._level > 0.005 else 0
        peak_idx = int(round(self._peak * n)) - 1 if self._peak > 0.02 else -1

        if self._orientation == "vertical":
            seg_h = max(2.0, (rect.height() - gap * (n - 1)) / n)
            seg_w = max(4.0, rect.width() - 2.0)
            r = min(2.5, seg_h / 2.0)
            for i in range(n):
                frac = (i + 1) / n
                y = rect.height() - (i + 1) * seg_h - i * gap
                seg_rect = QRectF(1.0, y, seg_w, seg_h)
                if i < lit_count or i == peak_idx:
                    painter.setBrush(QBrush(QColor(self._segment_color(frac))))
                else:
                    painter.setBrush(QBrush(unlit))
                painter.drawRoundedRect(seg_rect, r, r)
        else:
            seg_w = max(2.0, (rect.width() - gap * (n - 1)) / n)
            seg_h = max(6.0, rect.height() - 4.0)
            y = (rect.height() - seg_h) / 2.0
            r = min(2.5, seg_w / 2.0)
            for i in range(n):
                frac = (i + 1) / n
                x = i * (seg_w + gap)
                seg_rect = QRectF(x, y, seg_w, seg_h)
                if i < lit_count:
                    painter.setBrush(QBrush(QColor(self._segment_color(frac))))
                elif i == peak_idx:
                    c = QColor(self._segment_color(frac))
                    c.setAlpha(210)
                    painter.setBrush(QBrush(c))
                else:
                    painter.setBrush(QBrush(unlit))
                painter.drawRoundedRect(seg_rect, r, r)

        painter.end()
