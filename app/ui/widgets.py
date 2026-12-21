"""Modern custom PyQt6 studio components & item delegates for OffAir.

All components degrade gracefully when PyQt6 is absent (same import-guard
pattern as ``level_meter.py``) and keep full API compatibility with standard
Qt widgets (e.g. :class:`ToggleSwitch` subclasses ``QCheckBox``).
"""
from __future__ import annotations

import re

from app.ui.level_meter import QT_AVAILABLE
from app.ui.waveform import color_for_speaker

if QT_AVAILABLE:
    from PyQt6.QtCore import QPointF, QRect, QRectF, QSize, Qt
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetrics,
        QPainter,
        QPainterPath,
        QPen,
        QTextDocument,
        QTextOption,
    )
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QFrame,
        QHBoxLayout,
        QLabel,
        QSizePolicy,
        QStyle,
        QStyledItemDelegate,
        QStyleOptionViewItem,
        QVBoxLayout,
        QWidget,
    )

    _SEGMENT_RE = re.compile(r"^\[(\d{1,3}:\d{2}(?::\d{2})?)\]\s+([^:]+):\s*(.*)$", re.DOTALL)

    def is_dark_theme(widget=None) -> bool:
        """Detect active Obsidian (dark) vs Alabaster (light) theme reliably.

        In PyQt6 offscreen/Linux environments, ``QApplication.setStyleSheet``
        does not update ``QPalette.window()`` lightness, so checking
        ``option.palette.window().color().lightness()`` falsely reports dark
        mode while Light QSS is active. Inspecting the active QSS (for the
        Obsidian canvas token ``#0D0E12``) is 100% accurate for the main
        window, standalone dialogs, and offscreen test runs.
        """
        candidates = []
        if widget is not None:
            try:
                ss = widget.styleSheet()
                if ss:
                    candidates.append(ss)
            except Exception:
                pass
            try:
                win = widget.window()
                if win is not None:
                    cfg = getattr(win, "config", None)
                    theme = getattr(cfg, "theme", None)
                    if theme in ("light", "dark"):
                        return theme == "dark"
                    wss = win.styleSheet()
                    if wss:
                        candidates.append(wss)
            except Exception:
                pass
        app = QApplication.instance()
        if app is not None:
            try:
                ass = app.styleSheet()
                if ass:
                    candidates.append(ass)
            except Exception:
                pass
        for qss in candidates:
            if "#0D0E12" in qss:
                return True
            if "#F5F6FA" in qss:
                return False
        if widget is not None:
            try:
                return widget.palette().window().color().lightness() < 128
            except Exception:
                pass
        return False

    class ToggleSwitch(QCheckBox):
        """Modern pill toggle switch with full QCheckBox API compatibility.

        Renders a 40x22 rounded pill track with a crisp circular thumb and
        the label text beside it. Supports light/dark palette colors, hover
        tint, disabled muting, and keyboard focus.
        """

        _TRACK_W = 40
        _TRACK_H = 22
        _GAP = 10

        def __init__(self, text: str = "", parent=None) -> None:
            super().__init__(text, parent)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setMinimumHeight(26)

        def sizeHint(self) -> QSize:  # noqa: N802
            fm = self.fontMetrics()
            text_w = fm.horizontalAdvance(self.text()) if self.text() else 0
            w = self._TRACK_W + (self._GAP + text_w if text_w else 0) + 6
            h = max(self._TRACK_H + 4, fm.height() + 6)
            return QSize(w, h)

        def hitButton(self, pos) -> bool:  # noqa: N802
            return self.rect().contains(pos)

        def paintEvent(self, event) -> None:  # noqa: N802
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            rect = self.rect()
            is_dark = is_dark_theme(self)

            checked = self.isChecked()
            enabled = self.isEnabled()

            ty = (rect.height() - self._TRACK_H) / 2.0
            track_rect = QRectF(1.0, ty, self._TRACK_W, self._TRACK_H)
            radius = self._TRACK_H / 2.0

            if not enabled:
                track_color = QColor("#262936" if is_dark else "#E2E5F0")
            elif checked:
                track_color = QColor("#6366F1" if is_dark else "#4F46E5")
            else:
                track_color = QColor("#32374A" if is_dark else "#CBD5E1")

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(track_color))
            painter.drawRoundedRect(track_rect, radius, radius)

            if self.hasFocus() and enabled:
                focus_pen = QPen(QColor("#818CF8" if is_dark else "#4F46E5"), 1.8)
                painter.setPen(focus_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(
                    track_rect.adjusted(-1.0, -1.0, 1.0, 1.0),
                    radius + 1.0, radius + 1.0)

            # Circular thumb
            margin = 3.0
            d = self._TRACK_H - 2 * margin
            tx = (track_rect.right() - margin - d) if checked else (track_rect.left() + margin)
            thumb_rect = QRectF(tx, ty + margin, d, d)
            thumb_color = QColor("#FFFFFF") if enabled else QColor("#94A3B8" if is_dark else "#F8FAFC")
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(thumb_color))
            painter.drawEllipse(thumb_rect)

            # Label text
            if self.text():
                text_x = int(self._TRACK_W + self._GAP)
                text_rect = QRect(text_x, 0, max(0, rect.width() - text_x), rect.height())
                if not enabled:
                    text_color = QColor("#64748B" if is_dark else "#94A3B8")
                else:
                    text_color = QColor("#F8FAFC" if is_dark else "#0F172A")
                painter.setPen(text_color)
                painter.setFont(self.font())
                painter.drawText(
                    text_rect,
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    self.text(),
                )
            painter.end()

    class SectionCard(QFrame):
        """Modern elevated surface card with an internal title header.

        Replaces dated ``QGroupBox`` title-on-border boxes with a clean
        ``QFrame#card`` container, bold header, optional subtitle, and
        internal ``body_layout``.
        """

        def __init__(self, title: str = "", *, subtitle: str = "",
                     parent=None) -> None:
            super().__init__(parent)
            self.setObjectName("card")
            outer = QVBoxLayout(self)
            outer.setContentsMargins(18, 16, 18, 16)
            outer.setSpacing(10)
            self._outer_layout = outer

            if title:
                header_row = QHBoxLayout()
                header_row.setContentsMargins(0, 0, 0, 0)
                header_row.setSpacing(8)
                self.title_label = QLabel(title)
                self.title_label.setObjectName("cardTitle")
                header_row.addWidget(self.title_label)
                header_row.addStretch(1)
                self.header_row = header_row
                outer.addLayout(header_row)
            else:
                self.title_label = None
                self.header_row = None

            if subtitle:
                self.subtitle_label = QLabel(subtitle)
                self.subtitle_label.setObjectName("hint")
                self.subtitle_label.setWordWrap(True)
                outer.addWidget(self.subtitle_label)
            else:
                self.subtitle_label = None

            self.body_layout = QVBoxLayout()
            self.body_layout.setContentsMargins(0, 0, 0, 0)
            self.body_layout.setSpacing(10)
            outer.addLayout(self.body_layout)

    class AvatarBadge(QWidget):
        """Circular speaker monogram badge tinted by speaker identity color."""

        def __init__(self, name: str = "", size: int = 44, parent=None) -> None:
            super().__init__(parent)
            self._name = name
            self._dark = False
            self._size = size
            self.setFixedSize(size, size)

        def set_name(self, name: str) -> None:
            self._name = name or ""
            self.update()

        def set_theme(self, theme: str) -> None:
            self._dark = (theme == "dark")
            self.update()

        def paintEvent(self, event) -> None:  # noqa: N802
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            color = QColor(color_for_speaker(self._name or "?", dark=self._dark))
            bg = QColor(color)
            bg.setAlpha(46 if self._dark else 34)
            rect = QRectF(1.0, 1.0, self._size - 2.0, self._size - 2.0)
            painter.setPen(QPen(color, 1.5))
            painter.setBrush(QBrush(bg))
            painter.drawEllipse(rect)
            initial = (self._name.strip()[:1] or "?").upper()
            font = QFont(self.font())
            font.setBold(True)
            font.setPointSizeF(max(10.0, self._size * 0.36))
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, initial)
            painter.end()

    class TranscriptRowDelegate(QStyledItemDelegate):
        """Modern meeting-transcript row renderer.

        Parses ``[MM:SS] Speaker: text`` rows and renders:
        - Colored speaker dot + bold speaker name + monospace timestamp pill
        - Clean high-contrast word-wrapped body text in primary theme ink
        - Subtle hover highlight & indigo left-accent bar when selected/playing
        Plain non-segment lines (empty-state placeholders, cloud-AI paragraphs)
        render cleanly without forcing a speaker header.
        """

        def __init__(self, parent=None) -> None:
            super().__init__(parent)
            self._dark = False

        def set_theme(self, theme: str) -> None:
            self._dark = (theme == "dark")

        def _is_dark(self, option) -> bool:
            return is_dark_theme(option.widget)

        def paint(self, painter, option, index) -> None:
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            flags = index.flags()
            selectable = bool(flags & Qt.ItemFlag.ItemIsSelectable)
            m = _SEGMENT_RE.match(text) if selectable else None

            if m is None:
                super().paint(painter, option, index)
                return

            ts, speaker, body = m.group(1), m.group(2).strip(), m.group(3).strip()
            dark = self._is_dark(option)
            selected = bool(option.state & QStyle.StateFlag.State_Selected)
            hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)

            card_rect = QRectF(option.rect).adjusted(4, 3, -4, -3)
            if selected:
                fill = QColor("#232742" if dark else "#EEF2FF")
                border = QColor("#6366F1" if dark else "#C7D2FE")
                painter.setPen(QPen(border, 1.0))
                painter.setBrush(QBrush(fill))
                painter.drawRoundedRect(card_rect, 8.0, 8.0)
                # Left accent bar
                bar = QRectF(card_rect.left() + 1, card_rect.top() + 7,
                             3.0, max(8.0, card_rect.height() - 14))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor("#818CF8" if dark else "#4F46E5")))
                painter.drawRoundedRect(bar, 1.5, 1.5)
            elif hovered:
                fill = QColor("#1F222E" if dark else "#F1F5F9")
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(fill))
                painter.drawRoundedRect(card_rect, 8.0, 8.0)

            inner = card_rect.adjusted(14, 9, -12, -9)
            spk_color = QColor(color_for_speaker(speaker, dark=dark))

            # Speaker dot
            dot_y = inner.top() + 7.5
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(spk_color))
            painter.drawEllipse(QPointF(inner.left() + 4.0, dot_y), 4.0, 4.0)

            # Speaker name
            name_font = QFont(option.font)
            name_font.setBold(True)
            name_font.setPointSizeF(max(9.0, option.font.pointSizeF()))
            name_fm = QFontMetrics(name_font)
            name_x = inner.left() + 14.0
            name_w = name_fm.horizontalAdvance(speaker)
            painter.setFont(name_font)
            painter.setPen(spk_color)
            painter.drawText(
                QRectF(name_x, inner.top(), name_w + 6, name_fm.lineSpacing()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                speaker,
            )

            # Monospace timestamp badge
            ts_font = QFont("monospace")
            ts_font.setPointSizeF(max(8.0, option.font.pointSizeF() - 1.5))
            ts_fm = QFontMetrics(ts_font)
            ts_w = ts_fm.horizontalAdvance(ts) + 12
            ts_h = ts_fm.lineSpacing() + 2
            ts_rect = QRectF(name_x + name_w + 10, inner.top() + 0.5, ts_w, ts_h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor("#262938" if dark else "#F1F5F9")))
            painter.drawRoundedRect(ts_rect, 5.0, 5.0)
            painter.setFont(ts_font)
            painter.setPen(QColor("#94A3B8" if dark else "#64748B"))
            painter.drawText(ts_rect, Qt.AlignmentFlag.AlignCenter, ts)

            # Wrapped body text in crisp primary ink
            body_top = inner.top() + max(name_fm.lineSpacing(), ts_h) + 5
            body_rect = QRectF(
                inner.left() + 14.0,
                body_top,
                max(60.0, inner.width() - 16.0),
                max(16.0, inner.bottom() - body_top),
            )
            body_font = QFont(option.font)
            body_color = QColor("#F1F5F9" if dark else "#0F172A")
            painter.setFont(body_font)
            painter.setPen(body_color)
            opt_text = QTextOption(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            opt_text.setWrapMode(QTextOption.WrapMode.WordWrap)
            painter.drawText(body_rect, body, opt_text)

            # Subtle divider line when not selected
            if not selected:
                div_color = QColor("#222532" if dark else "#ECEFF5")
                painter.setPen(QPen(div_color, 1.0))
                painter.drawLine(
                    QPointF(inner.left() + 14.0, option.rect.bottom()),
                    QPointF(inner.right(), option.rect.bottom()),
                )

            painter.restore()

        def sizeHint(self, option, index) -> QSize:
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            flags = index.flags()
            if not (flags & Qt.ItemFlag.ItemIsSelectable):
                return super().sizeHint(option, index)
            m = _SEGMENT_RE.match(text)
            if m is None:
                return super().sizeHint(option, index)
            body = m.group(3).strip()
            widget = option.widget
            avail_w = (widget.viewport().width() if widget is not None and hasattr(widget, "viewport")
                       else option.rect.width())
            text_w = max(240, avail_w - 52)
            body_fm = QFontMetrics(option.font)
            br = body_fm.boundingRect(
                0, 0, text_w, 10000,
                int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                body,
            )
            header_h = QFontMetrics(option.font).lineSpacing() + 4
            total_h = max(56, header_h + br.height() + 26)
            return QSize(max(200, avail_w - 8), total_h)

    class PeopleRowDelegate(QStyledItemDelegate):
        """Known-speaker list row with colored circular monogram avatar."""

        def paint(self, painter, option, index) -> None:
            raw_name = index.data(Qt.ItemDataRole.UserRole)
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            if not raw_name:
                super().paint(painter, option, index)
                return

            dark = is_dark_theme(option.widget)
            selected = bool(option.state & QStyle.StateFlag.State_Selected)
            hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            card = QRectF(option.rect).adjusted(4, 3, -4, -3)
            if selected:
                painter.setPen(QPen(QColor("#6366F1" if dark else "#4F46E5"), 1.0))
                painter.setBrush(QBrush(QColor("#232742" if dark else "#EEF2FF")))
                painter.drawRoundedRect(card, 8.0, 8.0)
            elif hovered:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor("#1F222E" if dark else "#F1F5F9")))
                painter.drawRoundedRect(card, 8.0, 8.0)

            name = str(raw_name)
            meta = ""
            if "—" in text:
                _, meta = text.split("—", 1)
                meta = meta.strip()
            elif "·" in text:
                _, meta = text.split("·", 1)
                meta = meta.strip()

            # Circular monogram avatar
            color = QColor(color_for_speaker(name, dark=dark))
            bg = QColor(color)
            bg.setAlpha(48 if dark else 34)
            av_size = 34.0
            av_rect = QRectF(
                card.left() + 12.0,
                card.top() + (card.height() - av_size) / 2.0,
                av_size, av_size,
            )
            painter.setPen(QPen(color, 1.4))
            painter.setBrush(QBrush(bg))
            painter.drawEllipse(av_rect)
            av_font = QFont(option.font)
            av_font.setBold(True)
            painter.setFont(av_font)
            painter.setPen(color)
            painter.drawText(av_rect, Qt.AlignmentFlag.AlignCenter,
                             (name[:1] or "?").upper())

            # Name + metadata
            tx = av_rect.right() + 12.0
            tw = max(40.0, card.right() - tx - 12.0)
            name_font = QFont(option.font)
            name_font.setBold(True)
            name_fm = QFontMetrics(name_font)
            meta_fm = QFontMetrics(option.font)
            if meta:
                y0 = card.top() + (card.height() - (name_fm.lineSpacing() + meta_fm.lineSpacing() + 2)) / 2.0
                painter.setFont(name_font)
                painter.setPen(QColor("#F8FAFC" if dark else "#0F172A"))
                painter.drawText(
                    QRectF(tx, y0, tw, name_fm.lineSpacing()),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    name_fm.elidedText(name, Qt.TextElideMode.ElideRight, int(tw)),
                )
                painter.setFont(option.font)
                painter.setPen(QColor("#94A3B8" if dark else "#64748B"))
                painter.drawText(
                    QRectF(tx, y0 + name_fm.lineSpacing() + 2, tw, meta_fm.lineSpacing()),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    meta_fm.elidedText(meta, Qt.TextElideMode.ElideRight, int(tw)),
                )
            else:
                painter.setFont(name_font)
                painter.setPen(QColor("#F8FAFC" if dark else "#0F172A"))
                painter.drawText(
                    QRectF(tx, card.top(), tw, card.height()),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    name_fm.elidedText(text, Qt.TextElideMode.ElideRight, int(tw)),
                )
            painter.restore()

        def sizeHint(self, option, index) -> QSize:
            if not index.data(Qt.ItemDataRole.UserRole):
                return super().sizeHint(option, index)
            return QSize(220, 56)

    class ScheduleRowDelegate(QStyledItemDelegate):
        """Scheduled recording row with colored status pill badge."""

        _STATUS_STYLES = {
            "upcoming": ("#4F46E5", "#EEF2FF", "#A5B4FC", "#25294A"),
            "pending": ("#4F46E5", "#EEF2FF", "#A5B4FC", "#25294A"),
            "fired": ("#059669", "#ECFDF5", "#6EE7B7", "#143329"),
            "completed": ("#059669", "#ECFDF5", "#6EE7B7", "#143329"),
            "skipped": ("#B45309", "#FFFBEB", "#FCD34D", "#3B2D14"),
            "cancelled": ("#64748B", "#F1F5F9", "#94A3B8", "#232634"),
            "expired": ("#64748B", "#F1F5F9", "#94A3B8", "#232634"),
        }

        def paint(self, painter, option, index) -> None:
            sid = index.data(Qt.ItemDataRole.UserRole)
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            if not sid:
                super().paint(painter, option, index)
                return

            dark = is_dark_theme(option.widget)
            selected = bool(option.state & QStyle.StateFlag.State_Selected)
            hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            card = QRectF(option.rect).adjusted(4, 3, -4, -3)
            if selected:
                painter.setPen(QPen(QColor("#6366F1" if dark else "#4F46E5"), 1.0))
                painter.setBrush(QBrush(QColor("#232742" if dark else "#EEF2FF")))
                painter.drawRoundedRect(card, 8.0, 8.0)
            elif hovered:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor("#1F222E" if dark else "#F1F5F9")))
                painter.drawRoundedRect(card, 8.0, 8.0)

            parts = [p.strip() for p in text.split("·")]
            status = parts[0] if parts else "Upcoming"
            rest = " · ".join(parts[1:]) if len(parts) > 1 else text

            l_fg, l_bg, d_fg, d_bg = self._STATUS_STYLES.get(
                status.lower(), self._STATUS_STYLES["upcoming"])
            pill_fg = QColor(d_fg if dark else l_fg)
            pill_bg = QColor(d_bg if dark else l_bg)

            pill_font = QFont(option.font)
            pill_font.setBold(True)
            pill_font.setPointSizeF(max(8.0, option.font.pointSizeF() - 1.0))
            pill_fm = QFontMetrics(pill_font)
            pill_w = pill_fm.horizontalAdvance(status) + 18
            pill_h = pill_fm.lineSpacing() + 6
            pill_rect = QRectF(
                card.left() + 12.0,
                card.top() + (card.height() - pill_h) / 2.0,
                pill_w, pill_h,
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(pill_bg))
            painter.drawRoundedRect(pill_rect, pill_h / 2.0, pill_h / 2.0)
            painter.setFont(pill_font)
            painter.setPen(pill_fg)
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, status)

            # Remaining text
            tx = pill_rect.right() + 12.0
            tw = max(40.0, card.right() - tx - 12.0)
            body_font = QFont(option.font)
            body_font.setWeight(QFont.Weight.Medium)
            body_fm = QFontMetrics(body_font)
            painter.setFont(body_font)
            painter.setPen(QColor("#F8FAFC" if dark else "#0F172A"))
            painter.drawText(
                QRectF(tx, card.top(), tw, card.height()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                body_fm.elidedText(rest, Qt.TextElideMode.ElideRight, int(tw)),
            )
            painter.restore()

        def sizeHint(self, option, index) -> QSize:
            if not index.data(Qt.ItemDataRole.UserRole):
                return super().sizeHint(option, index)
            return QSize(240, 48)
else:
    ToggleSwitch = object  # type: ignore[assignment,misc]
    SectionCard = object  # type: ignore[assignment,misc]
    AvatarBadge = object  # type: ignore[assignment,misc]
    TranscriptRowDelegate = object  # type: ignore[assignment,misc]
    PeopleRowDelegate = object  # type: ignore[assignment,misc]
    ScheduleRowDelegate = object  # type: ignore[assignment,misc]
