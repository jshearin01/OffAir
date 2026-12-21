"""Crisp Lucide-style vector icons rendered via QPainter (zero QtSvg/DLL deps).

Every icon is drawn at 2x device pixel ratio into a transparent QPixmap and
cached by ``(name, color_hex, size)``, so icons stay razor-sharp on HiDPI
Windows/Linux displays and bundle cleanly in PyInstaller with no extra plugins.
"""
from __future__ import annotations

import math

from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtCore import QPointF, QRectF, Qt
    from PyQt6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

    _ICON_CACHE: dict[tuple[str, str, int], QIcon] = {}
    _PIXMAP_CACHE: dict[tuple[str, str, int], QPixmap] = {}

    def _pen(color: QColor, width: float = 1.75) -> QPen:
        p = QPen(color, width)
        p.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        return p

    def render_icon_pixmap(name: str, color: str = "#64748B",
                           size: int = 18) -> QPixmap:
        """Render a named vector icon into a 2x HiDPI QPixmap."""
        key = (name, color, size)
        cached = _PIXMAP_CACHE.get(key)
        if cached is not None:
            return cached

        dpr = 2
        px = QPixmap(size * dpr, size * dpr)
        px.setDevicePixelRatio(dpr)
        px.fill(Qt.GlobalColor.transparent)

        painter = QPainter(px)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Normalize drawing to a 24x24 design grid
        scale = size / 24.0
        painter.scale(scale, scale)

        c = QColor(color)
        pen = _pen(c, 1.85)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if name == "brand_logo":
            # Indigo rounded square + white concentric recording ring & core
            bg = QPainterPath()
            bg.addRoundedRect(QRectF(1.0, 1.0, 22.0, 22.0), 6.0, 6.0)
            painter.fillPath(bg, QColor(color))
            painter.setPen(_pen(QColor("#FFFFFF"), 2.0))
            painter.drawEllipse(QPointF(12.0, 12.0), 5.6, 5.6)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor("#FFFFFF")))
            painter.drawEllipse(QPointF(12.0, 12.0), 2.3, 2.3)

        elif name == "nav_record":
            # Microphone capsule + arc + stand
            painter.drawRoundedRect(QRectF(9.0, 3.0, 6.0, 10.5), 3.0, 3.0)
            painter.drawArc(QRectF(6.0, 7.0, 12.0, 10.0), 180 * 16, 180 * 16)
            painter.drawLine(QPointF(12.0, 17.0), QPointF(12.0, 20.5))
            painter.drawLine(QPointF(8.5, 20.5), QPointF(15.5, 20.5))

        elif name == "nav_schedules":
            # Clock circle + hands
            painter.drawEllipse(QRectF(3.5, 3.5, 17.0, 17.0))
            painter.drawLine(QPointF(12.0, 7.5), QPointF(12.0, 12.0))
            painter.drawLine(QPointF(12.0, 12.0), QPointF(15.5, 13.8))

        elif name == "nav_library":
            # Stacked layers
            top = QPainterPath()
            top.moveTo(12.0, 3.5)
            top.lineTo(20.5, 8.0)
            top.lineTo(12.0, 12.5)
            top.lineTo(3.5, 8.0)
            top.closeSubpath()
            painter.drawPath(top)
            mid = QPainterPath()
            mid.moveTo(3.5, 12.5)
            mid.lineTo(12.0, 17.0)
            mid.lineTo(20.5, 12.5)
            painter.drawPath(mid)
            bot = QPainterPath()
            bot.moveTo(3.5, 16.5)
            bot.lineTo(12.0, 21.0)
            bot.lineTo(20.5, 16.5)
            painter.drawPath(bot)

        elif name == "nav_calendar":
            painter.drawRoundedRect(QRectF(3.5, 5.0, 17.0, 15.5), 2.5, 2.5)
            painter.drawLine(QPointF(3.5, 9.8), QPointF(20.5, 9.8))
            painter.drawLine(QPointF(8.0, 3.0), QPointF(8.0, 6.5))
            painter.drawLine(QPointF(16.0, 3.0), QPointF(16.0, 6.5))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(c))
            for cx in (8.0, 12.0, 16.0):
                painter.drawEllipse(QPointF(cx, 14.0), 1.1, 1.1)
            painter.drawEllipse(QPointF(8.0, 17.5), 1.1, 1.1)

        elif name == "nav_session":
            # Studio waveform bars
            bars = [(4.0, 9.5, 14.5), (8.0, 5.5, 18.5),
                    (12.0, 3.5, 20.5), (16.0, 6.5, 17.5), (20.0, 9.5, 14.5)]
            for x, y0, y1 in bars:
                painter.drawLine(QPointF(x, y0), QPointF(x, y1))

        elif name == "nav_people":
            # Primary user + secondary shoulder
            painter.drawEllipse(QRectF(6.5, 4.0, 6.5, 6.5))
            arc = QPainterPath()
            arc.moveTo(3.5, 20.0)
            arc.cubicTo(3.5, 15.5, 16.0, 15.5, 16.0, 20.0)
            painter.drawPath(arc)
            painter.drawArc(QRectF(14.0, 5.0, 5.5, 5.5), -60 * 16, 160 * 16)
            arc2 = QPainterPath()
            arc2.moveTo(17.5, 14.8)
            arc2.cubicTo(19.8, 15.5, 21.0, 17.5, 21.0, 20.0)
            painter.drawPath(arc2)

        elif name == "nav_settings":
            # Three slider rows
            for y, kx in ((6.5, 9.5), (12.0, 15.5), (17.5, 10.5)):
                painter.drawLine(QPointF(3.5, y), QPointF(kx - 2.2, y))
                painter.drawLine(QPointF(kx + 2.2, y), QPointF(20.5, y))
                painter.drawEllipse(QPointF(kx, y), 2.1, 2.1)

        elif name == "nav_help":
            # Circle question / open book
            painter.drawEllipse(QRectF(3.5, 3.5, 17.0, 17.0))
            q = QPainterPath()
            q.moveTo(9.3, 9.3)
            q.cubicTo(9.3, 6.8, 14.8, 6.8, 14.8, 9.5)
            q.cubicTo(14.8, 11.5, 12.0, 11.7, 12.0, 13.8)
            painter.drawPath(q)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(c))
            painter.drawEllipse(QPointF(12.0, 16.8), 1.15, 1.15)

        elif name == "nav_mcp":
            # Terminal window >_
            painter.drawRoundedRect(QRectF(3.0, 4.5, 18.0, 15.0), 2.8, 2.8)
            p = QPainterPath()
            p.moveTo(7.2, 9.2)
            p.lineTo(10.5, 12.0)
            p.lineTo(7.2, 14.8)
            painter.drawPath(p)
            painter.drawLine(QPointF(12.5, 14.8), QPointF(16.8, 14.8))

        elif name == "search":
            painter.drawEllipse(QRectF(4.0, 4.0, 12.5, 12.5))
            painter.drawLine(QPointF(14.8, 14.8), QPointF(20.0, 20.0))

        elif name == "sun":
            painter.drawEllipse(QRectF(8.0, 8.0, 8.0, 8.0))
            for deg in range(0, 360, 45):
                rad = math.radians(deg)
                x0 = 12.0 + 6.5 * math.cos(rad)
                y0 = 12.0 + 6.5 * math.sin(rad)
                x1 = 12.0 + 9.0 * math.cos(rad)
                y1 = 12.0 + 9.0 * math.sin(rad)
                painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))

        elif name == "moon":
            path = QPainterPath()
            path.moveTo(19.5, 14.8)
            path.arcTo(QRectF(4.5, 4.5, 15.0, 15.0), -25, -245)
            path.cubicTo(10.0, 11.0, 13.5, 15.5, 19.5, 14.8)
            painter.drawPath(path)

        elif name == "copy":
            painter.drawRoundedRect(QRectF(9.0, 9.0, 11.0, 11.0), 2.0, 2.0)
            p = QPainterPath()
            p.moveTo(6.0, 15.0)
            p.lineTo(5.0, 15.0)
            p.cubicTo(4.0, 15.0, 4.0, 14.0, 4.0, 13.0)
            p.lineTo(4.0, 6.0)
            p.cubicTo(4.0, 5.0, 5.0, 4.0, 6.0, 4.0)
            p.lineTo(13.0, 4.0)
            p.cubicTo(14.0, 4.0, 15.0, 5.0, 15.0, 6.0)
            painter.drawPath(p)

        elif name == "bookmark":
            p = QPainterPath()
            p.moveTo(6.5, 4.0)
            p.lineTo(17.5, 4.0)
            p.lineTo(17.5, 20.5)
            p.lineTo(12.0, 16.5)
            p.lineTo(6.5, 20.5)
            p.closeSubpath()
            painter.drawPath(p)

        elif name == "refresh":
            painter.drawArc(QRectF(4.5, 4.5, 15.0, 15.0), 30 * 16, 290 * 16)
            p = QPainterPath()
            p.moveTo(19.5, 4.5)
            p.lineTo(19.5, 9.5)
            p.lineTo(14.5, 9.5)
            painter.drawPath(p)

        painter.end()
        _PIXMAP_CACHE[key] = px
        return px

    def make_icon(name: str, color: str = "#64748B", size: int = 18) -> QIcon:
        """Return a cached QIcon for ``name`` tinted with ``color``."""
        key = (name, color, size)
        cached = _ICON_CACHE.get(key)
        if cached is not None:
            return cached
        icon = QIcon(render_icon_pixmap(name, color=color, size=size))
        _ICON_CACHE[key] = icon
        return icon

    def make_nav_icon(name: str, *, theme: str = "light") -> QIcon:
        """Two-state QIcon (normal muted ink + selected indigo accent)."""
        if theme == "dark":
            normal_c = "#94A3B8"
            active_c = "#A5B4FC"
        else:
            normal_c = "#64748B"
            active_c = "#4F46E5"
        icon = QIcon()
        icon.addPixmap(
            render_icon_pixmap(name, color=normal_c, size=18),
            QIcon.Mode.Normal, QIcon.State.Off)
        icon.addPixmap(
            render_icon_pixmap(name, color=active_c, size=18),
            QIcon.Mode.Selected, QIcon.State.Off)
        icon.addPixmap(
            render_icon_pixmap(name, color=active_c, size=18),
            QIcon.Mode.Active, QIcon.State.Off)
        return icon
else:
    def render_icon_pixmap(*args, **kwargs):  # type: ignore[misc]
        return None

    def make_icon(*args, **kwargs):  # type: ignore[misc]
        return None

    def make_nav_icon(*args, **kwargs):  # type: ignore[misc]
        return None
