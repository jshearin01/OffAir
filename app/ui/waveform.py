"""Studio interactive session waveform widget + streaming RMS loader.

Rebuilt for modern desktop clarity:
- Rounded studio surface with hairline border
- Rounded-pill speaker timeline ribbon along the top with hover speaker labels
- Symmetric rounded-capsule RMS waveform bars colored by active speaker
- Interactive hover scrub needle with floating timestamp pill
- Live playback playhead progress indicator
- Crimson teardrop bookmark pins

Two halves (same split as ``app/ui/level_meter.py``):
* Pure Python (no Qt): :func:`load_rms_buckets` (bounded streaming chunks,
  <4 MB RAM for multi-hour WAVs) and :func:`color_for_speaker`.
* Qt-gated: :class:`WaveformWidget`.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from app.ui.level_meter import QT_AVAILABLE

BUCKET_SECONDS: float = 0.25

# High-contrast speaker palette for Light mode (rich studio jewel tones).
SPEAKER_COLORS: tuple[str, ...] = (
    "#4F46E5",  # indigo
    "#0D9488",  # teal
    "#E11D48",  # rose
    "#D97706",  # amber
    "#7C3AED",  # violet
    "#0284C7",  # sky
    "#059669",  # emerald
    "#DB2777",  # pink
)

# Luminous high-contrast speaker palette for Dark mode (crisp pastels).
SPEAKER_COLORS_DARK: tuple[str, ...] = (
    "#818CF8",  # indigo-400
    "#2DD4BF",  # teal-400
    "#FB7185",  # rose-400
    "#FBBF24",  # amber-400
    "#A78BFA",  # violet-400
    "#38BDF8",  # sky-400
    "#34D399",  # emerald-400
    "#F472B6",  # pink-400
)

BOOKMARK_COLOR: str = "#F43F5E"


def color_for_speaker(speaker: str | None, *, dark: bool = False) -> str:
    """Stable hex colour for a speaker name (shared across waveform & list)."""
    palette = SPEAKER_COLORS_DARK if dark else SPEAKER_COLORS
    key = (speaker or "").strip().lower()
    if not key:
        return palette[0]
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
    index = int.from_bytes(digest, "big") % len(palette)
    return palette[index]


def _fmt_time(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


def load_rms_buckets(audio_path: str | Path, *,
                     bucket_seconds: float = BUCKET_SECONDS
                     ) -> tuple[list[float], float]:
    """Compute per-bucket RMS loudness (0..1) in bounded streaming chunks."""
    if bucket_seconds <= 0:
        raise ValueError(f"bucket_seconds must be positive, got {bucket_seconds}")
    path = Path(audio_path)
    if not path.is_file():
        return [], 0.0
    try:
        import soundfile as sf
    except ImportError:
        return [], 0.0
    try:
        with sf.SoundFile(str(path)) as f:
            sr = int(f.samplerate)
            total_frames = int(f.frames)
            if sr <= 0 or total_frames <= 0:
                return [], 0.0
            duration = total_frames / sr
            step = max(1, int(round(sr * bucket_seconds)))
            blocks_per_read = max(1, (65536 // step))
            chunk_frames = blocks_per_read * step
            buckets: list[float] = []
            while True:
                data = f.read(chunk_frames, dtype="float32", always_2d=False)
                if data is None or len(data) == 0:
                    break
                mono = data.mean(axis=1) if data.ndim > 1 else data
                n = len(mono)
                full = (n // step) * step
                if full > 0:
                    reshaped = mono[:full].reshape(-1, step)
                    rms_vals = np.sqrt(np.mean(reshaped * reshaped, axis=1))
                    for v in rms_vals:
                        val = float(v)
                        buckets.append(0.0 if not math.isfinite(val)
                                       else min(1.0, max(0.0, val)))
                rem = n - full
                if rem > 0:
                    tail = mono[full:]
                    val = float(np.sqrt(np.mean(tail * tail)))
                    buckets.append(0.0 if not math.isfinite(val)
                                   else min(1.0, max(0.0, val)))
            return buckets, duration
    except Exception:  # noqa: BLE001 — unreadable audio renders empty
        return [], 0.0


if QT_AVAILABLE:
    from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
    from PyQt6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
    from PyQt6.QtWidgets import QWidget

    class WaveformWidget(QWidget):
        """Studio interactive waveform with speaker ribbon, playhead & bookmarks."""

        time_clicked = pyqtSignal(float)

        def __init__(self, parent=None) -> None:
            super().__init__(parent)
            self._buckets: list[float] = []
            self._duration: float = 0.0
            self._segments: list[tuple[float, float, str]] = []
            self._bookmarks: list[float] = []
            self._dark: bool = False
            self._hover_x: float | None = None
            self._playhead_s: float | None = None
            self.setMinimumHeight(88)
            self.setMaximumHeight(104)
            self.setMouseTracking(True)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip(
                "Waveform — click anywhere to hear that moment. Coloured "
                "bars match speakers; crimson pins mark bookmarks.")

        def set_theme(self, theme: str) -> None:
            """Update colours for light/dark theme."""
            self._dark = (theme == "dark")
            self.update()

        def set_playback_position(self, seconds: float | None) -> None:
            """Move the live playhead needle (None hides it)."""
            self._playhead_s = (
                max(0.0, min(self._duration, float(seconds)))
                if seconds is not None and self._duration > 0
                else None
            )
            self.update()

        def set_data(self, buckets: list[float], duration: float, *,
                     segments=None, bookmarks=None) -> None:
            """Show new waveform data (from the worker / cache)."""
            self._buckets = list(buckets)
            self._duration = float(duration)
            self._segments = [(float(s), float(e), str(sp))
                              for s, e, sp in (segments or [])]
            self._bookmarks = [float(t) for t in (bookmarks or [])]
            self._playhead_s = None
            self.update()

        def clear(self) -> None:
            """Empty state (no session / no audio yet)."""
            self.set_data([], 0.0)

        def set_segments(self, segments) -> None:
            self._segments = [(float(s), float(e), str(sp))
                              for s, e, sp in segments]
            self.update()

        def set_bookmarks(self, bookmarks) -> None:
            self._bookmarks = [float(t) for t in bookmarks]
            self.update()

        def _time_at(self, x: float) -> float:
            pad = 12.0
            usable = max(1.0, self.width() - 2 * pad)
            if self._duration <= 0:
                return 0.0
            frac = max(0.0, min(1.0, (x - pad) / usable))
            return frac * self._duration

        def _x_for_time(self, t: float) -> float:
            pad = 12.0
            usable = max(1.0, self.width() - 2 * pad)
            if self._duration <= 0:
                return pad
            return pad + max(0.0, min(1.0, t / self._duration)) * usable

        def _speaker_at(self, t: float) -> str | None:
            for start, end, spk in self._segments:
                if start <= t <= end:
                    return spk
            return None

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                t = self._time_at(event.position().x())
                self._playhead_s = t
                self.update()
                self.time_clicked.emit(t)
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event) -> None:  # noqa: N802
            self._hover_x = event.position().x()
            self.update()
            super().mouseMoveEvent(event)

        def leaveEvent(self, event) -> None:  # noqa: N802
            self._hover_x = None
            self.update()
            super().leaveEvent(event)

        def paintEvent(self, event) -> None:  # noqa: N802
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)

            # Rounded studio container
            bg = QColor("#14161E" if self._dark else "#F8FAFC")
            border = QColor("#282C3C" if self._dark else "#E2E5F0")
            painter.setPen(QPen(border, 1.0))
            painter.setBrush(QBrush(bg))
            painter.drawRoundedRect(rect, 10.0, 10.0)

            if not self._buckets or self._duration <= 0:
                painter.setPen(QColor("#64748B" if self._dark else "#94A3B8"))
                painter.drawText(
                    rect, Qt.AlignmentFlag.AlignCenter,
                    "No waveform yet — no audio in this session.")
                painter.end()
                return

            pad_x = 12.0
            usable_w = max(1.0, rect.width() - 2 * pad_x)
            height = rect.height()

            # 1. Rounded speaker timeline ribbon along the top
            ribbon_y = 9.0
            ribbon_h = 6.0
            painter.setPen(Qt.PenStyle.NoPen)
            for start, end, speaker in self._segments:
                x0 = self._x_for_time(start)
                x1 = self._x_for_time(end)
                w = max(3.0, x1 - x0 - 2.0)
                c = QColor(color_for_speaker(speaker, dark=self._dark))
                painter.setBrush(QBrush(c))
                painter.drawRoundedRect(
                    QRectF(x0, ribbon_y, w, ribbon_h), 3.0, 3.0)

            # 2. Symmetric rounded-capsule RMS waveform bars
            bars_top = ribbon_y + ribbon_h + 10.0
            bars_h = max(24.0, height - bars_top - 12.0)
            center_y = bars_top + bars_h / 2.0

            # Downsample buckets to clean 4px bar cadence (3px bar + 1.5px gap)
            target_bars = max(24, min(len(self._buckets), int(usable_w / 4.5)))
            step = len(self._buckets) / target_bars
            sampled: list[float] = []
            for i in range(target_bars):
                i0 = int(i * step)
                i1 = max(i0 + 1, int((i + 1) * step))
                chunk = self._buckets[i0:i1]
                sampled.append(max(chunk) if chunk else 0.0)

            peak = max(sampled) if sampled else 1.0
            norm = (1.0 / peak) if peak > 0.02 else 1.0

            bar_pitch = usable_w / target_bars
            bar_w = max(2.0, min(3.4, bar_pitch * 0.64))
            default_bar = QColor("#818CF8" if self._dark else "#4F46E5")

            # Center hairline axis
            axis_c = QColor("#252838" if self._dark else "#E2E8F0")
            painter.setPen(QPen(axis_c, 1.0))
            painter.drawLine(
                QPointF(pad_x, center_y),
                QPointF(rect.right() - pad_x, center_y),
            )

            painter.setPen(Qt.PenStyle.NoPen)
            for i, rms in enumerate(sampled):
                t = ((i + 0.5) / target_bars) * self._duration
                spk = self._speaker_at(t)
                c = (QColor(color_for_speaker(spk, dark=self._dark))
                     if spk else QColor(default_bar))
                if self._playhead_s is not None and t > self._playhead_s:
                    c.setAlpha(115 if self._dark else 125)
                else:
                    c.setAlpha(235)
                scaled = min(1.0, (rms * norm) ** 0.72)
                bh = max(4.0, scaled * bars_h)
                bx = pad_x + i * bar_pitch + (bar_pitch - bar_w) / 2.0
                by = center_y - bh / 2.0
                painter.setBrush(QBrush(c))
                painter.drawRoundedRect(
                    QRectF(bx, by, bar_w, bh), bar_w / 2.0, bar_w / 2.0)

            # 3. Bookmark markers (crimson pin + teardrop head)
            bm_color = QColor(BOOKMARK_COLOR)
            for mark in self._bookmarks:
                bx = self._x_for_time(mark)
                painter.setPen(QPen(bm_color, 1.8))
                painter.drawLine(
                    QPointF(bx, ribbon_y + ribbon_h + 4.0),
                    QPointF(bx, height - 6.0),
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(bm_color))
                painter.drawEllipse(
                    QPointF(bx, ribbon_y + ribbon_h + 4.0), 3.6, 3.6)

            # 4. Active playhead needle
            if self._playhead_s is not None:
                px = self._x_for_time(self._playhead_s)
                needle = QColor("#FFFFFF" if self._dark else "#0F172A")
                painter.setPen(QPen(needle, 2.0))
                painter.drawLine(
                    QPointF(px, ribbon_y), QPointF(px, height - 5.0))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(needle))
                painter.drawEllipse(QPointF(px, ribbon_y + 2.0), 3.5, 3.5)

            # 5. Hover cursor + floating timestamp pill
            if self._hover_x is not None and pad_x <= self._hover_x <= rect.right() - pad_x:
                hx = self._hover_x
                ht = self._time_at(hx)
                hspk = self._speaker_at(ht)
                label = f"{hspk} · {_fmt_time(ht)}" if hspk else _fmt_time(ht)
                guide = QColor("#94A3B8" if self._dark else "#64748B")
                guide.setAlpha(150)
                pen = QPen(guide, 1.0, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawLine(
                    QPointF(hx, ribbon_y), QPointF(hx, height - 6.0))

                font = QFont(self.font())
                font.setPointSizeF(9.0)
                font.setBold(True)
                fm = QFontMetrics(font)
                tw = fm.horizontalAdvance(label) + 14.0
                th = fm.lineSpacing() + 4.0
                pill_x = max(pad_x, min(rect.right() - pad_x - tw, hx - tw / 2.0))
                pill_y = height - th - 5.0
                pill_rect = QRectF(pill_x, pill_y, tw, th)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor("#0F172A" if not self._dark else "#F8FAFC")))
                painter.drawRoundedRect(pill_rect, 5.0, 5.0)
                painter.setFont(font)
                painter.setPen(QColor("#F8FAFC" if not self._dark else "#0F172A"))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)

            painter.end()

    __all__ = [
        "BUCKET_SECONDS",
        "BOOKMARK_COLOR",
        "SPEAKER_COLORS",
        "SPEAKER_COLORS_DARK",
        "WaveformWidget",
        "color_for_speaker",
        "load_rms_buckets",
    ]
else:
    class WaveformWidget:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError(
                "PyQt6 is not installed — install it with "
                "`pip install -r requirements.txt` to use the GUI.")

    __all__ = [
        "BUCKET_SECONDS",
        "BOOKMARK_COLOR",
        "SPEAKER_COLORS",
        "SPEAKER_COLORS_DARK",
        "WaveformWidget",
        "color_for_speaker",
        "load_rms_buckets",
    ]
