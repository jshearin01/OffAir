"""Library view — elevated search/filter bar and modern recording cards."""
from __future__ import annotations

from app.config import DEFAULT_SEARCH_MODE, SEARCH_MODES
from app.ui.level_meter import QT_AVAILABLE

if QT_AVAILABLE:
    from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetrics,
        QKeySequence,
        QPainter,
        QPen,
        QShortcut,
    )
    from PyQt6.QtWidgets import (
        QApplication,
        QComboBox,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QPushButton,
        QStyle,
        QStyledItemDelegate,
        QStyleOptionViewItem,
        QVBoxLayout,
        QWidget,
    )

    from app.ui.widgets import is_dark_theme

    _SOURCE_PILL_COLORS = {
        "teams": ("#4F46E5", "#EEF2FF", "#A5B4FC", "#25294A"),
        "zoom": ("#0284C7", "#E0F2FE", "#7DD3FC", "#152C40"),
        "webex": ("#059669", "#ECFDF5", "#6EE7B7", "#143329"),
        "google meet": ("#0D9488", "#CCFBF1", "#5EEAD4", "#13312F"),
        "browser": ("#D97706", "#FEF3C7", "#FCD34D", "#382A14"),
        "solo (mic only)": ("#7C3AED", "#F3E8FF", "#C4B5FD", "#2A1F42"),
        "claude code": ("#BE123C", "#FFE4E6", "#FDA4AF", "#381824"),
    }

    class LibraryRowDelegate(QStyledItemDelegate):
        """Modern two-line Library recording row with source badge & star accent."""

        def paint(self, painter, option, index) -> None:
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            lines = text.split("\n")
            if len(lines) < 2:
                # Week header row — subtle uppercase-feel muted section divider
                dark = is_dark_theme(option.widget)
                painter.save()
                hdr_font = QFont(option.font)
                hdr_font.setBold(True)
                hdr_font.setPointSizeF(max(8.5, option.font.pointSizeF() - 1.0))
                painter.setFont(hdr_font)
                painter.setPen(QColor("#94A3B8" if dark else "#64748B"))
                r = QRectF(option.rect).adjusted(10, 6, -10, -2)
                painter.drawText(
                    r,
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    text.upper(),
                )
                painter.restore()
                return

            dark = is_dark_theme(option.widget)
            selected = bool(option.state & QStyle.StateFlag.State_Selected)
            hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)

            card = QRectF(option.rect).adjusted(4, 3, -4, -3)
            if selected:
                painter.setPen(QPen(QColor("#6366F1" if dark else "#4F46E5"), 1.0))
                painter.setBrush(QBrush(QColor("#222645" if dark else "#EEF2FF")))
                painter.drawRoundedRect(card, 8.0, 8.0)
                # Left accent bar
                bar = QRectF(card.left() + 1, card.top() + 8,
                             3.0, max(8.0, card.height() - 16))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor("#818CF8" if dark else "#4F46E5")))
                painter.drawRoundedRect(bar, 1.5, 1.5)
            elif hovered:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor("#1F222E" if dark else "#F1F5F9")))
                painter.drawRoundedRect(card, 8.0, 8.0)

            raw_title = lines[0]
            raw_meta = lines[1]

            # Extract trailing source label (after last '•' or '·') for a pill badge
            source_pill = ""
            meta_display = raw_meta
            for sep in (" • ", " · "):
                if sep in raw_meta:
                    head, tail = raw_meta.rsplit(sep, 1)
                    if tail.strip().lower() in _SOURCE_PILL_COLORS or tail.strip() in ("Teams", "Zoom", "Webex", "Other", "Browser"):
                        source_pill = tail.strip()
                        meta_display = head.strip()
                        break

            inner = card.adjusted(14, 9, -12, -9)
            pill_w = 0.0
            if source_pill:
                pill_font = QFont(option.font)
                pill_font.setBold(True)
                pill_font.setPointSizeF(max(8.0, option.font.pointSizeF() - 1.2))
                pfm = QFontMetrics(pill_font)
                pill_w = pfm.horizontalAdvance(source_pill) + 18.0
                pill_h = pfm.lineSpacing() + 5.0
                pill_rect = QRectF(
                    inner.right() - pill_w,
                    card.top() + (card.height() - pill_h) / 2.0,
                    pill_w, pill_h,
                )
                l_fg, l_bg, d_fg, d_bg = _SOURCE_PILL_COLORS.get(
                    source_pill.lower(),
                    ("#475569", "#F1F5F9", "#94A3B8", "#232634"),
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor(d_bg if dark else l_bg)))
                painter.drawRoundedRect(pill_rect, pill_h / 2.0, pill_h / 2.0)
                painter.setFont(pill_font)
                painter.setPen(QColor(d_fg if dark else l_fg))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, source_pill)

            text_w = max(80, int(inner.width() - (pill_w + 12.0 if pill_w else 0.0)))
            title_font = QFont(option.font)
            title_font.setBold(True)
            title_fm = QFontMetrics(title_font)
            meta_fm = QFontMetrics(option.font)

            tx = inner.left()
            if raw_title.startswith("★ "):
                star_font = QFont(title_font)
                painter.setFont(star_font)
                painter.setPen(QColor("#F59E0B"))
                sw = title_fm.horizontalAdvance("★ ")
                painter.drawText(
                    QRectF(tx, inner.top(), sw + 2, title_fm.lineSpacing()),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    "★",
                )
                tx += sw
                text_w = max(60, text_w - sw)
                title_body = raw_title[2:]
            else:
                title_body = raw_title

            title_color = QColor("#F8FAFC" if dark else "#0F172A")
            meta_color = QColor("#94A3B8" if dark else "#64748B")

            painter.setFont(title_font)
            painter.setPen(title_color)
            painter.drawText(
                QRectF(tx, inner.top(), text_w, title_fm.lineSpacing()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                title_fm.elidedText(title_body, Qt.TextElideMode.ElideRight, text_w),
            )

            painter.setFont(option.font)
            painter.setPen(meta_color)
            painter.drawText(
                QRectF(inner.left(), inner.top() + title_fm.lineSpacing() + 3,
                       int(inner.width() - (pill_w + 12.0 if pill_w else 0.0)),
                       meta_fm.lineSpacing()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                meta_fm.elidedText(meta_display, Qt.TextElideMode.ElideRight,
                                   max(60, int(inner.width() - (pill_w + 12.0 if pill_w else 0.0)))),
            )

            if not selected:
                painter.setPen(QPen(QColor("#222532" if dark else "#ECEFF5"), 1.0))
                painter.drawLine(
                    QPointF(inner.left(), option.rect.bottom()),
                    QPointF(inner.right(), option.rect.bottom()),
                )

            painter.restore()

        def sizeHint(self, option, index) -> QSize:
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            if "\n" not in text:
                return QSize(200, 32)
            title_font = QFont(option.font)
            title_font.setBold(True)
            height = max(
                58,
                QFontMetrics(title_font).lineSpacing()
                + QFontMetrics(option.font).lineSpacing() + 24)
            return QSize(240, height)


def build_library_view(win) -> QWidget:
    """Build the modernized Library page."""
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)

    # Top elevated search & filter bar card
    filter_card = QFrame()
    filter_card.setObjectName("card")
    filter_layout = QHBoxLayout(filter_card)
    filter_layout.setContentsMargins(14, 12, 14, 12)
    filter_layout.setSpacing(10)

    win.library_search_edit = QLineEdit()
    win.library_search_edit.setPlaceholderText("Search recordings by words or meaning…")
    win.library_search_edit.setClearButtonEnabled(True)
    win.library_search_edit.setMinimumHeight(38)
    win.library_search_edit.textChanged.connect(win._on_library_search_changed)
    filter_layout.addWidget(win.library_search_edit, 1)

    win.library_mode_combo = QComboBox()
    win.library_mode_combo.setMinimumHeight(38)
    win.library_mode_combo.addItem(
        "Text — exact words (fast, always works)", "text")
    win.library_mode_combo.addItem(
        "Semantic — by meaning (first use takes a moment)", "semantic")
    win.library_mode_combo.addItem(
        "Hybrid — exact matches first, then meaning (recommended)", "hybrid")
    win.library_mode_combo.setCurrentIndex(
        win.library_mode_combo.findData(
            win.config.search_mode
            if win.config.search_mode in SEARCH_MODES
            else DEFAULT_SEARCH_MODE))
    win.library_mode_combo.currentIndexChanged.connect(
        win._on_library_mode_changed)
    filter_layout.addWidget(win.library_mode_combo)

    win.library_source_combo = QComboBox()
    win.library_source_combo.setMinimumHeight(38)
    win.library_source_combo.setToolTip(
        "Show only sessions recorded from one source — Teams, "
        "Zoom, a browser, a Claude Code session…")
    win.library_source_combo.addItem("All sources", None)
    win.library_source_combo.currentIndexChanged.connect(
        win._on_library_source_changed)
    filter_layout.addWidget(win.library_source_combo)

    win.library_speaker_combo = QComboBox()
    win.library_speaker_combo.setMinimumHeight(38)
    win.library_speaker_combo.setToolTip(
        "Show only sessions where one speaker spoke — display "
        "name, exact match.")
    win.library_speaker_combo.addItem("All speakers", None)
    win.library_speaker_combo.currentIndexChanged.connect(
        win._on_library_speaker_changed)
    filter_layout.addWidget(win.library_speaker_combo)
    layout.addWidget(filter_card)

    # Main elevated recordings card
    list_card = QFrame()
    list_card.setObjectName("card")
    list_layout = QVBoxLayout(list_card)
    list_layout.setContentsMargins(14, 12, 14, 12)
    list_layout.setSpacing(10)

    win.library_list = QListWidget()
    win.library_list.setObjectName("embeddedList")
    win.library_list.setMouseTracking(True)
    win.library_list.setWordWrap(True)
    win.library_list.setHorizontalScrollBarPolicy(
        Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    win.library_list.setMinimumHeight(180)
    win.library_list.setItemDelegate(LibraryRowDelegate(win.library_list))
    win.library_list.setContextMenuPolicy(
        Qt.ContextMenuPolicy.CustomContextMenu)
    win.library_list.customContextMenuRequested.connect(
        win._on_library_context_menu)
    win.library_delete_shortcut = QShortcut(
        QKeySequence(Qt.Key.Key_Delete), win.library_list)
    win.library_delete_shortcut.setContext(
        Qt.ShortcutContext.WidgetWithChildrenShortcut)
    win.library_delete_shortcut.activated.connect(win._on_library_delete)
    win.library_list.itemClicked.connect(win._on_library_clicked)
    win.library_list.itemSelectionChanged.connect(
        win._update_library_action_buttons)
    win.library_list.itemDoubleClicked.connect(win._on_library_open)
    list_layout.addWidget(win.library_list, 1)

    div = QFrame()
    div.setObjectName("divider")
    list_layout.addWidget(div)

    open_row = QHBoxLayout()
    open_row.setSpacing(8)
    win.library_status_label = QLabel("")
    win.library_status_label.setObjectName("hint")
    win.library_status_label.setWordWrap(True)
    open_row.addWidget(win.library_status_label, 1)

    win.library_star_btn = QPushButton("☆ Star")
    win.library_star_btn.setMinimumHeight(38)
    win.library_star_btn.setToolTip(
        "Star the selected session — starred sessions sort "
        "first in the Library. Press again to unstar.")
    win.library_star_btn.setEnabled(False)
    win.library_star_btn.clicked.connect(win._on_library_star_toggle)
    open_row.addWidget(win.library_star_btn)

    win.library_rename_btn = QPushButton("Rename")
    win.library_rename_btn.setMinimumHeight(38)
    win.library_rename_btn.setToolTip(
        "Rename the selected session — a custom name for sessions "
        "not tied to an Outlook calendar event.")
    win.library_rename_btn.setEnabled(False)
    win.library_rename_btn.clicked.connect(win._on_library_rename)
    open_row.addWidget(win.library_rename_btn)

    win.library_delete_btn = QPushButton("Delete")
    win.library_delete_btn.setObjectName("dangerButton")
    win.library_delete_btn.setMinimumHeight(38)
    win.library_delete_btn.setToolTip(
        "Delete the selected session permanently — its audio, "
        "transcript, search entries and session record are "
        "removed. A confirmation is asked first.")
    win.library_delete_btn.setEnabled(False)
    win.library_delete_btn.clicked.connect(win._on_library_delete)
    open_row.addWidget(win.library_delete_btn)

    win.library_open_btn = QPushButton("Open in Session view")
    win.library_open_btn.setObjectName("primaryButton")
    win.library_open_btn.setMinimumHeight(38)
    win.library_open_btn.setToolTip(
        "Load the selected session into the Session view — its "
        "transcript, speakers and processing all follow it.")
    win.library_open_btn.setEnabled(False)
    win.library_open_btn.clicked.connect(win._on_library_open)
    open_row.addWidget(win.library_open_btn)
    list_layout.addLayout(open_row)

    layout.addWidget(list_card, 1)

    win.disk_status_label = QLabel("")
    win.disk_status_label.setObjectName("hint")
    win.disk_status_label.setWordWrap(True)
    layout.addWidget(win.disk_status_label)
    return page
