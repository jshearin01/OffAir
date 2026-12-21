"""Modern Studio design system for the OffAir PyQt6 UI — Alabaster Light & Obsidian Dark.

Consumer-grade desktop design inspired by modern studio tools (Linear, Granola,
Raycast): crisp tonal elevation, a dedicated sidebar rail, clean typography,
generous spacing, elevated cards instead of boxed borders, and a single
electric-indigo accent used with restraint.

Palettes
--------
Light ("Alabaster Studio"): crisp cool off-white canvas (#F5F6FA), tonal sidebar
rail (#ECEEF5), pure white elevated cards (#FFFFFF), subtle cool borders
(#E2E5F0), deep slate ink (#0F172A), electric indigo accent (#4F46E5).

Dark ("Obsidian Studio"): deep obsidian canvas (#0D0E12), tonal sidebar rail
(#13151C), elevated charcoal cards (#191B24), slate borders (#282C3C), crisp
off-white ink (#F8FAFC), luminous indigo accent (#6366F1 / #818CF8).

Corner radii tokens (one value per family):
* ``CARD_RADIUS = 12`` — cards (``QFrame#card``) and ``QGroupBox``.
* ``CONTROL_RADIUS = 8`` — buttons, inputs, combos, lists, menus, nav items.
* ``PILL_RADIUS = 10`` — status pills, callouts, badges.
* Thin chrome — progress bar (3 px) and scrollbar handle (4 px).
"""
from __future__ import annotations

ACCENT_LIGHT = "#4F46E5"
ACCENT_DARK = "#6366F1"

CARD_RADIUS = 12
CONTROL_RADIUS = 8
PILL_RADIUS = 10

_LIGHT = {
    "bg": "#F5F6FA",
    "sidebar": "#ECEEF5",
    "surface": "#FFFFFF",
    "surface2": "#F1F3F9",
    "surface_hover": "#E8ECF5",
    "border": "#E2E5F0",
    "border_strong": "#CBD5E1",
    "text": "#0F172A",
    "text2": "#475569",
    "text3": "#94A3B8",
    "accent": "#4F46E5",
    "accent_hover": "#4338CA",
    "accent_pressed": "#3730A3",
    "accent_soft": "#EEF2FF",
    "accent_soft_border": "#C7D2FE",
    "accent_soft_text": "#3730A3",
    "red": "#E11D48",
    "red_hover": "#BE123C",
    "red_pressed": "#9F1239",
    "red_soft": "#FFF1F2",
    "red_soft_hover": "#FFE4E6",
    "red_soft_border": "#FECDD3",
    "red_text": "#BE123C",
    "amber_soft": "#FFFBEB",
    "amber_soft_border": "#FDE68A",
    "amber_text": "#B45309",
    "green_soft": "#ECFDF5",
    "green_soft_border": "#A7F3D0",
    "green_text": "#047857",
    "green": "#10B981",
    "amber": "#F59E0B",
    "scroll_handle": "#CBD5E1",
    "scroll_handle_hover": "#94A3B8",
    "check_border": "#94A3B8",
    "tooltip_bg": "#0F172A",
    "tooltip_text": "#F8FAFC",
}

_DARK = {
    "bg": "#0D0E12",
    "sidebar": "#13151C",
    "surface": "#191B24",
    "surface2": "#212430",
    "surface_hover": "#282C3C",
    "border": "#282C3C",
    "border_strong": "#363B50",
    "text": "#F8FAFC",
    "text2": "#94A3B8",
    "text3": "#64748B",
    "accent": "#818CF8",
    "accent_hover": "#A5B4FC",
    "accent_pressed": "#6366F1",
    "accent_soft": "#222645",
    "accent_soft_border": "#3F4680",
    "accent_soft_text": "#C7D2FE",
    "red": "#F43F5E",
    "red_hover": "#FB7185",
    "red_pressed": "#E11D48",
    "red_soft": "#341620",
    "red_soft_hover": "#461B2A",
    "red_soft_border": "#7F1D3A",
    "red_text": "#FDA4AF",
    "amber_soft": "#332612",
    "amber_soft_border": "#713F12",
    "amber_text": "#FCD34D",
    "green_soft": "#102B24",
    "green_soft_border": "#1F5747",
    "green_text": "#6EE7B7",
    "green": "#10B981",
    "amber": "#F59E0B",
    "scroll_handle": "#363B50",
    "scroll_handle_hover": "#4E5573",
    "check_border": "#64748B",
    "tooltip_bg": "#212430",
    "tooltip_text": "#F8FAFC",
}

_PRIMARY_BG = {"light": "#4F46E5", "dark": "#6366F1"}
_PRIMARY_HOVER = {"light": "#4338CA", "dark": "#818CF8"}

_QSS_TEMPLATE = """
/* Base typography and canvas */
QWidget {{
    background-color: {bg};
    color: {text};
    font-family: "Inter", "Segoe UI Variable", "Segoe UI", "SF Pro Text", "Ubuntu", sans-serif;
    font-size: 13px;
}}
QMainWindow {{ background-color: {bg}; }}
QDialog {{ background-color: {bg}; }}

/* Typography scale */
QLabel {{ background-color: transparent; color: {text}; }}
QLabel#appTitle {{
    font-size: 18px; font-weight: 700; color: {text};
    letter-spacing: -0.3px;
}}
QLabel#appSubtitle {{ color: {text2}; font-size: 11px; }}
QLabel#pageTitle {{
    font-size: 18px; font-weight: 700; color: {text};
    letter-spacing: -0.2px;
}}
QLabel#cardTitle {{
    font-size: 14px; font-weight: 600; color: {text};
}}
QLabel#personHeroName {{
    font-size: 20px; font-weight: 700; color: {text};
}}
QLabel#timerLabel {{
    font-size: 22px; font-weight: 700; color: {text};
    font-family: "JetBrains Mono", "Cascadia Mono", "Consolas", monospace;
    padding: 0 4px;
}}
QLabel#timerLabel[recording="true"] {{ color: {red}; }}
QLabel#sectionTitle {{
    font-size: 13px; font-weight: 600; color: {text};
}}
QLabel#fieldLabel {{
    font-size: 12px; font-weight: 600; color: {text2};
}}
QLabel#hint {{ color: {text2}; font-size: 12px; }}
QLabel#loadedSessionLabel {{
    color: {text2}; font-size: 12px; font-weight: 600; padding: 2px 0;
}}

/* Sidebar rail */
QFrame#sidebar {{
    background-color: {sidebar};
    border: none;
    border-right: 1px solid {border};
}}
QFrame#sidebar QWidget {{
    background-color: transparent;
}}
QLabel#localBadge {{
    background-color: {green_soft};
    color: {green_text};
    border: 1px solid {green_soft_border};
    border-radius: {control_radius}px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
}}

/* Top utility header bar */
QFrame#headerBar {{
    background-color: {surface};
    border: none;
    border-bottom: 1px solid {border};
}}
QFrame#headerBar QWidget {{
    background-color: transparent;
}}

/* Callouts & status pills */
QLabel#modeLabel {{
    background-color: {surface2};
    color: {text2};
    border: 1px solid {border};
    border-radius: {pill_radius}px;
    padding: 8px 12px;
    font-size: 12px;
}}
QLabel#statusPill {{
    background-color: {surface2};
    color: {text2};
    border: 1px solid {border};
    border-radius: {pill_radius}px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 500;
}}
QLabel#statusPillRecording {{
    background-color: {red_soft};
    color: {red_text};
    border: 1px solid {red_soft_border};
    border-radius: {pill_radius}px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 700;
}}
QLabel#statusPillPaused {{
    background-color: {amber_soft};
    color: {amber_text};
    border: 1px solid {amber_soft_border};
    border-radius: {pill_radius}px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 700;
}}
QLabel#autoBadge {{
    background-color: {red};
    color: #ffffff;
    border-radius: {pill_radius}px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 700;
}}

/* Buttons */
QPushButton {{
    background-color: {surface};
    color: {text};
    border: 1px solid {border_strong};
    border-radius: {control_radius}px;
    padding: 8px 16px;
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {surface2};
    border-color: {text3};
}}
QPushButton:pressed {{ background-color: {surface_hover}; }}
QPushButton:focus {{ border: 2px solid {accent}; }}
QPushButton:checked {{
    background-color: {accent_soft};
    border: 1px solid {accent};
    color: {accent_soft_text};
    font-weight: 600;
}}
QPushButton:disabled {{
    color: {text3};
    background-color: {surface2};
    border-color: {border};
}}
QPushButton#searchCommandBtn {{
    background-color: {surface2};
    color: {text2};
    border: 1px solid {border_strong};
    border-radius: {control_radius}px;
    padding: 7px 14px;
    font-weight: 500;
    text-align: left;
}}
QPushButton#searchCommandBtn:hover {{
    background-color: {surface_hover};
    color: {text};
    border-color: {accent};
}}
QPushButton#themeToggleBtn {{
    background-color: transparent;
    color: {text2};
    border: 1px solid {border};
    border-radius: {control_radius}px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
    text-align: left;
}}
QPushButton#themeToggleBtn:hover {{
    background-color: {surface_hover};
    color: {text};
    border-color: {border_strong};
}}
QPushButton#ghostButton {{
    background-color: transparent;
    color: {text2};
    border: 1px solid transparent;
    border-radius: {control_radius}px;
    padding: 6px 12px;
    font-weight: 500;
}}
QPushButton#ghostButton:hover {{
    background-color: {surface2};
    color: {text};
    border-color: {border};
}}
QWidget#slimControls QPushButton {{
    padding: 6px 14px;
}}
QWidget#slimControls QComboBox {{
    padding: 5px 10px;
}}
QPushButton#primaryButton {{
    background-color: {primary_bg};
    color: #ffffff;
    border: none;
    border-radius: {control_radius}px;
    font-weight: 600;
}}
QPushButton#primaryButton:hover {{
    background-color: {primary_hover};
    border: none;
}}
QPushButton#primaryButton:pressed {{
    background-color: {accent_pressed};
}}
QPushButton#primaryButton:focus {{ border: 2px solid {accent}; }}
QPushButton#primaryButton:disabled {{
    background-color: {surface2};
    color: {text3};
}}
QPushButton#recordButton {{
    background-color: {red};
    color: #ffffff;
    border: none;
    font-weight: 700;
    font-size: 14px;
    padding: 12px 18px;
    border-radius: {control_radius}px;
}}
QPushButton#recordButton:hover {{
    background-color: {red_hover};
    border: none;
}}
QPushButton#recordButton:pressed {{
    background-color: {red_pressed};
}}
QPushButton#recordButton:focus {{ border: 2px solid {red}; }}
QPushButton#recordButton:disabled {{
    background-color: {surface2};
    color: {text3};
}}
QPushButton#dangerButton {{
    background-color: {red_soft};
    color: {red_text};
    border: 1px solid {red_soft_border};
    border-radius: {control_radius}px;
    font-weight: 600;
}}
QPushButton#dangerButton:hover {{ background-color: {red_soft_hover}; }}
QPushButton#dangerButton:pressed {{ background-color: {red_soft_hover}; }}
QPushButton#dangerButton:focus {{ border: 2px solid {red}; }}
QPushButton#dangerButton:disabled {{
    background-color: {surface2};
    color: {text3};
    border: 1px solid {border};
    font-weight: 500;
}}

/* Form controls */
QLineEdit, QComboBox, QListWidget, QTextEdit, QPlainTextEdit,
QSpinBox, QDoubleSpinBox, QDateEdit, QTimeEdit, QDateTimeEdit {{
    background-color: {surface};
    color: {text};
    border: 1px solid {border_strong};
    border-radius: {control_radius}px;
    padding: 8px 12px;
    selection-background-color: {accent};
    selection-color: #ffffff;
}}
QLineEdit:hover, QComboBox:hover, QTextEdit:hover,
QPlainTextEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover,
QDateEdit:hover, QTimeEdit:hover, QDateTimeEdit:hover {{
    border-color: {text3};
}}
QLineEdit:focus, QComboBox:focus, QTextEdit:focus,
QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QDateEdit:focus, QTimeEdit:focus, QDateTimeEdit:focus {{
    border: 2px solid {accent};
}}
QLineEdit:disabled, QComboBox:disabled, QTextEdit:disabled,
QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QDateEdit:disabled, QTimeEdit:disabled, QDateTimeEdit:disabled {{
    color: {text3};
    background-color: {surface2};
    border-color: {border};
}}
QComboBox::drop-down {{
    border: none;
    border-left: 1px solid {border};
    width: 28px;
    subcontrol-position: top right;
    subcontrol-origin: padding;
}}
QComboBox::drop-down:hover {{ background-color: {surface2}; }}
QComboBox::down-arrow {{
    width: 12px; height: 12px;
    {chevron_rule}
}}
QComboBox QAbstractItemView {{
    background-color: {surface};
    color: {text};
    border: 1px solid {border_strong};
    border-radius: {control_radius}px;
    padding: 4px;
    selection-background-color: {accent};
    selection-color: #ffffff;
    outline: none;
}}
QComboBox QAbstractItemView::item {{
    padding: 7px 10px;
    border-radius: {control_radius}px;
    min-height: 22px;
}}
QComboBox QAbstractItemView::item:selected {{
    background-color: {accent};
    color: #ffffff;
}}
QComboBox QAbstractItemView::item:hover {{ background-color: {surface2}; }}
QComboBox QAbstractItemView::item:selected:hover {{
    background-color: {accent};
}}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
    width: 24px; border: none; background-color: transparent;
    border-radius: {control_radius}px;
}}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{
    background-color: {surface2};
}}
QAbstractSpinBox::up-button:disabled,
QAbstractSpinBox::down-button:disabled {{
    background-color: transparent;
}}

/* Checkboxes & radios */
QCheckBox {{ color: {text}; spacing: 9px; background-color: transparent; }}
QCheckBox::indicator {{
    width: 18px; height: 18px;
    border: 1.5px solid {check_border};
    border-radius: {control_radius}px;
    background-color: {surface};
}}
QCheckBox::indicator:hover {{ border-color: {accent}; }}
QCheckBox::indicator:checked {{
    background-color: {accent};
    border-color: {accent};
    {check_rule}
}}
QCheckBox::indicator:disabled {{
    border-color: {border};
    background-color: {surface2};
}}
QCheckBox::indicator:checked:disabled {{
    background-color: {text3};
    border-color: {text3};
    {check_rule}
}}
QCheckBox:disabled {{ color: {text3}; }}
QRadioButton {{ color: {text}; spacing: 9px; background-color: transparent; }}
QRadioButton::indicator {{
    width: 18px; height: 18px;
    border: 1.5px solid {check_border};
    border-radius: {control_radius}px;
    background-color: {surface};
}}
QRadioButton::indicator:hover {{ border-color: {accent}; }}
QRadioButton::indicator:checked {{
    border: 1.5px solid {accent};
    background-color: qradialgradient(cx: 0.5, cy: 0.5, radius: 0.5,
        fx: 0.5, fy: 0.5, stop: 0 {accent}, stop: 0.42 {accent},
        stop: 0.43 {surface}, stop: 1 {surface});
}}
QRadioButton::indicator:disabled {{
    border-color: {border};
    background-color: {surface2};
}}
QRadioButton:disabled {{ color: {text3}; }}

/* Lists & rich feeds */
QListWidget {{
    outline: none;
    padding: 4px;
}}
QListWidget:focus {{ border: 2px solid {accent}; }}
QListWidget::item {{
    padding: 8px 10px;
    border-radius: {control_radius}px;
}}
QListWidget::item:selected {{
    background-color: {accent_soft};
    color: {text};
}}
QListWidget::item:hover {{ background-color: {surface2}; }}
QListWidget::item:selected:hover {{ background-color: {accent_soft}; }}
QListWidget::item:disabled {{ color: {text3}; }}
QListWidget#embeddedList {{
    background-color: transparent;
    border: none;
    padding: 0px;
}}
QListWidget#embeddedList:focus {{ border: none; }}
QTextEdit {{ line-height: 1.45; }}

/* Context menus */
QMenu {{
    background-color: {surface};
    color: {text};
    border: 1px solid {border_strong};
    border-radius: {control_radius}px;
    padding: 6px;
}}
QMenu::item {{
    padding: 7px 28px 7px 12px;
    border-radius: {control_radius}px;
    background-color: transparent;
}}
QMenu::item:selected {{
    background-color: {accent_soft};
    color: {accent_soft_text};
}}
QMenu::item:disabled {{ color: {text3}; }}
QMenu::separator {{
    height: 1px;
    background-color: {border};
    margin: 6px 8px;
}}

/* Progress bar */
QProgressBar {{
    background-color: {surface2};
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
    color: {text};
}}
QProgressBar::chunk {{
    background-color: {accent};
    border-radius: 3px;
}}

/* Status bar */
QStatusBar {{
    background-color: {surface};
    color: {text2};
    font-size: 12px;
    border-top: 1px solid {border};
}}
QStatusBar::item {{ border: none; }}

/* Cards & containers */
QFrame#card {{
    background-color: {surface};
    border: 1px solid {border};
    border-radius: {card_radius}px;
}}
QFrame#card QLabel {{ background-color: transparent; }}
QFrame#card[today="true"] {{
    background-color: {accent_soft};
    border: 2px solid {accent};
    border-radius: {card_radius}px;
}}
QFrame#divider {{
    background-color: {border};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}
QFrame#calendarBadge {{
    background-color: {accent_soft};
    border: 1px solid {accent_soft_border};
    border-radius: {control_radius}px;
}}
QFrame#calendarBadge:hover {{ border-color: {accent}; }}
QLabel#calendarBadgeText {{ color: {accent_soft_text}; font-size: 12px; }}

QGroupBox {{
    border: 1px solid {border};
    border-radius: {card_radius}px;
    margin-top: 10px;
    padding: 14px;
    padding-top: 22px;
    font-weight: 600;
    background-color: {surface};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
    color: {text2};
    font-size: 12px;
    background-color: {surface};
}}

/* Tabs */
QTabWidget::pane {{ border: none; background-color: transparent; }}
QTabBar::tab {{
    background-color: transparent;
    color: {text2};
    border: none;
    border-bottom: 2px solid transparent;
    padding: 10px 16px;
    margin-right: 4px;
    font-weight: 500;
}}
QTabBar::tab:selected {{
    color: {text};
    font-weight: 600;
    border-bottom: 2px solid {accent};
}}
QTabBar::tab:hover {{ color: {text}; }}

/* Left sidebar navigation */
QListWidget#navList {{
    background-color: transparent;
    border: none;
    outline: none;
    font-size: 13px;
    padding: 0px;
}}
QListWidget#navList::item {{
    color: {text2};
    border-radius: {control_radius}px;
    padding: 9px 12px;
    margin: 1px 0px;
    font-weight: 500;
}}
QListWidget#navList::item:selected {{
    color: {accent_soft_text};
    font-weight: 600;
    background-color: {accent_soft};
}}
QListWidget#navList::item:hover {{
    color: {text};
    background-color: {surface_hover};
}}
QListWidget#navList::item:selected:hover {{
    background-color: {accent_soft};
    color: {accent_soft_text};
}}
QLabel#navSection {{
    color: {text3};
    font-size: 11px;
    font-weight: 700;
    padding: 12px 12px 4px 12px;
}}

QWidget#slimControls {{ background-color: transparent; }}

/* Splitters, scroll areas & scrollbars */
QSplitter::handle {{ background-color: transparent; }}
QSplitter::handle:horizontal {{ width: 10px; }}
QSplitter::handle:vertical {{ height: 10px; }}
QSplitter::handle:hover {{ background-color: {border}; }}
QScrollArea {{ background-color: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background-color: transparent; }}

QScrollBar:vertical {{
    background-color: transparent;
    width: 8px;
    margin: 2px 0;
}}
QScrollBar::handle:vertical {{
    background-color: {scroll_handle};
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background-color: {scroll_handle_hover};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}

QScrollBar:horizontal {{
    background-color: transparent;
    height: 8px;
    margin: 0 2px;
}}
QScrollBar::handle:horizontal {{
    background-color: {scroll_handle};
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background-color: {scroll_handle_hover};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}

/* Tooltips */
QToolTip {{
    background-color: {tooltip_bg};
    color: {tooltip_text};
    border: 1px solid {border};
    border-radius: {control_radius}px;
    padding: 6px 10px;
    font-size: 12px;
}}
"""


def _asset_url(filename: str) -> str:
    """Resolve an asset file under ``assets/`` as a forward-slash QSS URL."""
    from app.resources import resource_path

    path = resource_path(f"assets/{filename}")
    if path.exists():
        return path.as_posix()
    return ""


def _build_qss(theme: str, palette: dict[str, str]) -> str:
    chevron_file = (
        "chevron_down_dark.svg" if theme == "dark" else "chevron_down_light.svg"
    )
    chevron_path = _asset_url(chevron_file)
    check_path = _asset_url("checkmark.svg")
    chevron_rule = f'image: url("{chevron_path}");' if chevron_path else ""
    check_rule = f'image: url("{check_path}");' if check_path else ""
    return _QSS_TEMPLATE.format(
        **palette,
        primary_bg=_PRIMARY_BG[theme],
        primary_hover=_PRIMARY_HOVER[theme],
        card_radius=CARD_RADIUS,
        control_radius=CONTROL_RADIUS,
        pill_radius=PILL_RADIUS,
        chevron_rule=chevron_rule,
        check_rule=check_rule,
    )


LIGHT_QSS = _build_qss("light", _LIGHT)
DARK_QSS = _build_qss("dark", _DARK)

THEMES: dict[str, str] = {
    "light": LIGHT_QSS,
    "dark": DARK_QSS,
}

DEFAULT_THEME: str = "light"


def available_themes() -> list[str]:
    """Return the sorted list of available theme names."""
    return sorted(THEMES)


def stylesheet_for(theme: str) -> str:
    """Return the Qt stylesheet for ``theme`` ("light" or "dark")."""
    if theme not in THEMES:
        raise ValueError(
            f"Unknown theme {theme!r}; expected one of {sorted(THEMES)}"
        )
    return THEMES[theme]


def apply_theme(widget, theme: str = DEFAULT_THEME) -> str:
    """Apply ``theme`` to a QWidget / QMainWindow and return the stylesheet."""
    qss = stylesheet_for(theme)
    if not hasattr(widget, "setStyleSheet"):
        raise RuntimeError(
            "apply_theme requires a Qt widget with setStyleSheet() "
            "(is PyQt6 installed?)"
        )
    widget.setStyleSheet(qss)
    return qss


def apply_theme_to_app(app, theme: str = DEFAULT_THEME) -> str:
    """Apply ``theme`` to a QApplication so every window inherits it."""
    qss = stylesheet_for(theme)
    if not hasattr(app, "setStyleSheet"):
        raise RuntimeError(
            "apply_theme_to_app requires a QApplication with "
            "setStyleSheet() (is PyQt6 installed?)"
        )
    app.setStyleSheet(qss)
    return qss
