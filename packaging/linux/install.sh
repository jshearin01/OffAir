#!/usr/bin/env bash
# Per-user Linux installer for the standalone OffAir bundle (no root required).
# Installs to ~/.local/share/OffAir, symlinks ~/.local/bin/offair, and registers
# the desktop icon + application launcher.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${HOME}/.local/share/OffAir"
BIN_DIR="${HOME}/.local/bin"
APP_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/256x256/apps"

if [[ ! -x "${SCRIPT_DIR}/OffAir" ]]; then
  echo "Error: run install.sh from inside the extracted OffAir folder." >&2
  exit 1
fi

echo "Installing OffAir to ${INSTALL_DIR}..."
rm -rf "${INSTALL_DIR}"
mkdir -p "${INSTALL_DIR}" "${BIN_DIR}" "${APP_DIR}" "${ICON_DIR}"
cp -a "${SCRIPT_DIR}/." "${INSTALL_DIR}/"
chmod +x "${INSTALL_DIR}/OffAir"

ln -sf "${INSTALL_DIR}/OffAir" "${BIN_DIR}/offair"

if [[ -f "${INSTALL_DIR}/_internal/assets/offair-icon.png" ]]; then
  cp "${INSTALL_DIR}/_internal/assets/offair-icon.png" "${ICON_DIR}/offair.png"
elif [[ -f "${INSTALL_DIR}/assets/offair-icon.png" ]]; then
  cp "${INSTALL_DIR}/assets/offair-icon.png" "${ICON_DIR}/offair.png"
fi

cat > "${APP_DIR}/offair.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=OffAir
Comment=Local meeting recorder, transcriber, and speaker learning (CPU-only)
Exec=${INSTALL_DIR}/OffAir
Icon=offair
Terminal=false
Categories=AudioVideo;Audio;Recorder;Office;
StartupWMClass=OffAir
EOF

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${APP_DIR}" >/dev/null 2>&1 || true
fi

echo ""
echo "OffAir installed!"
echo "  Run from menu : OffAir"
echo "  Run from CLI  : ${BIN_DIR}/offair"
echo "  MCP server    : ${INSTALL_DIR}/OffAir --mcp"
echo ""
echo "Note: For live audio recording on Linux, ensure PortAudio is installed:"
echo "  Debian/Ubuntu : sudo apt install libportaudio2"
echo "  Fedora        : sudo dnf install portaudio"
echo "  Arch          : sudo pacman -S portaudio"
