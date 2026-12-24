#!/usr/bin/env bash
# Adds "ARKIES AVEE" to the Linux application menu (and desktop) for the current user.
# Run once:  bash app/desktop/install_linux_menu.sh
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APPS"
ENTRY="$APPS/arkies-avee.desktop"
cat > "$ENTRY" <<EOF
[Desktop Entry]
Type=Application
Name=ARKIES AVEE
Comment=Video Enhancement Engine - local web UI
Exec=bash "$ROOT/app/desktop/avee-launcher.sh" --no-browser
Icon=$ROOT/app/icons/avee_icon_512.png
Terminal=true
Categories=AudioVideo;Video;
EOF
chmod +x "$ROOT/app/desktop/avee-launcher.sh" "$ROOT/app/desktop/install_linux_menu.sh" "$ENTRY"
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS" >/dev/null 2>&1 || true
fi
echo "Installed menu entry: $ENTRY"
echo "Run 'ARKIES AVEE' from the application menu. It shows the address for your Android phone."
