#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DESKTOP="$(dirname "$HERE")"
APP="$DESKTOP/dist/linux-unpacked"
NAME="archer-robot"
VERSION="1.0.0"
OUT="${1:-$DESKTOP/dist/${NAME}_${VERSION}_amd64.deb}"

if [ ! -x "$APP/$NAME" ]; then
  echo "no unpacked app at $APP" >&2
  echo "run first: (cd desktop && npx electron-builder --linux dir --config electron-builder.yml)" >&2
  exit 2
fi
command -v dpkg-deb >/dev/null || { echo "dpkg-deb is not installed" >&2; exit 2; }

WORK="$(mktemp -d /tmp/archer-deb-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/opt" \
         "$WORK/usr/share/applications" \
         "$WORK/usr/share/icons/hicolor/512x512/apps" \
         "$WORK/DEBIAN"

echo "linking the app into the package root"
cp -al "$APP" "$WORK/opt/Archer Robot"
cp "$DESKTOP/build/icon.png" "$WORK/usr/share/icons/hicolor/512x512/apps/$NAME.png"

cat > "$WORK/usr/share/applications/$NAME.desktop" <<'DESKTOP_ENTRY'
[Desktop Entry]
Name=Archer Robot
Comment=Sing in Cree, the robot answers
Exec="/opt/Archer Robot/archer-robot" %U
Terminal=false
Type=Application
Icon=archer-robot
StartupWMClass=archer-robot
Categories=AudioVideo;Audio;Music;
DESKTOP_ENTRY

SIZE_KB="$(du -sk "$WORK/opt" | cut -f1)"

cat > "$WORK/DEBIAN/control" <<CONTROL
Package: $NAME
Version: $VERSION
Section: sound
Priority: optional
Architecture: amd64
Installed-Size: $SIZE_KB
Maintainer: haaaarsh4 <harshupadhyay2004@gmail.com>
Homepage: https://apxo.net
Depends: libgtk-3-0, libnotify4, libnss3, libxss1, libxtst6, xdg-utils, libatspi2.0-0, libuuid1, libsecret-1-0
Recommends: libappindicator3-1
Description: Cree singing studio with a robot harmony voice
 Archer Robot is a vocal collaboration studio. It listens to a singer,
 transcribes speech in Plains Cree and English, and answers with a harmony
 voice.
 .
 Everything it needs is inside the package: the models, the Python runtime
 and the interface. It works with no network connection.
CONTROL

cat > "$WORK/DEBIAN/postinst" <<'POSTINST'
set -e
if [ -x /usr/bin/update-desktop-database ]; then
  update-desktop-database -q /usr/share/applications || true
fi
if [ -x /usr/bin/gtk-update-icon-cache ]; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
exit 0
POSTINST
chmod 0755 "$WORK/DEBIAN/postinst"

echo "compressing into $OUT (about 24 GB, this takes a while)"
dpkg-deb --build --root-owner-group -Zgzip "$WORK" "$OUT"

ls -lh "$OUT"
dpkg-deb --info "$OUT" | sed -n '1,20p'
