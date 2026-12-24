# AVEE apps (desktop launcher + Android app)

AVEE runs on your computer. The apps make it easy to start and to reach it from an
Android phone on the same Wi-Fi network.

```
app/
  desktop/   one-click launchers for Windows, Linux and macOS
  android/   Android app project (WebView container for the AVEE web UI)
  icons/     app icon source + generator (make_icons.py)
```

## 1. Desktop launcher (Windows, Linux, macOS)

Install AVEE first (`scripts/install_linux.sh`, `scripts/install_macos.sh` or
`scripts/install_windows.ps1`). Then start it with one click:

| OS | File to start |
|----|---------------|
| Windows | `app\desktop\AVEE.bat` (double-click) |
| Linux | `bash app/desktop/avee-launcher.sh` (or add a menu entry: `bash app/desktop/install_linux_menu.sh`, then start **ARKIES AVEE** from the menu) |
| macOS | `app/desktop/AVEE.command` (double-click in Finder) |

What the launcher does:

1. Starts `main.py serve --host 0.0.0.0` on port 8000 (the next free port 8000-8019 is used
   when 8000 is busy).
2. Waits until `/api/health` answers.
3. Opens the web UI in the default browser (`http://localhost:<port>`).
4. Shows the address for the Android phone, for example `http://192.168.1.25:8000`.
5. Stops the server when you close the window or press Ctrl+C.

Options (pass to the launcher script): `--port 8000`, `--no-browser`, `--host 0.0.0.0`.
Environment variable `AVEE_PORT` sets the preferred port.

Linux/macOS/Windows notes:
- The launcher needs the project virtual environment (`.venv`). Without it, it falls back to
  the system `python3` / `py -3`, which must have the AVEE requirements installed.
- On Linux use `--no-browser` on a machine without a desktop browser (the URL is printed).
- On Windows the first start can show a firewall prompt. Allow access on **private networks**
  so the phone can connect.

Tested here: Linux launcher start, health check, URL output and stop (headless VM, no browser
window). The Windows and macOS launchers were not executed (no Windows/macOS host available);
they call the same Python launcher.

## 2. Android app

Project: `app/android` (Java, only Android framework APIs, no third-party libraries).

Features:
- Opens the AVEE web UI in a full-screen WebView.
- First start asks for the server address (type what the desktop launcher shows, for example
  `http://192.168.1.25:8000`). The address is saved; the **⚙ Server** button changes it later.
- Import button opens the Android file picker (video from gallery, and multiple subtitle files).
- Output and comparison videos download to `Movies/AVEE` on the phone through `DownloadManager`.
- Error screen with **Retry** and **Change server address** when the computer cannot be reached.
- Back button navigates inside the web UI. Cleartext HTTP is allowed for local network use.

Build the debug APK:

```bash
cd app/android
./gradlew assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
```

You need JDK 17 and an Android SDK with platform 34 and build-tools 34.0.0
(`ANDROID_HOME` must point to the SDK). The GitHub Actions workflow
`.github/workflows/android-apk.yml` builds the same APK in the cloud and uploads it as the
artifact `AVEE-android-debug-apk` (tab **Actions** -> **Build Android APK**).

Install on the phone: copy `app-debug.apk` to the phone and open it, or run
`adb install -r app-debug.apk` with USB debugging on. Allow "install from unknown sources"
for the file manager when Android asks.

Tested here: the debug APK was built with Gradle 8.7 / AGP 8.5.2 in the Linux VM.
**Not tested on a real phone or emulator** (none available in the VM): WebView layout on
device, file picker results, downloads and the error screen are untested on hardware.

Limits:
- The phone only controls the web UI. Encoding runs on the computer (CPU or GPU there).
- The app needs the same Wi-Fi network as the computer. It does not use mobile data.
- AVEE has no login. Use it only on a trusted home/studio network.
