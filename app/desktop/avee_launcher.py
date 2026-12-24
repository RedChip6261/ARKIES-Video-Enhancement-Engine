#!/usr/bin/env python3
"""AVEE V1 desktop launcher.

Starts the AVEE web server as a local process, opens the browser user interface
and prints the address to use from an Android phone on the same Wi-Fi network.
Works on Windows, Linux and macOS with the project's virtual environment.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def lan_ip() -> str:
    """Return the IPv4 address of this computer on the local network."""
    for probe in ("10.255.255.255", "8.8.8.8", "192.168.1.1"):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.settimeout(0.3)  # UDP connect sends no packets
            s.connect((probe, 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        except OSError:
            pass
        finally:
            s.close()
    return "127.0.0.1"


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0


def pick_port(preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        if not port_open(port):
            return port
    raise SystemExit(f"[AVEE] No free port in range {preferred}-{preferred + 19}.")


def is_healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="ARKIES AVEE V1 launcher")
    ap.add_argument("--port", type=int, default=int(os.environ.get("AVEE_PORT", "8000")))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--no-browser", action="store_true", help="Do not open the browser window")
    args = ap.parse_args()

    if not (ROOT / "main.py").exists():
        print(f"[AVEE] main.py not found in {ROOT}. Put this folder inside the AVEE project.")
        return 1

    port = pick_port(args.port)
    cmd = [sys.executable, str(ROOT / "main.py"), "serve", "--host", args.host, "--port", str(port)]
    proc = subprocess.Popen(cmd, cwd=str(ROOT))
    try:
        deadline = time.time() + 60
        while time.time() < deadline and proc.poll() is None and not is_healthy(port):
            time.sleep(0.5)
        if proc.poll() is not None or not is_healthy(port):
            print("[AVEE] The server did not start. Run the installer first:")
            print("       Linux/macOS: scripts/install_linux.sh or scripts/install_macos.sh")
            print("       Windows    : scripts\\install_windows.bat")
            return 1

        local = f"http://localhost:{port}"
        phone = f"http://{lan_ip()}:{port}"
        print("=" * 66)
        print("  ARKIES AVEE V1 - Video Enhancement Engine")
        print("=" * 66)
        print(f"  This computer : {local}")
        print(f"  Android phone : {phone}")
        print("                  (same Wi-Fi; open the AVEE app and use this address,")
        print("                   or open it in Chrome, or scan the QR code below)")
        print("")
        qr_saved = write_qr(phone)
        if qr_saved:
            print(f"  Phone QR code : {qr_saved}")
        print("")
        print("  Keep this window open while you work. Press Ctrl+C to stop AVEE.")
        print("=" * 66, flush=True)

        if not args.no_browser:
            try:
                webbrowser.open(local)
            except Exception:
                pass
        proc.wait()
        return 0
    except KeyboardInterrupt:
        print("\n[AVEE] Stopping ...", flush=True)
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()


def write_qr(url: str) -> str:
    """Write a PNG QR code for the phone URL into app/last_phone_url.png when qrcode is installed."""
    try:
        import qrcode  # optional dependency
    except Exception:
        return ""
    try:
        out = ROOT / "app" / "last_phone_url.png"
        qrcode.make(url).save(out)
        return str(out)
    except Exception:
        return ""


if __name__ == "__main__":
    raise SystemExit(main())
