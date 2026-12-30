"""Share the API through a temporary public Cloudflare link, protected by a password. Ctrl+C stops both.

    python -m services.tinyasr_api.share
"""
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PORT = 8011  # not 8010, so a local API without a password is never the one that is shared
LOCAL = f"http://127.0.0.1:{PORT}"
DEFAULT_CLOUDFLARED = r"D:\cloudflared\cloudflared.exe"


def status():
    try:
        return urllib.request.urlopen(LOCAL + "/health", timeout=2).status
    except urllib.error.HTTPError as error:
        return error.code
    except OSError:
        return None


def main():
    cloudflared = os.environ.get("CLOUDFLARED") or shutil.which("cloudflared") or DEFAULT_CLOUDFLARED
    if not Path(cloudflared).exists():
        sys.exit(f"cloudflared was not found at {cloudflared}")
    if status() is not None:
        sys.exit(f"port {PORT} is already in use; close the other share window first")
    password = os.environ.get("TINYASR_PASSWORD") or secrets.token_urlsafe(12)
    api = subprocess.Popen([sys.executable, "-m", "services.tinyasr_api", "--port", str(PORT)],
                           env=dict(os.environ, TINYASR_PASSWORD=password))
    tunnel = None
    try:
        for _ in range(120):
            if api.poll() is not None:
                sys.exit("the API did not start; see the message above")
            if (code := status()) is not None:
                break
            time.sleep(0.5)
        else:
            sys.exit("the API did not start in time")
        if code != 401:
            sys.exit("the API is not asking for a password, so it was not shared")
        tunnel = subprocess.Popen([cloudflared, "tunnel", "--no-autoupdate", "--url", LOCAL],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        url, shown = None, False
        for line in tunnel.stderr:
            found = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", line)
            url = url or (found and found.group())
            if url and not shown and "Registered tunnel connection" in line:
                shown = True
                print(f"\n  Link:      {url}/docs\n  User name: demo\n  Password:  {password}\n\n"
                      "  Keep this window open. Ctrl+C stops sharing.\n", flush=True)
            elif " ERR " in line:
                print(line.rstrip(), flush=True)
        sys.exit("the tunnel closed")
    except KeyboardInterrupt:
        print("Sharing stopped.")
    finally:
        for process in (tunnel, api):
            if process and process.poll() is None:
                process.terminate()
                process.wait()


if __name__ == "__main__":
    main()
