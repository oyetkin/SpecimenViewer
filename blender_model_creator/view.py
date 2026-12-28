"""Turn a finished model around in the web browser.

    ./view.sh output.ply      ./view.sh output.blend      (Windows: view.bat ...)

Starts a small web server that only this computer can reach and opens the page. Ctrl+C stops it.
A .blend is first turned into a temporary .ply."""
import argparse
import functools
import http.server
import os
import shutil
import subprocess
import sys
import tempfile
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))


class Handler(http.server.BaseHTTPRequestHandler):
    def __init__(self, *a, model=None, **k):
        self.model = model
        super().__init__(*a, **k)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            with open(os.path.join(HERE, "viewer.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
        elif path == "/model.ply":
            with open(self.model, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
        else:
            self.send_error(404)
            return
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:
            pass

    def log_message(self, *a):
        pass


def open_browser(url):
    if hasattr(os, "uname") and "microsoft" in os.uname().release.lower():      # WSL: use the Windows browser
        for cmd in (["wslview", url], ["cmd.exe", "/c", "start", url]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd="/mnt/c" if os.path.isdir("/mnt/c") else None)
                return
    webbrowser.open(url)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="a .ply or .blend written by reconstruct")
    p.add_argument("--port", type=int, default=0, help="default: any free port")
    p.add_argument("--no_browser", action="store_true", help="only print the address")
    a = p.parse_args()
    if not os.path.exists(a.model):
        raise SystemExit(f"{a.model} does not exist")
    with tempfile.TemporaryDirectory() as tmp:
        model = os.path.abspath(a.model)
        if model.lower().endswith(".blend"):
            print("reading the .blend ...", flush=True)
            ply = os.path.join(tmp, "model.ply")
            r = subprocess.run([sys.executable, os.path.join(HERE, "lib", "ply.py"), model, ply], capture_output=True, text=True)
            if r.returncode or not os.path.exists(ply):
                raise SystemExit("could not read the .blend:\n" + r.stdout[-2000:] + r.stderr[-2000:])
            model = ply
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, model=model))
        url = f"http://127.0.0.1:{srv.server_port}/"
        print(f"{os.path.basename(a.model)} is at {url}  (Ctrl+C to stop)", flush=True)
        if not a.no_browser:
            open_browser(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
