"""Serve the static project page at the same /RAPO/ prefix as GitHub Pages."""

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

SITE = Path(__file__).resolve().parents[1] / "docs"


class ProjectHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SITE), **kwargs)

    def do_GET(self):
        self.serve_project(super().do_GET)

    def do_HEAD(self):
        self.serve_project(super().do_HEAD)

    def serve_project(self, serve):
        # Map only the project prefix into docs/. Never expose the manuscript
        # source directory, Git metadata, or other files in the workspace.
        path = urlsplit(self.path).path
        if path in ("/", "/RAPO"):
            self.send_response(302)
            self.send_header("Location", "/RAPO/")
            self.end_headers()
        elif path.startswith("/RAPO/"):
            self.path = self.path[len("/RAPO"):]
            serve()
        else:
            self.send_error(404)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), ProjectHandler)
    print(f"RAPO local preview: http://127.0.0.1:{args.port}/RAPO/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
