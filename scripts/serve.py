"""Serve demo/ locally, with the byte ranges browsers need for seeking in video.

    python scripts/serve.py 8484
"""
import os
import re
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.left, path = None, self.translate_path(self.path)
        span = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if not span or not os.path.isfile(path):
            return super().send_head()
        size, start = os.path.getsize(path), int(span[1])
        end = min(int(span[2] or size - 1), size - 1)
        if start > end:
            self.send_error(416)
            return None
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        file, self.left = open(path, "rb"), end - start + 1
        file.seek(start)
        return file

    def copyfile(self, source, target):
        if self.left is None:
            return super().copyfile(source, target)
        try:
            while self.left and (data := source.read(min(65536, self.left))):
                target.write(data)
                self.left -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1] / "demo")
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8484), Handler).serve_forever()
