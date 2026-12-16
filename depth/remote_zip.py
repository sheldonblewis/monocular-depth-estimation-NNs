"""Read single files out of a zip archive on a web server, without downloading the archive.

A zip stores an index of its contents at the end. We fetch that index with an HTTP
range request, then fetch only the byte ranges of the files we need.
"""
import io
import struct
import time
import urllib.request
import zipfile
import zlib


def _open(url, headers=None, method=None, retries=5):
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers=headers or {}, method=method)
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, response.headers, response.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch_range(url, start, end):
    """Return bytes start..end-1 of the file at `url`."""
    status, _, body = _open(url, {"Range": f"bytes={start}-{end - 1}"})
    if status != 206:
        raise IOError(f"server ignored the range request for {url}")
    return body


class _RemoteFile(io.RawIOBase):
    """Minimal seekable file, enough for `zipfile` to parse the archive's index."""

    def __init__(self, url):
        self.url, self.pos, self.buf_start, self.buf = url, 0, 0, b""
        self.size = int(_open(url, method="HEAD")[1]["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos + n, self.size)
        if end <= self.pos:
            return b""
        if not (self.buf_start <= self.pos and end <= self.buf_start + len(self.buf)):
            self.buf_start = self.pos
            self.buf = fetch_range(self.url, self.pos, min(self.size, max(end, self.pos + 65536)))
        out = self.buf[self.pos - self.buf_start:end - self.buf_start]
        self.pos = end
        return out


class RemoteZip:
    def __init__(self, url):
        self.url = url
        with zipfile.ZipFile(_RemoteFile(url)) as archive:
            self.index = {info.filename: info for info in archive.infolist()}

    def read(self, name):
        """Download, decompress and checksum one member."""
        info = self.index[name]
        # A 30-byte local header, the name and a short extra field precede the data.
        guess = 30 + len(name.encode()) + 256
        blob = fetch_range(self.url, info.header_offset,
                           info.header_offset + guess + info.compress_size)
        name_len, extra_len = struct.unpack("<HH", blob[26:30])
        start = 30 + name_len + extra_len
        data = blob[start:start + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        if zlib.crc32(data) != info.CRC:
            raise IOError(f"checksum mismatch for {name}")
        return data
