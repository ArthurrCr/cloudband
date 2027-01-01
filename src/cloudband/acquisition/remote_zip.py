"""Reading chosen files of a zip archive on the web without downloading all of it.

KappaSet is one 56 GB zip on Zenodo. A zip ends with a list of its files and their
positions, so a few HTTP Range requests give the list, and one more request gives any run
of consecutive files. Requests cover many files each, because Zenodo limits how often it
may be asked, not how much each answer holds.
"""

from __future__ import annotations

import io
import time
import zipfile
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import requests

ATTEMPTS = 20  # with the waits below, about half an hour before giving up
LONGEST_WAIT_SECONDS = 120.0
WORTH_SAYING_SECONDS = 60.0
TIMEOUT_SECONDS = 120
LOCAL_HEADER_BYTES = 30
LOCAL_HEADER_SIGNATURE = b"PK\x03\x04"
BUSY = (429, 500, 502, 503, 504)

Fetch = Callable[[int, int], bytes]


@dataclass(frozen=True)
class Entry:
    """One file of the archive; the bytes [offset, end) hold its header and its data."""

    path: str
    offset: int
    end: int
    compressed_bytes: int
    method: int
    crc: int


def range_fetcher(
    url: str,
    get: Callable[..., requests.Response] = requests.get,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> Fetch:
    """fetch(start, end) gives the bytes [start, end) of the address.

    Tries again after a dropped connection and when the server asks to wait. A server that
    ignores the range is refused, or it would send the whole archive. The long waits are
    logged, so that a server out of service does not look like a stopped session.
    """

    def fetch(start: int, end: int) -> bytes:
        problem = ""
        for attempt in range(ATTEMPTS):
            wait = min(LONGEST_WAIT_SECONDS, 2.0 ** (attempt + 1))
            try:
                with get(
                    url,
                    headers={"Range": f"bytes={start}-{end - 1}"},
                    timeout=TIMEOUT_SECONDS,
                    stream=True,
                ) as reply:
                    if reply.status_code == 206:
                        data = reply.content
                        if len(data) == end - start:
                            return data
                        problem = f"{len(data)} of {end - start} bytes received"
                    elif reply.status_code in BUSY:
                        problem = f"HTTP {reply.status_code}"
                        asked = reply.headers.get("Retry-After", "")
                        if asked.isdigit():
                            wait = max(wait, float(asked))
                    else:
                        raise RuntimeError(
                            f"{url} answered HTTP {reply.status_code} to a Range request"
                        )
            except requests.RequestException as error:
                problem = f"{type(error).__name__}: {error}"
            if attempt < ATTEMPTS - 1:
                if wait >= WORTH_SAYING_SECONDS:
                    log(f"{problem}; trying again in {wait:.0f} s ({attempt + 2} of {ATTEMPTS})")
                sleep(wait)
        raise RuntimeError(f"{url} failed {ATTEMPTS} times: {problem}")

    return fetch


def content_length(url: str) -> int:
    """The size of the file, from the answer to a request for its first byte."""
    with requests.get(
        url, headers={"Range": "bytes=0-0"}, timeout=TIMEOUT_SECONDS, stream=True
    ) as reply:
        if reply.status_code != 206:
            raise RuntimeError(f"{url} answered HTTP {reply.status_code} to a Range request")
        return int(reply.headers["Content-Range"].rsplit("/", 1)[1])


class _RemoteFile(io.RawIOBase):
    """Just enough of a file for zipfile to read the list at the end of the archive."""

    def __init__(self, fetch: Fetch, size: int) -> None:
        self._fetch, self._size, self._position = fetch, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        self._position = max(0, base + offset)
        return self._position

    def readinto(self, buffer) -> int:
        wanted = min(len(buffer), self._size - self._position)
        if wanted <= 0:
            return 0
        buffer[:wanted] = self._fetch(self._position, self._position + wanted)
        self._position += wanted
        return wanted


def list_entries(fetch: Fetch, size: int) -> list[Entry]:
    """Every file of the archive, in the order it is stored."""
    remote = io.BufferedReader(_RemoteFile(fetch, size), buffer_size=1 << 20)
    with zipfile.ZipFile(remote) as archive:
        infos = sorted(archive.infolist(), key=lambda info: info.header_offset)
        ends = [info.header_offset for info in infos[1:]] + [archive.start_dir]
    return [
        Entry(i.filename, i.header_offset, end, i.compress_size, i.compress_type, i.CRC)
        for i, end in zip(infos, ends, strict=True)
        if not i.is_dir()
    ]


def _unpack(entry: Entry, data: bytes) -> bytes:
    if data[:4] != LOCAL_HEADER_SIGNATURE:
        raise ValueError(f"{entry.path}: no file header at byte {entry.offset}")
    name_bytes = int.from_bytes(data[26:28], "little")
    extra_bytes = int.from_bytes(data[28:30], "little")
    start = LOCAL_HEADER_BYTES + name_bytes + extra_bytes
    packed = data[start : start + entry.compressed_bytes]
    if entry.method == zipfile.ZIP_STORED:
        content = packed
    elif entry.method == zipfile.ZIP_DEFLATED:
        content = zlib.decompress(packed, -zlib.MAX_WBITS)
    else:
        raise ValueError(f"{entry.path}: compression method {entry.method} is not supported")
    if zlib.crc32(content) != entry.crc:
        raise ValueError(f"{entry.path}: checksum differs, the download is damaged")
    return content


def read_entries(fetch: Fetch, entries: Sequence[Entry]) -> list[bytes]:
    """The content of files stored close together, from a single request."""
    first = min(entry.offset for entry in entries)
    block = memoryview(fetch(first, max(entry.end for entry in entries)))
    return [
        _unpack(entry, bytes(block[entry.offset - first : entry.end - first]))
        for entry in entries
    ]
