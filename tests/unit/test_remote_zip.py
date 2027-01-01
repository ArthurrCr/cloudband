import io
import zipfile

import pytest
import requests

from cloudband.acquisition import remote_zip


def archive(files, method=zipfile.ZIP_DEFLATED):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as target:
        target.writestr("folder/", b"")
        for name, content in files.items():
            target.writestr(name, content)
    return buffer.getvalue()


def fetcher(data, calls=None):
    def fetch(start, end):
        if calls is not None:
            calls.append((start, end))
        return data[start:end]
    return fetch


@pytest.mark.parametrize("method", [zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED])
def test_files_are_listed_and_read_without_the_whole_archive(method):
    files = {f"folder/{i}.nc": bytes([i]) * (100 + i) for i in range(5)}
    data = archive(files, method)
    entries = remote_zip.list_entries(fetcher(data), len(data))
    assert [e.path for e in entries] == list(files)
    calls = []
    found = remote_zip.read_entries(fetcher(data, calls), entries[1:4])
    assert found == list(files.values())[1:4]
    assert calls == [(entries[1].offset, entries[3].end)]


def test_a_damaged_file_is_refused():
    data = archive({"a.nc": b"x" * 50}, zipfile.ZIP_STORED)
    [entry] = remote_zip.list_entries(fetcher(data), len(data))
    broken = data.replace(b"x" * 50, b"x" * 49 + b"y")
    with pytest.raises(ValueError, match="checksum"):
        remote_zip.read_entries(fetcher(broken), [entry])


class Reply:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *details):
        return False


def test_a_busy_server_is_asked_again_after_the_wait_it_names():
    replies = [Reply(429, headers={"Retry-After": "30"}), requests.ConnectionError("cut"),
               Reply(206, b"ab"), Reply(206, b"abc")]
    asked, waits = [], []

    def get(url, headers, **options):
        asked.append(headers["Range"])
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    fetch = remote_zip.range_fetcher("https://x", get=get, sleep=waits.append)
    assert fetch(10, 13) == b"abc"
    assert asked == ["bytes=10-12"] * 4
    assert waits[0] == 30 and len(waits) == 3


def test_a_server_that_would_send_the_whole_archive_is_refused():
    fetch = remote_zip.range_fetcher("https://x", get=lambda url, **k: Reply(200), sleep=None)
    with pytest.raises(RuntimeError, match="HTTP 200"):
        fetch(0, 10)


def test_a_server_out_of_service_is_given_half_an_hour_before_giving_up():
    waits, said = [], []
    fetch = remote_zip.range_fetcher(
        "https://x", get=lambda url, **k: Reply(500), sleep=waits.append, log=said.append
    )
    with pytest.raises(RuntimeError, match="HTTP 500"):
        fetch(0, 3)
    assert sum(waits) > 25 * 60
    assert max(waits) == remote_zip.LONGEST_WAIT_SECONDS
    assert len(said) == sum(w >= remote_zip.WORTH_SAYING_SECONDS for w in waits) > 0
