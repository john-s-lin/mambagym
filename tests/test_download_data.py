import base64
import io
import json
import logging
import sys
import zipfile
from collections import namedtuple
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import download_data as dd

Usage = namedtuple("Usage", ["total", "used", "free"])
GIB = dd.GIB


class FakeResponse:
    def __init__(self, status_code=200, headers=None, chunks=()):
        self.status_code = status_code
        self.headers = dict(headers or {})
        self.chunks = list(chunks)
        self.closed = False
        self.chunk_sizes = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1):
        self.chunk_sizes.append(chunk_size)
        for item in self.chunks:
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self):
        self.closed = True


def make_zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def write_zip(path: Path, members: dict[str, bytes]) -> Path:
    path.write_bytes(make_zip_bytes(members))
    return path


def _b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode("ascii")


def run_cli(
    monkeypatch,
    argv,
    *,
    get_resp=None,
    head_resp=None,
    free_bytes=100 * GIB,
    platform="linux",
):
    calls: dict[str, list] = {"get": [], "head": []}

    def _dispatch(kind, target):
        def _fn(url, **kwargs):
            calls[kind].append((url, kwargs))
            if isinstance(target, BaseException):
                raise target
            return target if target is not None else FakeResponse()

        return _fn

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(dd, "build_auth_headers", lambda: ({}, "test"))
    monkeypatch.setattr(
        dd.shutil, "disk_usage", lambda _: Usage(free_bytes, 0, free_bytes)
    )
    monkeypatch.setattr(dd.requests, "get", _dispatch("get", get_resp))
    monkeypatch.setattr(dd.requests, "head", _dispatch("head", head_resp))
    return dd.main(argv), calls


# --- Auth precedence ---


def _clear_kaggle_env(monkeypatch, tmp_path):
    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


def test_auth_bearer_takes_precedence(monkeypatch, tmp_path):
    _clear_kaggle_env(monkeypatch, tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "tok-123")
    monkeypatch.setenv("KAGGLE_USERNAME", "user")
    monkeypatch.setenv("KAGGLE_KEY", "key")
    headers, mode = dd.build_auth_headers()
    assert headers == {"Authorization": "Bearer tok-123"}
    assert "KAGGLE_API_TOKEN" in mode


def test_auth_basic_from_env(monkeypatch, tmp_path):
    _clear_kaggle_env(monkeypatch, tmp_path)
    monkeypatch.setenv("KAGGLE_USERNAME", "user")
    monkeypatch.setenv("KAGGLE_KEY", "secret")
    headers, mode = dd.build_auth_headers()
    assert headers == {"Authorization": f"Basic {_b64('user:secret')}"}
    assert "KAGGLE_USERNAME" in mode


def test_auth_basic_from_kaggle_json(monkeypatch, tmp_path):
    _clear_kaggle_env(monkeypatch, tmp_path)
    cfg = tmp_path / ".kaggle" / "kaggle.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps({"username": "u", "key": "k"}), encoding="utf-8")
    headers, mode = dd.build_auth_headers()
    assert headers == {"Authorization": f"Basic {_b64('u:k')}"}
    assert "kaggle.json" in mode


def test_auth_unauthenticated_when_missing(monkeypatch, tmp_path):
    _clear_kaggle_env(monkeypatch, tmp_path)
    assert dd.build_auth_headers() == ({}, "unauthenticated")


def test_auth_unauthenticated_when_malformed(monkeypatch, tmp_path, caplog):
    _clear_kaggle_env(monkeypatch, tmp_path)
    cfg = tmp_path / ".kaggle" / "kaggle.json"
    cfg.parent.mkdir()
    cfg.write_text("{bad json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert dd.build_auth_headers() == ({}, "unauthenticated")
    assert "Could not read" in caplog.text


# --- Safety guardrails ---


def test_darwin_refused_without_allow_local(monkeypatch, tmp_path):
    code, calls = run_cli(monkeypatch, ["-o", str(tmp_path / "out")], platform="darwin")
    assert code == dd.EXIT_SAFETY
    assert calls == {"get": [], "head": []}


def test_insufficient_disk_space_refused(monkeypatch, tmp_path):
    code, calls = run_cli(
        monkeypatch,
        ["-o", str(tmp_path / "out"), "--allow-local", "--min-free-gb", "2"],
        head_resp=FakeResponse(200, {"Content-Length": str(1 * GIB)}),
        free_bytes=2 * GIB,
        platform="darwin",
    )
    assert code == dd.EXIT_SAFETY
    assert calls["get"] == []


def test_skip_disk_check_allows_download(monkeypatch, tmp_path):
    out = tmp_path / "out"
    zip_data = make_zip_bytes({"a.txt": b"hi"})
    code, calls = run_cli(
        monkeypatch,
        [
            "-o", str(out), "--allow-local", "--skip-disk-check",
            "-i", "https://example.com/data.zip",
        ],
        get_resp=FakeResponse(200, {"Content-Length": str(len(zip_data))}, [zip_data]),
        free_bytes=0,
    )
    assert code == dd.EXIT_OK
    assert len(calls["get"]) == 1
    assert (out / "a.txt").read_bytes() == b"hi"


def test_negative_min_free_gb_rejected():
    with pytest.raises(SystemExit):
        dd.parse_args(["--min-free-gb", "-1"])


# --- Streaming download & Range resume ---


def test_stream_download_fresh_and_atomic_rename(monkeypatch, tmp_path):
    resp = FakeResponse(200, {"Content-Length": "6"}, [b"abc", b"def"])
    calls = []
    monkeypatch.setattr(
        dd.requests, "get", lambda url, **kw: calls.append((url, kw)) or resp
    )
    dest = dd.stream_download("https://example.com/d.zip", tmp_path / "d.zip", chunk_size=3)
    assert dest.read_bytes() == b"abcdef"
    assert not (tmp_path / "d.zip.part").exists()
    assert resp.closed and resp.chunk_sizes == [3]
    assert calls[0][1]["stream"] is True and calls[0][1]["headers"] == {}


def test_stream_download_resumes_on_206(monkeypatch, tmp_path):
    part = tmp_path / "d.zip.part"
    part.write_bytes(b"hello")
    resp = FakeResponse(
        206, {"Content-Range": "bytes 5-9/10", "Content-Length": "5"}, [b"wor", b"ld"]
    )
    calls = []
    monkeypatch.setattr(dd.requests, "get", lambda url, **kw: calls.append(kw) or resp)
    dest = dd.stream_download("https://example.com/d.zip", tmp_path / "d.zip")
    assert dest.read_bytes() == b"helloworld"
    assert not part.exists()
    assert calls[0]["headers"]["Range"] == "bytes=5-"


def test_stream_download_restarts_on_200_when_range_ignored(
    monkeypatch, tmp_path, caplog
):
    part = tmp_path / "d.zip.part"
    part.write_bytes(b"stale-old-data")
    resp = FakeResponse(200, {"Content-Length": "5"}, [b"fresh"])
    calls = []
    monkeypatch.setattr(dd.requests, "get", lambda url, **kw: calls.append(kw) or resp)
    with caplog.at_level(logging.WARNING):
        dest = dd.stream_download("https://example.com/d.zip", tmp_path / "d.zip")
    assert dest.read_bytes() == b"fresh"
    assert calls[0]["headers"]["Range"] == "bytes=14-"
    assert "ignored Range" in caplog.text


def test_stream_download_keeps_part_on_interruption(monkeypatch, tmp_path):
    resp = FakeResponse(
        200, {"Content-Length": "6"}, [b"abc", requests.ConnectionError("lost")]
    )
    monkeypatch.setattr(dd.requests, "get", lambda url, **kw: resp)
    with pytest.raises(requests.ConnectionError):
        dd.stream_download("https://example.com/d.zip", tmp_path / "d.zip")
    assert (tmp_path / "d.zip.part").read_bytes() == b"abc"
    assert not (tmp_path / "d.zip").exists()
    assert resp.closed


def test_stream_download_logs_progress_periodically(monkeypatch, tmp_path, caplog):
    resp = FakeResponse(200, {"Content-Length": "6"}, [b"abc", b"def"])
    ticks = iter([0.0, 5.0, 11.0])
    monkeypatch.setattr(dd.requests, "get", lambda url, **kw: resp)
    monkeypatch.setattr(dd.time, "monotonic", lambda: next(ticks))
    with caplog.at_level(logging.INFO):
        dd.stream_download("https://example.com/d.zip", tmp_path / "d.zip", progress_interval=10.0)
    assert "Downloaded" in caplog.text and "Download complete" in caplog.text


# --- Safe ZIP extraction ---


def test_extract_archive_and_filter(tmp_path):
    archive = write_zip(
        tmp_path / "data.zip",
        {"p1/a.txt": b"one", "p1/c.txt": b"three", "p2/b.txt": b"two"},
    )
    out_all = tmp_path / "all"
    assert dd.extract_archive(archive, out_all) == 3
    assert (out_all / "p2" / "b.txt").read_bytes() == b"two"

    out_sub = tmp_path / "sub"
    assert dd.extract_archive(archive, out_sub, pattern="p1/*") == 2
    assert (out_sub / "p1" / "a.txt").exists()
    assert not (out_sub / "p2" / "b.txt").exists()


@pytest.mark.parametrize("bad_name", ["../escape.txt", "/abs.txt", "C:\\win.txt"])
def test_extract_rejects_zip_slip(tmp_path, bad_name):
    archive = write_zip(tmp_path / "evil.zip", {bad_name: b"bad", "ok.txt": b"ok"})
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        dd.extract_archive(archive, out)
    assert not (tmp_path / "escape.txt").exists()
    assert not (out / "ok.txt").exists()


def test_extract_rejects_symlink(tmp_path):
    archive = tmp_path / "sym.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        info = zipfile.ZipInfo("link")
        info.external_attr = (0o120777 << 16)
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(ValueError, match="Symlink"):
        dd.extract_archive(archive, tmp_path / "out")


def test_extract_bad_zip_raises(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(zipfile.BadZipFile):
        dd.extract_archive(bad, tmp_path / "out")


# --- CLI end-to-end ---


def test_cli_prunes_archive_by_default(monkeypatch, tmp_path):
    out = tmp_path / "out"
    zip_data = make_zip_bytes({"a.txt": b"hello", "sub/b.txt": b"world"})
    code, calls = run_cli(
        monkeypatch,
        [
            "-o", str(out), "--allow-local", "--skip-disk-check",
            "-i", "https://example.com/data.zip",
        ],
        get_resp=FakeResponse(200, {"Content-Length": str(len(zip_data))}, [zip_data[:4], zip_data[4:]]),
    )
    assert code == dd.EXIT_OK
    assert (out / "a.txt").read_bytes() == b"hello"
    assert (out / "sub" / "b.txt").read_bytes() == b"world"
    assert not (out / "data.zip").exists()
    assert len(calls["get"]) == 1


def test_cli_keep_archive_and_no_extract(monkeypatch, tmp_path):
    zip_data = make_zip_bytes({"a.txt": b"hello"})

    out_keep = tmp_path / "keep"
    code, _ = run_cli(
        monkeypatch,
        [
            "-o", str(out_keep), "--allow-local", "--skip-disk-check",
            "--keep-archive", "-i", "https://example.com/data.zip",
        ],
        get_resp=FakeResponse(200, chunks=[zip_data]),
    )
    assert code == dd.EXIT_OK
    assert (out_keep / "a.txt").exists() and (out_keep / "data.zip").read_bytes() == zip_data

    out_noex = tmp_path / "noex"
    code, _ = run_cli(
        monkeypatch,
        [
            "-o", str(out_noex), "--allow-local", "--skip-disk-check",
            "--no-extract", "-i", "https://example.com/data.zip",
        ],
        get_resp=FakeResponse(200, chunks=[zip_data]),
    )
    assert code == dd.EXIT_OK
    assert (out_noex / "data.zip").exists() and not (out_noex / "a.txt").exists()


def test_cli_filter(monkeypatch, tmp_path):
    out = tmp_path / "out"
    zip_data = make_zip_bytes({"p1/a.txt": b"1", "p2/b.txt": b"2"})
    code, _ = run_cli(
        monkeypatch,
        [
            "-o", str(out), "--allow-local", "--skip-disk-check",
            "--filter", "p1/*", "-i", "https://example.com/data.zip",
        ],
        get_resp=FakeResponse(200, chunks=[zip_data]),
    )
    assert code == dd.EXIT_OK
    assert (out / "p1" / "a.txt").exists() and not (out / "p2" / "b.txt").exists()


@pytest.mark.parametrize(
    ("head_resp", "expected_msg"),
    [
        (FakeResponse(200, {"Content-Length": str(1 * GIB)}), "would pass"),
        (FakeResponse(200, {"Content-Length": str(10 * GIB)}), "would fail"),
        (requests.Timeout("timed out"), "remote size=unknown"),
    ],
)
def test_cli_dry_run(monkeypatch, tmp_path, caplog, head_resp, expected_msg):
    out = tmp_path / "out"
    with caplog.at_level(logging.INFO):
        code, calls = run_cli(
            monkeypatch,
            ["-o", str(out), "--allow-local", "--dry-run", "--min-free-gb", "2"],
            head_resp=head_resp,
            free_bytes=4 * GIB,
        )
    assert code == dd.EXIT_OK
    assert calls["get"] == [] and len(calls["head"]) == 1
    assert not out.exists()
    assert expected_msg in caplog.text


@pytest.mark.parametrize(
    "get_resp",
    [
        requests.ConnectionError("no network"),
        FakeResponse(200, chunks=[b"not a zip"]),
        FakeResponse(200, chunks=[make_zip_bytes({"../escape.txt": b"bad"})]),
    ],
)
def test_cli_returns_error_code(monkeypatch, tmp_path, get_resp):
    code, _ = run_cli(
        monkeypatch,
        [
            "-o", str(tmp_path / "out"), "--allow-local", "--skip-disk-check",
            "-i", "https://example.com/data.zip",
        ],
        get_resp=get_resp,
    )
    assert code == dd.EXIT_ERROR
    assert not (tmp_path / "escape.txt").exists()


def test_archive_name_variants():
    assert dd.archive_name(dd.DATASET_FULL) == "ct-low-dose-reconstruction.zip"
    assert dd.archive_name("https://example.com/a/b.zip") == "b.zip"
    assert dd.archive_name("https://example.com/download") == "download.zip"
