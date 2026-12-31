import argparse
import base64
import fnmatch
import json
import logging
import os
import shutil
import sys
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlparse

import requests

DATASET_FULL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "andrewmvd/ct-low-dose-reconstruction"
)
CHUNK_SIZE = 1024 * 1024
GIB = 1024**3
EXIT_OK, EXIT_ERROR, EXIT_SAFETY = 0, 1, 2

logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper())
)
logger = logging.getLogger(__name__)


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "unknown"
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{int(size)} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    return f"{n} B"


def _basic_auth(user: str, key: str) -> dict[str, str]:
    token = base64.b64encode(f"{user}:{key}".encode()).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def build_auth_headers() -> tuple[dict[str, str], str]:
    if token := os.environ.get("KAGGLE_API_TOKEN", "").strip():
        return {"Authorization": f"Bearer {token}"}, "KAGGLE_API_TOKEN"

    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if user and key:
        return _basic_auth(user, key), "KAGGLE_USERNAME/KAGGLE_KEY"

    cfg = Path.home() / ".kaggle" / "kaggle.json"
    try:
        data = json.loads(cfg.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, "unauthenticated"
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning(
            "Could not read %s (%s); using unauthenticated access", cfg, exc
        )
        return {}, "unauthenticated"

    if isinstance(data, dict):
        u, k = data.get("username"), data.get("key")
        if isinstance(u, str) and isinstance(k, str) and u.strip() and k.strip():
            return _basic_auth(u.strip(), k.strip()), "~/.kaggle/kaggle.json"

    logger.warning("Ignoring incomplete %s; using unauthenticated access", cfg)
    return {}, "unauthenticated"


def free_disk_bytes(path: Path) -> int:
    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    existing = next(
        (p for p in (candidate, *candidate.parents) if p.exists()), Path.cwd()
    )
    return shutil.disk_usage(existing).free


def probe_remote_size(url: str, headers: dict[str, str]) -> int | None:
    try:
        with requests.head(
            url, headers=headers, allow_redirects=True, timeout=30
        ) as resp:
            if resp.status_code >= 400:
                logger.warning(
                    "HEAD %s returned HTTP %s; size unknown", url, resp.status_code
                )
                return None
            length = resp.headers.get("Content-Length", "")
            return int(length) if length.isascii() and length.isdigit() else None
    except requests.RequestException as exc:
        logger.warning("Could not probe remote size for %s: %s", url, exc)
        return None


def archive_name(url: str) -> str:
    name = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1] or "dataset"
    return name if name.lower().endswith(".zip") else f"{name}.zip"


def _total_size(headers: Mapping[str, str], offset: int, status: int) -> int | None:
    if status == 206:
        total = headers.get("Content-Range", "").partition("/")[2]
        if total.isascii() and total.isdigit():
            return int(total)
    raw = headers.get("Content-Length", "")
    if raw.isascii() and raw.isdigit():
        return (offset if status == 206 else 0) + int(raw)
    return None


def stream_download(
    url: str,
    dest: Path,
    *,
    headers: Mapping[str, str] | None = None,
    chunk_size: int = CHUNK_SIZE,
    progress_interval: float = 10.0,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    start = part.stat().st_size if part.exists() else 0
    req_headers = dict(headers or {})
    if start > 0:
        req_headers["Range"] = f"bytes={start}-"
        logger.info("Resuming '%s' from %s (%d bytes)", part.name, _fmt_bytes(start), start)
    else:
        logger.info("Starting streamed download to '%s'", part)

    with requests.get(
        url, headers=req_headers, stream=True, timeout=(30, 300)
    ) as resp:
        if start > 0 and resp.status_code == 206:
            mode, offset = "ab", start
            logger.info("Server accepted Range resume (HTTP 206)")
        elif resp.status_code == 200:
            if start > 0:
                logger.warning(
                    "Server ignored Range resume (HTTP 200); restarting from byte 0"
                )
            mode, offset = "wb", 0
        else:
            resp.raise_for_status()
            raise RuntimeError(f"Unexpected HTTP {resp.status_code} for '{url}'")

        total = _total_size(resp.headers, offset, resp.status_code)
        received, last_log = 0, time.monotonic()

        with part.open(mode) as fh:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                fh.write(chunk)
                received += len(chunk)
                now = time.monotonic()
                if progress_interval <= 0 or now - last_log >= progress_interval:
                    cur = offset + received
                    if total:
                        pct = min(100.0, 100.0 * cur / total)
                        logger.info(
                            "Downloaded %s / %s (%.1f%%)",
                            _fmt_bytes(cur),
                            _fmt_bytes(total),
                            pct,
                        )
                    else:
                        logger.info("Downloaded %s", _fmt_bytes(cur))
                    last_log = now

    os.replace(part, dest)
    logger.info("Download complete: '%s' (%d bytes)", dest, dest.stat().st_size)
    return dest


def _safe_member_path(root: Path, info: zipfile.ZipInfo) -> Path:
    if ((info.external_attr >> 16) & 0o170000) == 0o120000:
        raise ValueError(f"Symlink ZIP entry rejected: {info.filename!r}")
    name = info.filename
    posix, win = PurePosixPath(name), PureWindowsPath(name)
    if (
        not name
        or "\x00" in name
        or posix.is_absolute()
        or posix.root
        or win.is_absolute()
        or win.drive
        or win.root
        or ".." in posix.parts
        or ".." in win.parts
    ):
        raise ValueError(f"Unsafe ZIP entry path rejected: {name!r}")
    target = (root / name).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"ZIP entry escapes target directory: {name!r}")
    return target


def extract_archive(
    archive: Path, target_dir: Path, *, pattern: str | None = None
) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    root = target_dir.resolve()
    extracted = 0
    logger.info("Extracting '%s' to '%s/'", archive, target_dir)
    with zipfile.ZipFile(archive, "r") as zf:
        entries = [(info, _safe_member_path(root, info)) for info in zf.infolist()]
        for info, target in entries:
            if info.is_dir() or info.filename.endswith("/"):
                if pattern is None:
                    target.mkdir(parents=True, exist_ok=True)
                continue
            if pattern is not None and not fnmatch.fnmatchcase(
                info.filename, pattern
            ):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=CHUNK_SIZE)
            extracted += 1
    logger.info(
        "Extracted %d file(s) to '%s/' (filter=%s)", extracted, target_dir, pattern
    )
    return extracted


def _non_negative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stream and safely extract the Kaggle LDCT dataset archive"
    )
    p.add_argument("-i", "--input", default=DATASET_FULL)
    p.add_argument("-o", "--output", default="data")
    p.add_argument("--allow-local", action="store_true", help="Allow macOS")
    p.add_argument(
        "--min-free-gb",
        type=_non_negative_float,
        default=50.0,
        help="Minimum free GiB reserve (default: 50.0)",
    )
    p.add_argument(
        "--skip-disk-check", action="store_true", help="Skip disk space check"
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect remote size and free space without downloading",
    )
    p.add_argument(
        "--filter", default=None, metavar="GLOB", help="Extract members matching GLOB"
    )
    p.add_argument(
        "--no-extract", action="store_true", help="Download only; keep archive"
    )
    p.add_argument(
        "--keep-archive", action="store_true", help="Keep .zip after extraction"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if sys.platform == "darwin" and not args.allow_local:
        logger.error(
            "Refusing to download 100+ GB LDCT archive on macOS without --allow-local."
        )
        return EXIT_SAFETY

    output = Path(args.output)
    headers, auth_mode = build_auth_headers()
    logger.info("Kaggle auth mode: %s", auth_mode)

    if args.dry_run or not args.skip_disk_check:
        remote = probe_remote_size(args.input, headers)
        free = free_disk_bytes(output)
        required = int(args.min_free_gb * GIB) + (remote or 0)
        if args.dry_run:
            logger.info(
                "Dry run: url=%s, remote size=%s", args.input, _fmt_bytes(remote)
            )
            logger.info(
                "Dry run: free space=%s, required=%s (min-free-gb=%s)",
                _fmt_bytes(free),
                _fmt_bytes(required),
                args.min_free_gb,
            )
            if args.skip_disk_check:
                logger.info("Dry run: disk check would be skipped")
            elif free >= required:
                logger.info("Dry run: disk space check would pass")
            else:
                logger.warning(
                    "Dry run: disk space check would fail (short by %s)",
                    _fmt_bytes(required - free),
                )
            return EXIT_OK
        if free < required:
            logger.error(
                "Insufficient disk space for '%s': %s free, %s required.",
                output,
                _fmt_bytes(free),
                _fmt_bytes(required),
            )
            return EXIT_SAFETY
        logger.info(
            "Disk space check passed: %s free, %s required",
            _fmt_bytes(free),
            _fmt_bytes(required),
        )
    else:
        logger.warning("Skipping disk space check (--skip-disk-check)")

    try:
        output.mkdir(parents=True, exist_ok=True)
        archive = output / archive_name(args.input)
        if archive.exists():
            logger.info("Archive already exists at '%s'; skipping download", archive)
        else:
            stream_download(args.input, archive, headers=headers)
        if args.no_extract:
            logger.info("Skipping extraction (--no-extract); kept '%s'", archive)
            return EXIT_OK
        extract_archive(archive, output, pattern=args.filter)
        if args.keep_archive:
            logger.info("Keeping archive at '%s' (--keep-archive)", archive)
        else:
            archive.unlink()
            logger.info("Pruned archive at '%s'", archive)
        return EXIT_OK
    except (
        requests.RequestException,
        zipfile.BadZipFile,
        ValueError,
        RuntimeError,
        OSError,
    ) as exc:
        logger.error("Download/extraction failed: %s", exc)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
