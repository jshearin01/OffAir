"""Pinned model-artifact verification — shared by every model download.

OffAir downloads model files once, on first use, from public releases
and caches them under ``~/.offair/models/``. A corrupt, truncated, or
proxy-block-page download must never be trusted as a model: this
module is the one place that decides whether a file on disk (or a
fresh download in a temp file) is good.

Every artifact is checked the same way, following the tinyfix
pattern that already pinned SHA-256 hashes:

* expected byte size, when the publisher (or a pinned measurement)
  gives one — catches truncation;
* expected SHA-256, when one is pinned — catches corruption and
  substitution;
* a markup sniff of the leading bytes — catches the HTML block page
  a captive portal or proxy returns with a 200 status, which no
  size/hash check on a *cached* file can catch on its own once the
  bad payload is already on disk.

Downloads always go to a temp file, are verified there, and only
then atomically replace the installed copy (:func:`install_verified`),
so a failed verification keeps the previous good copy. A valid
cache is never re-downloaded: callers check
:func:`artifact_is_valid` first, and offline use with valid models
works exactly as before.

Stdlib only. No network, no behaviour change on the happy path.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

#: Leading-byte signatures of an HTML/markup payload (a proxy or
#: captive-portal block page served instead of the model file).
#: Checked after stripping a UTF-8 BOM and leading whitespace, so
#: a page that starts with a blank line or two is still caught.
#: None of OffAir's artifacts legitimately starts with any of
#: these: ONNX files are protobuf, the sherpa tarball is bzip2,
#: and vocab/word lists start with a ``[`` token or a word.
_MARKUP_PREFIXES: tuple[bytes, ...] = (
    b"<html",
    b"<!doctype",
    b"<head",
    b"<body",
    b"<title",
    b"<?xml",
)

#: How many leading bytes the markup sniff reads. A block page
#: declares itself in its first line; reading more would only
#: risk false positives from text artifacts.
_SNIFF_BYTES = 4096


class ArtifactVerificationError(ValueError):
    """A file failed size, hash, or markup verification.

    Callers translate this into their own guided error type; the
    message names the file and the specific check that failed so
    the user (and the log) can tell corruption from truncation
    from a block page.
    """


def sha256_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file, streamed (no whole-file read)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def contains_markup(data: bytes) -> bool:
    """True when ``data`` starts with an HTML/markup signature.

    Leading whitespace and a UTF-8 BOM are skipped first, and the
    comparison is case-insensitive (``<!DOCTYPE`` and ``<!doctype``
    are the same page). Empty data is not markup — the size check
    is what rejects an empty file.
    """
    stripped = data.lstrip(b" \t\r\n\x0b\x0c")
    if stripped.startswith(b"\xef\xbb\xbf"):
        stripped = stripped[3:].lstrip(b" \t\r\n\x0b\x0c")
    lowered = stripped.lower()
    return any(lowered.startswith(prefix) for prefix in _MARKUP_PREFIXES)


def file_contains_markup(path: str | Path) -> bool:
    """Markup sniff of a file's leading bytes (see :func:`contains_markup`)."""
    with open(path, "rb") as handle:
        return contains_markup(handle.read(_SNIFF_BYTES))


def verify_artifact(path: str | Path, *, expected_bytes: int | None = None,
                    expected_sha256: str | None = None,
                    label: str | None = None) -> None:
    """Raise :class:`ArtifactVerificationError` unless ``path`` verifies.

    Checks, in order: the file exists and is readable, its size
    matches ``expected_bytes`` (when given), its leading bytes are
    not markup, and its SHA-256 matches ``expected_sha256`` (when
    given). The markup check runs before the hash so a block page
    gets the clearest possible message even when no hash is pinned.
    """
    path = Path(path)
    name = label or path.name
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ArtifactVerificationError(
            f"{name} is missing or unreadable: {exc}") from exc
    try:
        if file_contains_markup(path):
            raise ArtifactVerificationError(
                f"{name} looks like an HTML page, not a model file "
                f"(a proxy or captive portal may have served a "
                f"block page instead of the download)")
    except OSError as exc:
        raise ArtifactVerificationError(
            f"{name} is unreadable: {exc}") from exc
    if expected_bytes is not None and size != expected_bytes:
        raise ArtifactVerificationError(
            f"{name} has an unexpected size (got {size} bytes, "
            f"expected {expected_bytes}) — the file may be "
            f"truncated or the release may have changed")
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise ArtifactVerificationError(
                f"{name} failed its hash check "
                f"(got {actual}, expected {expected_sha256}) — "
                f"the file may be corrupt")


def artifact_is_valid(path: str | Path, *,
                      expected_bytes: int | None = None,
                      expected_sha256: str | None = None) -> bool:
    """True when ``path`` passes every pinned check (see :func:`verify_artifact`).

    Never raises: an unreadable, truncated, corrupt, or markup
    file is simply not valid, and the caller re-downloads it.
    """
    try:
        verify_artifact(path, expected_bytes=expected_bytes,
                        expected_sha256=expected_sha256)
    except (ArtifactVerificationError, OSError):
        return False
    return True


def install_verified(tmp_path: str | Path, dest_path: str | Path, *,
                     expected_bytes: int | None = None,
                     expected_sha256: str | None = None) -> None:
    """Verify ``tmp_path`` and atomically replace ``dest_path`` with it.

    On any verification failure the temp file is removed and
    :class:`ArtifactVerificationError` is raised; the previous
    installed copy at ``dest_path`` is left untouched. On success
    the replacement is a single :func:`os.replace`, so there is
    no window where ``dest_path`` holds a half-written file.
    """
    tmp_path = Path(tmp_path)
    dest_path = Path(dest_path)
    try:
        verify_artifact(tmp_path, expected_bytes=expected_bytes,
                        expected_sha256=expected_sha256,
                        label=dest_path.name)
    except ArtifactVerificationError:
        tmp_path.unlink(missing_ok=True)
        raise
    try:
        os.replace(tmp_path, dest_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
