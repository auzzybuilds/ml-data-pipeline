from __future__ import annotations

import hashlib

import pytest

from scripts.download_data import download_file, sha256_file, verify_sha256


def test_verify_sha256_accepts_matching_file(tmp_path) -> None:
    path = tmp_path / "sample.bin"
    path.write_bytes(b"adult-dataset-placeholder")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    verify_sha256(path, expected)
    assert sha256_file(path) == expected


def test_verify_sha256_rejects_mismatch(tmp_path) -> None:
    path = tmp_path / "sample.bin"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_sha256(path, "0" * 64)


def test_download_file_copies_and_verifies_local_source(tmp_path) -> None:
    source = tmp_path / "source.data"
    source.write_bytes(b"a,b,c\n1,2,3\n")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "nested" / "adult.data"

    result = download_file(source.as_uri(), destination, expected)
    assert result == destination
    assert destination.read_bytes() == source.read_bytes()

    # A second call uses the cached file and verifies it again.
    cached = download_file(source.as_uri(), destination, expected)
    assert cached == destination
