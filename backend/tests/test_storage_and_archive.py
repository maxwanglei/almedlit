"""Targeted regression tests for storage safety and bounded ZIP cleanup."""

from __future__ import annotations

import io
import stat
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from minio import Minio
from minio.error import S3Error
from minio.helpers import read_part_data

from al_medlit.core import storage as storage_module
from al_medlit.core.archive import (
    ArchiveExtractionError,
    ArchiveExtractionLimits,
    _validate_zip_inventory,
    extract_zip_bounded,
)
from al_medlit.core.storage import (
    LocalObjectStorage,
    MinioObjectStorage,
    ObjectStorageError,
)


@pytest.mark.parametrize(
    "prefix",
    [".", "./", "models/.", "models/./sub", "..", "../escape", "/abs", "a\\b", "a//b"],
)
def test_local_storage_list_objects_rejects_unsafe_prefixes(tmp_path, prefix):
    storage = LocalObjectStorage(tmp_path / "objects")
    storage.put_bytes("models/weights.bin", b"data")

    with pytest.raises(ObjectStorageError):
        storage.list_objects(prefix)


@pytest.mark.parametrize(
    "key",
    ["", ".", "./", "a/.", "a/./b", "..", "../escape", "/abs", "a/b/", "a\\b", "a//b"],
)
def test_local_storage_put_stream_and_delete_reject_invalid_keys(tmp_path, key):
    storage = LocalObjectStorage(tmp_path / "objects")

    with pytest.raises(ObjectStorageError):
        storage.put_stream(key, io.BytesIO(b"payload"), length=7)

    with pytest.raises(ObjectStorageError):
        storage.delete(key)


def test_get_object_storage_concurrent_calls_initialize_once(monkeypatch):
    monkeypatch.setattr(storage_module, "_storage", None)
    sentinel = object()
    init_calls = 0
    count_lock = threading.Lock()
    barrier = threading.Barrier(6)

    def fake_build():
        nonlocal init_calls
        time.sleep(0.05)
        with count_lock:
            init_calls += 1
        return sentinel

    monkeypatch.setattr(storage_module, "build_object_storage", fake_build)

    def call_get():
        barrier.wait(timeout=5)
        return storage_module.get_object_storage()

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(call_get) for _ in range(6)]
        results = [future.result(timeout=10) for future in futures]

    assert init_calls == 1
    assert all(result is sentinel for result in results)


def _s3_error(code: str, message: str = "s3 error") -> S3Error:
    return S3Error(
        response=SimpleNamespace(status=409, data=b""),
        code=code,
        message=message,
        resource="/models",
        request_id="req-1",
        host_id="host-1",
        bucket_name="models",
    )


def test_minio_init_ignores_bucket_already_owned_by_you(monkeypatch):
    class FakeMinio:
        def __init__(self, *_args, **_kwargs):
            self.make_bucket_calls = 0

        def bucket_exists(self, _bucket):
            return False

        def make_bucket(self, _bucket):
            self.make_bucket_calls += 1
            raise _s3_error("BucketAlreadyOwnedByYou")

    monkeypatch.setattr("minio.Minio", FakeMinio)
    storage = MinioObjectStorage(
        endpoint="storage.test",
        access_key="access",
        secret_key="secret",
        bucket="models",
        secure=True,
    )
    assert storage.client.make_bucket_calls == 1


def test_minio_init_wraps_other_make_bucket_errors(monkeypatch):
    class FakeMinio:
        def __init__(self, *_args, **_kwargs):
            pass

        def bucket_exists(self, _bucket):
            return False

        def make_bucket(self, _bucket):
            raise _s3_error("AccessDenied", "denied")

    monkeypatch.setattr("minio.Minio", FakeMinio)
    with pytest.raises(ObjectStorageError, match="AccessDenied"):
        MinioObjectStorage(
            endpoint="storage.test",
            access_key="access",
            secret_key="secret",
            bucket="models",
            secure=True,
        )


@pytest.mark.parametrize("client_mode", ["read_part_data", "read_all", "real_minio"])
@pytest.mark.parametrize(
    ("payload", "declared_length"),
    [
        (b"short", 10),
        (b"longer-than-declared", 6),
        (b"non-empty", 0),
    ],
)
def test_minio_put_stream_rejects_length_mismatch_without_deleting_existing_key(
    monkeypatch, client_mode, payload, declared_length
):
    objects: dict[str, bytes] = {"existing.bin": b"original-data"}
    removed: list[str] = []

    if client_mode == "real_minio":
        real_client = Minio(
            "storage.test",
            access_key="access",
            secret_key="secret",
            secure=True,
        )
        monkeypatch.setattr(real_client, "bucket_exists", lambda _b: True)

        def fake_put(_bucket, key, part_data, _headers):
            objects[key] = part_data
            return SimpleNamespace(bucket_name="models", object_name=key, etag="etag")

        monkeypatch.setattr(real_client, "_put_object", fake_put)
        monkeypatch.setattr(
            real_client, "remove_object", lambda _b, key: removed.append(key)
        )
        storage = MinioObjectStorage.__new__(MinioObjectStorage)
        storage.bucket = "models"
        storage.encryption_mode = "none"
        storage.encryption_key_id = None
        storage.client = real_client
    else:

        class FakeMinio:
            def __init__(self, *_args, **_kwargs):
                pass

            def bucket_exists(self, _bucket):
                return True

            def put_object(self, _bucket, key, stream, *, length, **_kwargs):
                if client_mode == "read_part_data":
                    data = read_part_data(stream, length)
                    if len(data) != length:
                        raise OSError("short stream")
                else:
                    data = stream.read()
                objects[key] = data

            def remove_object(self, _bucket, key):
                removed.append(key)
                objects.pop(key, None)

        monkeypatch.setattr("minio.Minio", FakeMinio)
        storage = MinioObjectStorage(
            endpoint="storage.test",
            access_key="access",
            secret_key="secret",
            bucket="models",
            secure=True,
        )

    with pytest.raises(ObjectStorageError, match="length mismatch"):
        storage.put_stream("existing.bin", io.BytesIO(payload), length=declared_length)

    assert objects["existing.bin"] == b"original-data"
    assert removed == []


def test_minio_put_stream_succeeds_for_exact_length(monkeypatch):
    objects: dict[str, bytes] = {}
    real_client = Minio(
        "storage.test",
        access_key="access",
        secret_key="secret",
        secure=True,
    )
    monkeypatch.setattr(real_client, "bucket_exists", lambda _b: True)
    monkeypatch.setattr(
        real_client,
        "_put_object",
        lambda _b, key, part_data, _headers: objects.__setitem__(key, part_data),
    )
    storage = MinioObjectStorage.__new__(MinioObjectStorage)
    storage.bucket = "models"
    storage.encryption_mode = "none"
    storage.encryption_key_id = None
    storage.client = real_client

    stored = storage.put_stream("exact.bin", io.BytesIO(b"exact!"), length=6)
    assert stored.size_bytes == 6
    assert objects["exact.bin"] == b"exact!"


def test_extract_zip_bounded_leaves_no_partial_files_when_second_member_fails_crc(tmp_path):
    archive_path = tmp_path / "corrupt-second.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("nested/first.txt", b"valid member 1")
        archive.writestr("nested/second.txt", b"member 2 with bad crc")

    data = bytearray(archive_path.read_bytes())
    second_local = data.rfind(b"PK\x03\x04")
    second_central = data.rfind(b"PK\x01\x02")
    data[second_local + 14] ^= 0xFF
    data[second_central + 16] ^= 0xFF
    archive_path.write_bytes(data)

    destination = tmp_path / "extracted"
    with pytest.raises(ArchiveExtractionError):
        extract_zip_bounded(archive_path, destination)

    assert list(destination.rglob("*")) == []


def test_extract_zip_bounded_leaves_no_partial_files_when_second_member_exceeds_size(
    tmp_path, monkeypatch
):
    from al_medlit.core import archive as archive_module

    archive_path = tmp_path / "oversized-second.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("nested/first.txt", b"1234")
        archive.writestr("nested/second.txt", b"A" * 100)

    destination = tmp_path / "extracted"
    limits = ArchiveExtractionLimits(
        max_archive_bytes=4096,
        max_members=10,
        max_member_bytes=10,
        max_total_bytes=200,
        max_path_length=64,
    )
    monkeypatch.setattr(
        archive_module,
        "_validated_archive_members",
        lambda archive, dest, _limits, **_kw: [
            (member, (dest / member.filename).resolve()) for member in archive.infolist()
        ],
    )
    with pytest.raises(ArchiveExtractionError, match="extraction limit"):
        extract_zip_bounded(archive_path, destination, limits=limits)

    assert list(destination.rglob("*")) == []


def test_extract_zip_bounded_preserves_prior_files_when_second_member_fails(tmp_path):
    archive_path = tmp_path / "corrupt-second.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("nested/first.txt", b"valid member 1")
        archive.writestr("nested/second.txt", b"member 2 with bad crc")

    data = bytearray(archive_path.read_bytes())
    second_local = data.rfind(b"PK\x03\x04")
    second_central = data.rfind(b"PK\x01\x02")
    data[second_local + 14] ^= 0xFF
    data[second_central + 16] ^= 0xFF
    archive_path.write_bytes(data)

    destination = tmp_path / "extracted"
    destination.mkdir()
    prior = destination / "prior.txt"
    prior.write_bytes(b"keep-me")

    with pytest.raises(ArchiveExtractionError):
        extract_zip_bounded(archive_path, destination)

    assert [path.relative_to(destination).as_posix() for path in destination.rglob("*")] == [
        "prior.txt"
    ]
    assert prior.read_bytes() == b"keep-me"


def test_validate_zip_inventory_enforces_max_archive_bytes(tmp_path):
    archive_path = tmp_path / "bounded.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("checkpoint/config.json", b"{}")

    archive_size = archive_path.stat().st_size
    with archive_path.open("rb") as source:
        _validate_zip_inventory(
            source,
            ArchiveExtractionLimits(max_archive_bytes=archive_size),
        )
        with pytest.raises(ArchiveExtractionError, match="input limit"):
            _validate_zip_inventory(
                source,
                ArchiveExtractionLimits(max_archive_bytes=archive_size - 1),
            )


@pytest.mark.parametrize(
    "bad_mode",
    [
        stat.S_IFLNK | 0o777,
        stat.S_IFIFO | 0o600,
        stat.S_IFCHR | 0o600,
        stat.S_IFDIR | 0o755,
    ],
)
def test_extract_zip_bounded_rejects_unsafe_mode_bits_for_create_system_19(tmp_path, bad_mode):
    archive_path = tmp_path / "darwin-special.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("safe.txt", b"ok")
        member = zipfile.ZipInfo("special")
        member.create_system = 19
        member.external_attr = bad_mode << 16
        archive.writestr(member, b"target")

    destination = tmp_path / "extracted"
    with pytest.raises(ArchiveExtractionError, match="unsupported file type"):
        extract_zip_bounded(archive_path, destination)

    assert list(destination.rglob("*")) == []


def test_extract_zip_bounded_accepts_regular_entries_for_create_system_19(tmp_path):
    archive_path = tmp_path / "darwin-regular.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        dir_member = zipfile.ZipInfo("nested/")
        dir_member.create_system = 19
        dir_member.external_attr = (stat.S_IFDIR | 0o755) << 16
        archive.writestr(dir_member, b"")

        file_member = zipfile.ZipInfo("nested/weights.json")
        file_member.create_system = 19
        file_member.external_attr = (stat.S_IFREG | 0o644) << 16
        archive.writestr(file_member, b"{}")

    destination = extract_zip_bounded(archive_path, tmp_path / "extracted")
    assert (destination / "nested/weights.json").read_bytes() == b"{}"
