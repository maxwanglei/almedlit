"""Object storage abstraction.

MinIO is the canonical backend (see infra/docker-compose.yml). The local
filesystem backend exists for unit tests and docker-less laptop development.
"""

import hashlib
import io
import os
import tempfile
import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Protocol

from al_medlit.core.config import settings


class ObjectStorageError(RuntimeError):
    pass


class ObjectNotFoundError(ObjectStorageError):
    pass


@dataclass(frozen=True, slots=True)
class StoredObject:
    """Metadata calculated while an object is streamed into storage."""

    key: str
    size_bytes: int
    checksum_sha256: str
    content_type: str


@dataclass(frozen=True, slots=True)
class StorageInventoryObject:
    key: str
    last_modified: datetime


class ObjectStorage(Protocol):
    backend_name: str
    encryption_mode: str
    encryption_key_id: str | None

    def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None: ...

    def get_bytes(self, key: str) -> bytes: ...

    def put_stream(
        self,
        key: str,
        stream: BinaryIO,
        *,
        length: int | None = None,
        content_type: str = "application/octet-stream",
        chunk_size: int = 1024 * 1024,
    ) -> StoredObject: ...

    def iter_bytes(
        self,
        key: str,
        *,
        chunk_size: int = 1024 * 1024,
    ) -> Generator[bytes, None, None]:
        """Open ``key`` before returning, so failures precede the first byte.

        Closing the stream releases whatever the backend holds open for it.
        """
        ...

    def put_file(
        self,
        key: str,
        source: str | Path,
        *,
        content_type: str = "application/octet-stream",
    ) -> StoredObject: ...

    def download_file(self, key: str, destination: str | Path) -> StoredObject: ...

    def delete(self, key: str) -> None: ...

    def list_objects(self, prefix: str) -> Iterator[StorageInventoryObject]: ...


def object_last_modified(storage: ObjectStorage, key: str) -> datetime | None:
    """Return when ``key`` was last written, or None if no such object exists."""

    for item in storage.list_objects(key):
        if item.key == key:
            modified = item.last_modified
            return modified if modified.tzinfo is not None else modified.replace(tzinfo=UTC)
    return None


def _validate_relative_name(
    value: str,
    *,
    allow_empty: bool,
    allow_trailing_slash: bool,
    kind: str,
) -> None:
    """Reject traversal, empty segments, backslashes, or root-targeting names."""
    if not isinstance(value, str) or "\x00" in value or "\\" in value or value.startswith("/"):
        raise ObjectStorageError(f"Invalid object {kind}: {value!r}")
    if not value:
        if allow_empty:
            return
        raise ObjectStorageError(f"Invalid object {kind}: {value!r}")
    if value.endswith("/"):
        if not allow_trailing_slash:
            raise ObjectStorageError(f"Invalid object {kind}: {value!r}")
        trimmed = value[:-1]
        if not trimmed:
            raise ObjectStorageError(f"Invalid object {kind}: {value!r}")
    else:
        trimmed = value
    if any(segment in {"", ".", ".."} for segment in trimmed.split("/")):
        raise ObjectStorageError(f"Invalid object {kind}: {value!r}")


def _validate_object_key(key: str) -> None:
    _validate_relative_name(key, allow_empty=False, allow_trailing_slash=False, kind="key")


class LocalObjectStorage:
    backend_name = "local"
    encryption_mode = "none"
    encryption_key_id = None

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)

    def _path(self, key: str) -> Path:
        _validate_object_key(key)
        self.root.mkdir(parents=True, exist_ok=True)
        root_resolved = self.root.resolve()
        path = (root_resolved / key).resolve()
        if path == root_resolved or not path.is_relative_to(root_resolved):
            raise ObjectStorageError(f"Invalid object key: {key!r}")
        return path

    def list_objects(self, prefix: str) -> Iterator[StorageInventoryObject]:
        _validate_relative_name(
            prefix,
            allow_empty=True,
            allow_trailing_slash=True,
            kind="prefix",
        )
        self.root.mkdir(parents=True, exist_ok=True)
        root_resolved = self.root.resolve()
        if not prefix:
            directory = root_resolved
        else:
            candidate = (root_resolved / prefix).resolve()
            if not candidate.is_relative_to(root_resolved):
                raise ObjectStorageError(f"Invalid object prefix: {prefix!r}")
            directory = candidate if prefix.endswith("/") else candidate.parent
        return self._iter_objects(directory, root_resolved, prefix)

    def _iter_objects(
        self,
        directory: Path,
        root_resolved: Path,
        prefix: str,
    ) -> Iterator[StorageInventoryObject]:
        if not directory.is_dir():
            return
        for path in directory.rglob("*"):
            key = path.relative_to(root_resolved).as_posix()
            if key.startswith(prefix) and path.is_file() and not path.is_symlink():
                yield StorageInventoryObject(
                    key=key,
                    last_modified=datetime.fromtimestamp(path.stat().st_mtime, UTC),
                )

    def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        self.put_stream(
            key,
            io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )

    def get_bytes(self, key: str) -> bytes:
        return b"".join(self.iter_bytes(key))

    def put_stream(
        self,
        key: str,
        stream: BinaryIO,
        *,
        length: int | None = None,
        content_type: str = "application/octet-stream",
        chunk_size: int = 1024 * 1024,
    ) -> StoredObject:
        if chunk_size <= 0:
            raise ObjectStorageError("chunk_size must be positive")
        if length is not None and length < 0:
            raise ObjectStorageError("length must be non-negative")

        path = self._path(key)
        if path.is_dir():
            raise ObjectStorageError(f"Invalid object key: {key!r}")
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
                temporary_path = Path(target.name)
                while True:
                    chunk = stream.read(chunk_size)
                    if not chunk:
                        break
                    if not isinstance(chunk, bytes):
                        raise ObjectStorageError("Object streams must yield bytes")
                    target.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if length is not None and size != length:
                raise ObjectStorageError(
                    f"Stream length mismatch for {key!r}: expected {length}, received {size}"
                )
            os.replace(temporary_path, path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        return StoredObject(
            key=key,
            size_bytes=size,
            checksum_sha256=digest.hexdigest(),
            content_type=content_type,
        )

    def iter_bytes(
        self,
        key: str,
        *,
        chunk_size: int = 1024 * 1024,
    ) -> Generator[bytes, None, None]:
        if chunk_size <= 0:
            raise ObjectStorageError("chunk_size must be positive")
        path = self._path(key)
        if not path.is_file():
            raise ObjectNotFoundError(f"Object not found: {key!r}")
        return self._iter_file_bytes(path, chunk_size)

    @staticmethod
    def _iter_file_bytes(path: Path, chunk_size: int) -> Generator[bytes, None, None]:
        with path.open("rb") as source:
            while chunk := source.read(chunk_size):
                yield chunk

    def put_file(
        self,
        key: str,
        source: str | Path,
        *,
        content_type: str = "application/octet-stream",
    ) -> StoredObject:
        source_path = Path(source)
        with source_path.open("rb") as stream:
            return self.put_stream(
                key,
                stream,
                length=source_path.stat().st_size,
                content_type=content_type,
            )

    def download_file(self, key: str, destination: str | Path) -> StoredObject:
        destination_path = Path(destination)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination_path.parent,
                delete=False,
            ) as target:
                temporary_path = Path(target.name)
                for chunk in self.iter_bytes(key):
                    target.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            os.replace(temporary_path, destination_path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return StoredObject(
            key=key,
            size_bytes=size,
            checksum_sha256=digest.hexdigest(),
            content_type="application/octet-stream",
        )

    def delete(self, key: str) -> None:
        path = self._path(key)
        if path.is_dir():
            raise ObjectStorageError(f"Invalid object key: {key!r}")
        path.unlink(missing_ok=True)


class MinioObjectStorage:
    backend_name = "minio"

    def __init__(
        self,
        *,
        endpoint: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        secure: bool,
        ca_cert_path: str | Path | None = None,
        encryption_mode: str = "none",
        kms_key_id: str | None = None,
    ) -> None:
        from minio import Minio

        if not secure:
            raise ObjectStorageError(
                "MinIO connections must use TLS; insecure HTTP transport is not supported"
            )
        normalized_ca_path = str(ca_cert_path or "").strip()
        http_client = None
        if normalized_ca_path:
            ca_path = Path(normalized_ca_path)
            if not ca_path.is_file():
                raise ObjectStorageError(f"MinIO CA certificate not found: {ca_path}")
            import urllib3

            # Passing a custom client bypasses MinIO's own pool construction.
            # Preserve its finite timeouts and retries when overriding the CA.
            http_client = urllib3.PoolManager(
                timeout=urllib3.Timeout(connect=300, read=300),
                maxsize=10,
                cert_reqs="CERT_REQUIRED",
                ca_certs=str(ca_path),
                retries=urllib3.Retry(
                    total=5,
                    backoff_factor=0.2,
                    status_forcelist=[500, 502, 503, 504],
                ),
            )

        normalized_mode = encryption_mode.strip().lower()
        if normalized_mode not in {"none", "sse-s3", "sse-kms"}:
            raise ObjectStorageError(
                f"Unsupported MinIO encryption mode: {encryption_mode!r}"
            )
        normalized_key_id = (kms_key_id or "").strip() or None
        if normalized_mode == "sse-kms" and normalized_key_id is None:
            raise ObjectStorageError("MinIO SSE-KMS requires a KMS key identifier")
        if normalized_mode != "sse-kms" and normalized_key_id is not None:
            raise ObjectStorageError(
                "A MinIO KMS key identifier is valid only with SSE-KMS"
            )
        self.bucket = bucket
        self.encryption_mode = normalized_mode
        self.encryption_key_id = normalized_key_id
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            http_client=http_client,
        )
        from minio.error import S3Error

        with _minio_errors():
            if not self.client.bucket_exists(bucket):
                try:
                    self.client.make_bucket(bucket)
                except S3Error as exc:
                    if exc.code != "BucketAlreadyOwnedByYou":
                        raise

    def _server_side_encryption(self):
        if self.encryption_mode == "none":
            return None
        if self.encryption_mode == "sse-s3":
            from minio.sse import SseS3

            return SseS3()
        from minio.sse import SseKMS

        return SseKMS(self.encryption_key_id, {})

    def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> None:
        self.put_stream(
            key,
            io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )

    def get_bytes(self, key: str) -> bytes:
        return b"".join(self.iter_bytes(key))

    def put_stream(
        self,
        key: str,
        stream: BinaryIO,
        *,
        length: int | None = None,
        content_type: str = "application/octet-stream",
        chunk_size: int = 1024 * 1024,
    ) -> StoredObject:
        _validate_object_key(key)
        if chunk_size <= 0:
            raise ObjectStorageError("chunk_size must be positive")
        if length is not None and length < 0:
            raise ObjectStorageError("length must be non-negative")

        if length == 0:
            extra = stream.read(1)
            if not isinstance(extra, bytes):
                raise ObjectStorageError("Object streams must yield bytes")
            if extra:
                raise ObjectStorageError(
                    f"Stream length mismatch for {key!r}: expected 0, received more than 0"
                )

        hashing_stream = _HashingReader(stream, expected_length=length, key=key)
        kwargs: dict = {}
        object_length = -1 if length is None else length
        if length is None:
            kwargs["part_size"] = max(10 * 1024 * 1024, chunk_size)
        server_side_encryption = self._server_side_encryption()
        if server_side_encryption is not None:
            kwargs["sse"] = server_side_encryption
        with _minio_errors():
            self.client.put_object(
                self.bucket,
                key,
                hashing_stream,
                length=object_length,
                content_type=content_type,
                **kwargs,
            )
        if length is not None and hashing_stream.size_bytes != length:
            raise ObjectStorageError(
                f"Stream length mismatch for {key!r}: expected {length}, "
                f"received {hashing_stream.size_bytes}"
            )
        return StoredObject(
            key=key,
            size_bytes=hashing_stream.size_bytes,
            checksum_sha256=hashing_stream.checksum_sha256,
            content_type=content_type,
        )

    def iter_bytes(
        self,
        key: str,
        *,
        chunk_size: int = 1024 * 1024,
    ) -> Generator[bytes, None, None]:
        from minio.error import MinioException, S3Error
        from urllib3.exceptions import HTTPError

        _validate_object_key(key)
        if chunk_size <= 0:
            raise ObjectStorageError("chunk_size must be positive")
        try:
            response = self.client.get_object(self.bucket, key)
        except (MinioException, HTTPError, ValueError) as exc:
            if isinstance(exc, S3Error) and exc.code == "NoSuchKey":
                raise ObjectNotFoundError(f"Object not found: {key!r}") from exc
            raise ObjectStorageError(str(exc)) from exc
        stream = self._iter_response_bytes(response, chunk_size)
        # Closing a generator that never started skips its ``finally``. Advance
        # past the first yield so close() always releases the connection.
        next(stream)
        return stream

    @staticmethod
    def _iter_response_bytes(response, chunk_size: int) -> Generator[bytes, None, None]:
        try:
            yield b""
            with _minio_errors():
                while chunk := response.read(chunk_size):
                    yield chunk
        finally:
            response.close()
            response.release_conn()

    def put_file(
        self,
        key: str,
        source: str | Path,
        *,
        content_type: str = "application/octet-stream",
    ) -> StoredObject:
        source_path = Path(source)
        with source_path.open("rb") as stream:
            return self.put_stream(
                key,
                stream,
                length=source_path.stat().st_size,
                content_type=content_type,
            )

    def download_file(self, key: str, destination: str | Path) -> StoredObject:
        destination_path = Path(destination)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        size = 0
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination_path.parent,
                delete=False,
            ) as target:
                temporary_path = Path(target.name)
                for chunk in self.iter_bytes(key):
                    target.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            os.replace(temporary_path, destination_path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return StoredObject(
            key=key,
            size_bytes=size,
            checksum_sha256=digest.hexdigest(),
            content_type="application/octet-stream",
        )

    def delete(self, key: str) -> None:
        _validate_object_key(key)
        with _minio_errors():
            self.client.remove_object(self.bucket, key)

    def list_objects(self, prefix: str) -> Iterator[StorageInventoryObject]:
        with _minio_errors():
            for item in self.client.list_objects(self.bucket, prefix=prefix, recursive=True):
                if item.last_modified is not None:
                    yield StorageInventoryObject(item.object_name, item.last_modified)


@contextmanager
def _minio_errors():
    from minio.error import MinioException
    from urllib3.exceptions import HTTPError

    try:
        yield
    except (MinioException, HTTPError) as exc:
        raise ObjectStorageError(str(exc)) from exc


class _HashingReader:
    """File-like adapter used to checksum a MinIO upload without buffering it."""

    def __init__(
        self,
        source: BinaryIO,
        *,
        expected_length: int | None = None,
        key: str = "",
    ) -> None:
        self.source = source
        self._expected_length = expected_length
        self._key = key
        self._digest = hashlib.sha256()
        self.size_bytes = 0

    def _raise_length_mismatch(self, detail: str) -> None:
        raise ObjectStorageError(
            f"Stream length mismatch for {self._key!r}: "
            f"expected {self._expected_length}, {detail}"
        )

    def _read_chunk(self, size: int) -> bytes:
        chunk = self.source.read(size)
        if not isinstance(chunk, bytes):
            raise ObjectStorageError("Object streams must yield bytes")
        return chunk

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if self._expected_length is None:
            chunk = self._read_chunk(size)
            if chunk:
                self._digest.update(chunk)
                self.size_bytes += len(chunk)
            return chunk

        remaining = self._expected_length - self.size_bytes
        if remaining <= 0:
            extra = self._read_chunk(1)
            if extra:
                self._raise_length_mismatch(f"received more than {self._expected_length}")
            return b""

        if size < 0:
            chunks: list[bytes] = []
            while True:
                step = min(1024 * 1024, (self._expected_length - self.size_bytes) + 1)
                chunk = self._read_chunk(step)
                if not chunk:
                    break
                self._digest.update(chunk)
                self.size_bytes += len(chunk)
                if self.size_bytes > self._expected_length:
                    self._raise_length_mismatch(f"received more than {self._expected_length}")
                chunks.append(chunk)
            if self.size_bytes != self._expected_length:
                self._raise_length_mismatch(f"received {self.size_bytes}")
            return b"".join(chunks)

        chunk = self._read_chunk(min(size, remaining + 1))
        if not chunk:
            if self.size_bytes < self._expected_length:
                self._raise_length_mismatch(f"received {self.size_bytes}")
            return b""
        self._digest.update(chunk)
        self.size_bytes += len(chunk)
        if self.size_bytes > self._expected_length:
            self._raise_length_mismatch(f"received more than {self._expected_length}")
        if self.size_bytes == self._expected_length:
            extra = self._read_chunk(1)
            if extra:
                self._raise_length_mismatch(f"received more than {self._expected_length}")
        return chunk

    @property
    def checksum_sha256(self) -> str:
        return self._digest.hexdigest()


def build_object_storage() -> ObjectStorage:
    if settings.storage_backend == "local":
        return LocalObjectStorage(settings.storage_local_dir)
    if settings.storage_backend == "minio":
        return MinioObjectStorage(
            endpoint=settings.storage_endpoint,
            access_key=settings.storage_access_key,
            secret_key=settings.storage_secret_key,
            bucket=settings.storage_bucket,
            secure=settings.storage_secure,
            ca_cert_path=settings.storage_ca_cert_path,
            encryption_mode=settings.storage_encryption_mode,
            kms_key_id=settings.storage_kms_key_id,
        )
    raise ObjectStorageError(f"Unknown storage backend: {settings.storage_backend!r}")


_storage: ObjectStorage | None = None
_storage_lock = threading.Lock()


def get_object_storage() -> ObjectStorage:
    """FastAPI dependency. Lazily built so importing the app never dials MinIO."""
    global _storage
    if _storage is None:
        with _storage_lock:
            if _storage is None:
                _storage = build_object_storage()
    return _storage
