from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING
from typing import NoReturn
from zipfile import ZipFile
from zipfile import ZipInfo

from django.utils import timezone

if TYPE_CHECKING:
    from collections.abc import Callable

    from documents.models import Document

#: Name of the verification manifest stored at the root of the archive.
MANIFEST_FILENAME = "manifest-sha256.json"

#: Read block size used while streaming a file into the archive.
READ_CHUNK_SIZE = 1024 * 1024


class BulkArchiveError(Exception):
    """Base class for failures while assembling a bulk download archive."""


class BulkDownloadPermissionError(BulkArchiveError):
    """
    Raised when a document that passed the initial permission check is no
    longer visible to the requesting user while the archive is being written.
    """


class BulkDownloadReadError(BulkArchiveError):
    """
    Raised when a file that belongs to the archive is missing or cannot be
    read completely. A partially written entry must never be delivered, so
    the whole archive is treated as failed.
    """


class BulkArchiveStrategy:
    def __init__(
        self,
        zipf: ZipFile,
        *,
        follow_formatting: bool = False,
        with_verification: bool = False,
        has_permission: Callable[[int], bool] | None = None,
    ) -> None:
        self.zipf: ZipFile = zipf
        self.with_verification = with_verification
        # Live permission callback supplied by the view. When verification is
        # enabled, every entry is re-checked while writing so a permission
        # revoked concurrently aborts the archive.
        self.has_permission = has_permission
        if follow_formatting:
            self.make_unique_filename: Callable[..., Path | str] = (
                self._formatted_filepath
            )
        else:
            self.make_unique_filename = self._filename_only

        # Entries actually written to the archive, in write order. Only
        # populated when verification is enabled.
        self.manifest_entries: list[dict[str, object]] = []
        # Names reserved up front so a document filename can never collide
        # with the manifest entry.
        self.reserved_names: set[str] = (
            {MANIFEST_FILENAME} if with_verification else set()
        )

    def _filename_only(
        self,
        doc: Document,
        *,
        archive: bool = False,
        folder: str = "",
    ) -> str:
        """
        Constructs a unique name for the given document to be used inside the
        zip file.

        The filename might not be unique enough, so a counter is appended if needed
        """
        counter = 0
        while True:
            filename: str = folder + doc.get_public_filename(
                archive=archive,
                counter=counter,
            )
            if filename in self.zipf.namelist() or filename in self.reserved_names:
                counter += 1
            else:
                return filename

    def _formatted_filepath(
        self,
        doc: Document,
        *,
        archive: bool = False,
        folder: str = "",
    ) -> Path:
        """
        Constructs a full file path for the given document to be used inside
        the zipfile.

        The path is already unique, as handled when a document is consumed or updated
        """
        if archive and doc.has_archive_version:
            if TYPE_CHECKING:
                assert doc.archive_filename is not None
            in_archive_path: Path = Path(folder) / doc.archive_filename
        else:
            if TYPE_CHECKING:
                assert doc.filename is not None
            in_archive_path = Path(folder) / doc.filename

        # A stored filename must never shadow the verification manifest.
        counter = 1
        while in_archive_path.as_posix() in self.reserved_names:
            in_archive_path = in_archive_path.with_name(
                f"{in_archive_path.stem}_{counter:02}{in_archive_path.suffix}",
            )
            counter += 1

        return in_archive_path

    def _write_entry(self, doc: Document, source_path: Path, arcname: str) -> None:
        """
        Stream ``source_path`` into the archive as ``arcname``.

        When verification is enabled, the requesting user's permission is
        re-checked against the pre-computed permission snapshot, the bytes
        actually written are counted and SHA-256 hashed, and any missing file
        or read failure aborts the whole archive instead of shipping a
        truncated or absent entry.
        """
        if not self.with_verification:
            # Legacy behavior, byte-for-byte as before.
            self.zipf.write(source_path, arcname)
            return

        if self.has_permission is not None and not self.has_permission(doc.pk):
            raise BulkDownloadPermissionError(
                f"Document {doc.pk} is no longer visible to the requesting user",
            )

        hasher = hashlib.sha256()
        size = 0
        # ZipFile.open() only inherits the archive-level compression when a
        # name string is passed; a pre-built ZipInfo keeps ZIP_STORED unless
        # the compression is copied explicitly.
        zinfo = ZipInfo(arcname)
        zinfo.compress_type = self.zipf.compression
        try:
            with (
                source_path.open("rb") as src,
                self.zipf.open(
                    zinfo,
                    mode="w",
                ) as dest,
            ):
                while chunk := src.read(READ_CHUNK_SIZE):
                    hasher.update(chunk)
                    size += len(chunk)
                    dest.write(chunk)
        except OSError as exc:
            raise BulkDownloadReadError(
                f"Could not read file {source_path} for document {doc.pk}: {exc}",
            ) from exc

        self.manifest_entries.append(
            {
                "document_id": doc.pk,
                "archive_path": arcname,
                "size_bytes": size,
                "sha256": hasher.hexdigest(),
            },
        )

    def write_manifest(self) -> None:
        """
        Write the verification manifest. Only files that were actually written
        successfully are listed, and the manifest itself is intentionally not
        listed.
        """
        if not self.with_verification:
            return

        if MANIFEST_FILENAME in self.zipf.namelist():
            # Defensive: with follow_formatting the entry name comes from the
            # stored filename. Fail explicitly rather than write a second zip
            # entry under the same name and corrupt the manifest contract.
            raise BulkArchiveError(
                f"An archive entry already uses the reserved name {MANIFEST_FILENAME}",
            )

        manifest = {
            "format": "paperless-ngx-bulk-download-manifest",
            "version": 1,
            "created": timezone.now().isoformat(),
            "hash_algorithm": "sha256",
            "files": self.manifest_entries,
        }
        self.zipf.writestr(
            MANIFEST_FILENAME,
            json.dumps(manifest, indent=2, ensure_ascii=False),
        )

    def add_document(self, doc: Document) -> NoReturn:
        raise NotImplementedError  # pragma: no cover


class OriginalsOnlyStrategy(BulkArchiveStrategy):
    def add_document(self, doc: Document) -> None:
        self._write_entry(
            doc,
            doc.source_path,
            str(self.make_unique_filename(doc)),
        )


class ArchiveOnlyStrategy(BulkArchiveStrategy):
    def add_document(self, doc: Document) -> None:
        if doc.has_archive_version:
            if TYPE_CHECKING:
                assert doc.archive_path is not None
            self._write_entry(
                doc,
                doc.archive_path,
                str(self.make_unique_filename(doc, archive=True)),
            )
        else:
            self._write_entry(
                doc,
                doc.source_path,
                str(self.make_unique_filename(doc)),
            )


class OriginalAndArchiveStrategy(BulkArchiveStrategy):
    def add_document(self, doc: Document) -> None:
        if doc.has_archive_version:
            if TYPE_CHECKING:
                assert doc.archive_path is not None
            self._write_entry(
                doc,
                doc.archive_path,
                str(
                    self.make_unique_filename(doc, archive=True, folder="archive/"),
                ),
            )

        self._write_entry(
            doc,
            doc.source_path,
            str(self.make_unique_filename(doc, folder="originals/")),
        )
