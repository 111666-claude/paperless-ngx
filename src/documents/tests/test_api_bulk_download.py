import datetime
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from unittest import mock

from django.test import override_settings
from django.utils import timezone
from guardian.shortcuts import remove_perm
from rest_framework import status
from rest_framework.test import APITestCase

from documents.models import Correspondent
from documents.models import Document
from documents.models import DocumentType
from documents.tests.utils import SampleDirMixin
from paperless_testing.dirs import DirectoriesMixin
from paperless_testing.factories import UserFactory
from paperless_testing.http import read_streaming_response
from paperless_testing.permissions import grant_global
from paperless_testing.permissions import grant_object


class TestBulkDownload(DirectoriesMixin, SampleDirMixin, APITestCase):
    ENDPOINT = "/api/documents/bulk_download/"

    def setUp(self) -> None:
        super().setUp()

        self.user = UserFactory(username="temp_admin", superuser=True)
        self.client.force_authenticate(user=self.user)

        self.doc1 = Document.objects.create(title="unrelated", checksum="A")
        self.doc2 = Document.objects.create(
            title="document A",
            filename="docA.pdf",
            mime_type="application/pdf",
            checksum="B",
            created=timezone.make_aware(datetime.datetime(2021, 1, 1)),
        )
        self.doc2b = Document.objects.create(
            title="document A",
            filename="docA2.pdf",
            mime_type="application/pdf",
            checksum="D",
            created=timezone.make_aware(datetime.datetime(2021, 1, 1)),
        )
        self.doc3 = Document.objects.create(
            title="document B",
            filename="docB.jpg",
            mime_type="image/jpeg",
            checksum="C",
            created=timezone.make_aware(datetime.datetime(2020, 3, 21)),
            archive_filename="docB.pdf",
            archive_checksum="D",
        )

        shutil.copy(self.SIMPLE_PDF, self.doc2.source_path)
        shutil.copy(self.SAMPLE_DIR / "simple.png", self.doc2b.source_path)
        shutil.copy(self.SAMPLE_DIR / "simple.jpg", self.doc3.source_path)
        shutil.copy(self.SAMPLE_DIR / "test_with_bom.pdf", self.doc3.archive_path)

    def test_download_originals(self) -> None:
        response = self.client.post(
            self.ENDPOINT,
            json.dumps(
                {"documents": [self.doc2.id, self.doc3.id], "content": "originals"},
            ),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response["Content-Type"], "application/zip")

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            self.assertEqual(len(zipf.filelist), 2)
            self.assertIn("2021-01-01 document A.pdf", zipf.namelist())
            self.assertIn("2020-03-21 document B.jpg", zipf.namelist())

            with self.doc2.source_file as f:
                self.assertEqual(f.read(), zipf.read("2021-01-01 document A.pdf"))

            with self.doc3.source_file as f:
                self.assertEqual(f.read(), zipf.read("2020-03-21 document B.jpg"))

    def test_download_default(self) -> None:
        response = self.client.post(
            self.ENDPOINT,
            json.dumps({"documents": [self.doc2.id, self.doc3.id]}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response["Content-Type"], "application/zip")

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            self.assertEqual(len(zipf.filelist), 2)
            self.assertIn("2021-01-01 document A.pdf", zipf.namelist())
            self.assertIn("2020-03-21 document B.pdf", zipf.namelist())

            with self.doc2.source_file as f:
                self.assertEqual(f.read(), zipf.read("2021-01-01 document A.pdf"))

            with self.doc3.archive_file as f:
                self.assertEqual(f.read(), zipf.read("2020-03-21 document B.pdf"))

    def test_download_both(self) -> None:
        response = self.client.post(
            self.ENDPOINT,
            json.dumps({"documents": [self.doc2.id, self.doc3.id], "content": "both"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response["Content-Type"], "application/zip")

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            self.assertEqual(len(zipf.filelist), 3)
            self.assertIn("originals/2021-01-01 document A.pdf", zipf.namelist())
            self.assertIn("archive/2020-03-21 document B.pdf", zipf.namelist())
            self.assertIn("originals/2020-03-21 document B.jpg", zipf.namelist())

            with self.doc2.source_file as f:
                self.assertEqual(
                    f.read(),
                    zipf.read("originals/2021-01-01 document A.pdf"),
                )

            with self.doc3.archive_file as f:
                self.assertEqual(
                    f.read(),
                    zipf.read("archive/2020-03-21 document B.pdf"),
                )

            with self.doc3.source_file as f:
                self.assertEqual(
                    f.read(),
                    zipf.read("originals/2020-03-21 document B.jpg"),
                )

    def test_filename_clashes(self) -> None:
        response = self.client.post(
            self.ENDPOINT,
            json.dumps({"documents": [self.doc2.id, self.doc2b.id]}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response["Content-Type"], "application/zip")

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            self.assertEqual(len(zipf.filelist), 2)

            self.assertIn("2021-01-01 document A.pdf", zipf.namelist())
            self.assertIn("2021-01-01 document A_01.pdf", zipf.namelist())

            with self.doc2.source_file as f:
                self.assertEqual(f.read(), zipf.read("2021-01-01 document A.pdf"))

            with self.doc2b.source_file as f:
                self.assertEqual(f.read(), zipf.read("2021-01-01 document A_01.pdf"))

    def test_compression(self) -> None:
        response = self.client.post(
            self.ENDPOINT,
            json.dumps(
                {"documents": [self.doc2.id, self.doc2b.id], "compression": "lzma"},
            ),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response["Content-Type"], "application/zip")

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            self.assertEqual(zipf.infolist()[0].compress_type, zipfile.ZIP_LZMA)

            with self.doc2.source_file as f:
                self.assertEqual(f.read(), zipf.read("2021-01-01 document A.pdf"))

    @override_settings(FILENAME_FORMAT="{correspondent}/{title}")
    def test_formatted_download_originals(self) -> None:
        """
        GIVEN:
            - Defined file naming format
        WHEN:
            - Bulk download request for original documents
            - Bulk download request requests to follow format
        THEN:
            - Files in resulting zipfile are formatted
        """

        c = Correspondent.objects.create(name="test")
        c2 = Correspondent.objects.create(name="a space name")

        self.doc2.correspondent = c
        self.doc2.title = "This is Doc 2"
        self.doc2.save()

        self.doc3.correspondent = c2
        self.doc3.title = "Title 2 - Doc 3"
        self.doc3.save()

        response = self.client.post(
            self.ENDPOINT,
            json.dumps(
                {
                    "documents": [self.doc2.id, self.doc3.id],
                    "content": "originals",
                    "follow_formatting": True,
                },
            ),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response["Content-Type"], "application/zip")

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            self.assertEqual(len(zipf.filelist), 2)
            self.assertIn("a space name/Title 2 - Doc 3.jpg", zipf.namelist())
            self.assertIn("test/This is Doc 2.pdf", zipf.namelist())

            with self.doc2.source_file as f:
                self.assertEqual(f.read(), zipf.read("test/This is Doc 2.pdf"))

            with self.doc3.source_file as f:
                self.assertEqual(
                    f.read(),
                    zipf.read("a space name/Title 2 - Doc 3.jpg"),
                )

    @override_settings(FILENAME_FORMAT="somewhere/{title}")
    def test_formatted_download_archive(self) -> None:
        """
        GIVEN:
            - Defined file naming format
        WHEN:
            - Bulk download request for archive documents
            - Bulk download request requests to follow format
        THEN:
            - Files in resulting zipfile are formatted
        """

        self.doc2.title = "This is Doc 2"
        self.doc2.save()

        self.doc3.title = "Title 2 - Doc 3"
        self.doc3.save()

        response = self.client.post(
            self.ENDPOINT,
            json.dumps(
                {
                    "documents": [self.doc2.id, self.doc3.id],
                    "follow_formatting": True,
                },
            ),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response["Content-Type"], "application/zip")

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            self.assertEqual(len(zipf.filelist), 2)
            self.assertIn("somewhere/This is Doc 2.pdf", zipf.namelist())
            self.assertIn("somewhere/Title 2 - Doc 3.pdf", zipf.namelist())

            with self.doc2.source_file as f:
                self.assertEqual(f.read(), zipf.read("somewhere/This is Doc 2.pdf"))

            with self.doc3.archive_file as f:
                self.assertEqual(f.read(), zipf.read("somewhere/Title 2 - Doc 3.pdf"))

    @override_settings(FILENAME_FORMAT="{document_type}/{title}")
    def test_formatted_download_both(self) -> None:
        """
        GIVEN:
            - Defined file naming format
        WHEN:
            - Bulk download request for original documents and archive documents
            - Bulk download request requests to follow format
        THEN:
            - Files defined in resulting zipfile are formatted
        """

        dc1 = DocumentType.objects.create(name="bill")
        dc2 = DocumentType.objects.create(name="statement")

        self.doc2.document_type = dc1
        self.doc2.title = "This is Doc 2"
        self.doc2.save()

        self.doc3.document_type = dc2
        self.doc3.title = "Title 2 - Doc 3"
        self.doc3.save()

        response = self.client.post(
            self.ENDPOINT,
            json.dumps(
                {
                    "documents": [self.doc2.id, self.doc3.id],
                    "content": "both",
                    "follow_formatting": True,
                },
            ),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response["Content-Type"], "application/zip")

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            self.assertEqual(len(zipf.filelist), 3)
            self.assertIn("originals/bill/This is Doc 2.pdf", zipf.namelist())
            self.assertIn("archive/statement/Title 2 - Doc 3.pdf", zipf.namelist())
            self.assertIn("originals/statement/Title 2 - Doc 3.jpg", zipf.namelist())

            with self.doc2.source_file as f:
                self.assertEqual(
                    f.read(),
                    zipf.read("originals/bill/This is Doc 2.pdf"),
                )

            with self.doc3.archive_file as f:
                self.assertEqual(
                    f.read(),
                    zipf.read("archive/statement/Title 2 - Doc 3.pdf"),
                )

            with self.doc3.source_file as f:
                self.assertEqual(
                    f.read(),
                    zipf.read("originals/statement/Title 2 - Doc 3.jpg"),
                )

    def test_download_insufficient_permissions(self) -> None:
        user = UserFactory(username="temp_user")
        grant_global(user, "view_document")
        self.client.force_authenticate(user=user)

        self.doc2.owner = self.user
        self.doc2.save()

        response = self.client.post(
            self.ENDPOINT,
            json.dumps({"documents": [self.doc2.id, self.doc3.id]}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(response.content, b"Insufficient permissions")

    def test_bad_search_query_returns_400(self) -> None:
        """
        GIVEN:
            - Bulk download request selects documents via a saved-search
              query filter
        WHEN:
            - The query contains a malformed field value (an invalid date)
        THEN:
            - The response is a 400 naming the bad value, exactly like the
              search list endpoint, never a 500
        """
        response = self.client.post(
            self.ENDPOINT,
            json.dumps(
                {
                    "all": True,
                    "filters": {"query": "added:notadate"},
                    "content": "originals",
                },
            ),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn(b"notadate", response.content)


class TestBulkDownloadVerification(DirectoriesMixin, SampleDirMixin, APITestCase):
    ENDPOINT = "/api/documents/bulk_download/"
    MANIFEST_NAME = "manifest-sha256.json"

    def setUp(self) -> None:
        super().setUp()

        self.user = UserFactory(username="temp_admin", superuser=True)
        self.client.force_authenticate(user=self.user)

        self.doc1 = Document.objects.create(
            title="document A",
            filename="docA.pdf",
            mime_type="application/pdf",
            checksum="B",
            created=timezone.make_aware(datetime.datetime(2021, 1, 1)),
        )
        # Same display name as doc1: the second entry must get a _01 suffix.
        self.doc1b = Document.objects.create(
            title="document A",
            filename="docA2.pdf",
            mime_type="application/pdf",
            checksum="D",
            created=timezone.make_aware(datetime.datetime(2021, 1, 1)),
        )
        self.doc2 = Document.objects.create(
            title="document B",
            filename="docB.jpg",
            mime_type="image/jpeg",
            checksum="C",
            created=timezone.make_aware(datetime.datetime(2020, 3, 21)),
            archive_filename="docB.pdf",
            archive_checksum="D",
        )

        shutil.copy(self.SIMPLE_PDF, self.doc1.source_path)
        shutil.copy(self.SAMPLE_DIR / "simple.png", self.doc1b.source_path)
        shutil.copy(self.SAMPLE_DIR / "simple.jpg", self.doc2.source_path)
        shutil.copy(self.SAMPLE_DIR / "test_with_bom.pdf", self.doc2.archive_path)

    def _post_verified(self, payload_extra: dict | None = None):
        payload = {
            "documents": [self.doc1.id, self.doc1b.id, self.doc2.id],
            "verify": True,
        }
        if payload_extra is not None:
            payload.update(payload_extra)
        return self.client.post(
            self.ENDPOINT,
            json.dumps(payload),
            content_type="application/json",
        )

    def test_manifest_lists_every_written_entry_with_size_and_sha256(self) -> None:
        """
        GIVEN:
            - A verified bulk download request
        WHEN:
            - All files can be read
        THEN:
            - The archive contains one entry per written file plus a manifest
            - The manifest records document id, archive path, byte size and
              SHA-256 for each file, and the digests match the stored files
        """
        response = self._post_verified()

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        data = read_streaming_response(response)

        with zipfile.ZipFile(io.BytesIO(data)) as zipf:
            names = zipf.namelist()
            self.assertIn(self.MANIFEST_NAME, names)
            # 3 originals/doc2 archive fallback + 1 manifest
            self.assertEqual(len(names), 4)

            manifest = json.loads(zipf.read(self.MANIFEST_NAME))
            self.assertEqual(
                manifest["format"],
                "paperless-ngx-bulk-download-manifest",
            )
            self.assertEqual(manifest["version"], 1)
            self.assertEqual(manifest["hash_algorithm"], "sha256")

            files = manifest["files"]
            self.assertEqual(len(files), 3)
            self.assertEqual(
                {entry["archive_path"] for entry in files},
                set(names) - {self.MANIFEST_NAME},
            )

            by_id = {entry["document_id"]: entry for entry in files}
            for document in (self.doc1, self.doc1b, self.doc2):
                entry = by_id[document.pk]
                # Default content is "archive": doc2 is served from its
                # archive version, the others from their originals.
                stored_path = (
                    document.archive_path
                    if document.has_archive_version
                    else document.source_path
                )
                stored = stored_path.read_bytes()
                self.assertEqual(entry["size_bytes"], len(stored))
                self.assertEqual(
                    entry["sha256"],
                    hashlib.sha256(stored).hexdigest(),
                )
                # The digest must describe the bytes actually in the zip,
                # not merely the on-disk file.
                self.assertEqual(
                    hashlib.sha256(zipf.read(entry["archive_path"])).hexdigest(),
                    entry["sha256"],
                )

            # Manifest only lists actually written files, never itself
            self.assertNotIn(
                self.MANIFEST_NAME,
                [entry["archive_path"] for entry in files],
            )

    def test_manifest_detects_a_substituted_or_corrupted_entry(self) -> None:
        """
        GIVEN:
            - A verified archive whose entry bytes are tampered with after
              download (the auditor's "file swapped in transit" scenario)
        THEN:
            - Re-hashing the stored entry no longer matches the manifest, so
              the substitution is detectable offline
        """
        response = self._post_verified({"content": "originals"})
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        data = bytearray(read_streaming_response(response))

        with zipfile.ZipFile(io.BytesIO(data)) as zipf:
            manifest = json.loads(zipf.read(self.MANIFEST_NAME))
            target = next(
                entry
                for entry in manifest["files"]
                if entry["document_id"] == self.doc1.pk
            )
            original_bytes = zipf.read(target["archive_path"])
            original_digest = target["sha256"]

        # Rebuild the archive with one entry replaced, keeping the manifest
        # from the original archive, exactly as a mid-storage swap would look.
        tampered_buffer = io.BytesIO()
        with (
            zipfile.ZipFile(io.BytesIO(bytes(data))) as source_zip,
            zipfile.ZipFile(tampered_buffer, "w", zipfile.ZIP_STORED) as out_zip,
        ):
            for info in source_zip.infolist():
                payload = source_zip.read(info.filename)
                if info.filename == target["archive_path"]:
                    payload = b"not the document the auditor expected"
                out_zip.writestr(info, payload)

        with zipfile.ZipFile(io.BytesIO(tampered_buffer.getvalue())) as zipf:
            tampered = json.loads(zipf.read(self.MANIFEST_NAME))
            tampered_entry = next(
                entry
                for entry in tampered["files"]
                if entry["document_id"] == self.doc1.pk
            )
            swapped_bytes = zipf.read(tampered_entry["archive_path"])

        self.assertNotEqual(swapped_bytes, original_bytes)
        self.assertEqual(tampered_entry["sha256"], original_digest)
        self.assertNotEqual(
            hashlib.sha256(swapped_bytes).hexdigest(),
            tampered_entry["sha256"],
        )

    def test_manifest_entries_cover_both_content_folders(self) -> None:
        response = self._post_verified({"content": "both"})
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            manifest = json.loads(zipf.read(self.MANIFEST_NAME))
            paths = {entry["archive_path"] for entry in manifest["files"]}
            # doc2 has an archive version -> 4 file entries total
            self.assertEqual(len(manifest["files"]), 4)
            self.assertIn("originals/2021-01-01 document A.pdf", paths)
            self.assertIn("originals/2021-01-01 document A_01.pdf", paths)
            self.assertIn("originals/2020-03-21 document B.jpg", paths)
            self.assertIn("archive/2020-03-21 document B.pdf", paths)

            for entry in manifest["files"]:
                with self.assertRaises(KeyError):
                    # No server-side filesystem path leaks into the manifest
                    entry["source_path"]

    def test_same_named_files_get_distinct_manifest_entries(self) -> None:
        """
        GIVEN:
            - Two documents producing the same public filename
        WHEN:
            - A verified archive is built
        THEN:
            - The colliding entry is renamed with a counter and both files,
              with their own hashes, are listed separately in the manifest
        """
        response = self._post_verified({"content": "originals"})
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            manifest = json.loads(zipf.read(self.MANIFEST_NAME))
            by_id = {entry["document_id"]: entry for entry in manifest["files"]}

            first = by_id[self.doc1.pk]
            second = by_id[self.doc1b.pk]
            self.assertEqual(first["archive_path"], "2021-01-01 document A.pdf")
            self.assertEqual(
                second["archive_path"],
                "2021-01-01 document A_01.pdf",
            )
            self.assertNotEqual(first["sha256"], second["sha256"])
            self.assertEqual(
                zipf.read(first["archive_path"]),
                self.doc1.source_path.read_bytes(),
            )
            self.assertEqual(
                zipf.read(second["archive_path"]),
                self.doc1b.source_path.read_bytes(),
            )

    def test_legacy_download_without_verify_has_no_manifest(self) -> None:
        """
        GIVEN:
            - A request without the verification flag (old format)
        THEN:
            - No manifest entry is added and behavior matches the old archive
        """
        response = self.client.post(
            self.ENDPOINT,
            json.dumps({"documents": [self.doc1.id, self.doc2.id]}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            self.assertEqual(len(zipf.filelist), 2)
            self.assertNotIn(self.MANIFEST_NAME, zipf.namelist())

    def test_verified_archive_honors_compression(self) -> None:
        response = self._post_verified(
            {"content": "originals", "compression": "lzma"},
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            file_entries = [
                info for info in zipf.infolist() if info.filename != self.MANIFEST_NAME
            ]
            self.assertTrue(file_entries)
            self.assertTrue(
                all(info.compress_type == zipfile.ZIP_LZMA for info in file_entries),
            )

    def test_missing_file_fails_the_verified_archive(self) -> None:
        """
        GIVEN:
            - A verified request and a document whose file is missing
        THEN:
            - The response is an explicit failure (404), not a partial zip
        """
        self.doc1.source_path.unlink()

        response = self._post_verified()
        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertNotEqual(response["Content-Type"], "application/zip")

    def test_read_error_mid_stream_fails_the_verified_archive(self) -> None:
        """
        GIVEN:
            - A verified request where reading a file raises an OS error
        THEN:
            - The archive fails explicitly (404) instead of shipping a
              truncated entry
        """
        original_open = Path.open
        failing_path = self.doc1b.source_path

        def flaky_open(self, *args, **kwargs):
            handle = original_open(self, *args, **kwargs)
            if self == failing_path:

                def raising_read(size=-1):
                    raise OSError("simulated disk failure")

                handle.read = raising_read
            return handle

        with mock.patch("pathlib.Path.open", flaky_open):
            response = self._post_verified()

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertIn(b"failed", response.content.lower())

    def test_permission_revoked_during_build_fails_the_archive(self) -> None:
        """
        GIVEN:
            - A non-superuser with object-level view permission on both docs
            - A verified archive build
        WHEN:
            - View permission on one document is revoked while entries are
              being written
        THEN:
            - The archive fails with 403 and no file of the revoked document
              is delivered; documents the user never could see are excluded
        """
        owner = UserFactory(username="owner")
        requester = UserFactory(username="requester")
        grant_global(requester, "view_document")
        self.doc1.owner = owner
        self.doc1b.owner = owner
        self.doc1.save()
        self.doc1b.save()
        grant_object(requester, self.doc1, "view_document")
        grant_object(requester, self.doc1b, "view_document")
        self.client.force_authenticate(user=requester)

        from documents.bulk_download import OriginalsOnlyStrategy

        real_add = OriginalsOnlyStrategy.add_document
        call_count = 0

        def revoking_add(self_inner, document):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                # Simulate a concurrent permission change between entries.
                remove_perm("view_document", requester, self.doc1b)
            return real_add(self_inner, document)

        with mock.patch.object(
            OriginalsOnlyStrategy,
            "add_document",
            revoking_add,
        ):
            response = self._post_verified({"content": "originals"})

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        self.assertEqual(response.content, b"Insufficient permissions")

    def test_other_users_document_is_never_included(self) -> None:
        """
        GIVEN:
            - A non-superuser who can only see one of the requested documents
        THEN:
            - The request is rejected and no archive is produced
        """
        owner = UserFactory(username="owner")
        requester = UserFactory(username="requester")
        grant_global(requester, "view_document")
        self.doc1.owner = owner
        self.doc1b.owner = owner
        self.doc1.save()
        self.doc1b.save()
        grant_object(requester, self.doc1, "view_document")
        self.client.force_authenticate(user=requester)

        response = self._post_verified()
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_unreadable_file_without_verify_keeps_legacy_behavior(self) -> None:
        """
        Old-format downloads must keep working as before; verification is
        opt-in and the new failure contract only applies when requested.
        """
        self.doc1.source_path.unlink()

        with self.assertRaises(FileNotFoundError):
            self.client.post(
                self.ENDPOINT,
                json.dumps({"documents": [self.doc1.id]}),
                content_type="application/json",
            )

    @override_settings(FILENAME_FORMAT="{title}")
    def test_formatted_entry_cannot_collide_with_manifest_name(self) -> None:
        """
        GIVEN:
            - follow_formatting is enabled and a stored filename equals the
              reserved manifest name
        WHEN:
            - A verified archive is built
        THEN:
            - The entry is renamed and the manifest remains a distinct entry
        """
        colliding = Document.objects.create(
            title="manifest-sha256.json",
            filename="manifest-sha256.json",
            mime_type="application/json",
            checksum="E",
            created=timezone.make_aware(datetime.datetime(2022, 6, 1)),
        )
        shutil.copy(self.SAMPLE_DIR / "simple.png", colliding.source_path)

        response = self.client.post(
            self.ENDPOINT,
            json.dumps(
                {
                    "documents": [colliding.id],
                    "verify": True,
                    "content": "originals",
                    "follow_formatting": True,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        with zipfile.ZipFile(io.BytesIO(read_streaming_response(response))) as zipf:
            names = zipf.namelist()
            self.assertIn(self.MANIFEST_NAME, names)
            file_entries = [name for name in names if name != self.MANIFEST_NAME]
            self.assertEqual(len(file_entries), 1)
            self.assertNotEqual(file_entries[0], self.MANIFEST_NAME)

            manifest = json.loads(zipf.read(self.MANIFEST_NAME))
            self.assertEqual(
                manifest["files"][0]["archive_path"],
                file_entries[0],
            )
            self.assertEqual(
                hashlib.sha256(zipf.read(file_entries[0])).hexdigest(),
                manifest["files"][0]["sha256"],
            )
