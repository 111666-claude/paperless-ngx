import uuid
from datetime import timedelta

import celery
from django.core.files.uploadedfile import SimpleUploadedFile
from django.utils import timezone
from rest_framework import status
from rest_framework.test import APITestCase

from documents.models import PaperlessTask
from documents.models import UploadIdempotencyRecord
from documents.tests.utils import ConsumeTaskMixin
from paperless_testing.dirs import DirectoriesMixin
from paperless_testing.factories import UserFactory
from paperless_testing.samples import SIMPLE_DIGITAL_PDF


class TestPostDocumentIdempotency(DirectoriesMixin, ConsumeTaskMixin, APITestCase):
    ENDPOINT = "/api/documents/post_document/"

    def setUp(self) -> None:
        super().setUp()
        self.user_a = UserFactory(username="user_a", superuser=True)
        self.user_b = UserFactory(username="user_b", superuser=True)
        # Every queued task gets its own ID, like the real broker would assign
        self.consume_file_mock.side_effect = lambda **kwargs: celery.result.AsyncResult(
            id=str(uuid.uuid4()),
        )

    def upload(
        self,
        user,
        content: bytes,
        key: str | None = None,
        title: str | None = None,
    ):
        self.client.force_authenticate(user=user)
        data = {"document": SimpleUploadedFile("simple.pdf", content)}
        if title is not None:
            data["title"] = title
        extra = {"HTTP_IDEMPOTENCY_KEY": key} if key is not None else {}
        return self.client.post(self.ENDPOINT, data, **extra)

    def test_same_key_same_content_returns_same_task_id(self) -> None:
        """
        GIVEN an upload with an idempotency key
        WHEN the same request is retried twice with the same key
        THEN all responses return the original task ID and only one task is queued
        """
        content = SIMPLE_DIGITAL_PDF.read_bytes()

        first = self.upload(self.user_a, content, key="key-1")
        self.assertEqual(first.status_code, status.HTTP_200_OK)
        retry1 = self.upload(self.user_a, content, key="key-1")
        retry2 = self.upload(self.user_a, content, key="key-1")

        self.assertEqual(retry1.status_code, status.HTTP_200_OK)
        self.assertEqual(retry2.status_code, status.HTTP_200_OK)
        self.assertEqual(retry1.data, first.data)
        self.assertEqual(retry2.data, first.data)
        self.assertEqual(self.consume_file_mock.call_count, 1)
        self.assertEqual(
            UploadIdempotencyRecord.objects.filter(owner=self.user_a).count(),
            1,
        )

    def test_same_key_different_content_conflicts(self) -> None:
        """
        GIVEN an upload with an idempotency key
        WHEN the key is reused with different content
        THEN the request is rejected with 409 and no second task is queued
        """
        first = self.upload(
            self.user_a,
            SIMPLE_DIGITAL_PDF.read_bytes(),
            key="key-1",
            title="original",
        )
        self.assertEqual(first.status_code, status.HTTP_200_OK)

        conflict = self.upload(
            self.user_a,
            SIMPLE_DIGITAL_PDF.read_bytes(),
            key="key-1",
            title="changed",
        )

        self.assertEqual(conflict.status_code, status.HTTP_409_CONFLICT)
        self.assertEqual(self.consume_file_mock.call_count, 1)

    def test_keys_are_scoped_per_user(self) -> None:
        """
        GIVEN two users uploading identical content with the same key
        WHEN both upload
        THEN each gets their own task and neither sees the other's result
        """
        content = SIMPLE_DIGITAL_PDF.read_bytes()

        response_a = self.upload(self.user_a, content, key="shared-key")
        response_b = self.upload(self.user_b, content, key="shared-key")

        self.assertEqual(response_a.status_code, status.HTTP_200_OK)
        self.assertEqual(response_b.status_code, status.HTTP_200_OK)
        self.assertNotEqual(response_a.data, response_b.data)
        self.assertEqual(self.consume_file_mock.call_count, 2)
        self.assertEqual(UploadIdempotencyRecord.objects.count(), 2)

    def test_failed_task_can_be_retried_with_same_key(self) -> None:
        """
        GIVEN an upload whose consumption task failed
        WHEN the upload is retried with the same key and content
        THEN a new task is queued and returned
        """
        content = SIMPLE_DIGITAL_PDF.read_bytes()
        first = self.upload(self.user_a, content, key="key-1")
        self.assertEqual(first.status_code, status.HTTP_200_OK)

        PaperlessTask.objects.create(
            task_id=first.data,
            task_type=PaperlessTask.TaskType.CONSUME_FILE,
            trigger_source=PaperlessTask.TriggerSource.API_UPLOAD,
            status=PaperlessTask.Status.FAILURE,
            owner=self.user_a,
        )

        retry = self.upload(self.user_a, content, key="key-1")

        self.assertEqual(retry.status_code, status.HTTP_200_OK)
        self.assertNotEqual(retry.data, first.data)
        self.assertEqual(self.consume_file_mock.call_count, 2)
        record = UploadIdempotencyRecord.objects.get(owner=self.user_a, key="key-1")
        self.assertEqual(record.task_id, retry.data)

    def test_expired_key_can_be_reused_for_new_upload(self) -> None:
        """
        GIVEN an idempotency record that has expired
        WHEN the key is used again
        THEN a new task is queued under the same key
        """
        content = SIMPLE_DIGITAL_PDF.read_bytes()
        first = self.upload(self.user_a, content, key="key-1")
        self.assertEqual(first.status_code, status.HTTP_200_OK)

        UploadIdempotencyRecord.objects.filter(owner=self.user_a, key="key-1").update(
            expires=timezone.now() - timedelta(seconds=1),
        )

        second = self.upload(self.user_a, content, key="key-1")

        self.assertEqual(second.status_code, status.HTTP_200_OK)
        self.assertNotEqual(second.data, first.data)
        self.assertEqual(self.consume_file_mock.call_count, 2)
        self.assertEqual(
            UploadIdempotencyRecord.objects.filter(owner=self.user_a).count(),
            1,
        )

    def test_upload_without_key_always_queues_new_task(self) -> None:
        """
        GIVEN uploads without an idempotency key
        WHEN the same content is uploaded twice
        THEN both queue their own task, preserving the old behavior
        """
        content = SIMPLE_DIGITAL_PDF.read_bytes()

        first = self.upload(self.user_a, content)
        second = self.upload(self.user_a, content)

        self.assertEqual(first.status_code, status.HTTP_200_OK)
        self.assertEqual(second.status_code, status.HTTP_200_OK)
        self.assertNotEqual(first.data, second.data)
        self.assertEqual(self.consume_file_mock.call_count, 2)
        self.assertEqual(UploadIdempotencyRecord.objects.count(), 0)

    def test_key_longer_than_255_chars_is_rejected(self) -> None:
        response = self.upload(
            self.user_a,
            SIMPLE_DIGITAL_PDF.read_bytes(),
            key="k" * 256,
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.consume_file_mock.assert_not_called()
