import io
import json
import zipfile
from pathlib import Path

import pytest

from storage import (
    S3Store,
    candidate_pool_key,
    create_api_zip,
    output_key,
    parse_s3_uri,
    result_key,
    scratch_workspace,
    source_key,
    validate_job_id,
    zip_key,
)


class FakeS3Client:
    def __init__(self):
        self.objects = {}
        self.calls = []

    def put_object(self, Bucket, Key, Body, ContentType):
        self.calls.append(("put_object", Bucket, Key))
        self.objects[(Bucket, Key)] = bytes(Body)

    def get_object(self, Bucket, Key):
        self.calls.append(("get_object", Bucket, Key))
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def upload_file(self, Filename, Bucket, Key, **kwargs):
        self.calls.append(("upload_file", Bucket, Key))
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()

    def download_file(self, Bucket, Key, Filename):
        self.calls.append(("download_file", Bucket, Key))
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])


def test_parse_s3_uri_returns_bucket_key_and_canonical_uri():
    parsed = parse_s3_uri("s3://my-bucket/projects/job-1/source.mp4")
    assert parsed.bucket == "my-bucket"
    assert parsed.key == "projects/job-1/source.mp4"
    assert parsed.uri == "s3://my-bucket/projects/job-1/source.mp4"


@pytest.mark.parametrize(
    "value",
    [
        "",
        "https://bucket/key",
        "s3://",
        "s3://bucket",
        "s3://bucket/",
        "s3://bucket//key",
        "s3://bucket/key?version=1",
        "s3://bad bucket/key",
    ],
)
def test_parse_s3_uri_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        parse_s3_uri(value)


def test_contract_keys_are_deterministic():
    job_id = "123e4567-e89b-42d3-a456-426614174000"
    prefix = f"projects/{job_id}"
    assert candidate_pool_key(job_id) == f"{prefix}/artifacts/candidate_pool.json"
    assert result_key(job_id) == f"{prefix}/result.json"
    assert zip_key(job_id) == f"{prefix}/cutclip-{job_id}.zip"
    assert source_key(job_id, ".mp4") == f"{prefix}/artifacts/source.mp4"
    assert output_key(job_id, "01_clips_verticais", "corte.mp4") == (
        f"{prefix}/output/01_clips_verticais/corte.mp4"
    )


@pytest.mark.parametrize("job_id", ["", "../other", "a/b", "a\\b", " "])
def test_job_id_rejects_path_traversal(job_id):
    with pytest.raises(ValueError):
        validate_job_id(job_id)


def test_output_key_rejects_unknown_category_and_traversal():
    with pytest.raises(ValueError):
        output_key("job-1", "other", "file.mp4")
    with pytest.raises(ValueError):
        output_key("job-1", "01_clips_verticais", "../file.mp4")


def test_scratch_workspace_is_always_removed(tmp_path, monkeypatch):
    root = tmp_path / "scratch"
    monkeypatch.setenv("CLOUD_SCRATCH_DIR", str(root))

    with scratch_workspace("job-1", "analyze") as workspace:
        (workspace / "large.bin").write_bytes(b"temporary")
        successful_path = workspace
    assert not successful_path.exists()

    with pytest.raises(RuntimeError):
        with scratch_workspace("job-1", "render") as workspace:
            failed_path = workspace
            raise RuntimeError("falha")
    assert not failed_path.exists()
    assert list(root.iterdir()) == []


def test_local_source_is_copied_without_deleting_original(tmp_path):
    original = tmp_path / "original.mkv"
    original.write_bytes(b"video")
    store = S3Store(bucket="bucket", client=FakeS3Client())

    copied = store.download_to_workspace(str(original), tmp_path / "work")

    assert copied.read_bytes() == b"video"
    assert copied.suffix == ".mkv"
    assert copied != original
    assert original.exists()


def test_s3_source_is_downloaded_into_workspace(tmp_path):
    client = FakeS3Client()
    client.objects[("source-bucket", "inputs/video.mp4")] = b"remote-video"
    store = S3Store(bucket="outputs", client=client)

    downloaded = store.download_to_workspace(
        "s3://source-bucket/inputs/video.mp4", tmp_path / "work"
    )

    assert downloaded.read_bytes() == b"remote-video"
    assert client.calls == [
        ("download_file", "source-bucket", "inputs/video.mp4")
    ]


class SlowDownError(Exception):
    """Imita botocore.exceptions.ClientError com SlowDown/503."""

    response = {
        "Error": {"Code": "SlowDown", "Message": "Your account has made too many requests"},
        "ResponseMetadata": {"HTTPStatusCode": 503},
    }


class ThrottlingS3Client(FakeS3Client):
    def __init__(self, fail_times: int, error: Exception | None = None):
        super().__init__()
        self.fail_times = fail_times
        self.error = error or SlowDownError()

    def download_file(self, Bucket, Key, Filename, **kwargs):
        self.calls.append(("download_file", Bucket, Key))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise self.error
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])


def test_boto3_client_uses_b2_environment_and_path_style(monkeypatch):
    captured = {}

    def fake_client(service, **kwargs):
        captured["service"] = service
        captured.update(kwargs)
        return FakeS3Client()

    monkeypatch.setattr("boto3.client", fake_client)
    monkeypatch.setenv("S3_ENDPOINT", "https://s3.example.test")
    monkeypatch.setenv("S3_REGION", "test-region-1")
    monkeypatch.setenv("S3_ACCESS_KEY_ID", "fake-key")
    monkeypatch.setenv("S3_SECRET_ACCESS_KEY", "fake-secret")
    monkeypatch.setenv("S3_FORCE_PATH_STYLE", "true")
    monkeypatch.setenv("S3_MAX_CONCURRENCY", "2")

    store = S3Store(bucket="bucket")
    assert isinstance(store.client, FakeS3Client)
    assert captured["service"] == "s3"
    assert captured["endpoint_url"] == "https://s3.example.test"
    assert captured["region_name"] == "test-region-1"
    assert captured["aws_access_key_id"] == "fake-key"
    assert captured["aws_secret_access_key"] == "fake-secret"
    assert captured["config"].s3["addressing_style"] == "path"
    assert captured["config"].retries["max_attempts"] >= 6
    assert store._transfer_kwargs()["Config"].max_concurrency == 2


def test_s3_download_retries_slowdown_with_backoff(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr("storage.time.sleep", sleeps.append)
    monkeypatch.setenv("S3_DOWNLOAD_ATTEMPTS", "4")
    client = ThrottlingS3Client(fail_times=2)
    client.objects[("source-bucket", "inputs/video.mp4")] = b"remote-video"
    store = S3Store(bucket="outputs", client=client)

    downloaded = store.download_to_workspace(
        "s3://source-bucket/inputs/video.mp4", tmp_path / "work"
    )

    assert downloaded.read_bytes() == b"remote-video"
    assert client.calls == [("download_file", "source-bucket", "inputs/video.mp4")] * 3
    assert len(sleeps) == 2 and all(s >= 2.0 for s in sleeps)
    assert sleeps[1] > sleeps[0]


def test_s3_download_does_not_retry_unrelated_errors(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr("storage.time.sleep", sleeps.append)
    client = ThrottlingS3Client(fail_times=1, error=ValueError("arquivo corrompido"))
    client.objects[("source-bucket", "inputs/video.mp4")] = b"remote-video"
    store = S3Store(bucket="outputs", client=client)

    with pytest.raises(ValueError, match="arquivo corrompido"):
        store.download_to_workspace("s3://source-bucket/inputs/video.mp4", tmp_path / "work")

    assert len(client.calls) == 1
    assert sleeps == []


def test_json_upload_and_download_use_the_same_deterministic_key():
    client = FakeS3Client()
    store = S3Store(bucket="bucket", client=client)
    key = candidate_pool_key("job-1")

    uri = store.upload_json(key, {"fonte": "ação", "value": 2})

    assert uri == f"s3://bucket/{key}"
    assert store.download_json(uri) == {"fonte": "ação", "value": 2}
    assert json.loads(client.objects[("bucket", key)])["fonte"] == "ação"


def test_upload_outputs_is_recursive_and_limited_to_contract_dirs(tmp_path):
    output = tmp_path / "output"
    (output / "01_clips_verticais" / "nested").mkdir(parents=True)
    (output / "02_xml_premiere_davinci").mkdir(parents=True)
    (output / "03_legendas_ass").mkdir(parents=True)
    (output / "ignored").mkdir(parents=True)
    (output / "01_clips_verticais" / "nested" / "a.mp4").write_bytes(b"mp4")
    (output / "02_xml_premiere_davinci" / "a.xml").write_bytes(b"xml")
    (output / "03_legendas_ass" / "a.ass").write_bytes(b"ass")
    (output / "ignored" / "secret.txt").write_bytes(b"no")
    client = FakeS3Client()
    store = S3Store(bucket="bucket", client=client)

    uploaded = store.upload_outputs("job-1", output)

    assert uploaded == [
        "s3://bucket/projects/job-1/output/01_clips_verticais/nested/a.mp4",
        "s3://bucket/projects/job-1/output/02_xml_premiere_davinci/a.xml",
        "s3://bucket/projects/job-1/output/03_legendas_ass/a.ass",
    ]
    assert all("ignored" not in key for _, _, key in client.calls)


def test_api_zip_contains_only_mp4_and_xml_directories_and_is_reproducible(tmp_path):
    output = tmp_path / "output"
    (output / "01_clips_verticais").mkdir(parents=True)
    (output / "02_xml_premiere_davinci").mkdir(parents=True)
    (output / "03_legendas_ass").mkdir(parents=True)
    (output / "01_clips_verticais" / "a.mp4").write_bytes(b"mp4")
    (output / "02_xml_premiere_davinci" / "a.xml").write_bytes(b"xml")
    (output / "03_legendas_ass" / "a.ass").write_bytes(b"ass")

    first = create_api_zip("job-1", output, tmp_path / "first.zip")
    second = create_api_zip("job-1", output, tmp_path / "second.zip")

    with zipfile.ZipFile(first) as archive:
        assert archive.namelist() == ["mp4/a.mp4", "xml/a.xml"]
        assert archive.read("mp4/a.mp4") == b"mp4"
    assert first.read_bytes() == second.read_bytes()
