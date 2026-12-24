from schemas import ClipDurationPreset, CreateJobPayload, JobStatusEnum, JobStatusProgressPayload, RenderedCut


def test_create_job_payload_defaults():
    payload = CreateJobPayload(job_id="abc", video_url_or_path="/videos/x.mp4")
    assert payload.style_config.subtitle_color == "#00FF00"
    assert payload.duration_preset == ClipDurationPreset.MEDIUM


def test_create_job_payload_accepts_duration_preset():
    payload = CreateJobPayload(job_id="abc", video_url_or_path="/videos/x.mp4", duration_preset="extended")
    assert payload.duration_preset == ClipDurationPreset.EXTENDED


def test_create_job_payload_accepts_editorial_focus_including_empty_string():
    payload = CreateJobPayload(job_id="abc", video_url_or_path="/videos/x.mp4")
    assert payload.editorial_focus is None

    custom = CreateJobPayload(
        job_id="abc", video_url_or_path="/videos/x.mp4", editorial_focus="história e ciência"
    )
    assert custom.editorial_focus == "história e ciência"

    neutral = CreateJobPayload(
        job_id="abc", video_url_or_path="/videos/x.mp4", editorial_focus=""
    )
    assert neutral.editorial_focus == ""


def test_job_status_enum_includes_analyzing():
    assert JobStatusEnum.ANALYZING.value == "ANALYZING"
    assert list(JobStatusEnum) == [
        JobStatusEnum.QUEUED,
        JobStatusEnum.TRANSCRIBING,
        JobStatusEnum.ANALYZING,
        JobStatusEnum.AWAITING_TITLES,
        JobStatusEnum.TRACKING,
        JobStatusEnum.RENDERING,
        JobStatusEnum.COMPLETED,
        JobStatusEnum.FAILED,
    ]


def test_progress_payload_carries_cuts_and_error():
    cut = RenderedCut(title="X", duration_sec=12.0, score=80, mp4_filename="a.mp4", xml_filename="a.xml")
    payload = JobStatusProgressPayload(job_id="abc", status=JobStatusEnum.COMPLETED, progress_percent=100.0, cuts=[cut])
    assert payload.cuts[0].title == "X"

    failed = JobStatusProgressPayload(job_id="abc", status=JobStatusEnum.FAILED, error_message="deu ruim")
    assert failed.error_message == "deu ruim"
