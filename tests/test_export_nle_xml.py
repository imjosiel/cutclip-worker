import xml.etree.ElementTree as ET

import pytest

from export_nle_xml import export_fcpxml_sequence


def test_export_fcpxml_sequence_produces_valid_xml(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake")
    out_xml = tmp_path / "out.xml"

    result_path = export_fcpxml_sequence(
        source_video_path=str(source),
        start_time_sec=12.5,
        end_time_sec=42.5,
        clip_name="Corte_01",
        xml_output_path=out_xml,
        srt_subtitle_path=str(tmp_path / "legenda.ass"),
    )

    assert result_path == out_xml
    root = ET.fromstring(out_xml.read_text(encoding="utf-8"))
    assert root.tag == "fcpxml"

    asset = root.find(".//asset")
    assert asset.get("src").startswith("file://")
    assert source.name in asset.get("src")

    asset_clip = root.find(".//asset-clip")
    assert asset_clip is not None


def test_export_fcpxml_sequence_rejects_non_positive_duration(tmp_path):
    with pytest.raises(ValueError):
        export_fcpxml_sequence(
            source_video_path=str(tmp_path / "s.mp4"),
            start_time_sec=10.0,
            end_time_sec=10.0,
            clip_name="X",
            xml_output_path=tmp_path / "out.xml",
        )
