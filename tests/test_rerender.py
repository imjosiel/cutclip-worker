"""Fase 2 — testes do re-render de um corte (parsing, trim/words/framing,
marca, status publicado e falhas sem derrubar os outros cortes)."""
import json
from pathlib import Path

import pytest

import ci_runner
import rerender
from artifact_schemas import CandidatePoolArtifact, ClipCandidate, WordTimestamp
from captions import generate_karaoke_ass, resolve_caption_style
from ffmpeg_render import Framing, build_concat_command, build_filter_graph, compute_crop
from schemas import JobStatusEnum, StyleConfig
from storage import analysis_key, candidate_pool_key, result_key


def _job(**overrides):
    job = {
        "job_id": "proj-1",
        "cut_id": "cut-9",
        "candidate_id": "cand_01",
        "title": "Título editado",
        "start_sec": 12.0,
        "end_sec": 42.0,
        "style_config": {
            "subtitle_color": "#FFFF00",
            "font_name": "Montserrat",
            "vertical_position": 1500,
            "title_cutout_enabled": True,
            "subtitle_preset": "sermao",
            "font_size": 84,
            "highlight_color": "#FF00FF",
            "campo_futuro_da_api": {"qualquer": "coisa"},
        },
        "framing": {"center_x": 0.25, "center_y": 0.4, "zoom": 1.5},
        "words": [
            {"word": "fora", "start": 5.0, "end": 6.0},
            {"word": "Graça", "start": 12.5, "end": 13.0},
            {"word": "suficiente", "start": 41.5, "end": 43.0},
        ],
        "brand": {
            "logo_url": "https://example.com/logo.png",
            "watermark_position": "top-right",
            "watermark_opacity": 0.6,
            "primary_color": "#7C3AED",
        },
        "vocabulary": ["Fabrício", "graça"],
        "outro_campo_extra": 123,
    }
    job.update(overrides)
    return job


def _candidate(**overrides):
    data = dict(
        candidate_id="cand_01",
        start_sec=10.0,
        end_sec=45.0,
        duration_sec=35.0,
        title="Título original",
        reason="gancho forte",
        hook_strength=0.9,
        payoff_clarity=0.8,
        context_independence=0.7,
        substance_density=0.6,
        quality_score=0.87,
        words=[
            WordTimestamp(word="palavra", start=11.0, end=11.5),
            WordTimestamp(word="salva", start=20.0, end=20.5),
        ],
        visual_score=0.75,
        scene_type="palco",
        cover_filename="cand_01.jpg",
    )
    data.update(overrides)
    return ClipCandidate(**data)


class FakeStore:
    bucket = "bucket-teste"

    def __init__(self, pool=None, analysis="default", result="default"):
        self.json_objects = {}
        if analysis == "default":
            analysis = {
                "job_id": "proj-1",
                "source_uri": "s3://bucket-teste/uploads/video.mp4",
                "candidate_pool_uri": f"s3://bucket-teste/{candidate_pool_key('proj-1')}",
                "duration_preset": "medium",
            }
        if analysis is not None:
            self.json_objects[analysis_key("proj-1")] = analysis
        pool = pool if pool is not None else CandidatePoolArtifact(
            source_video_path="s3://bucket-teste/uploads/video.mp4",
            candidates=[_candidate(), _candidate(candidate_id="cand_02", title="Outro")],
        )
        if pool is not False:
            self.json_objects[candidate_pool_key("proj-1")] = pool.model_dump(mode="json")
        if result == "default":
            result = {
                "job_id": "proj-1",
                "status": "COMPLETED",
                "cuts": [
                    {"candidate_id": "cand_01", "title": "Título original",
                     "mp4_filename": "87 - Título original - Rev. Fabrício.mp4"},
                    {"candidate_id": "cand_02", "title": "Outro",
                     "mp4_filename": "87 - Outro - Rev. Fabrício.mp4"},
                ],
                "outputs": [],
            }
        if result is not None:
            self.json_objects[result_key("proj-1")] = result
        self.uploaded_outputs = []
        self.uploaded_json = {}

    def download_json(self, key):
        normalized = key.split("bucket-teste/", 1)[-1] if key.startswith("s3://") else key
        if normalized not in self.json_objects:
            raise RuntimeError(f"NoSuchKey: {normalized}")
        return json.loads(json.dumps(self.json_objects[normalized]))

    def download_to_workspace(self, source, workspace):
        workspace = Path(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
        destination = workspace / "source.mp4"
        destination.write_bytes(b"video-fake")
        return destination

    def upload_outputs(self, job_id, output_dir):
        files = sorted(
            str(p.relative_to(output_dir)) for p in Path(output_dir).rglob("*") if p.is_file()
        )
        self.uploaded_outputs.append((job_id, files))
        return files

    def upload_json(self, key, data):
        if hasattr(data, "model_dump"):
            data = data.model_dump(mode="json")
        self.uploaded_json[key] = json.loads(json.dumps(data))
        return f"s3://{self.bucket}/{key}"


def _fake_render(calls):
    def render_fn(**kwargs):
        calls.append(kwargs)
        kwargs["output_path"].parent.mkdir(parents=True, exist_ok=True)
        kwargs["output_path"].write_bytes(b"mp4-fake")
        return kwargs["output_path"]

    return render_fn


def _fake_download(calls):
    def download_fn(store, url, destination_dir, stem, max_bytes):
        calls.append((url, stem))
        destination_dir = Path(destination_dir)
        destination_dir.mkdir(parents=True, exist_ok=True)
        path = destination_dir / f"{stem}.png"
        path.write_bytes(b"png-fake")
        return path

    return download_fn


# --- parsing do job -------------------------------------------------------

def test_parse_aceita_contrato_completo_e_extras():
    parsed = rerender.parse_rerender_job(_job())
    assert parsed.cut_id == "cut-9"
    assert parsed.duration_sec == 30.0
    assert parsed.style_config.subtitle_preset == "sermao"
    assert parsed.style_config.font_size == 84
    assert parsed.framing.zoom == 1.5
    assert parsed.brand.primary_color == "#7C3AED"


def test_parse_trim_invalido_fala_portugues():
    with pytest.raises(RuntimeError, match="fim do corte precisa ser maior"):
        rerender.parse_rerender_job(_job(start_sec=42.0, end_sec=12.0))


def test_parse_framing_fora_do_intervalo_e_rejeitado():
    with pytest.raises(RuntimeError, match="Job de re-render inválido"):
        rerender.parse_rerender_job(_job(framing={"center_x": 1.4, "zoom": 0.5}))


# --- words / trim ---------------------------------------------------------

def test_words_corrigidas_sao_recortadas_pra_janela_do_trim():
    parsed = rerender.parse_rerender_job(_job())
    words = rerender.resolve_words(parsed, _candidate())
    assert [w.word for w in words] == ["Graça", "suficiente"]
    assert words[-1].end == 42.0  # preso no fim do trim


def test_sem_words_usa_transcricao_salva_do_candidato():
    parsed = rerender.parse_rerender_job(_job(words=None))
    words = rerender.resolve_words(parsed, _candidate())
    # "palavra" (11.0-11.5) ficou fora do trim que começa em 12.0.
    assert [w.word for w in words] == ["salva"]


def test_words_vazias_significa_sem_legenda():
    parsed = rerender.parse_rerender_job(_job(words=[]))
    assert rerender.resolve_words(parsed, _candidate()) == []


# --- estilo da legenda ----------------------------------------------------

def test_legenda_aplica_cor_fonte_tamanho_posicao_e_preset(tmp_path):
    style = StyleConfig(**_job()["style_config"])
    resolved = resolve_caption_style(style)
    assert resolved.font_name == "Montserrat"
    assert resolved.font_size == 84
    assert resolved.vertical_position == 1500
    assert resolved.chunk_size == 3       # preset sermao
    assert resolved.active_scale == 140

    out = tmp_path / "legenda.ass"
    generate_karaoke_ass(
        [WordTimestamp(word="Graça", start=12.5, end=13.0)], 12.0, out, style=style
    )
    content = out.read_text(encoding="utf-8")
    assert "Montserrat,84" in content
    assert r"\pos(540,1500)" in content
    # highlight #FF00FF -> ASS &H00FF00FF; base #FFFF00 -> &H0000FFFF
    assert "&H00FF00FF" in content
    assert "&H0000FFFF" in content
    assert r"\fscx140" in content


def test_legenda_sem_highlight_mantem_visual_historico():
    resolved = resolve_caption_style(StyleConfig())
    assert resolved.base_color == "&H00FFFFFF"   # branco
    assert resolved.active_color == "&H0000FF00"  # verde #00FF00


# --- framing / marca no FFmpeg -------------------------------------------

def test_compute_crop_framing_manual_com_zoom_e_borda():
    # Sem framing: maior 9:16 centralizado num 1920x1080.
    assert compute_crop(1920, 1080) == (608, 1080, 656, 0)
    # Centro na borda esquerda com zoom 2: preso dentro do quadro.
    crop_w, crop_h, x, y = compute_crop(1920, 1080, Framing(0.0, 0.5, 2.0))
    assert (crop_w, crop_h, x) == (304, 540, 0)
    assert y == 270
    # Fonte já vertical não encolhe à toa.
    assert compute_crop(1080, 1920) == (1080, 1920, 0, 0)


def test_filter_graph_com_marca_dagua_e_sem_titulo_nem_legenda():
    graph = build_filter_graph(
        crop_filter="crop=w=608:h=1080:x=100:y=0",
        watermark_input_index=1,
        watermark_position="top-right",
        watermark_opacity=0.6,
    )
    assert "colorchannelmixer=aa=0.600" in graph
    assert "overlay=x=W-w-36:y=36" in graph
    assert "subtitles=" not in graph
    assert graph.endswith("[v_branded]null[v_final]")


def test_concat_vinheta_normaliza_e_gera_silencio_sem_audio(tmp_path):
    cmd = build_concat_command(
        [tmp_path / "intro.mp4", tmp_path / "corte.mp4"],
        [False, True],
        tmp_path / "final.mp4",
        segment_durations=[2.5, 30.0],
    )
    joined = " ".join(cmd)
    assert "concat=n=2:v=1:a=1" in joined
    assert "anullsrc" in joined and "atrim=0:2.500" in joined
    assert joined.count("scale=1080:1920") == 2


# --- orquestração ---------------------------------------------------------

def test_rerender_completo_publica_status_e_preserva_metadados():
    store = FakeStore()
    published = []
    render_calls, download_calls = [], []

    result = rerender.rerender_job(
        _job(),
        store=store,
        publish=lambda *a, **kw: published.append((a, kw)),
        render_fn=_fake_render(render_calls),
        download_asset_fn=_fake_download(download_calls),
    )

    # RENDERING -> COMPLETED, sempre identificados como re-render deste corte.
    assert [a[1] for a, _ in published] == [JobStatusEnum.RENDERING, JobStatusEnum.COMPLETED]
    for _, kwargs in published:
        assert kwargs["rerender_cut_id"] == "cut-9"
        assert kwargs["rerender_candidate_id"] == "cand_01"

    cut = published[-1][1]["cuts"][0]
    assert cut["cut_id"] == "cut-9"
    assert cut["candidate_id"] == "cand_01"
    assert cut["title"] == "Título editado"
    assert cut["duration_sec"] == 30.0
    assert cut["score"] == 87                      # nota preservada
    assert cut["reason"] == "gancho forte"         # metadados preservados
    assert cut["visual_score"] == 0.75
    assert cut["cover_filename"] == "cand_01.jpg"
    assert cut["start_sec"] == 12.0 and cut["end_sec"] == 42.0
    assert cut["mp4_filename"] == "87 - Título editado - Rev. Fabrício.mp4"
    assert cut["xml_filename"] == "87 - Título editado - Rev. Fabrício.xml"
    # Palavras corrigidas, relativas ao início do corte.
    assert cut["words"][0] == {"word": "Graça", "start": 0.5, "end": 1.0}
    assert result["cut"] == cut

    # Render recebeu trim, framing manual, logo e legenda.
    call = render_calls[0]
    assert call["start_sec"] == 12.0 and call["duration_sec"] == 30.0
    assert call["framing"] == Framing(center_x=0.25, center_y=0.4, zoom=1.5)
    assert call["watermark_position"] == "top-right"
    assert call["watermark_opacity"] == 0.6
    assert call["ass_path"] is not None and call["title_png_path"] is not None
    assert download_calls == [("https://example.com/logo.png", "logo")]

    # Upload nas categorias de sempre; pool e result espelhados sem tocar
    # no outro corte.
    uploaded = store.uploaded_outputs[0][1]
    assert any(name.endswith(".mp4") for name in uploaded)
    assert any(name.endswith(".xml") for name in uploaded)
    assert any(name.endswith(".ass") for name in uploaded)
    pool = store.uploaded_json[candidate_pool_key("proj-1")]
    assert pool["candidates"][0]["title"] == "Título editado"
    assert pool["candidates"][1]["title"] == "Outro"
    manifest = store.uploaded_json[result_key("proj-1")]
    assert manifest["cuts"][0]["title"] == "Título editado"
    assert manifest["cuts"][1]["title"] == "Outro"


def test_rerender_sem_framing_nem_marca_usa_fallback_central():
    store = FakeStore()
    render_calls = []
    rerender.rerender_job(
        _job(framing=None, brand=None, words=None),
        store=store,
        publish=lambda *a, **kw: None,
        render_fn=_fake_render(render_calls),
    )
    assert render_calls[0]["framing"] is None
    assert render_calls[0]["watermark_path"] is None


def test_rerender_com_vinheta_concatena_intro_e_outro():
    store = FakeStore()
    published, render_calls, download_calls, concat_calls = [], [], [], []

    def fake_concat(segments, output_path):
        concat_calls.append([Path(s).name for s in segments])
        Path(output_path).write_bytes(b"final")
        return output_path

    job = _job()
    job["brand"] = {
        "intro_url": "https://example.com/intro.mp4",
        "outro_url": "https://example.com/outro.mp4",
    }
    rerender.rerender_job(
        job,
        store=store,
        publish=lambda *a, **kw: published.append((a, kw)),
        render_fn=_fake_render(render_calls),
        concat_fn=fake_concat,
        download_asset_fn=_fake_download(download_calls),
    )
    assert concat_calls == [["intro.png", "corte-sem-vinheta.mp4", "outro.png"]]
    assert published[-1][0][1] == JobStatusEnum.COMPLETED


def test_logo_que_nao_baixa_vira_aviso_e_nao_derruba_o_corte():
    store = FakeStore()
    published, render_calls = [], []

    def failing_download(*args):
        raise RuntimeError("404")

    rerender.rerender_job(
        _job(),
        store=store,
        publish=lambda *a, **kw: published.append((a, kw)),
        render_fn=_fake_render(render_calls),
        download_asset_fn=failing_download,
    )
    assert published[-1][0][1] == JobStatusEnum.COMPLETED
    assert any("Logo da marca" in w for w in published[-1][1]["warnings"])
    assert render_calls[0]["watermark_path"] is None


def test_projeto_antigo_sem_artefatos_falha_em_portugues():
    store = FakeStore(analysis=None, pool=False, result=None)
    with pytest.raises(RuntimeError, match="Projetos antigos"):
        rerender.rerender_job(
            _job(),
            store=store,
            publish=lambda *a, **kw: None,
            render_fn=_fake_render([]),
        )


def test_sem_transcricao_salva_e_sem_words_falha_em_portugues():
    store = FakeStore(pool=False)
    with pytest.raises(RuntimeError, match="transcrição salva"):
        rerender.rerender_job(
            _job(words=None, brand=None),
            store=store,
            publish=lambda *a, **kw: None,
            render_fn=_fake_render([]),
        )


# --- ci_runner ------------------------------------------------------------

def test_ci_runner_rerender_usa_job_payload(monkeypatch):
    monkeypatch.setenv("CUTCLIP_JOB_JSON", json.dumps(_job()))
    called = {}
    monkeypatch.setattr(ci_runner, "rerender_job", lambda job: called.setdefault("job", job))
    ci_runner.run_rerender()
    assert called["job"]["candidate_id"] == "cand_01"


def test_ci_runner_rerender_publica_failed_so_do_corte(monkeypatch):
    monkeypatch.setenv("CUTCLIP_JOB_JSON", json.dumps(_job()))
    published = {}

    def boom(job):
        raise RuntimeError("artefato sumiu")

    monkeypatch.setattr(ci_runner, "rerender_job", boom)
    monkeypatch.setattr(
        ci_runner,
        "try_publish_failed",
        lambda job_id, error, **kw: published.update(job_id=job_id, error=str(error), **kw),
    )
    with pytest.raises(RuntimeError, match="artefato sumiu"):
        ci_runner.run_rerender()
    assert published == {
        "job_id": "proj-1",
        "error": "artefato sumiu",
        "rerender_cut_id": "cut-9",
        "rerender_candidate_id": "cand_01",
    }


def test_workflow_rerender_espelha_o_analyze():
    workflow = (
        Path(__file__).resolve().parent.parent
        / ".github" / "workflows" / "cutclip-rerender.yml"
    ).read_text(encoding="utf-8")
    assert "types: [cutclip-rerender]" in workflow
    assert "toJSON(github.event.client_payload.job)" in workflow
    assert "workflow_dispatch:" in workflow
    assert "python ci_runner.py rerender" in workflow
