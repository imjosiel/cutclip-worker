# CutClip Worker

Worker Python que consome jobs de uma fila Redis, roda a pipeline de IA
completa sobre um vídeo longo e produz cortes verticais 9:16 com legenda
estilo karaokê, título e timeline exportável (FCPXML).

É genérico por natureza — funciona igual para sermão, live de jogo, podcast
ou qualquer outro vídeo falado, porque a seleção de cortes é feita por um
modelo de linguagem lendo o conteúdo real da transcrição, não por regras
específicas de um tipo de vídeo.

## Pipeline

1. **Transcrição** (`stage1_transcribe.py`) — Faster-Whisper, idioma
   autodetectado, timestamps palavra-por-palavra.
2. **Seleção de cortes** (`clip_selection.py`) — a transcrição inteira é
   enviada pra um LLM, que devolve os melhores trechos com título,
   justificativa e notas de gancho/contexto/substância/fechamento. Por
   padrão usa Claude (Anthropic), mas qualquer backend que fale a API de
   function-calling da OpenAI funciona — Groq (grátis) ou Ollama local,
   por exemplo. Veja `.env.example`:
   ```bash
   # Groq (grátis, só precisa de conta em console.groq.com)
   LLM_PROVIDER=openai_compatible
   LLM_BASE_URL=https://api.groq.com/openai/v1
   LLM_API_KEY=<sua key da Groq>
   LLM_MODEL=llama-3.3-70b-versatile

   # Ollama local (sem key nenhuma, precisa `ollama pull llama3.1` antes)
   LLM_PROVIDER=openai_compatible
   LLM_BASE_URL=http://localhost:11434/v1
   LLM_MODEL=llama3.1
   ```
   Nem todo modelo local lida bem com tool calling estruturado — prefira um
   modelo conhecido por suportar isso (llama3.1, qwen2.5, mistral-nemo).
3. **Rastreamento visual** (`subject_tracking.py`) — YOLOv8 detecta o sujeito
   principal em cena e calcula a trajetória da câmera virtual pra manter o
   enquadramento 9:16; sem sujeito detectado, cai pra corte central.
4. **Renderização** (`stage4_render.py`) — FFmpeg (NVENC, com fallback pra
   libx264) aplica o recorte, o título e a legenda; exporta também o XML da
   timeline pra Premiere/DaVinci.

## Rodando localmente

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # preencha ANTHROPIC_API_KEY e o Redis
python3 worker.py
```

Um job é publicado na fila `opusclip:media_jobs` do Redis (feito pela API,
veja `cutclip-api`) no formato de `schemas.CreateJobPayload`. O progresso é
publicado em `opusclip:events:{job_id}`.

### GPU (Stage 1 — Faster-Whisper)

`nvidia-cublas-cu12`/`nvidia-cudnn-cu12` no `requirements.txt` já cobrem o
runtime CUDA que o Faster-Whisper precisa — não é o mesmo runtime que o
`torch` usa (ele empacota o dele junto). Se mesmo assim aparecer `Library
cublas64_12.dll is not found or cannot be loaded` ao transcrever, confirme
que os pacotes `nvidia-*` foram instalados no mesmo venv (`pip list | grep
nvidia` / `pip list | findstr nvidia` no Windows) e que a versão do driver
NVIDIA suporta CUDA 12.

## Execução cloud (GitHub Actions + B2 + Groq + Kaggle)

O modo cloud é aditivo: `worker.py`, a fila Redis e os caminhos locais
continuam sendo o modo legado. A API NestJS dispara dois eventos
`repository_dispatch` neste repositório:

- `cutclip-analyze` → `.github/workflows/cutclip-analyze.yml` → `ci_runner.py analyze`;
- `cutclip-render` → `.github/workflows/cutclip-render.yml` → `ci_runner.py render`.

Como são dois jobs separados, nenhum runner fica consumindo minutos enquanto o
usuário revisa os títulos. As funções reutilizáveis em `workflow.py` permanecem
disponíveis para o Render Workflows se ele for reativado depois.

### Variáveis e deploy

Configure um único segredo de repositório `CUTCLIP_ENV` com o conteúdo sanitizado
do `.env` (sem caminhos do Windows). As variáveis principais são:

- Redis (`REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD`, `REDIS_TLS`), usado para
  status e para as títulos aprovados;
- B2/S3 (`S3_ENDPOINT`, `S3_REGION`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`,
  `S3_SECRET_ACCESS_KEY`, `S3_FORCE_PATH_STYLE=true`);
- Groq (`GROQ_API_KEY`), OpenRouter (`LLM_API_KEY`/`LLM_MODEL`) e Kaggle
  (`KAGGLE_USERNAME`, `KAGGLE_API_TOKEN`);
- `TITLE_PROVIDER=hy4` com `OPENCODE_AUTH_JSON`, ou `none` para manter os
  títulos originais.

O `Dockerfile.cuda` e o `start-worker.bat` continuam apenas para o modo legado.

### Integração com a API

A análise recebe um único objeto:

```json
{
  "job_id": "123e4567-e89b-42d3-a456-426614174000",
  "video_url_or_path": "s3://BUCKET/uploads/user/uuid/video.mp4",
  "style_config": {},
  "duration_preset": "medium"
}
```

Para manter chaves seguras, `job_id` aceita de 1 a 128 caracteres: letras,
números, ponto, underscore e hífen.

Depois da análise, o worker publica `AWAITING_TITLES` e `drafts` no Redis. A API
grava as edições em `job:{job_id}:title_overrides` e dispara `cutclip-render`
com `{"job_id": "..."}`. O job de render relê as títulos aprovadas e só então
renderiza no Kaggle.

### Objetos produzidos

```text
projects/{job_id}/artifacts/analysis.json
projects/{job_id}/artifacts/candidate_pool.json
projects/{job_id}/output/01_clips_verticais/{filename}
projects/{job_id}/output/02_xml_premiere_davinci/{filename}
projects/{job_id}/output/03_legendas_ass/{filename}
projects/{job_id}/cutclip-{job_id}.zip
projects/{job_id}/result.json
```

O ZIP tem entradas `mp4/` e `xml/`, compatíveis com a API. As chaves são
determinísticas/idempotentes e `result.json` é o último objeto enviado. Cada
execução usa scratch temporário e publica `FAILED` no Redis em caso de erro. O
objeto de origem no B2 nunca é apagado automaticamente — use lifecycle.

## Testes

```bash
pytest
```

Os testes mockam Redis, Whisper, YOLOv8 e o cliente Anthropic — rodam sem
GPU e sem chave de API real. Renderização de vídeo de ponta a ponta (FFmpeg
NVENC, modelos baixados de verdade) precisa ser validada numa máquina com
GPU.
