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

## Workflow cloud (Render + B2 + Groq + Kaggle)

O modo cloud é aditivo: `worker.py`, a fila Redis, os caminhos locais e o
`Dockerfile` CUDA continuam sendo o modo legado. O entrypoint cloud é
`workflow.py`, com o flow `cutclip-worker/process_video` e a função Python
`process_video(ctx, job)`. Esse caminho força `RENDER_PROVIDER=kaggle` e
`TRANSCRIBE_PROVIDER=groq`, desliga o fallback para Faster-Whisper no Render e
não instala torch/CUDA/Ultralytics na imagem de orquestração. `TITLE_PROVIDER`
continua configurável (`none` ou `hy4`).

### Variáveis e deploy

Preencha as variáveis do `.env.example` no serviço Render, principalmente:

- Redis atual (`REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD`, `REDIS_TLS`), usado
  somente para `SET job:{id}:status` e `PUBLISH` de progresso;
- B2/S3 (`S3_ENDPOINT`, `S3_REGION`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`,
  `S3_SECRET_ACCESS_KEY` e `S3_FORCE_PATH_STYLE=true`);
- Groq (`GROQ_API_KEY`) e Kaggle (`KAGGLE_USERNAME`, `KAGGLE_API_TOKEN`);
- LLM da Stage 2 e, opcionalmente, autenticação do OpenCode para Hy4.

No Render Dashboard, crie um **Workflow**, escolha **Docker**, aponte
`Dockerfile Path` para `./Dockerfile.cloud` e use o Start Command
`./start-cloud.sh` (obrigatório para Workflows Docker, mesmo havendo `CMD`). A
imagem contém Python 3.12, FFmpeg/ffprobe com libass, fontes, Node 22 e OpenCode
CLI. O arquivo CUDA antigo continua em `Dockerfile` para o worker local.

Para Hy4, o start script provisiona `auth.json` a partir de
`OPENCODE_AUTH_JSON` ou de `/etc/secrets/opencode-auth.json`, sem logar o
segredo. Credenciais B2 ficam somente no orquestrador: o dataset/notebook do
Kaggle recebe vídeo, pool e código, não as variáveis S3.

### Integração com a API

Ao chamar `POST /v1/flow-runs` para o slug `cutclip-worker/process_video`, o
argumento `input` contém **um único dict** (não quatro argumentos posicionais):

```json
{
  "input": [{
    "job_id": "123e4567-e89b-42d3-a456-426614174000",
    "video_url_or_path": "s3://BUCKET/projects/originais/video.mp4",
    "style_config": {},
    "duration_preset": "medium"
  }]
}
```

Para manter as chaves e o scratch seguros, o `job_id` cloud aceita de 1 a 128
caracteres: letras, números, ponto, underscore e hífen (UUIDs são aceitos).

Depois da análise, o worker publica `AWAITING_TITLES` e `drafts` no Redis e o
flow suspende em `titles-approved`. A API aprova pelo endpoint
`POST /v1/flow-runs/{flowRunId}/signals/titles-approved`:

```json
{
  "payload": {
    "job_id": "123e4567-e89b-42d3-a456-426614174000",
    "titles": {"cand_01": "Título aprovado"}
  }
}
```

O resume pode acontecer em outra instância e com `/tmp` vazio. Por isso o
estado do flow guarda apenas URIs B2 e metadados pequenos; fonte e
`candidate_pool.json` são baixados novamente no render. Uma fonte local legada
é copiada para B2 na análise antes de qualquer suspensão. O objeto B2 original
nunca é apagado — a retenção deve ser configurada por lifecycle.

### Objetos produzidos

```text
projects/{job_id}/artifacts/candidate_pool.json
projects/{job_id}/output/01_clips_verticais/{filename}
projects/{job_id}/output/02_xml_premiere_davinci/{filename}
projects/{job_id}/output/03_legendas_ass/{filename}
projects/{job_id}/cutclip-{job_id}.zip
projects/{job_id}/result.json
```

O ZIP tem entradas `mp4/` e `xml/`, compatíveis com o consumo atual da API. O
upload é recursivo e usa chaves determinísticas/idempotentes; `result.json` é
sempre o último objeto enviado. Cada step usa scratch temporário próprio, com
limpeza em sucesso ou falha. `COMPLETED` é publicado em um step separado do
render, portanto retry de uma falha de publicação no Redis não rerenderiza.
Falhas de análise/render publicam `FAILED` antes de propagar a exceção. Não há
callback HTTP nem deleção do original B2 nesta rodada.

## Testes

```bash
pytest
```

Os testes mockam Redis, Whisper, YOLOv8 e o cliente Anthropic — rodam sem
GPU e sem chave de API real. Renderização de vídeo de ponta a ponta (FFmpeg
NVENC, modelos baixados de verdade) precisa ser validada numa máquina com
GPU.
