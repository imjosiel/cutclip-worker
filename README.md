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

## Testes

```bash
pytest
```

Os testes mockam Redis, Whisper, YOLOv8 e o cliente Anthropic — rodam sem
GPU e sem chave de API real. Renderização de vídeo de ponta a ponta (FFmpeg
NVENC, modelos baixados de verdade) precisa ser validada numa máquina com
GPU.
