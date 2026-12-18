# Orquestração Render Workflow (sem CUDA): transcrição na Groq e render no Kaggle.
FROM node:22-bookworm-slim AS node22

FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OUTPUT_DIR=/tmp/cutclip-output \
    MODEL_CACHE_DIR=/tmp/cutclip-models \
    RENDER_PROVIDER=kaggle \
    TRANSCRIBE_PROVIDER=groq \
    TRANSCRIBE_LOCAL_FALLBACK=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    libass9 \
    fonts-dejavu-core \
    fonts-liberation \
    libatomic1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# Node 22 + OpenCode CLI 1.x (compatível com auth.json e com o comando Hy4 atual).
COPY --from=node22 /usr/local/ /usr/local/
RUN node --version \
    && npm install -g opencode-ai \
    && npm cache clean --force

WORKDIR /app
COPY requirements-cloud.txt ./
RUN python -m pip install --no-cache-dir -r requirements-cloud.txt

COPY . .
RUN chmod +x /app/start-cloud.sh

CMD ["./start-cloud.sh"]
