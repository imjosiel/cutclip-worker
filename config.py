"""Configuração centralizada via variáveis de ambiente.

Nenhum caminho de arquivo ou host fica hardcoded no código — tudo aqui tem um
default sensato para desenvolvimento local e pode ser sobrescrito por env var
em qualquer ambiente (container, GPU dedicada, CI).
"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

# Secrets S3 vazios (workflow sem os secrets criados) não podem sombrear o .env
for _key in [k for k in os.environ if k.startswith("S3_") and not os.environ[k]]:
    del os.environ[_key]

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")
REDIS_TLS = os.getenv("REDIS_TLS", "").lower() == "true"
QUEUE_NAME = os.getenv("QUEUE_NAME", "opusclip:media_jobs")

# "anthropic" (padrão), "openai_compatible" (Groq, LM Studio, OpenRouter,
# vLLM, etc — backends com tool-calling nativo confiável) ou "ollama"
# (mesma API, mas sem forçar tool_choice: o parser de tool-call do Ollama
# descarta a resposta em silêncio com Qwen2.5 em prompts grandes, então
# pedimos JSON puro no prompt em vez disso).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Usados quando LLM_PROVIDER=openai_compatible ou LLM_PROVIDER=ollama.
# Groq:   LLM_BASE_URL=https://api.groq.com/openai/v1, LLM_API_KEY=<sua key da Groq>
# Ollama: LLM_BASE_URL=http://localhost:11434/v1, LLM_API_KEY pode ficar vazio
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "8192"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_TIMEOUT_SEC = float(os.getenv("LLM_TIMEOUT_SEC", "600"))

# Parâmetros extra enviados em cada chamada chat.completions.create.
# Ex.: na OpenRouter, modelos de raciocínio (nemotron) consomem todo o
# max_tokens em reasoning e respondem vazio; {"reasoning_effort": "none"}
# desliga isso. Vazio = não envia nada, mantém compatibilidade com Groq/Ollama.
try:
    LLM_EXTRA_BODY = json.loads(os.getenv("LLM_EXTRA_BODY", "{}") or "{}")
except (TypeError, ValueError):
    LLM_EXTRA_BODY = {}

# Provedor de reserva (opcional): se o principal recusar por cota, sumir do
# catálogo (404/410) ou cair (5xx/conexão), a seleção tenta o reserva uma
# vez antes de desistir. Ex. produção: NVIDIA NIM principal
# (integrate.api.nvidia.com, 40 req/min e 10 mil/dia no free) com
# OpenRouter free de reserva. Sem LLM_FALLBACK_BASE_URL+MODEL, sem reserva.
LLM_FALLBACK_BASE_URL = os.getenv("LLM_FALLBACK_BASE_URL", "")
LLM_FALLBACK_API_KEY = os.getenv("LLM_FALLBACK_API_KEY", "")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "")
try:
    LLM_FALLBACK_EXTRA_BODY = json.loads(os.getenv("LLM_FALLBACK_EXTRA_BODY", "{}") or "{}")
except (TypeError, ValueError):
    LLM_FALLBACK_EXTRA_BODY = {}

# Atalho de produção: com NVIDIA_API_KEY no ambiente, a NVIDIA vira o
# principal e o que já estava configurado em LLM_* (OpenRouter) vira a
# reserva — basta acrescentar a linha NVIDIA_API_KEY=<key> ao secret
# CUTCLIP_ENV, sem tocar nas outras variáveis. Sem a key, nada muda.
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
if NVIDIA_API_KEY and LLM_PROVIDER == "openai_compatible":
    if not LLM_FALLBACK_BASE_URL and LLM_BASE_URL and "integrate.api.nvidia.com" not in LLM_BASE_URL:
        LLM_FALLBACK_BASE_URL = LLM_BASE_URL
        LLM_FALLBACK_API_KEY = LLM_FALLBACK_API_KEY or LLM_API_KEY
        # O LLM_MODEL antigo pode ser um free já desativado; no OpenRouter a
        # reserva é o mesmo Nemotron, na variante :free.
        LLM_FALLBACK_MODEL = LLM_FALLBACK_MODEL or (
            "nvidia/nemotron-3.5-super-vl:free" if "openrouter" in LLM_BASE_URL else LLM_MODEL
        )
        LLM_FALLBACK_EXTRA_BODY = LLM_FALLBACK_EXTRA_BODY or {"reasoning_effort": "none"}
    LLM_BASE_URL = "https://integrate.api.nvidia.com/v1"
    LLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    LLM_API_KEY = NVIDIA_API_KEY
    LLM_EXTRA_BODY = LLM_EXTRA_BODY or {"reasoning_effort": "none"}

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./output")).resolve()
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploads")).resolve()
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", "./models")).resolve()

# --- Stage 1: transcrição (Groq cloud, com fallback local) ---
TRANSCRIBE_PROVIDER = os.getenv("TRANSCRIBE_PROVIDER", "local").lower()
# O legado mantém fallback para Faster-Whisper; a orquestração cloud desliga
# esse fallback para não exigir torch/CUDA no container sem GPU.
TRANSCRIBE_LOCAL_FALLBACK = os.getenv("TRANSCRIBE_LOCAL_FALLBACK", "true").lower() == "true"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_TRANSCRIBE_MODEL = os.getenv("GROQ_TRANSCRIBE_MODEL", "whisper-large-v3-turbo")
# Chunk curto o suficiente pra caber no limite de 25 MB do free tier.
GROQ_CHUNK_SEC = float(os.getenv("GROQ_CHUNK_SEC", "600"))
GROQ_CHUNK_OVERLAP_SEC = float(os.getenv("GROQ_CHUNK_OVERLAP_SEC", "5"))
GROQ_TRANSCRIBE_TIMEOUT_SEC = float(os.getenv("GROQ_TRANSCRIBE_TIMEOUT_SEC", "300"))

# Tempo máximo que o worker espera o usuário aprovar os títulos editados
# antes de desistir do job (padrão: 24h).
TITLE_APPROVAL_TIMEOUT_SEC = float(os.getenv("TITLE_APPROVAL_TIMEOUT_SEC", "86400"))

# "local" = Stage 3/4 na GPU da máquina; "kaggle" = dataset privado + notebook
# com T4 (o worker local só prepara/orquestra e baixa o resultado).
RENDER_PROVIDER = os.getenv("RENDER_PROVIDER", "local").lower()

# "hy4" = reescreve os títulos da Stage 2 com o modelo Hy4 flash free via
# OpenCode CLI antes da aprovação; "none" = mantém os títulos do LLM da Stage 2.
TITLE_PROVIDER = os.getenv("TITLE_PROVIDER", "none").lower()

# Stage 2.5: nota visual + capa pelo modelo multimodal. "auto" roda quando
# o provedor principal é openai_compatible (Nemotron VL); "off" desliga.
VISUAL_SCORING = os.getenv("VISUAL_SCORING", "auto").lower()

# Foco editorial padrão dos cortes/títulos. Cada job pode sobrescrever pelo
# campo `editorial_focus` do payload; string vazia desliga o foco (seleção neutra).
EDITORIAL_FOCUS = os.getenv(
    "EDITORIAL_FOCUS", "projeto de vida, ofertas e propósito do coração"
).strip()
EDITORIAL_FOCUS_MAX_LEN = 1000


def effective_editorial_focus(override: str | None = None) -> str:
    """Foco efetivo do job: None usa o default do ambiente; '' desliga."""
    if override is None:
        return EDITORIAL_FOCUS[:EDITORIAL_FOCUS_MAX_LEN]
    return override.strip()[:EDITORIAL_FOCUS_MAX_LEN]

# --- Kaggle (dataset privado + notebook com GPU para Stage 3/4) ---
KAGGLE_API_TOKEN = os.getenv("KAGGLE_API_TOKEN", "")
KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME", "")

WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
# "auto" tenta CUDA e cai pra CPU automaticamente se indisponível.
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")

YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")

# Vazio = deixa o Pillow escolher (tenta DejaVu Sans Bold, cai pro font padrão).
FONT_PATH = os.getenv("FONT_PATH", "")

TARGET_CLIP_MIN_SEC = float(os.getenv("TARGET_CLIP_MIN_SEC", "15"))
TARGET_CLIP_MAX_SEC = float(os.getenv("TARGET_CLIP_MAX_SEC", "120"))
