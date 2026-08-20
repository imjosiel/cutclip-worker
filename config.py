"""Configuração centralizada via variáveis de ambiente.

Nenhum caminho de arquivo ou host fica hardcoded no código — tudo aqui tem um
default sensato para desenvolvimento local e pode ser sobrescrito por env var
em qualquer ambiente (container, GPU dedicada, CI).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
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

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./output")).resolve()
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", "./models")).resolve()

WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
# "auto" tenta CUDA e cai pra CPU automaticamente se indisponível.
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")

YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")

# Vazio = deixa o Pillow escolher (tenta DejaVu Sans Bold, cai pro font padrão).
FONT_PATH = os.getenv("FONT_PATH", "")

TARGET_CLIP_MIN_SEC = float(os.getenv("TARGET_CLIP_MIN_SEC", "15"))
TARGET_CLIP_MAX_SEC = float(os.getenv("TARGET_CLIP_MAX_SEC", "120"))
