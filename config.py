"""Configuração centralizada via variáveis de ambiente.

Nenhum caminho de arquivo ou host fica hardcoded no código — tudo aqui tem um
default sensato para desenvolvimento local e pode ser sobrescrito por env var
em qualquer ambiente (container, GPU dedicada, CI).
"""
import os
from pathlib import Path

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
QUEUE_NAME = os.getenv("QUEUE_NAME", "opusclip:media_jobs")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5")

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./output")).resolve()
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", "./models")).resolve()

WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
# "auto" tenta CUDA e cai pra CPU automaticamente se indisponível.
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")

YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")

# Vazio = deixa o Pillow escolher (tenta DejaVu Sans Bold, cai pro font padrão).
FONT_PATH = os.getenv("FONT_PATH", "")

TARGET_CLIP_MIN_SEC = float(os.getenv("TARGET_CLIP_MIN_SEC", "4"))
TARGET_CLIP_MAX_SEC = float(os.getenv("TARGET_CLIP_MAX_SEC", "120"))
