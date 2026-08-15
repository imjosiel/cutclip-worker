# Container GPU para o OpusClip Worker (Whisper + YOLOv8 + FFmpeg NVENC)
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

# Instalar Python 3.12, FFmpeg e dependências de mídia
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-dev \
    ffmpeg \
    git \
    wget \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instalar dependências Python
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copiar arquivos do worker
COPY . .

# Comando de inicialização do worker
CMD ["python3", "worker.py"]
