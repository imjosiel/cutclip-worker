# Container GPU do CutClip Worker (Whisper + YOLOv8 + FFmpeg NVENC)
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-dev \
    ffmpeg \
    fonts-dejavu \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY . .

ENV OUTPUT_DIR=/data/output
ENV MODEL_CACHE_DIR=/data/models

CMD ["python3", "worker.py"]
