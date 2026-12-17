FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ffmpeg \
    libsndfile1 \
    portaudio19-dev \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN git clone --depth 1 --branch v1.5.1 https://github.com/fishaudio/fish-speech.git /app/fish-speech

WORKDIR /app/fish-speech

RUN pip install --no-cache-dir -e . && \
    pip install --no-cache-dir runpod huggingface_hub hf_transfer soundfile

# Pre-download Fish Speech 1.5 weights (~1.47 GB) so cold starts do not hit Hugging Face
RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download('fishaudio/fish-speech-1.5', local_dir='checkpoints/fish-speech-1.5')"

# Pre-bake clean 14s voice references (es, en, fr) and their transcripts
RUN mkdir -p references/es references/en references/fr && \
    curl -fsSL "https://raw.githubusercontent.com/xvimnt/portfolio_webgl_motion/main/public/sounds/xavi_voice_14s.wav" -o references/es/ref.wav && \
    curl -fsSL "https://raw.githubusercontent.com/xvimnt/portfolio_webgl_motion/main/public/sounds/xavi_en_14s.wav" -o references/en/ref.wav && \
    curl -fsSL "https://raw.githubusercontent.com/xvimnt/portfolio_webgl_motion/main/public/sounds/xavi_fr_14s.wav" -o references/fr/ref.wav && \
    printf '%s' "Hola, estoy grabando esta muestra para entrenar un modelo con mi voz natural. ¿Te has fijado en cómo cambia el ritmo cuando contamos una historia? El martes 14 de octubre a las nueve y media de la mañana" > references/es/ref.lab && \
    printf '%s' "Hello, I am recording this audio sample to capture the natural tone and rhythm of my voice. Have you ever noticed how differently we speak when we ask a question versus when we tell an exciting story?" > references/en/ref.lab && \
    printf '%s' "Bonjour, j'enregistre cet échantillon audio afin de capturer le timbre naturel et la mélodie de ma voix. Avez-vous déjà remarqué à quel point notre intonation change" > references/fr/ref.lab

COPY handler.py /app/fish-speech/handler.py

CMD ["python3", "-u", "/app/fish-speech/handler.py"]
