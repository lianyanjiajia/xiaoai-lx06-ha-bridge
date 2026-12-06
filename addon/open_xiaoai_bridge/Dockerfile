FROM python:3.11-slim

ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends curl bzip2 ca-certificates libspeexdsp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir websockets aiohttp sherpa-onnx numpy
RUN mkdir -p /models /models/sensevoice && \
    curl -sL https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2 | tar -xjf - -C /models --strip-components=1 && \
    curl -sL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 | tar -xjf - -C /models/sensevoice --strip-components=1 && \
    curl -sL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx -o /models/silero_vad.onnx

COPY server.py /server.py
CMD ["python3", "-u", "/server.py"]
