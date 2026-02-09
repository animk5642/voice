# Use standard Python CUDA image instead of NVIDIA's
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
  apt-get install -y ffmpeg && \
  rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip

# Fix filelock version conflict, then install faster-whisper
RUN pip install --no-cache-dir "filelock>=3.9,<3.14" "huggingface_hub>=0.20,<0.25"
RUN pip install --no-cache-dir faster-whisper fastapi uvicorn python-multipart

WORKDIR /app

COPY server.py .

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
