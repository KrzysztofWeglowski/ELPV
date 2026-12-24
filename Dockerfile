FROM python:3.13-slim

WORKDIR /app

# Bez PyTorch i CUDA - tylko onnxruntime + lekkie zaleznosci
RUN pip install --no-cache-dir \
    onnxruntime==1.23.2 \
    fastapi==0.128.0 \
    "uvicorn==0.38.0" \
    python-multipart==0.0.20 \
    pillow==12.1.0 \
    numpy==2.4.0

COPY src/preprocess.py src/preprocess.py
COPY src/api.py src/api.py
COPY models/ models/
COPY results/model_info.json results/model_info.json

ENV MODEL_VARIANT=fp32

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
