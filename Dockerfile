FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    libxcb1 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1 torchvision==0.20.1

RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn>=0.30.0" \
    "pydantic>=2.0.0" \
    "python-docx>=1.1.0" \
    "PyPDF2>=3.0.1" \
    "python-multipart>=0.0.9" \
    "pillow>=10.0.0" \
    "numpy>=1.26.0" \
    "pymupdf>=1.24.0" \
    "rapidocr-onnxruntime>=1.2.0" \
    && (pip uninstall -y opencv-python || true) \
    && pip install --no-cache-dir --force-reinstall "opencv-python-headless>=4.8.0" \
    && python -c "import cv2, torch, torchvision, rapidocr_onnxruntime, pymupdf; print('DOCKER_ML_OK')"

COPY . /app

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
