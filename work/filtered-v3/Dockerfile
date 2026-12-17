FROM python:3.12-slim AS dependencies
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
RUN pip install --no-cache-dir --only-binary=:all: numpy==2.2.6 tifffile==2025.6.11 imagecodecs==2025.3.30 onnxruntime==1.23.2
RUN pip install --no-cache-dir --only-binary=:all: xmltodict==0.15.1
FROM dependencies AS inference
WORKDIR /opt/warp
COPY runtime.py model.onnx model.h5 bundle.json ./
USER 10001:10001
ENTRYPOINT ["python", "/opt/warp/runtime.py"]
