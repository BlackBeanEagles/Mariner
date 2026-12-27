FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HOME=/tmp
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 mariner && useradd --no-create-home --uid 10001 --gid mariner mariner
COPY requirements-service.txt constraints-linux.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-service.txt -c constraints-linux.txt && python -m pip check
COPY reports/phase5/export.json reports/phase5/
COPY runs/split_b/weights/best.onnx runs/split_b/weights/
COPY service/ service/
COPY smoke.py ./
USER 10001:10001
RUN python -c "from service.app import Detector, MODEL; Detector(MODEL)"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["python","smoke.py","--health"]
CMD ["python","-m","uvicorn","service.app:app","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log"]
