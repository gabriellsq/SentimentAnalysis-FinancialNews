# ---- build stage: compilers live here only ----
FROM python:3.11-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH PIP_NO_CACHE_DIR=1
COPY requirements.txt .
# cpu (default): the CPU index makes pip pick torch "+cpu" wheels on linux/amd64 (no multi-GB CUDA libs).
# cuda: the same torch version from PyPI, which brings NVIDIA's CUDA 13.2 libraries (linux/amd64 only).
ARG TORCH=cpu
RUN if [ "$TORCH" = cpu ]; then export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu; fi \
    && pip install -r requirements.txt

# ---- drift job image: Evidently + Postgres client, no torch (build with --target drift) ----
FROM python:3.11-slim AS drift
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements-drift.txt .
RUN pip install -r requirements-drift.txt
WORKDIR /app
COPY src ./src
COPY config ./config
RUN useradd --uid 10001 --no-create-home app
USER 10001
CMD ["python", "-m", "src.monitoring.drift"]

# ---- runtime stage ----
FROM python:3.11-slim
ENV PATH=/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_CACHE_DIR=/models \
    HF_HOME=/models
COPY --from=build /venv /venv
WORKDIR /app
COPY src ./src
COPY config ./config
COPY run_scheduler.py .
RUN useradd --uid 10001 --no-create-home app \
    && mkdir -p /app/data /models && chown -R 10001 /app/data /models
USER 10001
EXPOSE 8000
# Default process is the API. The scheduler runs the same image with: python run_scheduler.py
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
