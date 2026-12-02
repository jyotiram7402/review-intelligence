FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu .

COPY configs ./configs
COPY data/samples ./data/samples

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501

CMD ["uvicorn", "review_intel.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
