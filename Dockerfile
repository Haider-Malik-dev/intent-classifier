FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU wheels keep the image around 1 GB instead of several GB with CUDA libraries.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

RUN useradd --create-home appuser
USER appuser

# Weights are not baked into the image; mount a trained model directory here.
ENV INTENTCLF_MODEL_DIR=/model
EXPOSE 8000

CMD ["uvicorn", "intentclf.api:app", "--host", "0.0.0.0", "--port", "8000"]
