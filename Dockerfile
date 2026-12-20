# The prediction API (src/api/app.py).
#
# Build:  docker build -t market-pipeline-api .
# Run:    docker run -p 8000:8000 -v "$(pwd)/data/models:/app/data/models:ro" market-pipeline-api
# Check:  python -m src.api.smoke_test --url http://localhost:8000 --retries 15
#
# The model is not baked into the image: mount data/models (written by
# python -m src.models.train) and the newest version folder is served. Set
# MODEL_DIR to serve a specific one. See src/api/loader.py for every setting.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime, which the slim image leaves out
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# dependencies first, so a code change does not reinstall them
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/ src/

# run as a normal user, never root
RUN useradd --create-home --uid 1000 app \
    && mkdir -p data/models \
    && chown -R app:app data
USER app

# cloud platforms (e.g. Cloud Run) set PORT; 8000 otherwise
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn src.api.app:app --host 0.0.0.0 --port \"$PORT\""]
