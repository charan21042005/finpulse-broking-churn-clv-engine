# Step 1: Start from a supported Python runtime and install native tree-library support.
FROM python:3.11-slim

# Keep Python output visible in container logs and avoid stale bytecode files.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

# LightGBM uses the OpenMP runtime; install it before Python packages.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Step 2: Install only serving dependencies; notebook-only packages stay outside the image.
WORKDIR /app
COPY requirements-serving.txt ./requirements-serving.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements-serving.txt

# Step 3: Copy API/UI source and the small report needed for policy-version display.
COPY --chown=10001:10001 src ./src
COPY --chown=10001:10001 models/artifacts/day08_nba_report.json ./models/artifacts/day08_nba_report.json

# The named Compose volume mounts here and is initialized with this app user's permissions.
RUN mkdir -p /var/lib/finpulse \
    && chown -R 10001:10001 /var/lib/finpulse /app
USER 10001:10001

# API and Streamlit share the image but run as separate Compose services.
EXPOSE 8000 8501
