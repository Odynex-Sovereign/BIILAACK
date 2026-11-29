FROM python:3.11-slim

# Prevent Python from writing .pyc files and force unbuffered logs for Fly.io console
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/sdk

WORKDIR /app

# Upgrade pip and install CPU-only PyTorch + web server dependencies first (cached layer)
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy package metadata and SDK source code
COPY pyproject.toml README.md ./
COPY sdk ./sdk

# Install the biilaack package without re-downloading dependencies
RUN pip install --no-cache-dir --no-deps .

# Fly.io routes external traffic to internal_port 8080
EXPOSE 8080

# Run with 1 worker to keep PyTorch RAM footprint well under 1GB
CMD ["uvicorn", "biilaack.server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
