FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first to keep image small and fast
RUN pip install --no-cache-dir torch --index-url https://pytorch.org

COPY pyproject.toml README.md ./
COPY sdk ./sdk

RUN pip install --no-cache-dir .

EXPOSE 8080

CMD ["uvicorn", "biilaack.server:app", "--host", "0.0.0.0", "--port", "8080"]
