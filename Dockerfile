FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Serving needs only onnxruntime, not PyTorch, which keeps the image small.
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY static ./static
COPY models ./models

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn defect_inspection.api:app --host 0.0.0.0 --port ${PORT}"]
