# Start from a specific slim base image (slide 48)
FROM python:3.13-slim

WORKDIR /app

# Install dependencies first, so this layer is cached (slide 48)
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# Copy only the inference code, no training data (slide 48)
COPY pyproject.toml .
COPY src/ src/
COPY flower_web.py .
RUN pip install --no-cache-dir --no-deps .

# Configuration through environment variables (slide 48)
ENV HF_REPO_ID=Hanae-Ahalit/flower-classifier \
    MODEL_PATH=/app/models/flower_model.keras \
    CLASS_NAMES_PATH=/app/models/class_names.json \
    PORT=8000

# Do not run as root (slide 74)
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Shell form so $PORT is read; cloud platforms set PORT themselves
CMD ["sh", "-c", "exec uvicorn flower_web:app --host 0.0.0.0 --port ${PORT}"]