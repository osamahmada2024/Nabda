FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY saved_models ./saved_models
COPY heart.csv ./heart.csv

EXPOSE 8000

# Railway passes $PORT environment variable. Fallback to 8000 for local development.
CMD sh -c "uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"
