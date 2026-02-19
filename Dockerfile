FROM python:3.11-slim

WORKDIR /app

# System deps (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
  && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

ENV PORT=8000
EXPOSE 8000

# Ensure model exists (optional). If not, API will still start but scoring will error until trained.
# You can train during build if you want:
# RUN python src/train.py

CMD ["gunicorn", "-b", "0.0.0.0:8000", "src.app:app"]
