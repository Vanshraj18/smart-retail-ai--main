# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /app

# System deps required by opencv-contrib-python (libGL, glib) at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Generate demo data + train models at build time so the image is
# self-contained and works immediately on `docker run`.
RUN python scripts/generate_sample_data.py && python scripts/train_all_models.py

ENV API_KEY=change-me-in-production
ENV DISABLE_AUTH=false

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
