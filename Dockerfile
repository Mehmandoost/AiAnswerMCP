FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y build-essential \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

COPY . .

ENV AUDIOSOCKET_HOST=0.0.0.0
ENV AUDIOSOCKET_PORT=9092
ENV GREETING_AUDIO_PATH=/greeting/greeting.wav

CMD ["python", "main.py"]
