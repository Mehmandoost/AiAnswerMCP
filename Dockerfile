FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV AUDIOSOCKET_HOST=0.0.0.0
ENV AUDIOSOCKET_PORT=9092
ENV GREETING_AUDIO_PATH=/greeting/greeting.wav

CMD ["python", "main.py"]
