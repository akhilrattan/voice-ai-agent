FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENABLE_LOCAL_VOICE=false

WORKDIR /app

COPY backend/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY backend/main_api.py backend/hosted.py ./
COPY backend/doc/*.py ./doc/
COPY backend/web_search/*.py ./web_search/
COPY backend/llm/*.py ./llm/
COPY voice-agent-frontend/ /voice-agent-frontend/
RUN mkdir -p audio_responses

EXPOSE 8000
CMD ["sh", "-c", "uvicorn hosted:app --host 0.0.0.0 --port ${PORT:-8000}"]
