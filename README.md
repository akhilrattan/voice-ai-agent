# Joi voice assistant

The Render Blueprint in `render.yaml` deploys the single-owner web app from
`main`. The Docker build uses the repository root. FastAPI serves the UI in
`voice-agent-frontend` and the API on one origin. Use username `joi` and the
generated `JOI_PASSWORD` from Render. Only GET /health is public.

Speech recognition and playback use browser capabilities. Your browser may
send audio to its speech provider. Chat and search use OpenRouter and Tavily
and may consume paid credits. Chat history and PDF uploads are shared within
the running process and lost on restart. Keep the password private.

## Local use

See [backend setup](backend/README.md). For optional persistent memory and
semantic PDF search, install `pip install -r requirements-memory.txt` from
`backend` in the local app environment and set `JOI_LOCAL_MEMORY=true`.
This downloads a sentence embedding model, stores facts and documents locally
and makes extra LLM calls for summaries and fact extraction. Leave it off on
Render. The hosted image excludes the local database and memory files.
