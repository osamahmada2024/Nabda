# Nabda Intelligence (formerly PulseGuard AI)

A premium, minimalist heart disease screening dashboard built with a modern MVC FastAPI architecture, Docker, and a dynamic HTML/CSS frontend.

## Prerequisites

Before running the application, set up your environment variables:

```powershell
# Copy the example environment file
cp .env.example .env
```

## Run with Local Environment (Conda)

```powershell
conda activate stargan2_new
pip install -r requirements.txt
uvicorn src.main:app --reload
```

Open `http://127.0.0.1:8000`

## Run with Docker

```powershell
docker build -t nabda-ai .
docker run --rm -p 8000:8000 nabda-ai
```

Open `http://127.0.0.1:8000`

## Run with Docker Compose

```powershell
docker compose up --build
```

Open `http://127.0.0.1:8000`

## Deployment (Railway)

This repository is pre-configured for seamless deployment on **Railway.app**:
- `railway.toml` provides Infrastructure-as-Code settings.
- `Dockerfile` utilizes dynamic port binding via `$PORT`.
- `.dockerignore` and `.gitignore` ensure `.env` secrets are not uploaded.

## What is included

- Clean **MVC Architecture** (`src/models`, `src/controllers`, `src/routes`, `src/services`).
- Data validation using **Pydantic**.
- Zero-JavaScript premium UI (HTML/CSS) featuring 3D SVG animations.
- FastAPI backend with saved-model inference (Recall-first).
- Dockerized and Cloud-ready runtime.
