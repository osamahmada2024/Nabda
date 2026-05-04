from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.core import settings, PROJECT_ROOT
from src.routes import home_router

app = FastAPI(
    title=settings.PROJECT_NAME,
    description=settings.PROJECT_DESCRIPTION,
    version=settings.PROJECT_VERSION,
)

app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "src" / "views" / "static"), name="static")

app.include_router(home_router)
