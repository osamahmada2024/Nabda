from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    PROJECT_NAME: str = "Nabda Intelligence"
    PROJECT_DESCRIPTION: str = "Nabda heart disease screening dashboard powered by FastAPI and a recall-first SVM model."
    PROJECT_VERSION: str = "1.0.0"
    MODEL_DIR: str = "saved_models"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()
