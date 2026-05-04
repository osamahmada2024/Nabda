from fastapi import Request
from src.services import HeartDiseaseService
from src.core import settings

class HomeController:
    def __init__(self, service: HeartDiseaseService):
        self.service = service

    def get_home_page(self, request: Request) -> dict:
        context = self.service.get_page_context()
        context["request"] = request
        return context

    def process_prediction(self, request: Request, payload_dict: dict) -> dict:
        context = self.service.get_page_context()
        context["request"] = request
        context["form_values"] = payload_dict
        context["prediction"] = self.service.predict(payload_dict)
        return context

    def get_health_status(self) -> dict:
        return {
            "status": "ok", 
            "project": settings.PROJECT_NAME,
            "version": settings.PROJECT_VERSION,
            "model": self.service.best_model["name"], 
            "recall_1": self.service.best_model["recall_1"]
        }
