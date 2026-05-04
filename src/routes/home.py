from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from src.models import HeartPredictionRequest, get_heart_prediction_form
from src.controllers import HomeController
from src.services import HeartDiseaseService
from src.core import PROJECT_ROOT

router = APIRouter()

TEMPLATES_DIR = PROJECT_ROOT / "src" / "views" / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Initialize Service and Controller
service = HeartDiseaseService(PROJECT_ROOT)
controller = HomeController(service)

@router.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    context = controller.get_home_page(request)
    return templates.TemplateResponse("index.html", context)

@router.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    payload: HeartPredictionRequest = Depends(get_heart_prediction_form),
) -> HTMLResponse:
    context = controller.process_prediction(request, payload.model_dump())
    return templates.TemplateResponse("index.html", context)

@router.get("/health", response_class=JSONResponse)
async def health() -> JSONResponse:
    return JSONResponse(controller.get_health_status())
