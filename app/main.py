import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from app.api.routes import router
from app.core.config import get_settings, BASE_DIR
from app.core.logging import configure_logging
from app.rag.vectorstore import get_vectorstore
from app.rag.workflow import llm
from app.services.audit import init_db
from app.services.cache import get_cache_service


configure_logging()
logger = logging.getLogger(__name__)
settings = get_settings()
init_db()


def _warmup_clients() -> None:
    try:
        get_cache_service().get_status()
        llm()
        get_vectorstore()
        logger.info("Warmup complete: LLM, Pinecone vectorstore, and cache initialized.")
    except Exception as exc:
        logger.warning("Background warmup skipped: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warmup_clients, daemon=True).start()
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
app.include_router(router)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    css_mtime = int((BASE_DIR / "static" / "css" / "style.css").stat().st_mtime)
    js_mtime = int((BASE_DIR / "static" / "js" / "app.js").stat().st_mtime)
    asset_v = max(css_mtime, js_mtime)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"app_name": settings.app_name, "asset_v": asset_v},
    )
