# api.py
from typing import List, Optional, Dict, Any, Callable
from fastapi import FastAPI, Header, HTTPException, Depends, status, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from datetime import datetime
import os

# Optional JWT support (pyjwt). If not installed, JWT-based auth will return a clear error.
try:
    import jwt  
except Exception:
    jwt = None  

app = FastAPI(
    title=os.getenv("APP_TITLE", "Pipeline API"),
    description=os.getenv("APP_DESCRIPTION", "Pluggable scoring & alerts API"),
    version=os.getenv("APP_VERSION", "1.0.0"),
)

# ----------------------
# Utilities / config
# ----------------------
def _get_api_keys() -> Optional[List[str]]:
    raw = os.getenv("APP_API_KEYS")
    if not raw:
        # Default for local dev; override with real keys in production.
        return [os.getenv("APP_DEV_API_KEY", "devkey")]
    return [k.strip() for k in raw.split(",") if k.strip()]

# ----------------------
# Auth
# ----------------------
def validate_api_key(x_api_key: Optional[str] = Header(None)) -> Dict[str, str]:
    keys = _get_api_keys()
    if not keys:
        raise HTTPException(status_code=500, detail="API key configuration missing")
    if not x_api_key or x_api_key not in keys:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing or invalid X-API-Key")
    return {"auth_type": "api_key", "principal": x_api_key}

def validate_jwt(authorization: Optional[str] = Header(None)) -> Dict[str, str]:
    if jwt is None:
        raise HTTPException(status_code=500, detail="pyjwt not installed; install it to enable JWT auth")
    if not authorization:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Authorization header")
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid Authorization scheme")

    token = authorization.split(" ", 1)[1] 
    secret = os.getenv("APP_JWT_SECRET")
    public_key = os.getenv("APP_JWT_PUBLIC_KEY")
    if not secret and not public_key:
        raise HTTPException(status_code=500, detail="JWT verification not configured (APP_JWT_SECRET or APP_JWT_PUBLIC_KEY)")

    try:
        if secret:
            payload = jwt.decode(token, secret, algorithms=[os.getenv("APP_JWT_ALG", "HS256")])
        else:
            payload = jwt.decode(token, public_key, algorithms=[os.getenv("APP_JWT_ALG", "RS256")])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

    sub = payload.get("sub") or payload.get("user") or payload.get("uid")
    return {"auth_type": "jwt", "principal": str(sub) if sub else "unknown"}

async def require_auth(authorization: Optional[str] = Header(None), x_api_key: Optional[str] = Header(None)) -> Dict[str, str]:
    # prefer JWT if both provided
    if authorization:
        return validate_jwt(authorization)
    if x_api_key:
        return validate_api_key(x_api_key)
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing credentials")

# ----------------------
# Schemas
# ----------------------
class ScoreItem(BaseModel):
    id: str
    features: Dict[str, Any]

class ScoreBatchRequest(BaseModel):
    items: List[ScoreItem]
    model: Optional[str] = Field(None, description="Model identifier to use for scoring")

class ScoreResult(BaseModel):
    id: str
    score: float
    metadata: Optional[Dict[str, Any]] = None

class ScoreBatchResponse(BaseModel):
    results: List[ScoreResult]
    processed_at: datetime

class Alert(BaseModel):
    id: str
    title: str
    description: Optional[str]
    severity: Optional[str] = Field("low", description="low|medium|high")
    status: Optional[str] = Field("open", description="open|acknowledged|closed")
    source: Optional[str]
    created_at: datetime

class PaginatedAlerts(BaseModel):
    items: List[Alert]
    page: int
    page_size: int
    total: int

class ModelInfo(BaseModel):
    id: str
    name: str
    version: str
    description: Optional[str]
    created_at: datetime

# ----------------------
# Pluggable backends (defaults raise 501)
# ----------------------
async def _score_not_implemented(*args, **kwargs):
    raise HTTPException(status_code=501, detail="Scoring backend not configured. Override get_score_handler")

async def _alerts_not_implemented(*args, **kwargs):
    raise HTTPException(status_code=501, detail="Alerts store not configured. Override get_alerts_store")

async def _models_not_implemented(*args, **kwargs):
    raise HTTPException(status_code=501, detail="Models store not configured. Override get_models_store")

def get_score_handler() -> Callable:
    return _score_not_implemented  

def get_alerts_store():
    return _alerts_not_implemented

def get_models_store():
    return _models_not_implemented

# ----------------------
# Error handlers
# ----------------------
@app.exception_handler(HTTPException)
async def handle_http_exception(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})

@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": "Internal server error"})

# ----------------------
# Endpoints
# ----------------------
@app.post("/score/batch", response_model=ScoreBatchResponse, tags=["scoring"])
async def score_batch(
    req: ScoreBatchRequest,
    auth: Dict[str, str] = Depends(require_auth),
    score_handler: Callable = Depends(get_score_handler),
):
    """Score a batch. score_handler signature:
       async def score_handler(items: List[ScoreItem], model: Optional[str], ctx: Dict) -> List[ScoreResult]
    """
    results = await score_handler(req.items, req.model, {"auth": auth})
    return ScoreBatchResponse(results=results, processed_at=datetime.utcnow())

@app.get("/alerts", response_model=PaginatedAlerts, tags=["alerts"])
async def list_alerts(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=500),
    status: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    source: Optional[str] = Query(None),
    start_time: Optional[datetime] = Query(None),
    end_time: Optional[datetime] = Query(None),
    auth: Dict[str, str] = Depends(require_auth),
    alerts_store=Depends(get_alerts_store),
):
    filters = {"status": status, "severity": severity, "source": source, "start_time": start_time, "end_time": end_time}
    items, total = await alerts_store.list_alerts(filters=filters, page=page, page_size=page_size, ctx={"auth": auth})
    return PaginatedAlerts(items=items, page=page, page_size=page_size, total=total)

@app.post("/alerts", response_model=Alert, status_code=201, tags=["alerts"])
async def create_alert(alert: Alert, auth: Dict[str, str] = Depends(require_auth), alerts_store=Depends(get_alerts_store)):
    created = await alerts_store.create_alert(alert, ctx={"auth": auth})
    return created

@app.get("/alerts/{alert_id}", response_model=Alert, tags=["alerts"])
async def get_alert(alert_id: str, auth: Dict[str, str] = Depends(require_auth), alerts_store=Depends(get_alerts_store)):
    found = await alerts_store.get_alert(alert_id, ctx={"auth": auth})
    if not found:
        raise HTTPException(status_code=404, detail="Alert not found")
    return found

@app.get("/models", response_model=List[ModelInfo], tags=["models"])
async def list_models(auth: Dict[str, str] = Depends(require_auth), models_store=Depends(get_models_store)):
    return await models_store.list_models(ctx={"auth": auth})

@app.get("/models/{model_id}", response_model=ModelInfo, tags=["models"])
async def get_model(model_id: str, auth: Dict[str, str] = Depends(require_auth), models_store=Depends(get_models_store)):
    model = await models_store.get_model(model_id, ctx={"auth": auth})
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    return model

# ----------------------
# Health
# ----------------------
@app.get("/health", tags=["meta"])
async def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}
