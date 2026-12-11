from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from app.services.activity_service import (
    CreateActivityRequest
)

router = APIRouter()

@router.post("/activities", response_model=CreateActivityRequest, status_code=status.HTTP_201_CREATED)
def post_activity() # type: ignore