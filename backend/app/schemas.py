from typing import List, Optional

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query_image_id: int
    model: str = Field(default="resnet50", pattern="^(resnet50|mobilenetv3)$")
    top_k: int = Field(default=8, ge=1, le=50)


class SearchResult(BaseModel):
    id: int
    image_name: str
    image_url: str
    class_label: str
    distance: float


class SearchResponse(BaseModel):
    query_image_id: int
    query_image_url: str
    model: str
    latency_ms: float
    results: List[SearchResult]


class EvaluateRequest(BaseModel):
    model: str = Field(default="resnet50", pattern="^(resnet50|mobilenetv3|both)$")
    top_k: int = Field(default=5, ge=1, le=50)


class ConfusionMatrixResult(BaseModel):
    labels: List[str]
    matrix: List[List[int]]
    accuracy: float
    evaluated: int
    model: str
    average_latency_ms: float
    csv_url: Optional[str] = None
    json_url: Optional[str] = None
