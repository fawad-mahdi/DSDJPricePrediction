"""Pydantic schemas for API request and response validation."""
from pydantic import BaseModel, Field, validator
from typing import Optional


class PredictionRequest(BaseModel):
    """Request schema for price prediction."""

    name: str = Field(..., description="Product name/title")
    item_condition_id: int = Field(..., ge=1, le=5, description="Item condition (1-5)")
    category_name: Optional[str] = Field(None, description="Category in format Main/Sub1/Sub2")
    brand_name: Optional[str] = Field(None, description="Brand name")
    shipping: int = Field(..., ge=0, le=1, description="Shipping fee (0=buyer pays, 1=seller pays)")
    item_description: Optional[str] = Field(None, description="Product description")

    @validator('category_name', 'brand_name', 'item_description', pre=True, always=True)
    def empty_str_to_none(cls, v):
        """Convert empty strings to None."""
        if v == "":
            return None
        return v

    class Config:
        schema_extra = {
            "example": {
                "name": "Nike Air Max Running Shoes",
                "item_condition_id": 2,
                "category_name": "Men/Shoes/Athletic",
                "brand_name": "Nike",
                "shipping": 0,
                "item_description": "Gently used Nike Air Max running shoes in excellent condition. "
                                   "Size 10. Minor wear on soles."
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for price prediction."""

    predicted_price: float = Field(..., description="Predicted price in USD")
    confidence_interval: Optional[dict] = Field(None, description="Confidence interval (if available)")

    class Config:
        schema_extra = {
            "example": {
                "predicted_price": 45.50,
                "confidence_interval": None
            }
        }


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: str
    model_loaded: bool
    model_info: Optional[dict] = None


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions."""

    items: list[PredictionRequest] = Field(..., description="List of items to predict prices for")

    class Config:
        schema_extra = {
            "example": {
                "items": [
                    {
                        "name": "Nike Air Max Running Shoes",
                        "item_condition_id": 2,
                        "category_name": "Men/Shoes/Athletic",
                        "brand_name": "Nike",
                        "shipping": 0,
                        "item_description": "Gently used Nike Air Max running shoes."
                    },
                    {
                        "name": "iPhone Case",
                        "item_condition_id": 1,
                        "category_name": "Electronics/Cell Phones & Accessories/Cases",
                        "brand_name": "Apple",
                        "shipping": 1,
                        "item_description": "Brand new iPhone case, never used."
                    }
                ]
            }
        }


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""

    predictions: list[PredictionResponse] = Field(..., description="List of predictions")
