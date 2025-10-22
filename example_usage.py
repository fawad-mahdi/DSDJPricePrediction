"""Example usage of the Price Prediction API.

This script demonstrates how to interact with the API programmatically.
"""
import requests
import json
from typing import Dict, List


class PricePredictionClient:
    """Client for interacting with the Price Prediction API."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        """Initialize the client.

        Args:
            base_url: Base URL of the API
        """
        self.base_url = base_url.rstrip('/')

    def health_check(self) -> Dict:
        """Check if the API is healthy and model is loaded.

        Returns:
            Health status dictionary
        """
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

    def predict(self,
                name: str,
                item_condition_id: int,
                shipping: int,
                category_name: str = None,
                brand_name: str = None,
                item_description: str = None) -> float:
        """Predict price for a single item.

        Args:
            name: Product name
            item_condition_id: Condition (1-5)
            shipping: 0 (buyer pays) or 1 (seller pays)
            category_name: Category in format "Main/Sub1/Sub2"
            brand_name: Brand name
            item_description: Product description

        Returns:
            Predicted price
        """
        item = {
            "name": name,
            "item_condition_id": item_condition_id,
            "shipping": shipping,
            "category_name": category_name,
            "brand_name": brand_name,
            "item_description": item_description
        }

        response = requests.post(f"{self.base_url}/predict", json=item)
        response.raise_for_status()
        return response.json()['predicted_price']

    def predict_batch(self, items: List[Dict]) -> List[float]:
        """Predict prices for multiple items.

        Args:
            items: List of item dictionaries

        Returns:
            List of predicted prices
        """
        response = requests.post(
            f"{self.base_url}/predict/batch",
            json={"items": items}
        )
        response.raise_for_status()
        return [pred['predicted_price'] for pred in response.json()['predictions']]


def main():
    """Example usage."""
    print("=" * 60)
    print("Price Prediction API - Example Usage")
    print("=" * 60)

    # Initialize client
    client = PricePredictionClient()

    # 1. Health check
    print("\n1. Checking API health...")
    try:
        health = client.health_check()
        print(f"   Status: {health['status']}")
        print(f"   Model loaded: {health['model_loaded']}")
        if health['model_loaded']:
            print(f"   Model type: {health['model_info']['model_type']}")
    except Exception as e:
        print(f"   Error: {e}")
        print("\n   Make sure the API is running: python api/main.py")
        return

    # 2. Single prediction - Electronics
    print("\n2. Predicting price for Nike running shoes...")
    try:
        price = client.predict(
            name="Nike Air Max 2019 Running Shoes",
            item_condition_id=2,
            category_name="Men/Shoes/Athletic",
            brand_name="Nike",
            shipping=0,
            item_description="Gently used Nike Air Max running shoes. Size 10. "
                           "Good condition with minor wear on soles."
        )
        print(f"   Predicted price: ${price:.2f}")
    except Exception as e:
        print(f"   Error: {e}")

    # 3. Single prediction - Electronics
    print("\n3. Predicting price for iPhone case...")
    try:
        price = client.predict(
            name="Apple iPhone 12 Silicone Case",
            item_condition_id=1,
            category_name="Electronics/Cell Phones & Accessories/Cases",
            brand_name="Apple",
            shipping=1,
            item_description="Brand new Apple silicone case for iPhone 12. "
                           "Still in original packaging, never opened."
        )
        print(f"   Predicted price: ${price:.2f}")
    except Exception as e:
        print(f"   Error: {e}")

    # 4. Batch prediction
    print("\n4. Batch prediction for multiple items...")
    try:
        items = [
            {
                "name": "Vintage Band T-Shirt",
                "item_condition_id": 3,
                "category_name": "Men/Tops/T-shirts",
                "brand_name": "unknown",
                "shipping": 1,
                "item_description": "Vintage rock band t-shirt from the 90s"
            },
            {
                "name": "PINK Victoria's Secret Leggings",
                "item_condition_id": 1,
                "category_name": "Women/Athletic Apparel/Pants, Tights, Leggings",
                "brand_name": "PINK",
                "shipping": 0,
                "item_description": "Brand new PINK leggings, never worn"
            },
            {
                "name": "PlayStation 4 Game - Call of Duty",
                "item_condition_id": 2,
                "category_name": "Electronics/Video Games & Consoles/Games",
                "brand_name": "Sony",
                "shipping": 1,
                "item_description": "Used PS4 game in good condition with original case"
            }
        ]

        prices = client.predict_batch(items)

        for i, (item, price) in enumerate(zip(items, prices), 1):
            print(f"   Item {i}: {item['name']}")
            print(f"           Predicted: ${price:.2f}")
    except Exception as e:
        print(f"   Error: {e}")

    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
