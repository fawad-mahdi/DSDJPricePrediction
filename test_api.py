"""Simple test script for the price prediction API."""
import requests
import json
import sys


def test_health(base_url: str):
    """Test the health endpoint."""
    print("\n1. Testing health endpoint...")
    response = requests.get(f"{base_url}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200


def test_single_prediction(base_url: str):
    """Test single prediction endpoint."""
    print("\n2. Testing single prediction...")

    item = {
        "name": "Nike Air Max Running Shoes",
        "item_condition_id": 2,
        "category_name": "Men/Shoes/Athletic",
        "brand_name": "Nike",
        "shipping": 0,
        "item_description": "Gently used Nike Air Max running shoes in excellent condition. Size 10. Minor wear on soles."
    }

    response = requests.post(f"{base_url}/predict", json=item)
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"   Predicted price: ${result['predicted_price']:.2f}")
    else:
        print(f"   Error: {response.json()}")

    return response.status_code == 200


def test_batch_prediction(base_url: str):
    """Test batch prediction endpoint."""
    print("\n3. Testing batch prediction...")

    items = {
        "items": [
            {
                "name": "Nike Air Max",
                "item_condition_id": 2,
                "category_name": "Men/Shoes/Athletic",
                "brand_name": "Nike",
                "shipping": 0,
                "item_description": "Used running shoes"
            },
            {
                "name": "iPhone Case",
                "item_condition_id": 1,
                "category_name": "Electronics/Cell Phones & Accessories/Cases",
                "brand_name": "Apple",
                "shipping": 1,
                "item_description": "Brand new iPhone case, never used."
            },
            {
                "name": "Vintage T-Shirt",
                "item_condition_id": 3,
                "category_name": "Men/Tops/T-shirts",
                "brand_name": "unknown",
                "shipping": 1,
                "item_description": "Vintage band t-shirt from the 90s"
            }
        ]
    }

    response = requests.post(f"{base_url}/predict/batch", json=items)
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        for i, pred in enumerate(result['predictions'], 1):
            print(f"   Item {i} predicted price: ${pred['predicted_price']:.2f}")
    else:
        print(f"   Error: {response.json()}")

    return response.status_code == 200


def main():
    """Main test function."""
    base_url = "http://localhost:8000"

    if len(sys.argv) > 1:
        base_url = sys.argv[1]

    print(f"Testing API at: {base_url}")
    print("=" * 50)

    try:
        # Run tests
        results = []
        results.append(test_health(base_url))
        results.append(test_single_prediction(base_url))
        results.append(test_batch_prediction(base_url))

        # Summary
        print("\n" + "=" * 50)
        print(f"Tests passed: {sum(results)}/{len(results)}")

        if all(results):
            print("\n✓ All tests passed!")
            sys.exit(0)
        else:
            print("\n✗ Some tests failed")
            sys.exit(1)

    except requests.exceptions.ConnectionError:
        print(f"\n✗ Error: Could not connect to {base_url}")
        print("   Make sure the API is running: python api/main.py")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
