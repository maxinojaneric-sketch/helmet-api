import requests

url = "http://127.0.0.1:8000/analyze-stream"
payload = {"source": "test_media/traffic_test.mp4"}

try:
    print("Sending video to backend...")
    response = requests.post(url, json=payload)
    print("Status Code:", response.status_code)
    print("Response:", response.json())
except Exception as e:
    print("Error connecting to server:", e)