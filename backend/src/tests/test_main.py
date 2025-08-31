import pytest
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture
def client():
    return TestClient(app)

def test_websocket_connection(client):
    with client.websocket_connect("/ws") as websocket:
        data = {"type": "user_message", "content": "Hello"}
        websocket.send_json(data)
        response = websocket.receive_json()
        assert response["type"] == "assistant_message"
        assert "content" in response
