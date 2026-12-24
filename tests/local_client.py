"""A test client that calls from this computer, as the live daemon's no-token mode requires."""
from fastapi.testclient import TestClient


class LocalClient(TestClient):
    def __init__(self, app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000), **kwargs):
        super().__init__(app, base_url=base_url, client=client, **kwargs)
