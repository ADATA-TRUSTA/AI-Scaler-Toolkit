"""
The frontend's pages must be re-checked on every use (service/app.py, _FrontendFiles).

index.html keeps its name across releases and names the hashed bundle to load. Served with
only an ETag and Last-Modified, the app's webview reused its stored copy after an upgrade
and kept showing the old interface, even across a reboot. These pin that the page asks
again, and that the hashed files, which change name when they change, are not forced to.
"""

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from service.app import _FrontendFiles

pytestmark = pytest.mark.inference


@pytest.fixture
def client(tmp_path):
    (tmp_path / "index.html").write_text("<html>app</html>")
    (tmp_path / "other.html").write_text("<html>other</html>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "index-abc123.js").write_text("console.log(1)")
    app = Starlette()
    app.mount("/frontend", _FrontendFiles(directory=str(tmp_path), html=True))
    return TestClient(app)


@pytest.mark.parametrize("path", ["/frontend/", "/frontend/index.html", "/frontend/other.html"])
def test_pages_are_sent_with_no_cache(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"


def test_an_unchanged_page_is_still_answered_with_the_header_on_revalidation(client):
    first = client.get("/frontend/")
    second = client.get("/frontend/", headers={"If-None-Match": first.headers["etag"]})
    assert second.status_code == 304
    assert second.headers["cache-control"] == "no-cache"


def test_hashed_assets_are_not_forced_to_revalidate(client):
    response = client.get("/frontend/assets/index-abc123.js")
    assert response.status_code == 200
    assert "cache-control" not in response.headers
