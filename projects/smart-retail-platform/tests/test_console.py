"""The browser console is served by the API with a strict content security policy."""

from fastapi.testclient import TestClient

from smart_retail.api.app import create_app
from smart_retail.repositories.memory import InMemoryRetailRepository


def _client() -> TestClient:
    return TestClient(create_app(InMemoryRetailRepository()))


def test_root_redirects_to_the_console() -> None:
    response = _client().get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/console"


def test_console_page_and_assets_are_served_with_a_strict_policy() -> None:
    client = _client()

    page = client.get("/console")
    script = client.get("/console/console.js")
    style = client.get("/console/console.css")

    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert 'src="/console/console.js"' in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert script.headers["content-type"].startswith("text/javascript")
    assert style.headers["content-type"].startswith("text/css")
    # Model and device text must never be rendered as HTML.
    assert "innerHTML" not in script.text


def test_only_known_console_assets_are_served() -> None:
    client = _client()

    assert client.get("/console/console.html").status_code == 404
    assert client.get("/console/app.py").status_code == 404
    assert client.get("/console/..%2Fapp.py").status_code == 404
