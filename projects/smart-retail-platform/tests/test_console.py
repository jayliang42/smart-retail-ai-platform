"""The browser console is served by the API with a strict content security policy."""

import re

from fastapi.testclient import TestClient

from smart_retail.api.app import create_app
from smart_retail.api.schemas import ChatRequest
from smart_retail.domain import ActorRole
from smart_retail.repositories.memory import InMemoryRetailRepository
from smart_retail.security import ApiKeyAuthenticator, Principal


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


def test_script_only_uses_elements_the_page_has() -> None:
    client = _client()
    page_ids = set(re.findall(r'\bid="([^"]+)"', client.get("/console").text))
    script_ids = set(re.findall(r'\$\("([^"]+)"\)', client.get("/console/console.js").text))

    assert script_ids
    assert script_ids <= page_ids


def test_message_box_has_a_name_and_the_same_limit_as_the_api() -> None:
    [box] = re.findall(r'<textarea id="chat-input"[^>]*>', _client().get("/console").text)
    limit = ChatRequest.model_json_schema()["properties"]["message"]["maxLength"]

    assert 'aria-label="Message"' in box
    assert f'maxlength="{limit}"' in box


def test_api_keys_with_accented_characters_do_not_crash() -> None:
    admin = Principal("admin-1", ActorRole.ADMIN)
    authenticator = ApiKeyAuthenticator({"cl\u00e9": admin})
    app = create_app(InMemoryRetailRepository(), authenticator=authenticator)

    response = TestClient(app, raise_server_exceptions=False).get(
        "/copilot/inbox", headers={b"X-API-Key": "caf\u00e9".encode("latin-1")}
    )

    assert response.status_code == 401
    # The test client re-encodes headers as UTF-8, so the matching case is checked directly.
    assert authenticator.authenticate("cl\u00e9") == admin
