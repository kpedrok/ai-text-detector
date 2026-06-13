import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from tests.fixtures import ESSAY_200_WORDS, HUMAN_55_WORDS, make_stub_ensemble

AUTH = {"X-API-Key": "test-key"}


@pytest.fixture
def app(settings: Settings):
    app = create_app(settings=settings, load_models=False)
    app.state.ensemble = make_stub_ensemble(settings, classifier_prob=0.95)
    return app


@pytest.fixture
async def client(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_detect_requires_api_key(client):
    resp = await client.post("/v1/detect", json={"text": ESSAY_200_WORDS})
    assert resp.status_code == 401
    resp = await client.post(
        "/v1/detect", json={"text": ESSAY_200_WORDS}, headers={"X-API-Key": "wrong"}
    )
    assert resp.status_code == 401


async def test_detect_happy_path(client):
    resp = await client.post("/v1/detect", json={"text": ESSAY_200_WORDS}, headers=AUTH)
    assert resp.status_code == 200
    body = resp.json()
    assert body["schema_version"] == "1.0"
    doc = body["document"]
    assert 0.0 <= doc["ai_probability"] <= 1.0
    # classifier_prob=0.95 with the fixture calibration => sigmoid(1.8) ~ 0.86
    assert doc["band"] == "likely_ai"
    assert doc["confidence"] == "normal"
    assert doc["confidence_interval"][0] <= doc["ai_probability"] <= doc["confidence_interval"][1]
    assert len(body["sentences"]) > 1
    for s in body["sentences"]:
        assert 0.0 <= s["ai_probability"] <= 1.0
    assert body["caveats"]  # always present
    assert body["model_versions"]["calibration"] == "calibration_test"


async def test_sentences_can_be_excluded(client):
    resp = await client.post(
        "/v1/detect",
        json={"text": ESSAY_200_WORDS, "options": {"include_sentences": False}},
        headers=AUTH,
    )
    assert resp.status_code == 200
    assert resp.json()["sentences"] == []


async def test_short_text_low_confidence(client):
    resp = await client.post("/v1/detect", json={"text": HUMAN_55_WORDS}, headers=AUTH)
    assert resp.status_code == 200
    body = resp.json()
    assert body["document"]["confidence"] == "low"
    assert any("under ~150 words" in c for c in body["caveats"])


async def test_insufficient_text_band(client):
    resp = await client.post(
        "/v1/detect", json={"text": "Way too short to score reliably."}, headers=AUTH
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["document"]["band"] == "insufficient_text"
    assert body["document"]["confidence_interval"] == [0.0, 1.0]


async def test_non_english_rejected(client):
    spanish = (
        "La revolución industrial cambió la estructura de la vida cotidiana de maneras "
        "que todavía son visibles hoy. Las ciudades crecieron rápidamente y aparecieron "
        "nuevos tipos de trabajo en las fábricas durante el siglo diecinueve."
    )
    resp = await client.post("/v1/detect", json={"text": spanish}, headers=AUTH)
    assert resp.status_code == 422
    assert resp.json()["detail"]["error"] == "unsupported_language"


async def test_oversize_text_rejected(client):
    resp = await client.post("/v1/detect", json={"text": "word " * 12_000}, headers=AUTH)
    assert resp.status_code == 413


async def test_oversize_body_rejected(client):
    resp = await client.post(
        "/v1/detect", content=b"x" * 300_000, headers={**AUTH, "Content-Type": "application/json"}
    )
    assert resp.status_code == 413


async def test_identical_text_served_from_cache(client, app):
    resp1 = await client.post("/v1/detect", json={"text": ESSAY_200_WORDS}, headers=AUTH)
    # Swap the ensemble out; a cache hit means the stub is never called again.
    app.state.ensemble.detect = None  # type: ignore[assignment]
    resp2 = await client.post("/v1/detect", json={"text": ESSAY_200_WORDS}, headers=AUTH)
    assert resp2.status_code == 200
    assert resp1.json() == resp2.json()


async def test_models_endpoint(client):
    resp = await client.get("/v1/models", headers=AUTH)
    assert resp.status_code == 200
    assert resp.json()["models"]["ensemble"] == "v1"


async def test_healthz_needs_no_auth(client):
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["models_loaded"] is True
