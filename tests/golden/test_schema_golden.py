"""Locks the /v1/detect response contract. If this test fails, the schema
changed: either revert, or bump SCHEMA_VERSION and regenerate the fixture with
    uv run pytest tests/golden -q --regen-golden
"""

import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from tests.fixtures import make_stub_ensemble

FIXTURE = Path(__file__).parent / "fixtures" / "detect_response_v1.json"

GOLDEN_TEXT = (
    "The committee met on Tuesday to discuss the proposal in detail. Several "
    "members raised concerns about the projected costs and the timeline. After "
    "two hours of debate, a revised version was drafted and circulated. The "
    "secretary recorded each amendment as it was accepted or rejected. A final "
    "vote was scheduled for the following week, pending legal review. Members "
    "agreed the revised proposal addressed most of the original objections."
)


@pytest.fixture
async def golden_response():
    settings = Settings(
        api_keys="test-key", load_models=False, rate_limit="1000/minute", _env_file=None
    )
    app = create_app(settings=settings, load_models=False)
    app.state.ensemble = make_stub_ensemble(settings, classifier_prob=0.95)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/detect", json={"text": GOLDEN_TEXT}, headers={"X-API-Key": "test-key"}
        )
    assert resp.status_code == 200
    return resp.json()


async def test_detect_response_matches_golden(golden_response, request):
    if request.config.getoption("--regen-golden", default=False):
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(golden_response, indent=2) + "\n")
        pytest.skip("golden fixture regenerated")
    expected = json.loads(FIXTURE.read_text())
    assert golden_response == expected
