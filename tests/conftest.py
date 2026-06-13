import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app


def pytest_addoption(parser):
    parser.addoption("--regen-golden", action="store_true", default=False)


@pytest.fixture
def settings() -> Settings:
    # High rate limit: the slowapi limiter is module-global, so hits
    # accumulate across tests within one pytest run.
    return Settings(
        api_keys="test-key", load_models=False, rate_limit="1000/minute", _env_file=None
    )


@pytest.fixture
def app(settings: Settings):
    return create_app(settings=settings, load_models=False)


@pytest.fixture
async def client(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
