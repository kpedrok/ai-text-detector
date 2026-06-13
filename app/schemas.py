"""Versioned request/response schemas for /v1/detect.

The schema (including band semantics and always-present caveats) is a
contract: breaking changes require bumping SCHEMA_VERSION and the golden
test fixture.
"""

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"


class DetectOptions(BaseModel):
    include_sentences: bool = True


class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The essay/text to analyze.")
    options: DetectOptions = DetectOptions()


class SentenceOut(BaseModel):
    text: str
    start: int = Field(description="Char offset in the normalized text.")
    end: int
    ai_probability: float
    band: str


class DocumentOut(BaseModel):
    ai_probability: float = Field(description="Calibrated P(AI-generated), 0..1.")
    confidence_interval: tuple[float, float]
    band: str = Field(
        description="likely_human | uncertain | likely_ai | insufficient_text"
    )
    confidence: str = Field(description="normal | low (short texts)")
    word_count: int


class DetectResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "schema_version": "1.0",
                "document": {
                    "ai_probability": 0.83,
                    "confidence_interval": [0.71, 0.91],
                    "band": "likely_ai",
                    "confidence": "normal",
                    "word_count": 412,
                },
                "sentences": [
                    {
                        "text": "The industrial revolution represents a pivotal moment.",
                        "start": 0,
                        "end": 55,
                        "ai_probability": 0.91,
                        "band": "likely_ai",
                    }
                ],
                "model_versions": {
                    "ensemble": "v1",
                    "calibration": "calibration_v1",
                    "binoculars_profile": "small",
                    "classifier": "desklib/ai-text-detector-v1.01@5fdea974cd42",
                },
                "caveats": [
                    "AI detectors are probabilistic and produce false positives; "
                    "this score must not be the sole basis for an academic-integrity decision."
                ],
            }
        }
    )

    schema_version: str = SCHEMA_VERSION
    document: DocumentOut
    sentences: list[SentenceOut] = []
    model_versions: dict[str, str]
    caveats: list[str]


class ModelsResponse(BaseModel):
    schema_version: str = SCHEMA_VERSION
    models: dict[str, str]
