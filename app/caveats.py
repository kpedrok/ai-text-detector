"""Caveat strings attached to every response. These are part of the product
contract — the API never issues a verdict, only a calibrated probability with
documented failure modes."""

from app.calibration import BAND_INSUFFICIENT, BAND_UNCERTAIN

ALWAYS = [
    "AI detectors are probabilistic and produce false positives; this score must "
    "not be the sole basis for an academic-integrity decision.",
    "Text by non-native English writers is statistically more likely to be "
    "misclassified as AI-generated.",
    "Edited or paraphrased AI text, and human text polished with AI tools, blur "
    "this distinction.",
]

SHORT_TEXT = (
    "Scores on texts under ~150 words are unreliable; this text is short, so the "
    "confidence interval has been widened."
)

INSUFFICIENT = (
    "This text is under 50 words — too short to score. No probability is reported."
)

UNCERTAIN = (
    "This score falls in the uncertain band: the ensemble cannot meaningfully "
    "distinguish human from AI authorship for this text."
)


def caveats_for(band: str, confidence: str) -> list[str]:
    result = list(ALWAYS)
    if band == BAND_INSUFFICIENT:
        result.append(INSUFFICIENT)
    elif confidence == "low":
        result.append(SHORT_TEXT)
    if band == BAND_UNCERTAIN:
        result.append(UNCERTAIN)
    return result
