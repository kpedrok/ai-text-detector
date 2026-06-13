"""Smoke test with real model weights + the committed calibration artifact.

Excluded from the default run (pytest -m slow to include). Requires the
small-profile weights in the HF cache and app/artifacts/calibration_v1.json.
"""

import pytest

from app.config import Settings
from app.ensemble import Ensemble

# First-person, bursty, idiosyncratic — the register the ensemble should
# read as human. (Formal five-paragraph-essay prose scores high even when a
# human wrote it; that bias is documented in the API caveats.)
HUMAN_ESSAY = (
    "I didn't want to take chemistry. My counselor put me in it because band "
    "conflicted with art history, and by the time the schedule shook out it was "
    "either chemistry or weight training with the football coaches. So chemistry. "
    "Mr. Delgado had this habit of starting class with a question nobody could "
    "answer. Why does ice float? Everybody knows it does. Nobody in that room "
    "could say why, not really. I still remember the day he lit a strip of "
    "magnesium and the light was so white it left a green stripe across my vision "
    "for ten minutes. Somebody in the back said it looked fake. He laughed and "
    "said that real things usually do. I got a B minus that semester, and "
    "honestly I worked harder for that B minus than for any A I got in high "
    "school. The thing about chemistry was that you couldn't fake it. Either the "
    "math came out or it didn't. Either your titration turned pink at the right "
    "moment or you overshot and had to start over while everyone else was packing "
    "up. I overshot a lot. I'm not a scientist now. I do payroll for a "
    "landscaping company, which is about as far from magnesium fires as you can "
    "get. But sometimes when I can't sleep I think about ice floating, and how "
    "water is the weird one, the exception, and how nobody ever told me that "
    "before a tired man in a stained tie made it seem like the strangest fact in "
    "the world."
)

AI_ESSAY = (
    "The role of technology in modern education represents one of the most "
    "significant transformations in the history of learning. It is important to "
    "note that digital tools have fundamentally reshaped how students engage with "
    "educational content. Furthermore, the integration of online platforms has "
    "enabled unprecedented access to information and resources. Adaptive software "
    "can adjust to each student's pace, providing targeted support where it is "
    "needed most. However, it is essential to acknowledge the challenges associated "
    "with this transformation. In conclusion, while technology offers remarkable "
    "opportunities for enhancing education, its implementation must be thoughtful "
    "and equitable, creating more effective and inclusive learning environments."
)


@pytest.mark.slow
def test_real_ensemble_separates_ai_from_human():
    ensemble = Ensemble.load(Settings(load_models=True, _env_file=None))

    ai = ensemble.detect(AI_ESSAY)
    human = ensemble.detect(HUMAN_ESSAY)

    assert ai.ai_probability > human.ai_probability
    assert ai.band in ("likely_ai", "uncertain")
    assert human.band in ("likely_human", "uncertain")
    assert ai.sentences and all(0.0 <= s.ai_probability <= 1.0 for s in ai.sentences)
    lo, hi = ai.confidence_interval
    assert lo <= ai.ai_probability <= hi
