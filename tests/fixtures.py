"""Deterministic test doubles: stub detectors + a handcrafted calibration
artifact, wired into a REAL Ensemble so tests exercise the production path
(normalization, guards, chunking, window scoring, calibration, bands)."""

from app.calibration import CalibrationArtifact
from app.config import Settings
from app.detectors.stylometry import StylometryDetector
from app.ensemble import Ensemble


class StubBinoculars:
    name = "binoculars"

    def __init__(self, score: float = 0.9, log_rank: float = 1.5):
        self.features = {"binoculars_score": score, "mean_log_rank": log_rank}

    def score_windows(self, windows):
        return [dict(self.features) for _ in windows]

    def score_document(self, text):
        return dict(self.features)


class StubClassifier:
    name = "classifier"

    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def score_windows(self, windows):
        return [{"classifier_prob": self.prob} for _ in windows]

    def score_document(self, text):
        return {"classifier_prob": self.prob}


def make_calibration() -> CalibrationArtifact:
    """p = sigmoid(4 * (classifier_prob - 0.5)): only the classifier feature
    matters, making expected outputs hand-computable."""
    feature_names = [
        "binoculars_score",
        "mean_log_rank",
        "classifier_prob",
        "sent_len_var",
        "mtld",
        "stopword_ratio",
        "log_word_count",
    ]
    return CalibrationArtifact(
        version="calibration_test",
        binoculars_profile="small",
        classifier_model="stub",
        feature_names=feature_names,
        scaler_mean=[1.0, 1.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        scaler_scale=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        coef=[0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        intercept=0.0,
        threshold_human=0.25,
        threshold_ai=0.8,
        ci_length_buckets=[150, 400],
        ci_prob_buckets=[0.2, 0.4, 0.6, 0.8],
        ci_errors=[[0.1] * 5, [0.1] * 5, [0.1] * 5],
        global_error=0.1,
        metrics={},
        provenance={"fixture": True},
    )


def make_stub_ensemble(
    settings: Settings, classifier_prob: float = 0.5, binoculars_score: float = 0.9
) -> Ensemble:
    return Ensemble(
        binoculars=StubBinoculars(score=binoculars_score),
        classifier=StubClassifier(prob=classifier_prob),
        stylometry=StylometryDetector(),
        calibration=make_calibration(),
        settings=settings,
    )


HUMAN_55_WORDS = (
    "When my grandmother taught me to make pierogi, I burned the onions twice and "
    "tore half the dough. She did not care at all. We stood in that cramped kitchen "
    "for six hours, flour everywhere, while she told me about leaving Krakow with "
    "one suitcase. The pierogi were terrible. Mine still are, honestly."
)

ESSAY_200_WORDS = " ".join(
    [
        "The industrial revolution changed the structure of daily life in ways that "
        "are still visible today. Cities grew quickly, and new kinds of work appeared.",
        "Factory schedules replaced seasonal rhythms, and families reorganized "
        "themselves around shift work rather than harvests. Children often worked "
        "long hours until reform movements pushed back.",
        "Public health struggled to keep pace with crowded housing. Cholera outbreaks "
        "forced cities to build sewers and water systems, which in turn changed urban "
        "politics and taxation.",
        "Education expanded as employers demanded literate workers, and as reformers "
        "argued that childhood should be spent in school rather than in mills.",
        "Transportation networks, first canals and then railways, rewired the economic "
        "geography of entire countries. Towns on the new lines boomed while bypassed "
        "ones faded.",
        "By the century's end, the assumptions of agrarian life had been replaced by "
        "industrial ones: clock time, wage labor, mass production, and the modern city.",
    ]
    * 2
)
