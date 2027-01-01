import joblib
import numpy as np
import pytest

from app.diseases import LABELS
from app.followup_questions import next_question
from app.ml.data import TARGET, load_unique
from app.ml.model import EvidenceNB
from app.predict import MODEL_PATH, load_model, rank, vectorize
from app.screening_validation import assess, evidence_fit
from app.symptoms import IDS


def test_dataset_scope_and_dedup():
    data = load_unique()
    assert set(data[TARGET]) == set(LABELS) and len(LABELS) == 20
    assert not data.duplicated(list(IDS)).any()


def test_model_only_20_classes_and_reloads():
    model = load_model()
    assert set(model.classes_) == set(LABELS)
    again = joblib.load(MODEL_PATH)
    x = [vectorize({"fever": True, "cough": True})]
    assert np.allclose(model.predict_proba(x), again.predict_proba(x))


def test_training_is_reproducible():
    data = load_unique()
    X, y = data[list(IDS)].to_numpy(), data[TARGET].to_numpy()
    assert np.allclose(EvidenceNB(0.1).fit(X, y).theta_, load_model().theta_)


def test_unknown_is_not_negative():
    unknown = rank({"cough": True, "phlegm": None})
    absent = rank({"cough": True})
    assert unknown == absent
    assert rank({"cough": True, "fever": False}) != absent


def test_negative_never_counts_as_positive():
    assert vectorize({"cough": False})[IDS.index("cough")] == 0
    with pytest.raises(ValueError):
        vectorize({"tidak_ada": True})


@pytest.mark.parametrize("evidence", [{}, {"cough": True}, {"cough": False, "fever": False},
                                      {"fever": None, "cough": None}])
def test_insufficient_information_is_withheld(evidence):
    assert not assess(evidence)["ok"]


def test_no_fixed_three_symptom_rule():
    """Dua gejala khas plus jawaban lain sudah dapat menghasilkan skrining."""
    evidence = {"pus_pimples": True, "blackheads": True, "fever": False, "cough": False,
                "itching": False, "nausea": False}
    result = assess(evidence)
    assert result["ok"] and result["ranking"][0][0] == "Acne"


def test_evidence_fit_penalizes_conflicting_answers():
    class DummyModel:
        classes_ = np.array(["Acne"])
        theta_ = np.full((1, len(IDS)), 0.1)

    model = DummyModel()
    model.theta_[0, IDS.index("pus_pimples")] = 0.9
    model.theta_[0, IDS.index("blackheads")] = 0.9

    matching = {"pus_pimples": True, "blackheads": True,
                "cough": False, "fever": False}
    conflicting = {"pus_pimples": True, "blackheads": True,
                   "cough": True, "fever": True}

    assert evidence_fit(matching, "Acne", model) > evidence_fit(conflicting, "Acne", model)


def test_followup_prefers_symptom_that_separates_candidates():
    class DummyModel:
        classes_ = np.array(["A", "B", "C"])
        theta_ = np.full((3, len(IDS)), 0.1)

        def predict_proba(self, _):
            return np.array([[0.7, 0.2, 0.1]])

    model = DummyModel()
    fever = IDS.index("fever")
    headache = IDS.index("headache")
    model.theta_[:, fever] = [0.40, 0.10, 0.15]
    model.theta_[:, headache] = [0.80, 0.80, 0.80]

    assert next_question({}, asked=0, model=model) == "fever"


def test_followup_does_not_repeat_answered_symptom():
    class DummyModel:
        classes_ = np.array(["A", "B", "C"])
        theta_ = np.full((3, len(IDS)), 0.1)

        def predict_proba(self, _):
            return np.array([[0.7, 0.2, 0.1]])

    model = DummyModel()
    model.theta_[:, IDS.index("fever")] = [0.40, 0.10, 0.15]
    model.theta_[:, IDS.index("headache")] = [0.80, 0.80, 0.80]

    assert next_question({"fever": None}, asked=0, model=model) != "fever"


def test_evidence_nb_rejects_invalid_alpha():
    for alpha in (0, -0.1, float("nan"), "invalid"):
        with pytest.raises(ValueError, match="alpha"):
            EvidenceNB(alpha).fit([[0, 1], [1, 0]], ["A", "B"])


def test_evidence_nb_rejects_invalid_feature_values():
    with pytest.raises(ValueError, match="0, 1, atau NaN"):
        EvidenceNB().fit([[0, 2], [1, 0]], ["A", "B"])


def test_evidence_nb_rejects_mismatched_target():
    with pytest.raises(ValueError, match="jumlah baris"):
        EvidenceNB().fit([[0, 1], [1, 0]], ["A"])


def test_evidence_nb_rejects_single_class_training():
    with pytest.raises(ValueError, match="minimal dua kelas"):
        EvidenceNB().fit([[0, 1], [1, 0]], ["A", "A"])


def test_evidence_nb_rejects_wrong_prediction_feature_count():
    model = EvidenceNB().fit([[0, 1], [1, 0]], ["A", "B"])
    with pytest.raises(ValueError, match="Jumlah fitur"):
        model.predict_proba([[1, 0, 1]])


def test_evidence_nb_handles_unknown_training_values():
    model = EvidenceNB().fit(
        [[1, np.nan], [0, 1], [0, np.nan], [1, 0]],
        ["A", "A", "B", "B"],
    )
    assert np.isfinite(model.theta_).all()
    assert np.all((model.theta_ > 0) & (model.theta_ < 1))
    probabilities = model.predict_proba([[1, np.nan]])
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_evidence_nb_probability_output_is_valid():
    X = [[1, 0, np.nan], [0, 1, 0], [1, 1, 0], [0, 0, 1]]
    model = EvidenceNB(alpha=0.1).fit(X, ["A", "A", "B", "B"])
    probabilities = model.predict_proba([[1, np.nan, 0], [np.nan, np.nan, np.nan]])
    assert probabilities.shape == (2, 2)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
