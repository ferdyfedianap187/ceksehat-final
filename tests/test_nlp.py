import pytest

from app.nlp import analyze
from app.symptom_mapping import detect_symptoms

P, N, U = "positive", "negative", "uncertain"

CASES = [
    # contoh wajib
    ("Saya demam.", {"fever": P}),
    ("Badan terasa panas.", {"fever": P}),
    ("Badan saya terasa panas.", {"fever": P}),
    ("Kepala saya pusing.", {"headache": U, "dizziness": U}),
    ("Saya tidak batuk.", {"cough": N}),
    ("Saya tidak mengalami batuk.", {"cough": N}),
    ("Saya mengalami batuk dan demam.", {"cough": P, "fever": P}),
    ("Tenggorokan terasa sakit.", {"throat_irritation": P}),
    ("Saya merasa mual tetapi tidak muntah.", {"nausea": P, "vomiting": N}),
    ("Kepala terasa berat dan berdenyut.", {"headache": P}),
    ("Saya demam, batuk, dan mual.", {"fever": P, "cough": P, "nausea": P}),
    # slang, typo, pengulangan huruf, reduplikasi
    ("aku gak batuk tp demam bgt", {"cough": N, "fever": P}),
    ("sy batukk dan demaaam", {"cough": P, "fever": P}),
    ("saya bantuk terus", {"cough": P}),
    ("tengorokan saya gatel", {"throat_irritation": P}),
    ("muncul bintik-bintik merah di badan", {"red_spots": P}),
    ("kepalaku sakit sekali", {"headache": P}),
    # negasi pada daftar dan pemutusnya
    ("tidak demam, batuk, atau pilek", {"fever": N, "cough": N, "runny_nose": N}),
    ("saya tidak batuk, saya demam", {"cough": N, "fever": P}),
    ("tanpa mual dan muntah", {"nausea": N, "vomiting": N}),
    ("batuk tidak ada", {"cough": N}),
    ("batuknya sudah hilang", {"cough": N}),
    ("demam tidak turun turun", {"fever": P}),
    ("bukan batuk, hanya pilek", {"cough": N, "runny_nose": P}),
    ("tidak hanya batuk tapi juga demam", {"cough": P, "fever": P}),
    # "tidak" sebagai bagian gejala
    ("saya tidak nafsu makan", {"loss_of_appetite": P}),
    ("badan tidak enak", {"fatigue": P}),
    ("tidak bisa bab sudah tiga hari", {"constipation": P}),
    # ketidakpastian, konteks
    ("mungkin saya demam", {"fever": U}),
    ("saya tidak yakin apakah demam", {"fever": U}),
    ("apakah saya demam?", {"fever": U}),
    ("dulu saya pernah batuk", {"cough": U}),
    ("ibu saya batuk", {"cough": U}),
    # frasa vs kata
    ("saya sering buang air kecil dan cepat lapar", {"polyuria": P, "excessive_hunger": P}),
    ("mata saya kuning dan urine berwarna gelap seperti teh", {"yellow_eyes": P, "dark_urine": P}),
    ("pusing berputar", {"dizziness": P}),
    ("suhu badan saya 39 derajat", {"fever": P}),
    ("saya belum muntah", {"vomiting": N}),
    ("tidak ada keluhan batuk maupun sesak", {"cough": N, "breathlessness": N}),
    ("demamnya udah turun", {"fever": U}),
    # bukan gejala
    ("saya takut kena demam berdarah", {}),
    ("saya panas dalam", {}),
    ("cuaca hari ini panas", {}),
    ("halo apa kabar", {}),
    ("", {}),
    # Tahap 3: kasus slang/daerah/konteks baru
    ("badan saya greges", {"fever": P, "fatigue": P}),
    ("ga doyan makan", {"loss_of_appetite": P}),
    ("kepala saya cekot-cekot", {"headache": P}),
    ("dada saya panas habis makan", {"acidity": P}),
    ("kemarin demam sekarang sudah sembuh", {"fever": N}),
    ("eneg pengen muntah", {"nausea": P}),
    # Variasi Jawa/percakapan daerah yang dinormalisasi sebelum ekstraksi.
    ("awak meriang nggreges kabeh mulai bengi", {"fever": P, "chills": P, "fatigue": P}),
    ("sirahku mumet cekot-cekot", {"headache": P, "dizziness": U}),
    ("wetengku mules mencret terus", {"abdominal_pain": P, "diarrhoea": P}),
    ("ora doyan mangan blas", {"loss_of_appetite": P}),
    ("cangkem pait weteng eneg arep mutah", {"nausea": P}),
    ("aku ngos2an saben munggah tangga", {"breathlessness": P}),
    ("watuk lan pileg ora mari-mari", {"cough": P, "runny_nose": P}),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_analyze(text, expected):
    assert analyze(text).status == expected


def test_legacy_interface_returns_only_positive():
    assert detect_symptoms("saya demam tapi tidak batuk") == ["fever"]


def test_duration_extracted():
    assert analyze("demam sudah 3 hari").duration == "3 hari"


def test_llm_extractor_consent_validation_and_fallback(monkeypatch):
    from app.llm_extractor import extract_with_fallback, validate_llm_json

    status, dur, sev = validate_llm_json(
        '{"symptoms": {"fever": "ya", "invalid_id": "ya", "cough": "tidak"}, "duration": "2 hari", "severity": "sedang"}'
    )
    assert status == {"fever": P, "cough": N}
    assert dur == "2 hari" and sev == "sedang"

    monkeypatch.setenv("CEKSEHAT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("CEKSEHAT_LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("CEKSEHAT_LLM_API_KEY", "dummy-test-key")

    called = {"count": 0}

    def fake_caller(text, cfg):
        called["count"] += 1
        return '{"symptoms": {"fatigue": "ya"}, "duration": "3 hari", "severity": "ringan"}'

    # Tanpa consent, LLM tidak boleh dipanggil
    res_no = extract_with_fallback("saya demam", consent=False, caller=fake_caller)
    assert called["count"] == 0 and not res_no.used_llm

    # Dengan consent, LLM dipanggil dan hasilnya digabung
    res_yes = extract_with_fallback("saya demam", consent=True, caller=fake_caller)
    assert called["count"] == 1 and res_yes.used_llm
    assert res_yes.analysis.status["fever"] == P and res_yes.analysis.status["fatigue"] == P
    assert res_yes.severity == "ringan"

    # Jika API gagal, fallback ke NLP lokal
    def failing_caller(text, cfg):
        raise OSError("network error")

    res_fb = extract_with_fallback("saya demam", consent=True, caller=failing_caller)
    assert not res_fb.used_llm and res_fb.analysis.status["fever"] == P


def test_llm_conflict_becomes_uncertain_and_timeout_is_bounded(monkeypatch):
    from app.llm_extractor import extract_with_fallback, get_llm_config

    monkeypatch.setenv("CEKSEHAT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("CEKSEHAT_LLM_MODEL", "test-model")
    monkeypatch.setenv("CEKSEHAT_LLM_API_KEY", "test-key")
    monkeypatch.setenv("CEKSEHAT_LLM_TIMEOUT", "not-a-number")
    assert get_llm_config()["timeout"] == 6.0

    result = extract_with_fallback(
        "saya demam",
        consent=True,
        caller=lambda *_: {"symptoms": {"fever": "tidak"}},
    )
    assert result.used_llm
    assert result.analysis.status["fever"] == U
    assert any("berbeda" in note for note in result.analysis.notes)


def test_llm_unexpected_provider_error_falls_back_to_local_nlp(monkeypatch):
    from app.llm_extractor import extract_with_fallback

    monkeypatch.setenv("CEKSEHAT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("CEKSEHAT_LLM_MODEL", "test-model")
    monkeypatch.setenv("CEKSEHAT_LLM_API_KEY", "test-key")

    result = extract_with_fallback(
        "saya demam",
        consent=True,
        caller=lambda *_: (_ for _ in ()).throw(IndexError("unexpected response")),
    )
    assert not result.used_llm
    assert result.analysis.status == {"fever": P}
