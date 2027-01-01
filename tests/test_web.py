import re

from app.symptoms import IDS
from tests.conftest import post, token


def html(response):
    return response.get_data(as_text=True)


def start(client, text):
    return post(client, "/skrining", {"keluhan": text})


def to_confirmation(client, text):
    start(client, text)
    return html(post(client, "/proses-followup", {"tahap": "bahaya", "bahaya": "tidak_ada"}))


def qid(page):
    match = re.search(r'name="qid" value="([^"]+)"', page)
    return match.group(1) if match else None


def confirm(client, answers):
    return html(post(client, "/proses-followup", {"tahap": "konfirmasi", **{f"g_{k}": v for k, v in answers.items()}}))


def evidence_of(client):
    from app import session_store
    with client.session_transaction() as s:
        return session_store.load(s["sid"])["evidence"]


def finish(client, page, answer="tidak"):
    while qid(page):
        page = html(post(client, "/proses-followup",
                         {"tahap": "tanya", "qid": qid(page), "jawaban": answer, "aksi": "jawab"}))
    return page


def test_home_and_headers(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "default-src 'self'" in response.headers["Content-Security-Policy"]


def test_empty_invalid_long_input(client):
    for text in ("", "   ", "12345 !!!", "a" * 1001):
        assert start(client, text).status_code == 400
    assert "belum menemukan gejala" in html(start(client, "halo apa kabar"))
    assert "belum menemukan gejala" in html(start(client, "saya tidak batuk"))


def test_csrf_required(client):
    assert client.post("/skrining", data={"keluhan": "demam"}).status_code == 400


def test_user_text_is_escaped(client):
    page = html(start(client, "<script>alert(1)</script> demam"))
    assert "<script>alert" not in page and "&lt;script&gt;" in page


def test_full_flow_confirmation_corrects_symptoms(client):
    page = to_confirmation(client, "Saya demam, batuk, dan mual.")
    for name in ("g_fever", "g_cough", "g_nausea"):
        assert name in page
    page = confirm(client, {"fever": "ya", "cough": "tidak", "nausea": "ya"})
    first = qid(page)
    assert first in IDS and first not in ("fever", "cough", "nausea")
    evidence = evidence_of(client)
    assert evidence == {"fever": True, "cough": False, "nausea": True}

    page = html(post(client, "/proses-followup",
                     {"tahap": "tanya", "qid": first, "jawaban": "tidak_yakin", "aksi": "jawab"}))
    evidence = evidence_of(client)
    assert evidence[first] is None and evidence["fever"] is True and evidence["cough"] is False
    assert qid(page) != first

    page = finish(client, page)
    assert "Hasil Skrining" in page and "bukan diagnosis" in page
    denied = page.split("Gejala disangkal")[1].split("Tidak yakin</h3>")[0]
    assert "Batuk" in denied


def test_back_button_and_double_submit(client):
    to_confirmation(client, "saya demam dan batuk")
    page = confirm(client, {"fever": "ya", "cough": "ya"})
    first = qid(page)
    data = {"tahap": "tanya", "qid": first, "jawaban": "tidak", "aksi": "jawab"}
    post(client, "/proses-followup", data)
    post(client, "/proses-followup", data)  # kirim ganda diabaikan
    assert list(evidence_of(client)).count(first) == 1 and len(evidence_of(client)) == 3
    page = html(post(client, "/proses-followup", {"tahap": "tanya", "aksi": "kembali"}))
    assert qid(page) == first and first not in evidence_of(client)


def test_insufficient_result_names_no_disease(client):
    to_confirmation(client, "saya batuk")
    page = confirm(client, {"cough": "ya"})
    page = html(post(client, "/proses-followup", {"tahap": "tanya", "aksi": "selesai"}))
    assert "belum dapat memberikan hasil" in page and "Pola gejala paling sesuai" not in page


def test_all_denied_goes_to_insufficient(client):
    to_confirmation(client, "saya demam")
    page = confirm(client, {"fever": "tidak"})
    assert "belum dapat memberikan hasil" in page


def test_successful_result(client):
    to_confirmation(client, "saya ada jerawat bernanah dan komedo")
    page = confirm(client, {"pus_pimples": "ya", "blackheads": "ya"})
    page = finish(client, page)
    assert "Jerawat (acne)" in page and "%" not in page


def test_emergency_from_text(client):
    page = html(start(client, "nyeri dada berat dan sesak"))
    assert "Cari pertolongan sekarang" in page and "Pola gejala paling sesuai" not in page
    assert client.get("/hasil", follow_redirects=True).status_code == 200


def test_emergency_from_checklist(client):
    start(client, "saya demam")
    page = html(post(client, "/proses-followup", {"tahap": "bahaya", "bahaya": ["stroke"]}))
    assert "Cari pertolongan sekarang" in page


def test_self_harm_message(client):
    page = html(start(client, "saya ingin mengakhiri hidup"))

    assert "Cari pertolongan sekarang" in page
    assert "Terima kasih sudah mengatakannya" in page
    assert "orang yang kamu percaya" in page
    assert "IGD terdekat" in page


def test_emergency_from_answers(client):
    to_confirmation(client, "saya demam dan leher terasa agak tegang, batuk darah tidak ada")
    page = confirm(client, {"fever": "ya", "blood_in_sputum": "ya"})
    assert "Cari pertolongan sekarang" in page


def test_cannot_skip_stages(client):
    start(client, "saya demam")
    page = html(post(client, "/proses-followup", {"tahap": "tanya", "qid": "cough", "jawaban": "ya"}))
    assert "periksa tanda bahaya" in page
    assert "periksa tanda bahaya" in html(client.get("/hasil", follow_redirects=True))


def test_invalid_answer_rejected(client):
    to_confirmation(client, "saya demam")
    assert post(client, "/proses-followup", {"tahap": "konfirmasi", "g_fever": "mungkin"}).status_code == 400


def test_reset_and_isolation(client):
    from app import create_app
    start(client, "saya demam")
    other = create_app({"TESTING": True}).test_client()
    assert "periksa tanda bahaya" not in html(other.get("/skrining", follow_redirects=True))
    token(client)
    post(client, "/ulang", {})
    assert "Selamat datang" in html(client.get("/skrining", follow_redirects=True))


def _chat_post(client, path, payload):
    csrf = token(client)
    return client.post(path, json=payload, headers={"X-CSRF-Token": csrf})


def test_chat_api_continuous_flow_to_result(client):
    res = _chat_post(client, "/api/chat", {"message": "saya ada jerawat bernanah dan komedo"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["stage"] == "bahaya"
    assert data["messages"][-1]["kind"] == "safety_check"

    res = _chat_post(client, "/api/chat", {"message": "", "quick_answer": "tidak_ada"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["stage"] == "tanya"
    assert data["messages"][-1]["kind"] == "question"

    # Jawab via teks bebas di kolom chat sampai selesai
    while data["stage"] == "tanya":
        res = _chat_post(client, "/api/chat", {"message": "tidak"})
        assert res.status_code == 200
        data = res.get_json()

    assert data["stage"] == "selesai"
    last = data["messages"][-1]
    assert last["kind"] == "result"
    assert last["result"]["ok"] is True
    assert "Jerawat (acne)" in last["result"]["utama"]["name"]


def test_chat_api_safety_check_triggers_emergency(client):
    res = _chat_post(client, "/api/chat", {"message": "saya demam"})
    assert res.status_code == 200
    assert res.get_json()["stage"] == "bahaya"

    res = _chat_post(client, "/api/chat", {"message": "", "quick_answer": "stroke"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["stage"] == "darurat"
    assert data["emergency"] is True


def test_chat_api_out_of_scope_and_reset(client):
    res = _chat_post(client, "/api/chat", {"message": "siapa presiden indonesia sekarang?"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["stage"] == "awal"
    assert "hanya memiliki pengetahuan tentang skrining kesehatan" in data["messages"][-1]["text"]

    rst = _chat_post(client, "/api/chat/reset", {})
    assert rst.status_code == 200
    assert rst.get_json()["stage"] == "awal"
    assert len(rst.get_json()["messages"]) == 1


def test_chat_api_emergency_detection(client):
    res = _chat_post(client, "/api/chat", {"message": "nyeri dada berat dan sesak"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["stage"] == "darurat"
    assert data["emergency"] is True
    assert data["messages"][-1]["kind"] == "emergency"


def test_chat_api_tanya_extra_symptoms_and_natural_answers(client):
    res = _chat_post(client, "/api/chat", {"message": "saya demam dan batuk"})
    assert res.status_code == 200
    assert res.get_json()["stage"] == "bahaya"
    res = _chat_post(client, "/api/chat", {"message": "tidak ada"})
    assert res.status_code == 200
    first_qid = res.get_json()["messages"][-1]["qid"]

    # BUG 1: jawaban + gejala tambahan (dengan koma/tapi)
    res = _chat_post(client, "/api/chat", {"message": "tidak, tapi sekarang saya sesak dan menggigil"})
    assert res.status_code == 200
    ev = evidence_of(client)
    assert ev[first_qid] is False
    assert ev["breathlessness"] is True
    assert ev["chills"] is True

    # BUG 1: tanpa koma atau "tapi"
    second_qid = res.get_json()["messages"][-1]["qid"]
    res = _chat_post(client, "/api/chat", {"message": "tidak saya mual"})
    assert res.status_code == 200
    ev = evidence_of(client)
    assert ev[second_qid] is False
    assert ev["nausea"] is True

    # BUG 2: jawaban wajar -> ya ("kadang-kadang", "lumayan") & tidak_yakin ("sepertinya iya", "kayaknya")
    for msg, expected in (
        ("kadang-kadang", True),
        ("lumayan", True),
        ("sepertinya iya", None),
        ("kayaknya", None),
    ):
        data = res.get_json()
        if data["stage"] != "tanya":
            break
        q = data["messages"][-1]["qid"]
        res = _chat_post(client, "/api/chat", {"message": msg})
        assert res.status_code == 200
        assert evidence_of(client)[q] is expected


def test_chat_api_context_questions_no_repeat_and_travel_relevance(client):
    # Sudah menyebut durasi, keparahan, dan usia -> tidak boleh ditanya ulang
    _chat_post(client, "/api/chat", {"message": "saya ada jerawat bernanah dan komedo sudah 3 hari, ringan, usia 25 tahun"})
    res = _chat_post(client, "/api/chat", {"message": "tidak ada"})
    data = res.get_json()
    asked_ctx = []
    while data["stage"] == "tanya":
        last = data["messages"][-1]
        if last.get("kind") == "context_question":
            asked_ctx.append(last["context_q"])
        res = _chat_post(client, "/api/chat", {"message": "tidak"})
        data = res.get_json()
    assert data["stage"] == "selesai"
    assert asked_ctx == []  # jerawat tidak butuh travel, dan duration/severity/age sudah disebut

    # Demam tanpa menyebut durasi/keparahan/usia/bepergian -> travel harus ditanyakan
    _chat_post(client, "/api/chat/reset", {})
    _chat_post(client, "/api/chat", {"message": "saya demam dan menggigil"})
    res = _chat_post(client, "/api/chat", {"message": "tidak ada"})
    data = res.get_json()
    asked_ctx2 = []
    while data["stage"] == "tanya":
        last = data["messages"][-1]
        if last.get("kind") == "context_question":
            asked_ctx2.append(last["context_q"])
        res = _chat_post(client, "/api/chat", {"message": "tidak"})
        data = res.get_json()
    assert data["stage"] == "selesai"
    assert "travel" in asked_ctx2 and "duration" in asked_ctx2


def test_chat_api_tanya_full_sentence_negation_and_idioms(client):
    _chat_post(client, "/api/chat", {"message": "saya sakit kepala"})
    _chat_post(client, "/api/chat", {"message": "tidak ada"})
    for msg, sid, expected in (
        ("tidak demam", "fever", False),
        ("gak ada batuk", "cough", False),
        ("tidak nafsu makan", "loss_of_appetite", True),
        ("tidak enak badan", "fatigue", True),
    ):
        res = _chat_post(client, "/api/chat", {"message": msg})
        assert res.status_code == 200
        assert evidence_of(client)[sid] is expected


def test_chat_api_tanya_slang_unsure_and_ambiguous_clarification(client):
    _chat_post(client, "/api/chat", {"message": "saya demam dan batuk"})
    res = _chat_post(client, "/api/chat", {"message": "tidak ada"})
    q1 = res.get_json()["messages"][-1]["qid"]

    # Ambigu: "pernah sekali" harus meminta klarifikasi tanpa mencatat jawaban dulu
    res = _chat_post(client, "/api/chat", {"message": "pernah sekali"})
    assert res.status_code == 200
    assert q1 not in evidence_of(client)
    assert "sekarang" in res.get_json()["messages"][-1]["text"].lower()

    # Jawaban wajar: "he eh" -> ya, "ya allah saya gak tau" -> tidak_yakin, "sedikit" -> ya
    for msg, expected in (
        ("he eh", True),
        ("ya allah saya gak tau", None),
        ("sedikit", True),
    ):
        data = res.get_json()
        if data["stage"] != "tanya":
            break
        q = data["messages"][-1]["qid"]
        res = _chat_post(client, "/api/chat", {"message": msg})
        assert res.status_code == 200
        assert evidence_of(client)[q] is expected


def test_chat_api_context_questions_no_repeat_and_travel_relevance(client):
    # Sudah menyebut durasi, keparahan, dan usia -> tidak boleh ditanya ulang
    _chat_post(client, "/api/chat", {"message": "saya ada jerawat bernanah dan komedo sudah 3 hari, ringan, usia 25 tahun"})
    res = _chat_post(client, "/api/chat", {"message": "tidak ada"})
    data = res.get_json()
    asked_ctx = []
    while data["stage"] == "tanya":
        last = data["messages"][-1]
        if last.get("kind") == "context_question":
            asked_ctx.append(last["context_q"])
        res = _chat_post(client, "/api/chat", {"message": "tidak"})
        data = res.get_json()
    assert data["stage"] == "selesai"
    assert asked_ctx == []  # jerawat tidak butuh travel, dan duration/severity/age sudah disebut

    # Demam tanpa menyebut durasi/keparahan/usia/bepergian -> travel harus ditanyakan
    _chat_post(client, "/api/chat/reset", {})
    _chat_post(client, "/api/chat", {"message": "saya demam dan menggigil"})
    res = _chat_post(client, "/api/chat", {"message": "tidak ada"})
    data = res.get_json()
    asked_ctx2 = []
    while data["stage"] == "tanya":
        last = data["messages"][-1]
        if last.get("kind") == "context_question":
            asked_ctx2.append(last["context_q"])
        res = _chat_post(client, "/api/chat", {"message": "tidak"})
        data = res.get_json()
    assert data["stage"] == "selesai"
    assert "travel" in asked_ctx2 and "duration" in asked_ctx2


def test_chat_api_rejects_invalid_payload_types_and_answers(client):
    for payload in (
        [],
        {"message": ["demam"]},
        {"message": 123},
        {"message": "demam", "quick_answer": "unknown"},
        {"message": "demam", "quick_answer": []},
        {"message": "demam", "llm_consent": "yes"},
    ):
        response = _chat_post(client, "/api/chat", payload)
        assert response.status_code == 400

