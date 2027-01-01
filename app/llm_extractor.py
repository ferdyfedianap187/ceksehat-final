"""Ekstraksi gejala opsional berbasis LLM dengan validasi JSON ketat dan fallback NLP.

Aturan keamanan:
- API key hanya dibaca dari environment variable (CEKSEHAT_LLM_API_KEY).
- Teks keluhan TIDAK pernah dicatat ke log.
- Hanya dijalankan jika pengguna memberi persetujuan (consent=True) dan konfigurasi tersedia.
- Keluaran divalidasi ketat terhadap ID gejala di app.symptoms.IDS.
- LLM tidak menentukan penyakit atau memberi saran medis.
"""
import json
import math
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .nlp import NEGATIVE, POSITIVE, UNCERTAIN, Analysis, analyze
from .symptoms import IDS

VALID_STATUSES = {"ya": POSITIVE, "tidak": NEGATIVE, "ragu": UNCERTAIN,
                  POSITIVE: POSITIVE, NEGATIVE: NEGATIVE, UNCERTAIN: UNCERTAIN}
VALID_SEVERITIES = {"ringan", "sedang", "berat", ""}


@dataclass
class ExtractionResult:
    analysis: Analysis
    severity: str = ""
    used_llm: bool = False


def get_llm_config():
    """Baca konfigurasi LLM tanpa membuat timeout rusak mematikan chatbot."""
    try:
        timeout = float(os.environ.get("CEKSEHAT_LLM_TIMEOUT", "6.0"))
        if not math.isfinite(timeout):
            raise ValueError
    except (TypeError, ValueError):
        timeout = 6.0

    return {
        "provider": os.environ.get("CEKSEHAT_LLM_PROVIDER", "").strip().lower(),
        "model": os.environ.get("CEKSEHAT_LLM_MODEL", "").strip(),
        "api_key": os.environ.get("CEKSEHAT_LLM_API_KEY", "").strip(),
        "base_url": os.environ.get("CEKSEHAT_LLM_BASE_URL", "").strip(),
        "timeout": min(30.0, max(1.0, timeout)),
    }


def is_llm_configured(cfg=None):
    cfg = cfg or get_llm_config()
    return bool(cfg["provider"] and cfg["model"] and cfg["api_key"])


def validate_llm_json(raw_payload):
    """Validasi ketat JSON keluaran LLM; buang ID tidak dikenal atau nilai tidak valid."""
    if isinstance(raw_payload, str):
        data = json.loads(raw_payload)
    elif isinstance(raw_payload, dict):
        data = raw_payload
    else:
        raise ValueError("Keluaran LLM bukan objek JSON.")

    if not isinstance(data, dict):
        raise ValueError("Keluaran LLM harus berupa objek JSON.")

    raw_symptoms = data.get("symptoms") or {}
    if not isinstance(raw_symptoms, dict):
        raise ValueError("Field symptoms harus berupa objek.")

    status = {}
    for sid, val in raw_symptoms.items():
        if sid not in IDS:
            continue
        norm_val = VALID_STATUSES.get(str(val).strip().lower())
        if norm_val:
            status[sid] = norm_val

    duration = str(data.get("duration") or "").strip()[:60]
    severity = str(data.get("severity") or "").strip().lower()
    if severity not in VALID_SEVERITIES:
        severity = ""

    return status, duration, severity


def _build_prompt(text):
    ids_csv = ", ".join(IDS)
    return (
        "Ekstrak gejala dari keluhan pasien ke JSON saja tanpa penjelasan. "
        f"Gunakan HANYA ID gejala berikut: [{ids_csv}]. "
        "Format: {\"symptoms\": {\"<id>\": \"ya|tidak|ragu\"}, "
        "\"duration\": \"<durasi atau kosong>\", \"severity\": \"ringan|sedang|berat|\"}. "
        "Tafsirkan hanya gejala yang benar-benar disebutkan. "
        "Bedakan keluhan pengguna sendiri, orang lain, dan riwayat masa lalu. "
        "Gunakan 'ragu' untuk pertanyaan, dugaan, atau konteks yang tidak jelas. "
        "Jangan mengubah gejala yang disangkal menjadi 'ya'. "
        "Jangan menyimpulkan gejala hanya dari nama penyakit atau kekhawatiran pengguna. "
        "Jangan mendiagnosis atau memberi saran medis.\n"
        f"Keluhan: {text}"
    )


def _call_provider(text, cfg):
    provider = cfg["provider"]
    prompt = _build_prompt(text)

    if provider in ("openai", "openai_compatible"):
        url = cfg["base_url"] or "https://api.openai.com/v1/chat/completions"
        body = json.dumps({
            "model": cfg["model"],
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['api_key']}",
        }
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=cfg["timeout"]) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]

    if provider == "gemini":
        base = cfg["base_url"] or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base}/models/{cfg['model']}:generateContent?key={cfg['api_key']}"
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=cfg["timeout"]) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["candidates"][0]["content"]["parts"][0]["text"]

    raise ValueError(f"Penyedia LLM tidak dikenal: {provider}")


def extract_with_fallback(text, consent=False, caller=None):
    """Ekstrak gejala menggunakan LLM jika consent=True & terkonfigurasi, fallback ke NLP lokal."""
    local = analyze(text)
    cfg = get_llm_config()
    if not consent or not is_llm_configured(cfg):
        return ExtractionResult(analysis=local, severity="", used_llm=False)

    try:
        raw_json = caller(text, cfg) if caller else _call_provider(text, cfg)
        llm_status, llm_duration, llm_severity = validate_llm_json(raw_json)
        # Gabungkan dengan NLP lokal sebagai pengaman jika ada gejala yang sudah pasti
        merged = dict(local.status)
        notes = list(local.notes)
        for sid, st in llm_status.items():
            if sid not in merged:
                merged[sid] = st
            elif merged[sid] != st:
                # Konflik ekstraksi tidak boleh dipaksa menjadi ya atau tidak.
                merged[sid] = UNCERTAIN
                notes.append(f"Ekstraksi gejala {sid} berbeda antara NLP lokal dan LLM; perlu konfirmasi.")
        analysis = Analysis(
            normalized=local.normalized,
            status=merged,
            mentions=local.mentions,
            notes=notes,
            duration=llm_duration or local.duration,
        )
        return ExtractionResult(analysis=analysis, severity=llm_severity, used_llm=True)
    except Exception:
        # Gangguan jaringan atau respons provider yang berubah tidak boleh menghentikan chatbot.
        return ExtractionResult(analysis=local, severity="", used_llm=False)
