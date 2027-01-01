"""NLP Bahasa Indonesia berbasis aturan: normalisasi, typo, frasa, negasi, konteks."""
import re
from dataclasses import dataclass, field

from .symptoms import SYMPTOMS

POSITIVE, NEGATIVE, UNCERTAIN = "positive", "negative", "uncertain"

NORMALIZE = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "engga": "tidak", "ndak": "tidak", "nda": "tidak", "tdk": "tidak", "tak": "tidak", "kagak": "tidak",
    "gaada": "tidak ada", "gada": "tidak ada", "blm": "belum", "blom": "belum", "belom": "belum",
    "sy": "saya", "aku": "saya", "gue": "saya", "gua": "saya", "gw": "saya", "ak": "saya",
    "bgt": "banget", "udh": "sudah", "udah": "sudah", "sdh": "sudah", "dah": "sudah", "trs": "terus",
    "yg": "yang", "dg": "dengan", "dgn": "dengan", "sm": "sama", "jg": "juga", "tp": "tapi", "tpi": "tapi",
    "krn": "karena", "karna": "karena", "skt": "sakit", "sakitt": "sakit", "pusink": "pusing",
    "kpl": "kepala", "kpala": "kepala", "nafas": "napas", "bernafas": "bernapas", "pernafasan": "pernapasan",
    "tenggorok": "tenggorokan", "tengorokan": "tenggorokan", "mencret": "diare", "mencret2": "diare",
    "lemes": "lemas", "capek": "lelah", "cape": "lelah", "capai": "lelah", "ilang": "hilang",
    "gatel": "gatal", "item": "hitam", "idung": "hidung", "idungnya": "hidung", "ngilu": "nyeri",
    "linu": "nyeri", "meler2": "meler", "dri": "dari", "hr": "hari", "mnggu": "minggu", "tdi": "tadi",
    "puyeng": "pusing", "mumet": "pusing", "gejala2": "gejala", "bab2": "bab", "keliatan": "kelihatan",
    "kmrn": "kemarin", "mampet": "tersumbat", "burem": "buram", "mriang": "meriang",
    # Variasi bahasa daerah yang umum; dinormalisasi sebelum pencocokan frasa.
    "awak": "badan", "sirah": "kepala", "weteng": "perut", "watuk": "batuk",
    "pileg": "pilek", "mangan": "makan", "mutah": "muntah", "arep": "ingin",
    "ora": "tidak", "loyo": "lesu", "kabeh": "semua", "bengi": "malam",
    "pait": "pahit", "mules": "melilit", "cangkem": "mulut", "ngos2an": "ngos ngosan",
}
# Kata umum yang tidak boleh "dikoreksi" menjadi kata gejala.
PROTECTED = {
    "dalam", "malam", "makan", "badan", "bidan", "lemah", "lemas", "kemarin", "sejak", "hari", "sehat",
    "sakit", "sikap", "tetapi", "namun", "hanya", "sudah", "masih", "mulai", "terus", "sekali", "sedikit",
    "kalau", "bisa", "tidak", "belum", "bukan", "tanpa", "dengan", "disertai", "merasa", "terasa",
    "mengalami", "seperti", "setelah", "sebelum", "rumah", "kerja", "minum", "tidur", "bangun",
    "pagi", "siang", "sore", "minggu", "bulan", "tahun", "banget", "sangat", "agak", "mungkin",
    "bentuk", "bantal", "batal", "basah", "bapak", "masuk", "angin", "buruk", "berat", "ringan",
    "depan", "belakang", "samping", "sekitar", "bagian", "warna", "putih", "merah", "kuning",
    "suka", "sering", "jarang", "kadang", "selalu", "lagi", "juga", "saya", "kamu", "dokter", "gantung",
}
NEGATORS = {"tidak", "bukan", "tanpa", "belum"}
CONTRAST = {"tetapi", "tapi", "namun", "cuma", "melainkan", "sedangkan", "hanya", "tetap"}
CONNECTORS = {"dan", "atau", "serta", "maupun", ",", "juga", "ataupun"}
# Kata yang boleh berada di antara penyangkalan dan gejalanya.
SKIPPABLE = {
    "ada", "mengalami", "merasa", "merasakan", "terasa", "rasa", "pernah", "sama", "sekali", "sedang",
    "lagi", "disertai", "juga", "sih", "kok", "begitu", "keluhan", "gejala", "masalah", "kena",
    "saya", "sampai", "yang", "namanya", "ada",
}
UNCERTAIN_CUES = {"mungkin", "sepertinya", "kayaknya", "kayanya", "entah", "takut", "khawatir",
                  "apakah", "jangan", "kalau", "jika", "apa"}
HISTORY_CUES = {"dulu", "pernah", "waktu itu", "tahun lalu", "bulan lalu", "riwayat"}
OTHER_PERSON = {"ibu", "ayah", "bapak", "mama", "papa", "anak", "adik", "kakak", "suami", "istri",
                "teman", "nenek", "kakek", "tetangga", "keluarga", "orang"}
FILLER_STOP = NEGATORS | CONTRAST | {"dan", "atau", "serta", ",", "."}


@dataclass
class Token:
    text: str
    clause: int


@dataclass
class Mention:
    symptom: str
    status: str
    start: int
    end: int
    text: str
    note: str = ""


@dataclass
class Analysis:
    normalized: str
    status: dict = field(default_factory=dict)  # id -> positive/negative/uncertain
    mentions: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    duration: str = ""

    def ids(self, status):
        return [sid for sid, value in self.status.items() if value == status]


def _compile(phrase):
    """Frasa -> daftar (pilihan_kata, jeda_maksimum_sebelum)."""
    slots, gap = [], 0
    for part in phrase.split():
        if part == "~":
            gap = 3
            continue
        slots.append((frozenset(part.split("|")), gap))
        gap = 0
    return slots


PATTERNS = [(s.id, _compile(p)) for s in SYMPTOMS for p in s.phrases]
VOCABULARY = {w for _, slots in PATTERNS for words, _ in slots for w in words} | {"pusing"}


def _distance_one(a, b):
    """True bila jarak Damerau-Levenshtein antara a dan b tepat 1."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _correct(word):
    if word in VOCABULARY or word in PROTECTED or len(word) < 5 or not word.isalpha():
        return word
    matches = [v for v in VOCABULARY if len(v) >= 5 and _distance_one(word, v)]
    return matches[0] if len(matches) == 1 else word


def _normalize_word(word):
    if word in NORMALIZE:
        return NORMALIZE[word]
    word = re.sub(r"(.)\1{2,}", r"\1", word)        # demaaam -> demam
    word = re.sub(r"^([a-z]+)2$", r"\1", word)       # batuk2 -> batuk
    if word in NORMALIZE:
        return NORMALIZE[word]
    if word not in VOCABULARY and word not in PROTECTED:
        stripped = re.sub(r"(nya|ku|mu|lah|kah|an(?=nya))$", "", word)
        stripped = NORMALIZE.get(stripped, stripped)
        if len(stripped) >= 3 and (stripped in VOCABULARY or stripped in PROTECTED):
            return stripped
    return _correct(word)


def tokenize(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"\b([a-z]{3,})-\1\b", r"\1", text)  # bintik-bintik -> bintik
    text = text.replace("-", " ").replace("/", " atau ")
    raw = re.findall(r"[a-z0-9]+|[.!?;,\n]", text)
    tokens, clause = [], 0
    for item in raw:
        if item in ".!?;\n":
            if item == "?" and tokens:
                tokens.append(Token("?", clause))
            clause += 1
            continue
        for word in _normalize_word(item).split() if item != "," else [","]:
            tokens.append(Token(word, clause))
    return tokens


def _match_at(tokens, start, slots):
    """Kembalikan daftar indeks yang cocok mulai dari `start`, atau None."""
    if tokens[start].text not in slots[0][0]:
        return None
    used, pos = [start], start
    for words, gap in slots[1:]:
        found = None
        for j in range(pos + 1, min(pos + 2 + gap, len(tokens))):
            if tokens[j].clause != tokens[start].clause:
                break
            if tokens[j].text in words:
                found = j
                break
            # sisipan tidak boleh melewati kata penghubung; "tidak" boleh (jadi penyangkalan)
            if tokens[j].text in FILLER_STOP - NEGATORS:
                break
        if found is None:
            return None
        used.append(found)
        pos = found
    return used


def _find_mentions(tokens):
    candidates = []
    for sid, slots in PATTERNS:
        for i in range(len(tokens)):
            used = _match_at(tokens, i, slots)
            if used:
                candidates.append((sid, used))
    # "pusing" sendirian bermakna ganda (sakit kepala atau pusing berputar)
    for i, tok in enumerate(tokens):
        if tok.text == "pusing":
            candidates.append(("?pusing", [i]))
    # frasa terpanjang menang; satu kata tidak dipakai dua gejala berbeda,
    # kecuali frasanya identik (mis. "panas dingin" = demam + menggigil)
    candidates.sort(key=lambda c: (-len(c[1]), c[1][-1] - c[1][0], c[1][0]))
    taken, chosen = {}, []
    for sid, used in candidates:
        span = tuple(used)
        if all(taken.get(i) in (None, span) for i in used):
            if (sid, span) not in chosen:
                chosen.append((sid, span))
            for i in used:
                taken[i] = span
    return sorted(chosen, key=lambda c: c[1][0])


def _before(tokens, start, limit=6):
    """Kata sebelum `start` dalam klausa yang sama, terdekat lebih dulu."""
    out, i = [], start - 1
    while i >= 0 and len(out) < limit and tokens[i].clause == tokens[start].clause:
        out.append(tokens[i].text)
        i -= 1
    return out


def _negated_before(words):
    for index, word in enumerate(words):
        if word in NEGATORS:
            following = words[index + 1] if index + 1 < len(words) else ""
            nxt = words[index - 1] if index else ""
            if nxt == "hanya" or following == "apakah":   # "tidak hanya X"
                return False
            return True
        if word == "terlalu":
            continue
        if word not in SKIPPABLE:
            return False
    return False


def _negated_after(tokens, end):
    words = []
    for tok in tokens[end + 1:end + 6]:
        if tok.clause != tokens[end].clause or tok.text in CONTRAST | {",", "dan"}:
            break
        words.append(tok.text)
    tail = " ".join(words)
    if re.match(r"^(saya )?((sih|nya) )?(sudah )?(tidak|belum) (turun|hilang|sembuh|reda|berhenti|membaik|kunjung)", tail):
        return False
    return bool(re.match(
        r"^(?:saya )?(?:(?:sih|juga|sekarang) )*(?:tidak ada|tidak$|tidak lagi|sudah tidak|sudah hilang|sudah sembuh|sudah reda|sudah berhenti|sama sekali tidak|enggak$)",
        tail))


def _duration(text):
    number = r"(\d+|se|satu|dua|tiga|empat|lima|enam|tujuh|beberapa)"
    match = re.search(rf"\b{number}\s*(jam|hari|minggu|bulan)\b", text)
    if match:
        return match.group(0).replace("se ", "se")
    match = re.search(
        r"\bse(hari|harian|minggu|bulan)\b|\bsejak (kemarin|tadi pagi|tadi malam|semalam|pagi|malam)\b"
        r"|\b(tadi pagi|tadi malam|semalam|seharian|bulan ini|minggu lalu|bulan lalu|tahun lalu)\b",
        text,
    )
    return match.group(0) if match else ""


def analyze(text):
    tokens = tokenize(text)
    normalized = " ".join(t.text for t in tokens)
    result = Analysis(normalized=normalized, duration=_duration(normalized))
    previous = None

    for sid, used in _find_mentions(tokens):
        start, end = used[0], used[-1]
        span = " ".join(t.text for t in tokens[start:end + 1])
        phrase_words = [tokens[i].text for i in used]
        inside = [tokens[i].text for i in range(start, end + 1) if i not in used]
        before = _before(tokens, start)
        clause = [t.text for t in tokens if t.clause == tokens[start].clause]
        status, note = POSITIVE, ""

        # "demam berdarah" adalah nama penyakit, bukan laporan gejala demam
        if phrase_words[-1] == "demam" and end + 1 < len(tokens) and tokens[end + 1].text == "berdarah":
            continue
        # "panas dalam" bukan demam
        if phrase_words[-1] == "panas" and end + 1 < len(tokens) and tokens[end + 1].text == "dalam":
            continue
        # "dada saya panas" / "perut saya panas" bukan demam
        if sid == "fever" and span == "saya panas" and any(
            w in {"dada", "perut", "lambung", "ulu", "tenggorokan", "kulit", "mata"} for w in before
        ):
            continue

        owns_negator = any(w in NEGATORS for w in phrase_words)
        uncertain = False
        for i, word in enumerate(before):
            if word in CONTRAST:
                break
            if word in UNCERTAIN_CUES or (word in {"yakin", "tahu"} and i + 1 < len(before)
                                          and before[i + 1] in {"tidak", "kurang", "belum"}):
                uncertain = True
                break

        negated = any(w in NEGATORS for w in inside)
        if not negated and not owns_negator:
            negated = _negated_before(before) or _negated_after(tokens, end)
        # penyangkalan menyebar pada daftar: "tidak batuk, pilek, atau demam"
        if not negated and previous and previous.status == NEGATIVE and tokens[previous.end].clause == tokens[start].clause:
            between = [t.text for t in tokens[previous.end + 1:start]]
            if between and between[0] in CONNECTORS and all(w in CONNECTORS | {"ada", "juga"} for w in between):
                negated = True

        history = any(cue in " ".join(before) for cue in HISTORY_CUES) and "pernah" not in [
            w for w in before[:3] if "tidak" in before]
        others = [w for w in clause if w in OTHER_PERSON]

        subsided = sid == "fever" and re.match(r"^(saya )?(sudah )?(turun|reda)\b",
                                              " ".join(t.text for t in tokens[end + 1:end + 4]))
        if subsided:
            status, note = UNCERTAIN, "menyebut demam yang sudah turun"
        elif uncertain or "?" in clause:
            status, note = UNCERTAIN, "diungkapkan dengan ragu atau berupa pertanyaan"
        elif negated:
            status = NEGATIVE
        elif history:
            status, note = UNCERTAIN, "tampaknya riwayat lampau"
        elif others:
            status, note = UNCERTAIN, "tampaknya menyangkut orang lain"

        if sid == "?pusing":
            for target in ("headache", "dizziness"):
                mention = Mention(target, NEGATIVE if status == NEGATIVE else UNCERTAIN, start, end, span,
                                  "kata 'pusing' bermakna ganda")
                result.mentions.append(mention)
            previous = result.mentions[-1]
            continue

        previous = Mention(sid, status, start, end, span, note)
        result.mentions.append(previous)

    # suhu tubuh yang disebut dengan angka (>= 38 derajat)
    reading = re.search(r"\bsuhu\b(?: \w+){0,4}? (3[89]|4[0-2])\b", normalized)
    if reading and not any(m.symptom == "fever" for m in result.mentions):
        result.mentions.append(Mention("fever", POSITIVE, 0, 0, reading.group(0)))

    grouped = {}
    for m in result.mentions:
        grouped.setdefault(m.symptom, []).append(m)
    for sid, items in grouped.items():
        statuses = {m.status for m in items if m.note != "kata 'pusing' bermakna ganda"}
        if not statuses:
            result.status[sid] = items[0].status
        elif {POSITIVE, NEGATIVE} <= statuses:
            result.status[sid] = UNCERTAIN
            result.notes.append("Ada pernyataan yang tampak bertentangan; mohon konfirmasi.")
        elif POSITIVE in statuses:
            result.status[sid] = POSITIVE
        elif NEGATIVE in statuses:
            result.status[sid] = NEGATIVE
        else:
            result.status[sid] = UNCERTAIN
    result.notes += sorted({f"Sebagian keluhan {m.note}." for m in result.mentions if m.note})
    return result
