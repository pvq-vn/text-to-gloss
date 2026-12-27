"""
2-Tier CPU VSL Gloss Retriever (RAG Top-25).

Faithfully reproduces the retrieval logic used during QLoRA SFT (u1b),
Offline BT+DPO (u2b), and Test-300 benchmark evaluation:
  - Tier 1: Unicode NFC + open-syllable Vietnamese tone normalization -> greedy
            longest-match + overlapping n-gram lookup over `canonical_labels.csv`
            and `alias_map.csv` -> homonym expansion -> structural VSL cues
            (discontinuous yes/no questions, WH-cues, negative & multi-digit numbers)
            -> context-gated false-friend trap filtering.
  - Tier 2: Vietnamese lexical paraphrase bridges (`VI_TO_VSL_BRIDGES`) + Vietnamese
            word segmentation (`pyvi.ViTokenizer`) + exact Okapi BM25 (`k1=1.5, b=0.75`)
            + tail reservation for core VSL grammatical anchors.
"""

from __future__ import annotations

import csv
import math
import re
import unicodedata
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .config import DEFAULT_ASSETS_DIR, DEFAULT_TOP_K

try:
    from pyvi import ViTokenizer
except ImportError:  # pragma: no cover - optional degraded fallback only if pyvi missing
    ViTokenizer = None  # type: ignore[assignment]

ORTHO_PAIRS = [
    ("oà", "òa"), ("oá", "óa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
    ("oè", "òe"), ("oé", "óe"), ("oẻ", "ỏe"), ("oẽ", "õe"), ("oẹ", "ọe"),
    ("uỳ", "ùy"), ("uý", "úy"), ("uỷ", "ủy"), ("uỹ", "ũy"), ("uỵ", "ụy"),
]

# Light Vietnamese function words given lower weight in Tier 2 BM25 (never removed from Tier 1)
VI_STOPWORDS: Set[str] = {
    "là", "của", "và", "các", "những", "một", "cho", "về", "đến", "từ",
    "để", "này", "đó", "kia", "thì", "mà", "như", "rất", "quá", "lắm",
    "đang", "đã", "sẽ", "được", "bị", "vào", "ra", "lên", "xuống", "ở",
    "cái", "chiếc", "nhưng", "vì", "nên", "nếu", "khi", "lúc", "nhé", "nhỉ", "ạ", "ơi",
}

# Bidirectional Vietnamese number word <-> digit mapping
NUM_WORD_TO_DIGIT: Dict[str, str] = {
    "không": "0 (số không)",
    "một": "1", "mốt": "1",
    "hai": "2",
    "ba": "3",
    "bốn": "4", "tư": "4",
    "năm": "5", "lăm": "5",
    "sáu": "6",
    "bảy": "7",
    "tám": "8",
    "chín": "9",
    "mười": "10",
    "trăm": "100",
    "nghìn": "1000 (một nghìn)", "ngàn": "1000 (một nghìn)",
    "triệu": "1 000 000 (một triệu)",
    "tỉ": "1 000 000 000 (một tỉ)", "tỷ": "1 000 000 000 (một tỉ)",
}

DIGIT_TO_NUM_WORD: Dict[str, str] = {
    "0": "0 (số không)", "1": "một", "2": "hai", "3": "ba (số 3)",
    "4": "bốn", "5": "năm (số 5)", "6": "sáu", "7": "bảy",
    "9": "chín (số 9)", "10": "mười", "100": "một trăm", "1000": "một nghìn",
}

# Linguistically grounded Vietnamese -> VSL lexical paraphrase bridges for Tier 2 expansion
VI_TO_VSL_BRIDGES: Dict[str, List[str]] = {
    # Pronouns / deixis in VSL
    "cậu": ["bạn"], "anh": ["anh trai", "bạn"], "chị": ["bạn"], "em": ["bạn", "mình"],
    "ông": ["bạn"], "bà": ["bạn"], "quý khách": ["bạn", "các bạn"], "tớ": ["mình"],
    "con": ["mình"], "cháu": ["mình"],
    # Negation & polarity cues
    "chưa": ["không"], "chẳng": ["không"], "chả": ["không"], "đừng": ["không"],
    "thay vì": ["không"], "ngoại trừ": ["không"], "trừ": ["không"], "thiếu": ["không"],
    "tránh": ["không"], "không thể": ["không", "có thể"],
    "không vấn đề gì": ["không sao", "không có gì"], "không vấn đề": ["không sao"],
    "đừng lo": ["không sao"], "không sao đâu": ["không sao"],
    # Questions / confirmation
    "thì sao": ["thế nào?"], "ra sao": ["thế nào?"], "làm sao": ["thế nào?"],
    "làm thế nào": ["thế nào?"], "như thế nào": ["thế nào?"],
    "có phải": ["đúng không?", "phải không?", "có"],
    "phải không": ["đúng không?", "phải không?"],
    "đấy chứ": ["đúng không?"], "chứ": ["đúng không?"],
    "nào": ["cái gì?", "thế nào?"],
    "và bạn": ["còn bạn?", "còn"], "còn bạn": ["còn bạn?", "còn"],
    # Common VSL lexicalized core concepts
    "vâng": ["đúng"], "chính xác": ["đúng"], "chuẩn": ["đúng"], "phải": ["đúng"],
    "thực sự": ["sự thật"], "thực ra": ["sự thật"], "thật sự": ["sự thật"],
    "hoàn toàn": ["sự thật"], "quả thật": ["sự thật"],
    "nữa": ["thêm", "còn"], "phụ": ["thêm"], "bổ sung": ["thêm"],
    "rất": ["nhiều"], "quá": ["nhiều"], "đông": ["nhiều"], "đủ loại": ["nhiều"],
    "tràn ngập": ["nhiều"], "hàng loạt": ["nhiều"], "hầu hết": ["nhiều"], "những": ["nhiều"],
    "với": ["cùng"], "vậy": ["cũng", "cùng"], "như vậy": ["cũng vậy", "cũng"],
    "tương tự": ["giống nhau", "cũng"],
    "ra ngoài": ["đi", "ra ngoài"], "tới": ["đến", "đi"], "sang": ["đi"],
    "ghé": ["đi", "đến"], "theo": ["đi"], "rời": ["đi"], "qua": ["đi"],
    "xin vui lòng": ["giúp đỡ", "xin"], "làm ơn": ["giúp đỡ", "xin"],
    "hỗ trợ": ["giúp đỡ"], "nhờ": ["giúp đỡ"], "giúp": ["giúp đỡ"],
    "quan sát": ["coi (xem)"], "ngắm": ["coi (xem)"], "nhìn": ["coi (xem)"],
    "xem": ["coi (xem)"], "theo dõi": ["coi (xem)", "theo dõi"],
    "giá": ["giá trị", "tiền"], "phí": ["tiền"], "chi phí": ["tiền"], "chi trả": ["tiền"],
    "trả": ["tiền"], "lương": ["tiền"], "đắt": ["tiền"], "rẻ": ["tiền"],
    "tệ": ["tiền"], "đô": ["tiền"], "đồng": ["tiền"], "tính phí": ["tiền"],
    "ổn": ["tốt"], "hữu ích": ["tốt"], "tuyệt vời": ["tốt"], "tuyệt": ["tốt"],
    "khá": ["tốt"], "hay": ["tốt"], "được": ["tốt", "có"],
    "tâm trí": ["nghĩ"], "cho rằng": ["nghĩ"], "đoán": ["nghĩ"], "ý tưởng": ["nghĩ"],
    "cân nhắc": ["nghĩ"], "tưởng": ["nghĩ"],
    "tìm kiếm": ["muốn", "tìm hiểu"], "định": ["muốn"], "sẽ": ["muốn"],
    "mong": ["muốn"], "hy vọng": ["hi vọng"],
    "vẫn": ["còn", "có"], "còn": ["còn", "có"], "đã": ["có"],
    "tiệm": ["cửa hàng"], "shop": ["cửa hàng"], "cửa tiệm": ["cửa hàng"],
    "cho": ["cho"], "tặng": ["cho"], "gửi": ["cho", "gửi"],
    "thích": ["thích", "muốn"], "yêu thích": ["thích"],
    "trò chuyện": ["nói chuyện"], "nói": ["nói chuyện", "kể"], "kể": ["kể chuyện", "kể"],
    "nghe": ["lắng nghe"], "hiểu": ["hiểu"], "nhớ": ["ghi nhớ"],
    "mua sắm": ["mua"], "sửa chữa": ["sửa"], "chuẩn bị": ["chuẩn bị"],
    "lớn": ["to"], "nhỏ": ["bé (nhỏ)", "nhỏ"], "nhanh": ["nhanh"], "chậm": ["chậm"],
    "hiện tại": ["bây giờ"], "lúc này": ["bây giờ"], "ngay": ["bây giờ"],
    "giờ": ["bây giờ", "giờ"], "hiện nay": ["bây giờ", "hiện nay"], "đang": ["bây giờ"],
    "kiểm tra": ["coi (xem)", "kiểm tra"], "thử": ["coi (xem)", "thử"],
    "cũng": ["cũng"], "đều": ["cũng", "nhiều"],
    "nâng cao": ["cải thiện", "phát triển", "tiến bộ"],
    "cải thiện": ["cải thiện", "phát triển"],
    "số nhà": ["con số", "địa chỉ", "nhà cửa"],
    "nhà": ["nhà cửa", "địa chỉ"],
    # Verified in-vocab bridges (anti-compound-splitting & pronoun/currency/weather coverage)
    "anh ấy": ["anh trai", "chàng trai", "đàn ông"],
    "anh ta": ["anh trai", "chàng trai", "đàn ông"],
    "cô ấy": ["cô", "phụ nữ"],
    "chị ấy": ["chị", "phụ nữ"],
    "cậu ấy": ["bạn"],
    "bạn ấy": ["bạn"],
    "đô la": ["ngoại tệ", "tiền tệ", "tiền"],
    "usd": ["ngoại tệ", "tiền tệ", "tiền"],
    "thanh toán": ["trả (đt)", "tiền"],
    "hộ chiếu": ["giấy tờ"],
    "tờ khai": ["tờ giấy", "khai báo"],
    "chủ nhà": ["gia chủ", "chính chủ"],
    "xác nhận": ["xác minh", "chứng nhận"],
    "khách sáo": ["lịch sự", "lễ phép"],
    "chủ yếu": ["quan trọng", "chủ chốt"],
    "luôn luôn": ["liên tục"],
    "không ngừng": ["liên tục"],
    "thử sức": ["thử", "cố gắng"],
    "cách": ["phương pháp", "biện pháp"],
    "phút": ["một phút"],
    "giây": ["một giây"],
    "âm": ["dưới", "0 (số không)"],
    "phía đông": ["phương đông"],
    "đáng kể": ["nhiều", "quan trọng"],
    "thời gian": ["giờ", "ngày"],
    "nghỉ phép": ["nghỉ", "xin phép"],
    "xin nghỉ": ["nghỉ", "xin phép"],
    "vài": ["một ít", "mấy"],
    "tất nhiên": ["chắc chắn", "đồng ý"],
    # Anti-H11 bridges
    "vui lòng": ["xin", "mời"],
    "miền bắc": ["phía bắc"],
    "miền đông": ["phương đông"],
    "hàng": ["vật", "bán hàng"],
    "hàng hóa": ["vật", "bán hàng"],
    "độ": ["nhiệt độ"],
    "công ty": ["doanh nghiệp"],
    "sinh viên": ["học sinh"],
    "id sinh viên": ["thẻ", "học sinh"],
    "thẻ sinh viên": ["thẻ", "học sinh"],
    "toán học": ["toán"],
    "chắc": ["chắc chắn"],
    "không chắc": ["không", "chắc chắn"],
    "chắc là": ["chắc chắn"],
    "làm gì": ["làm việc", "thực hiện", "cái gì?"],
    "tìm thấy": ["tìm hiểu"],
    "hành chính": ["văn phòng", "quản lý"],
}

# Context-gated labels: NEVER emitted unless source sentence matches required context regex
CONTEXT_GATED_LABELS: Dict[str, re.Pattern[str]] = {
    "anh (nước anh)": re.compile(
        r"\b(nước anh|người anh|tiếng anh|anh quốc|vương quốc anh|london|luân đôn|england|britain|uk)\b"
    ),
    "miền bắc việt nam": re.compile(r"\b(việt nam|vn)\b"),
    "miền nam việt nam": re.compile(r"\b(việt nam|vn)\b"),
    "nước việt nam": re.compile(r"\b(việt nam|vn)\b"),
    "bản đồ việt nam": re.compile(r"\b(việt nam|vn)\b"),
    "yêu nước việt nam": re.compile(r"\b(việt nam|vn)\b"),
    "khu vực cách ly": re.compile(r"\b(cách ly|dịch|covid|bệnh viện|lây nhiễm)\b"),
    "hộ khẩu": re.compile(r"\b(hộ khẩu|thường trú|tạm trú)\b"),
    "đánh giá": re.compile(r"\b(đánh giá|nhận xét|chấm điểm|xếp loại)\b"),
    "la": re.compile(r"\b(la hét|la mắng|la lên|hét|gào)\b"),
    "sáo": re.compile(r"\b(thổi sáo|cây sáo|chim sáo|sáo trúc)\b"),
    "toán": re.compile(r"\b(môn toán|học toán|làm toán|bài toán|toán học|tính toán|phép tính)\b"),
    "chiếu": re.compile(r"\b(chiếu phim|máy chiếu|trải chiếu|nằm chiếu|hình chiếu|chiếu sáng)\b"),
    "siêu âm độ mờ gáy": re.compile(r"\b(siêu âm|thai|bầu|mờ gáy)\b"),
    "điều độ": re.compile(r"\bđiều độ\b"),
    "đáng quý": re.compile(r"\b(đáng quý|quý giá|quý báu|quý)\b"),
    "hàng chục nghìn": re.compile(r"\b(hàng chục nghìn|chữ số|lớp nghìn)\b"),
    "hàng chục triệu": re.compile(r"\b(hàng chục triệu|chữ số)\b"),
    "hàng trăm nghìn": re.compile(r"\b(hàng trăm nghìn|chữ số)\b"),
    "hàng chục": re.compile(r"\b(hàng chục|chữ số)\b"),
    "hàng trăm": re.compile(r"\b(hàng trăm|chữ số)\b"),
    "hàng nghìn": re.compile(r"\b(hàng nghìn|chữ số)\b"),
    "hàng đơn vị": re.compile(r"\b(hàng đơn vị|chữ số)\b"),
    "con công": re.compile(r"\b(con công|chim công|múa công|lông công)\b"),
    "bưu chính": re.compile(r"\b(bưu chính|bưu điện|bưu cục|bưu phẩm)\b"),
}

# Core VSL grammatical operators appended at the tail of Tier 2 (up to 6 reserved slots)
VSL_CORE_GRAMMAR_ANCHORS: List[str] = [
    "không", "có", "bạn", "mình", "đi", "cho", "nhiều", "đến",
]

# Keep Vietnamese thousands-formatted numbers (2.000, 1.000.000, 2,000) and slash dates (18/4, 20/10) intact
TOKEN_RE = re.compile(
    r"\d{1,3}(?:[.,]\d{3})+(?![0-9a-zA-ZÀ-ỹ])|-?\d+(?:/\d+)?|[0-9a-zA-ZÀ-ỹ]+(?:[-/][0-9a-zA-ZÀ-ỹ]+)*",
    re.UNICODE,
)

# Only swap old->new tone placement on open syllables (hoà->hòa, khoẻ->khỏe, thuỷ->thủy),
# NEVER inside closed syllables with final consonants (toán, hoàn, toàn, khoảng).
_ORTHO_RE_PAIRS = [
    (re.compile(rf"{old}(?![a-zA-ZÀ-ỹ])"), new)
    for old, new in ORTHO_PAIRS
]

_PYVI_WARNED = False


def nfc_lower(text: Any) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    s = s.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


def norm_ortho(text: Any) -> str:
    s = nfc_lower(text)
    for pat, new in _ORTHO_RE_PAIRS:
        s = pat.sub(new, s)
    return s


def strip_punct_edges(text: str) -> str:
    return re.sub(r'^[\s\.,;:!\?"“”\'`\(\)\[\]]+|[\s\.,;:!\?"“”\'`\(\)\[\]]+$', "", text).strip()


def tokenize_words(text: str) -> List[str]:
    return TOKEN_RE.findall(norm_ortho(text))


def pyvi_terms(text: str) -> List[str]:
    """Return both pyvi compound terms (space-joined & underscored) and individual syllables."""
    global _PYVI_WARNED
    clean = norm_ortho(text)
    if not clean:
        return []
    if ViTokenizer is None:
        if not _PYVI_WARNED:
            warnings.warn(
                "Package 'pyvi' is not installed; falling back to regex tokenization for BM25. "
                "Install `pyvi` (`pip install pyvi`) to match exact benchmark RAG retrieval.",
                RuntimeWarning,
                stacklevel=2,
            )
            _PYVI_WARNED = True
        return tokenize_words(clean)

    seg = ViTokenizer.tokenize(clean)
    terms: List[str] = []
    for raw_tok in seg.split():
        tok = strip_punct_edges(raw_tok)
        if not tok:
            continue
        if "_" in tok:
            compound = tok.replace("_", " ")
            terms.append(compound)
            terms.append(tok)
            for sub in tok.split("_"):
                if sub:
                    terms.append(sub)
        else:
            terms.append(tok)
    return terms


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class VSLRetriever:
    """2-Tier CPU VSL Gloss Retriever (Longest-Match + Homonym Expansion + PyVi/BM25)."""

    def __init__(
        self,
        canonical_csv: Optional[Path] = None,
        alias_csv: Optional[Path] = None,
        default_variant_csv: Optional[Path] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        canonical_csv = Path(canonical_csv) if canonical_csv is not None else DEFAULT_ASSETS_DIR / "canonical_labels.csv"
        alias_csv = Path(alias_csv) if alias_csv is not None else DEFAULT_ASSETS_DIR / "alias_map.csv"
        default_variant_csv = (
            Path(default_variant_csv) if default_variant_csv is not None else DEFAULT_ASSETS_DIR / "default_variant.csv"
        )

        self._canon_rows = _read_csv_rows(canonical_csv)
        self._alias_rows = _read_csv_rows(alias_csv) if alias_csv.exists() else []
        self._default_rows = _read_csv_rows(default_variant_csv) if default_variant_csv.exists() else []

        self.bank_ids: List[str] = [r["bank_id"] for r in self._canon_rows]
        self.labels: List[str] = [r["canonical_label"] for r in self._canon_rows]
        self.bid_to_idx: Dict[str, int] = {bid: i for i, bid in enumerate(self.bank_ids)}
        self.bid_to_label: Dict[str, str] = dict(zip(self.bank_ids, self.labels))
        self.label_to_bid: Dict[str, str] = {norm_ortho(lbl): bid for lbl, bid in zip(self.labels, self.bank_ids)}
        self.raw_label_to_bid: Dict[str, str] = {nfc_lower(lbl): bid for lbl, bid in zip(self.labels, self.bank_ids)}

        # Homonym base -> list of all canonical bank_ids in that homonym group
        self.homonym_groups: Dict[str, List[str]] = defaultdict(list)
        self.bid_to_homonym_base: Dict[str, str] = {}
        for row in self._canon_rows:
            hb = (row.get("homonym_base") or "").strip()
            if hb:
                hb_norm = norm_ortho(hb)
                self.homonym_groups[hb_norm].append(row["bank_id"])
                self.bid_to_homonym_base[row["bank_id"]] = hb_norm

        # Map bare base of any parenthetical gloss for lookup
        self.paren_base_to_bids: Dict[str, List[str]] = defaultdict(list)
        for row in self._canon_rows:
            lbl = row["canonical_label"]
            m = re.match(r"^([^()]+?)\s*\(.+\)$", lbl)
            if m:
                base = norm_ortho(m.group(1).strip())
                if base:
                    self.paren_base_to_bids[base].append(row["bank_id"])

        # Unified Tier-1 lookup dictionary: normalized phrase -> list of bank_ids
        self.phrase_to_bids: Dict[str, List[str]] = defaultdict(list)
        self.alias_to_bid: Dict[str, str] = {}
        self.bid_to_aliases: Dict[str, List[str]] = defaultdict(list)

        def _register_phrase(phrase: str, bid: str) -> None:
            p = norm_ortho(phrase)
            if p and bid not in self.phrase_to_bids[p]:
                self.phrase_to_bids[p].append(bid)
            p_noq = p.rstrip("?").strip()
            if p_noq and p_noq != p and bid not in self.phrase_to_bids[p_noq]:
                self.phrase_to_bids[p_noq].append(bid)

        for bid, lbl in zip(self.bank_ids, self.labels):
            _register_phrase(lbl, bid)

        for hb, bids in self.homonym_groups.items():
            for bid in bids:
                _register_phrase(hb, bid)

        for row in self._alias_rows:
            a = norm_ortho(row.get("alias", ""))
            bid = row.get("bank_id", "")
            if a and bid in self.bid_to_idx:
                self.alias_to_bid[a] = bid
                self.bid_to_aliases[bid].append(a)
                _register_phrase(a, bid)

        # Compute max phrase token length for n-gram scanning
        self.phrase_tokens_map: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
        self.max_ngram = 1
        for phrase, bids in self.phrase_to_bids.items():
            toks = tuple(tokenize_words(phrase))
            if not toks:
                continue
            if len(toks) <= 8:
                self.max_ngram = max(self.max_ngram, len(toks))
                for bid in bids:
                    if bid not in self.phrase_tokens_map[toks]:
                        self.phrase_tokens_map[toks].append(bid)

        # Build fast exact Okapi BM25 inverted index over all canonical entries
        self.k1 = k1
        self.b = b
        self._build_bm25_index()

    def _build_bm25_index(self) -> None:
        n_docs = len(self.bank_ids)
        self.doc_lens: List[int] = [0] * n_docs
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        df_counter: Counter[str] = Counter()

        for idx, row in enumerate(self._canon_rows):
            bid = row["bank_id"]
            lbl = str(row["canonical_label"])
            raw = str(row["raw_gloss"]) if (row.get("raw_gloss") or "").strip() else lbl

            doc_tokens: List[str] = []
            lbl_words = tokenize_words(lbl)
            lbl_no_paren = tokenize_words(re.sub(r"\([^)]*\)", " ", lbl))
            doc_tokens.extend(lbl_words)
            doc_tokens.extend(lbl_no_paren)
            if len(lbl_no_paren) >= 2:
                doc_tokens.append("_".join(lbl_no_paren))
            if len(lbl_words) >= 2:
                for i in range(len(lbl_words) - 1):
                    doc_tokens.append(f"{lbl_words[i]}_{lbl_words[i + 1]}")

            raw_words = tokenize_words(raw)
            doc_tokens.extend(raw_words)

            for a in self.bid_to_aliases.get(bid, []):
                aw = tokenize_words(a)
                doc_tokens.extend(aw)
                if len(aw) >= 2:
                    doc_tokens.append("_".join(aw))

            tf = Counter(doc_tokens)
            self.doc_lens[idx] = sum(tf.values()) or 1
            for term, freq in tf.items():
                self.postings[term].append((idx, freq))
                df_counter[term] += 1

        self.avgdl = sum(self.doc_lens) / max(1, n_docs)
        self.idf: Dict[str, float] = {}
        for term, df_val in df_counter.items():
            self.idf[term] = math.log((n_docs - df_val + 0.5) / (df_val + 0.5) + 1.0)

    def label_to_bank_id(self, label: str) -> Optional[str]:
        """Lookup canonical bank_id for a gloss label (None if OOV)."""
        return self.label_to_bid.get(norm_ortho(label))

    def _expand_homonyms(self, bid: str) -> List[str]:
        """If bid belongs to a homonym group, return all bank_ids in the group (bid first)."""
        hb = self.bid_to_homonym_base.get(bid)
        if not hb:
            return [bid]
        group = self.homonym_groups.get(hb, [bid])
        return [bid] + [g for g in group if g != bid]

    def is_label_allowed_in_context(self, bid: str, s_norm: str) -> bool:
        lbl = self.bid_to_label.get(bid, "")
        gate_re = CONTEXT_GATED_LABELS.get(lbl)
        if gate_re is not None and not gate_re.search(s_norm):
            return False
        # Compound-masked unigram traps
        if lbl == "vui" and "vui lòng" in s_norm and not re.search(r"\bvui(?!\s+lòng)\b", s_norm):
            return False
        if lbl == "mặc" and "mặc dù" in s_norm and not re.search(r"\bmặc(?!\s+dù)\b", s_norm):
            return False
        if (
            lbl == "dù"
            and re.search(r"\b(mặc dù|cho dù|dù cho|dù sao)\b", s_norm)
            and not re.search(r"\b(cái dù|che dù|cầm dù|ô dù)\b", s_norm)
        ):
            return False
        if (
            lbl == "hành"
            and "hành chính" in s_norm
            and not re.search(r"\b(củ hành|hành lá|hành tây|hành tím|hành phi|rau hành|ăn hành)\b", s_norm)
        ):
            return False
        if (
            lbl in ("tiêu", "tiêu (ăn)")
            and "tiêu chuẩn" in s_norm
            and not re.search(r"\b(hạt tiêu|tiêu đen|tiêu xay|muối tiêu|gia vị)\b", s_norm)
        ):
            return False
        if (
            lbl == "tối"
            and re.search(r"\btối\s+(đa|thiểu)\b", s_norm)
            and not re.search(r"\btối(?!\s+(đa|thiểu))\b", s_norm)
        ):
            return False
        return True

    # Backward-compatible internal alias
    _is_label_allowed_in_context = is_label_allowed_in_context

    def _tier1_longest_match(self, sentence: str) -> Tuple[List[str], List[str], List[bool]]:
        """
        Tier 1: Longest-match + overlapping n-gram match on canonical_labels + alias_map
                + homonym expansion + structural VSL cues + context gating.
        """
        s_norm = norm_ortho(sentence)
        words = tokenize_words(s_norm)
        n = len(words)
        covered = [False] * n

        tier1_bids: List[str] = []
        seen: Set[str] = set()

        def add_bid(bid: str, expand_homonym: bool = True) -> None:
            items = self._expand_homonyms(bid) if expand_homonym else [bid]
            for b in items:
                if b not in seen and self.is_label_allowed_in_context(b, s_norm):
                    seen.add(b)
                    tier1_bids.append(b)

        # Pass 1A: Greedy longest-match left-to-right (marks covered mask)
        i = 0
        while i < n:
            matched_len = 0
            max_l = min(self.max_ngram, n - i)
            for length in range(max_l, 0, -1):
                span = tuple(words[i : i + length])
                if span in self.phrase_tokens_map:
                    for bid in self.phrase_tokens_map[span]:
                        add_bid(bid, expand_homonym=True)
                    for k in range(i, i + length):
                        covered[k] = True
                    matched_len = length
                    break
            i += matched_len if matched_len > 0 else 1

        # Pass 1B: Pull overlapping shorter n-grams (length <= 4) masked inside longer greedy matches
        for length in range(min(4, n), 0, -1):
            for start in range(0, n - length + 1):
                span = tuple(words[start : start + length])
                if span in self.phrase_tokens_map:
                    for bid in self.phrase_tokens_map[span]:
                        add_bid(bid, expand_homonym=True)

        # Pass 1C: Structural VSL cues (discontinuous questions, negation, numbers)
        if "?" in sentence:
            if re.search(r"\bcó\b.+\bkhông\b", s_norm):
                for key in ("có … không?", "không", "có"):
                    if key in self.label_to_bid:
                        add_bid(self.label_to_bid[key], expand_homonym=False)
            elif re.search(r"\bkhông\b|\bchưa\b", s_norm):
                for key in ("có … không?", "không"):
                    if key in self.label_to_bid:
                        add_bid(self.label_to_bid[key], expand_homonym=False)
            if re.search(r"\bphải\b.+\bkhông\b|\bcó phải\b", s_norm):
                for key in ("phải không?", "đúng không?"):
                    if key in self.label_to_bid:
                        add_bid(self.label_to_bid[key], expand_homonym=False)
            if re.search(r"\bbao nhiêu\b", s_norm):
                for key in ("bao nhiêu?", "mấy"):
                    if key in self.label_to_bid:
                        add_bid(self.label_to_bid[key], expand_homonym=False)
            if re.search(r"\bmấy\b", s_norm) and "bao nhiêu?" in self.label_to_bid:
                add_bid(self.label_to_bid["bao nhiêu?"], expand_homonym=False)
            if re.search(r"\btại sao\b|\bvì sao\b|\bsao\b", s_norm):
                for key in ("vì sao?", "sao"):
                    if key in self.label_to_bid:
                        add_bid(self.label_to_bid[key], expand_homonym=False)
            if re.search(r"\bnhư thế nào\b|\bthế nào\b|\bra sao\b|\bthì sao\b|\blàm sao\b", s_norm):
                if "thế nào?" in self.label_to_bid:
                    add_bid(self.label_to_bid["thế nào?"], expand_homonym=False)
            if re.search(r"\bở đâu\b|\bđâu\b", s_norm) and "ở đâu" in self.label_to_bid:
                add_bid(self.label_to_bid["ở đâu"], expand_homonym=False)
            if re.search(r"\bkhi nào\b|\bbao giờ\b|\blúc nào\b", s_norm):
                for key in ("khi nào", "bao giờ?", "lúc nào"):
                    if key in self.label_to_bid:
                        add_bid(self.label_to_bid[key], expand_homonym=False)
            for vq in (
                "muốn không?", "cần không?", "nên không?", "mệt không?",
                "đói không?", "sợ không?", "đẹp không?", "đúng không?",
            ):
                stem = vq.split()[0]
                if stem in words and vq in self.label_to_bid:
                    add_bid(self.label_to_bid[vq], expand_homonym=False)

        # Numeric word <-> digit equivalence, negative numbers, thousands, minutes, digit decomposition
        if re.search(r"\bâm\s+\d|(?<!\w)-\d", s_norm):
            for key in ("dưới", "0 (số không)"):
                if key in self.label_to_bid:
                    add_bid(self.label_to_bid[key], expand_homonym=False)
        if re.search(r"\d+\s*(nghìn|ngàn)\b", s_norm):
            for key in ("1000 (một nghìn)", "ngàn"):
                if key in self.label_to_bid:
                    add_bid(self.label_to_bid[key], expand_homonym=False)
        if re.search(r"\d+\s*phút\b", s_norm) and "một phút" in self.label_to_bid:
            add_bid(self.label_to_bid["một phút"], expand_homonym=False)

        for w in words:
            if w in NUM_WORD_TO_DIGIT:
                tgt = norm_ortho(NUM_WORD_TO_DIGIT[w])
                if tgt in self.label_to_bid:
                    add_bid(self.label_to_bid[tgt], expand_homonym=False)
            if w in DIGIT_TO_NUM_WORD:
                tgt = norm_ortho(DIGIT_TO_NUM_WORD[w])
                if tgt in self.label_to_bid:
                    add_bid(self.label_to_bid[tgt], expand_homonym=False)

            w_clean_num = w.lstrip("-")
            if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", w_clean_num):
                w_plain = w_clean_num.replace(".", "").replace(",", "")
                if (w_plain,) in self.phrase_tokens_map:
                    for bid in self.phrase_tokens_map[(w_plain,)]:
                        add_bid(bid, expand_homonym=False)
                w_clean_num = w_plain

            if w_clean_num.isdigit() and (w_clean_num,) not in self.phrase_tokens_map:
                val = int(w_clean_num)
                if 13 <= val <= 19:
                    for piece in ("10", str(val % 10)):
                        if (piece,) in self.phrase_tokens_map:
                            for bid in self.phrase_tokens_map[(piece,)]:
                                add_bid(bid, expand_homonym=False)
                elif val in (30, 50, 60):
                    for piece in (str(val // 10), "0"):
                        if (piece,) in self.phrase_tokens_map:
                            for bid in self.phrase_tokens_map[(piece,)]:
                                add_bid(bid, expand_homonym=False)
                else:
                    for ch in w_clean_num:
                        if (ch,) in self.phrase_tokens_map:
                            for bid in self.phrase_tokens_map[(ch,)]:
                                add_bid(bid, expand_homonym=False)

        return tier1_bids, words, covered

    def _tier2_bm25(
        self,
        sentence: str,
        words: List[str],
        covered: List[bool],
        exclude_bids: Set[str],
        need_k: int,
    ) -> List[Tuple[str, float]]:
        """
        Tier 2: Vietnamese lexical bridges + pyvi word segmentation + exact Okapi BM25.
        """
        if need_k <= 0:
            return []

        unmatched_words = [w for w, c in zip(words, covered) if not c]
        query_weights: Dict[str, float] = defaultdict(float)

        if unmatched_words:
            unmatched_text = " ".join(unmatched_words)
            for term in pyvi_terms(unmatched_text):
                if not term:
                    continue
                if "_" in term:
                    query_weights[term] += 2.8
                elif " " in term:
                    query_weights[term.replace(" ", "_")] += 2.8
                else:
                    w_val = 0.35 if term in VI_STOPWORDS else 1.8
                    query_weights[term] += w_val

        for term in pyvi_terms(sentence):
            if not term:
                continue
            if "_" in term:
                query_weights[term] += 1.5
            elif " " in term:
                query_weights[term.replace(" ", "_")] += 1.5
            else:
                w_val = 0.25 if term in VI_STOPWORDS else 1.0
                query_weights[term] += w_val

        for i in range(len(words) - 1):
            bg = f"{words[i]}_{words[i + 1]}"
            if bg in self.postings:
                query_weights[bg] += 1.4

        # Tier 2A: Vietnamese -> VSL lexical paraphrase bridges
        out: List[Tuple[str, float]] = []
        seen_t2: Set[str] = set(exclude_bids)
        s_norm = norm_ortho(sentence)

        def add_bridge(label_key: str, bridge_score: float) -> None:
            lk = norm_ortho(label_key)
            bid = self.label_to_bid.get(lk) or self.alias_to_bid.get(lk)
            if bid and bid not in seen_t2 and len(out) < need_k and self.is_label_allowed_in_context(bid, s_norm):
                seen_t2.add(bid)
                out.append((bid, bridge_score))

        n_w = len(words)
        for length in (3, 2, 1):
            for st in range(0, n_w - length + 1):
                ph = " ".join(words[st : st + length])
                if ph in VI_TO_VSL_BRIDGES:
                    for tgt in VI_TO_VSL_BRIDGES[ph]:
                        add_bridge(tgt, 50.0 + length)

        if len(out) >= need_k:
            return out[:need_k]

        # Tier 2B: Fast exact Okapi BM25 accumulation over posting lists
        scores: Dict[int, float] = defaultdict(float)
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl

        for term, q_w in query_weights.items():
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_idx, tf in plist:
                dl = self.doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[doc_idx] += q_w * idf * (tf * (k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda x: (-x[1], self.doc_lens[x[0]], x[0]))

        for doc_idx, sc in ranked:
            if sc <= 0.0:
                break
            bid = self.bank_ids[doc_idx]
            if bid in seen_t2:
                continue
            for b_item in self._expand_homonyms(bid):
                if b_item not in seen_t2 and self.is_label_allowed_in_context(b_item, s_norm):
                    seen_t2.add(b_item)
                    out.append((b_item, round(sc, 4)))
                    if len(out) >= need_k:
                        return out
        return out

    def retrieve(
        self,
        sentence: str,
        top_k: int = DEFAULT_TOP_K,
        extra_hint: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve up to `top_k` gloss candidates with bank_id, canonical_label, tier, and score."""
        tier1_bids, words, covered = self._tier1_longest_match(sentence)
        seen: Set[str] = set(tier1_bids)

        s_norm = norm_ortho(sentence)
        if extra_hint:
            for part in str(extra_hint).split("|"):
                p = norm_ortho(part)
                p_noq = p.rstrip("?").strip()
                for key in (p, p_noq):
                    if key in self.phrase_to_bids:
                        for bid in self.phrase_to_bids[key]:
                            for b_item in self._expand_homonyms(bid):
                                if b_item not in seen and self.is_label_allowed_in_context(b_item, s_norm):
                                    seen.add(b_item)
                                    tier1_bids.append(b_item)

        results: List[Dict[str, Any]] = []
        for bid in tier1_bids[:top_k]:
            results.append({
                "bank_id": bid,
                "canonical_label": self.bid_to_label[bid],
                "tier": 1,
                "score": 100.0,
            })

        need_k = max(0, top_k - len(results))
        if need_k > 0:
            missing_anchors = []
            for lbl in VSL_CORE_GRAMMAR_ANCHORS:
                bid = self.label_to_bid.get(norm_ortho(lbl))
                if bid and bid not in seen:
                    missing_anchors.append(bid)

            anchor_budget = min(len(missing_anchors), max(0, min(6, need_k // 4)))
            bm25_budget = need_k - anchor_budget

            t2 = self._tier2_bm25(sentence, words, covered, seen, need_k=bm25_budget)
            for bid, sc in t2:
                seen.add(bid)
                results.append({
                    "bank_id": bid,
                    "canonical_label": self.bid_to_label[bid],
                    "tier": 2,
                    "score": sc,
                })

            for bid in missing_anchors:
                if len(results) >= top_k:
                    break
                if bid not in seen:
                    seen.add(bid)
                    results.append({
                        "bank_id": bid,
                        "canonical_label": self.bid_to_label[bid],
                        "tier": 2,
                        "score": 0.1,
                    })

        return results[:top_k]

    def retrieve_labels(
        self,
        sentence: str,
        top_k: int = DEFAULT_TOP_K,
        extra_hint: Optional[str] = None,
    ) -> List[str]:
        """Return ordered canonical_label strings for RAG prompt injection."""
        return [r["canonical_label"] for r in self.retrieve(sentence, top_k=top_k, extra_hint=extra_hint)]
