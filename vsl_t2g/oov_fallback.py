"""
Precision-First 4-Tier Deterministic CPU OOV Fallback over the closed 6,841 VSL canonical bank.

Self-contained packaging of `src/05c_oov_fallback.py` + its Global Trap Filter and lexicon tables.
Loads the pre-computed train-only PMI alignment table (`assets/train_pmi_table.json`, 0% val/test
leakage) directly at startup without shipping raw training datasets.

Tiers:
  - Global Trap Filter (enforced across ALL 4 tiers):
      Blocks H11 false-friend traps, 5 RAG homonym context traps, retriever context-gated labels,
      hallucinated country/province labels, and context-mismatched homonyms.
  - Tier 1 (Deterministic Normalization, Safe Lexicon & Train-Only PMI):
      T1a: NFC + tone/orthography + i/y folding + hyphen/space + '?' restoration
      T1b: Safe parenthetical map, default_variant, safe alias map, verified typo & phrase maps,
           H04 numeric/number-word decomposition, and VSL lexical bridges
      T1c: Pre-computed train-only statistical PMI alignment (`assets/train_pmi_table.json`)
  - Tier 2 (Strict Near-Exact Typo & Controlled Exact Component Split):
      T2a: Unique diacritic+hyphen-free exact match or strict Levenshtein == 1 (same syllable count >= 2)
      T2b: Exact 2-way canonical partition [A, B] or transparent classifier/light-verb prefix + canonical head
  - Tier 3 (Contextual Unused Safe RAG Candidate — `T2c_rag_wrapper`):
      Matches an unused, trap-free candidate in `candidates_top25` wrapping 100% of the OOV token
      with exactly 1 transparent Vietnamese classifier/hypernym word.
  - Tier 4 (Precision-First Safe Drop — `T4_safe_drop` + `T4_nonempty_rag_guard`):
      Cleanly drops unresolvable rare OOV tokens rather than hallucinating false-friend labels,
      with a non-empty safeguard using the top safe RAG candidate if every token was dropped.
"""

from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import DEFAULT_ASSETS_DIR
from .retriever import VI_TO_VSL_BRIDGES, VSLRetriever, norm_ortho, tokenize_words

try:
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein

    def _lev_dist(a: str, b: str) -> int:
        return int(_RFLevenshtein.distance(a, b))
except Exception:
    def _lev_dist(a: str, b: str) -> int:
        n, m = len(a), len(b)
        if abs(n - m) > 2:
            return abs(n - m)
        prev = list(range(m + 1))
        for i in range(1, n + 1):
            curr = [i] + [0] * m
            ai = a[i - 1]
            for j in range(1, m + 1):
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
            prev = curr
        return prev[m]


# ---------------------------------------------------------------------------
# Context Regexes & Global Trap Filter Tables
# ---------------------------------------------------------------------------

UK_CONTEXT_RE = re.compile(
    r"\b(nước anh|người anh|tiếng anh|anh quốc|vương quốc anh|london|luân đôn|england|britain|uk)\b"
)
VN_CONTEXT_RE = re.compile(r"\b(việt nam|vn)\b")
SAIGON_RE = re.compile(r"\b(sài gòn|tp\.?\s*hcm|hồ chí minh)\b")

# 5 RAG Homonym Context Traps
_QUARTER_TIME_RE = re.compile(
    norm_ortho(r"\bquý\s+(?:này|trước|sau|tới|qua|ngoái|vừa rồi|đầu|cuối|[1-4]|i{1,3}|iv|một|hai|ba|tư|bốn)\b")
)
_PRECIOUS_CTX_RE = re.compile(norm_ortho(r"\b(?:quý giá|đáng quý|quý báu|quý hiếm|quý trọng|trân quý)\b"))

_BOILING_COOK_RE = re.compile(
    norm_ortho(r"\b(?:nước sôi|đun sôi|sôi sục|ấm|nồi|đun|nấu|bếp|luộc|canh|súp|chảo|nước nóng|trà|cà phê)\b")
)
_LIVELY_CTX_RE = re.compile(norm_ortho(r"\b(?:sôi động|náo nhiệt|nhộn nhịp|sôi nổi|bữa tiệc|lễ hội|không khí)\b"))

_VAPOR_SMOKE_RE = re.compile(norm_ortho(r"\b(?:hơi nước|bốc hơi|khói|mây|sương|sương mù)\b"))
_WAVE_CTX_RE = re.compile(norm_ortho(r"\b(?:làn sóng|sóng biển|sóng thần|sóng gió|con sóng|sóng lớn|sóng đánh)\b"))

_BLENDER_FOOD_RE = re.compile(
    norm_ortho(r"\b(?:sinh tố|thịt|cà phê|tươi|uống|nước ép|hoa quả|trái cây|rau|tiêu|ớt|tỏi|hạt|bột|nhuyễn|cốc|ly|bếp|máy xay)\b")
)
_WINDMILL_CTX_RE = re.compile(norm_ortho(r"\b(?:cối xay gió|điện gió|tua bin gió|hà lan)\b"))

_FOOD_PRODUCE_RE = re.compile(
    norm_ortho(r"\b(?:rau|cá|thịt|quả|trái cây|hoa quả|hải sản|tôm|cua|trứng|sữa|nước ép|sinh tố|thực phẩm|đồ ăn|tươi sống|tươi ngon|củ|nấm)\b")
)
_BLOSSOM_FRESH_RE = re.compile(norm_ortho(r"\b(?:tươi thắm|hoa tươi thắm|nụ cười tươi|rực rỡ)\b"))

_LBL_QUY_GIA = norm_ortho("quý giá")
_LBL_SOI_DONG = norm_ortho("sôi động")
_LBL_LAN_SONG = norm_ortho("làn sóng")
_LBL_COI_XAY_GIO = norm_ortho("cối xay gió")
_LBL_TUOI_THAM = norm_ortho("tươi thắm")
_LBL_YEU_QUY = norm_ortho("yêu quý")
_LBL_TUOI_CUOI = norm_ortho("tươi cười")

GLOBAL_TRAP_CHECKS: List[Tuple[str, re.Pattern[str]]] = [
    ("anh (nước anh)", UK_CONTEXT_RE),
    ("về (sài gòn)", SAIGON_RE),
    ("con công", re.compile(r"\b(con công|chim công|múa công|lông công)\b")),
    ("đa phương", re.compile(r"\bđa phương\b")),
    ("đau từng cơn", re.compile(r"\b(đau|bụng|bệnh|cơn đau|đẻ|sinh)\b")),
    ("miền bắc việt nam", VN_CONTEXT_RE),
    ("miền nam việt nam", VN_CONTEXT_RE),
    ("để (đặt)", re.compile(r"\b(đặt|để lên|để xuống|để vào|để trong|để trên|để ở|để lại|để cạnh|để gần|cất|bỏ lên|bỏ vào)\b")),
    ("giá (làm từ đậu xanh)", re.compile(r"\b(giá đỗ|giá sống|đậu xanh|rau giá|ăn giá)\b")),
    ("bản sao (chỉ người)", re.compile(r"\b(giống hệt|nhân bản|người giống)\b")),
    ("quan (chức vụ)", re.compile(r"\b(ông quan|quan lại|làm quan|triều đình|quan huyện|quan phủ)\b")),
    ("thương (số)", re.compile(r"\b(phép chia|số bị chia|số chia|thương số|toán)\b")),
    ("vàng (kim loại)", re.compile(r"\b(kim loại|nhẫn vàng|vòng vàng|dây chuyền vàng|mua vàng|bán vàng|đào vàng|mỏ vàng|tiền vàng|thỏi vàng|bằng vàng|vàng bạc|vàng ròng)\b")),
    ("nổi (trên nước)", re.compile(r"\b(nổi trên|nước|bơi|chìm|phao|sông|biển|hồ|chợ nổi)\b")),
    ("bưu chính", re.compile(r"\b(bưu chính|bưu điện|bưu cục|bưu phẩm)\b")),
    ("hành", re.compile(r"\b(củ hành|hành lá|hành tây|hành tím|hành phi|rau hành|ăn hành|băm hành)\b")),
    ("tiêu", re.compile(r"\b(hạt tiêu|tiêu đen|tiêu xay|muối tiêu|gia vị|bít tết tiêu|sốt tiêu)\b")),
    ("tiêu (ăn)", re.compile(r"\b(hạt tiêu|tiêu đen|tiêu xay|muối tiêu|gia vị|bít tết tiêu|sốt tiêu)\b")),
    ("hàng chục nghìn", re.compile(r"\b(hàng chục nghìn|chữ số)\b")),
    ("điều độ", re.compile(r"\bđiều độ\b")),
    ("đáng quý", re.compile(r"\b(đáng quý|quý giá|quý báu|quý)\b")),
    ("khu vực cách ly", re.compile(r"\b(cách ly|dịch|covid|bệnh viện|lây nhiễm)\b")),
    ("con cái", re.compile(r"\b(con cái|sinh con|nuôi con|cha mẹ và con)\b")),
    ("vâng lời", re.compile(r"\b(vâng lời|nghe lời)\b")),
    ("sử dụng bao cao su", re.compile(r"\b(bao cao su)\b")),
    ("giao hợp dùng bao cao su", re.compile(r"\b(bao cao su)\b")),
    ("vòng nguyệt quế", re.compile(r"\b(nguyệt quế|vòng hoa)\b")),
    ("căn cứ", re.compile(r"\b(căn cứ|quân sự)\b")),
    ("em út", re.compile(r"\b(em út|con út)\b")),
    ("cao dong dỏng", re.compile(r"\b(dong dỏng|cao)\b")),
    ("tăng cường miễn dịch", re.compile(r"\b(miễn dịch)\b")),
    ("nạp điện", re.compile(r"\b(nạp điện|sạc điện|pin|điện)\b")),
    ("tỏa hương", re.compile(r"\b(tỏa hương|hương thơm|mùi thơm|thơm)\b")),
    ("đóng góp", re.compile(r"\b(đóng góp|góp sức|góp phần|quyên góp)\b")),
    ("tuyệt vọng", re.compile(r"\btuyệt vọng\b")),
    ("lâm sàng", re.compile(r"\blâm sàng\b")),
    ("bút máy", re.compile(r"\bbút\b")),
    ("vẻ vang", re.compile(r"\bvẻ vang\b")),
    ("dân dã", re.compile(r"\bdân dã\b")),
    ("trông chờ", re.compile(r"\b(trông chờ|mong chờ|chờ đợi)\b")),
    ("sủa", re.compile(r"(?<!sáng )\bsủa\b")),
    ("tổ chim", re.compile(r"\bchim\b")),
    ("quân đội", re.compile(r"\b(quân đội|quân sự|bộ đội|lính|chiến sĩ)\b")),
    ("nhân", re.compile(r"\b(phép nhân|bảng nhân|tính nhân|nhân chia|nhân chiều cao|nhân với|nhân cho|tích|toán)\b")),
    ("khoảng cách", re.compile(r"\b(khoảng cách|cách xa)\b")),
    ("thật thà", re.compile(r"\b(thật thà|trung thực|chân thành|thẳng thắn|thành thật|thật lòng)\b")),
    ("tự do", re.compile(r"\btự do\b")),
    ("lượt đi", re.compile(r"\blượt đi\b")),
    ("xem đã", re.compile(r"\bxem đã\b")),
    ("cất giấu", re.compile(r"\b(giấu|cất giấu|ẩn giấu|che giấu|giấu kín)\b")),
    ("cúng", re.compile(r"(?<!ấm )\b(cúng|thờ cúng|cúng bái|cúng giỗ|mâm cúng)\b")),
    ("băng dính", re.compile(r"\b(băng dính|băng keo|keo dính)\b")),
]

COUNTRY_LABELS: Set[str] = {
    "hoa kỳ", "mỹ", "nước mỹ", "hàn quốc", "trung quốc", "nhật bản", "thái lan",
    "campuchia", "lào", "nước lào", "thổ nhĩ kỳ", "nước anh", "anh (nước anh)",
    "nước pháp", "pháp", "nước đức", "đức", "nước nga", "nga", "ấn độ", "ý",
    "tây ban nha", "bồ đào nha", "hà lan", "thụy sĩ", "thụy điển", "na uy",
    "úc", "ca-na-đa", "phi-líp-pin (nước phi-líp-pin)", "in-đô-nê-xi-a",
    "ma-lai-xi-a", "xing-ga-po", "mi-an-ma", "việt nam", "nước việt nam",
    "miền bắc việt nam", "miền nam việt nam",
}

PROVINCE_CITY_LABELS: Set[str] = {
    "an giang", "sài gòn", "hà nội", "hải phòng", "cần thơ", "đà lạt", "huế", "hà giang",
    "lâm đồng", "bình dương", "đồng nai", "nghệ an", "thanh hóa", "bắc giang", "bắc ninh",
    "bến tre", "cà mau", "gia lai", "hà tĩnh", "hưng yên", "khánh hòa", "kiên giang",
    "kon tum", "lạng sơn", "long an", "nam định", "ninh bình", "phú thọ", "quảng nam",
    "quảng ninh", "sóc trăng", "tây ninh", "thái bình", "tiền giang", "trà vinh",
    "tuyên quang", "vĩnh long", "yên bái", "bà rịa vũng tàu", "bình định", "bình phước",
    "bình thuận", "cao bằng", "đắk lắk", "điện biên", "hải dương", "hậu giang",
    "hòa bình", "lai châu", "lào cai", "ninh thuận", "phú yên", "quảng bình",
    "quảng ngãi", "quảng trị", "sơn la", "thái nguyên", "vĩnh phúc", "bạc liêu", "bắc kạn",
}

# ---------------------------------------------------------------------------
# Safe Lexicon Maps (Tier 1b)
# ---------------------------------------------------------------------------

BANNED_AUTO_MAP_SOURCES: Set[str] = {
    "để", "anh", "về", "công", "giá", "bản sao", "quan", "thương", "vàng", "nổi",
    "làm", "cái", "bê", "hay", "thật", "ba", "cò", "cáo", "cái bè", "bày",
    "lần", "kiếm", "việc", "trần",
}

SAFE_UNIQUE_PAREN_MAP: Dict[str, str] = {
    "0": "0 (số không)",
    "1000": "1000 (một nghìn)",
    "5000": "5000 (năm nghìn)",
    "10 000": "10 000 (mười nghìn)",
    "1 000 000": "1 000 000 (một triệu)",
    "1 000 000 000": "1 000 000 000 (một tỉ)",
    "bãi đỗ xe": "bãi đỗ xe (ô tô)",
    "bình sữa": "bình sữa (em bé)",
    "bị ốm": "bị ốm (bệnh)",
    "bắp": "bắp (ngô)",
    "chả giò": "chả giò (chả ram)",
    "chồng": "chồng (vợ chồng)",
    "coi": "coi (xem)",
    "con lợn": "con lợn (con heo)",
    "cá lóc": "cá lóc (cá quả)",
    "cái ô": "cái ô (dù)",
    "cô vy": "cô vy (covid)",
    "cùng với": "cùng với (giới từ)",
    "cần cẩu": "cần cẩu (cần trục)",
    "cầu thê húc": "cầu thê húc (hồ gươm)",
    "cố ý": "cố ý (như cố tình)",
    "giả bộ": "giả bộ (giống giả vờ)",
    "gào": "gào (thét)",
    "gặm xương": "gặm xương (con chó gặm xương)",
    "hay là": "hay là (hoặc là)",
    "hẻm": "hẻm (kiệt)",
    "kiên trì": "kiên trì (giống: kiên nhẫn)",
    "mê say": "mê say (như: say mê)",
    "mì chính": "mì chính (bột ngọt)",
    "mạnh bạo": "mạnh bạo (giống: mạnh dạn)",
    "người lái xe": "người lái xe (ô tô)",
    "nhộn nhịp": "nhộn nhịp (đông người)",
    "nước tương": "nước tương (xì dầu)",
    "nước ép": "nước ép (cam, cà chua,..)",
    "pi-a-nô": "pi-a-nô (dương cầm)",
    "trường ptcs": "trường ptcs (cấp 2)",
    "trường thpt": "trường thpt (cấp 3)",
    "trả": "trả (đt)",
    "tự": "tự (tự làm)",
    "vay": "vay (mượn)",
    "võng": "võng (cái võng)",
    "ăn mày": "ăn mày (ăn xin)",
    "đi lạc": "đi lạc (đường, rừng..)",
    "đẹp đẽ": "đẹp đẽ (như đẹp)",
    "bay liệng": "bay liệng (bay lượn)",
    "hét": "hét (giống la)",
}

VERIFIED_TYPO_MAP: Dict[str, List[str]] = {
    "bỏ xuông": ["bỏ", "xuống"],
    "đưa trẻ": ["trẻ con"],
    "tạp trung": ["tập trung"],
    "cảnh cát": ["cảnh sát"],
    "bánh mì sanwich": ["bánh sandwich"],
    "bánh mì sandwich": ["bánh sandwich"],
    "sanwich": ["bánh sandwich"],
    "sandwich": ["bánh sandwich"],
    "trai em": ["em trai"],
    "ânh ấy": ["anh trai"],
    "cô ây": ["cô"],
    "phong ngủ": ["phòng ngủ"],
    "hôm hay": ["hôm nay"],
    "chắcn chắn": ["chắc chắn"],
    "chắn chắn": ["chắc chắn"],
    "thê nào": ["thế nào?"],
    "thê nào?": ["thế nào?"],
    "gia đinh": ["gia đình"],
    "biét": ["biết"],
    "tâng": ["lầu (tầng)"],
    "vali": ["va li"],
    "hằng ngày": ["hàng ngày"],
    "tiểu chuẩn": ["tiêu chuẩn"],
    "ghê sofa": ["ghế sofa"],
    "tuyệt với": ["tuyệt vời"],
    "pho mai": ["phô mai"],
    "hành lí": ["hành lý"],
    "lí tưởng": ["lý tưởng"],
    "kì nghỉ": ["kỳ nghỉ"],
    "rănh cưa": ["răng cưa"],
    "hình rănh cưa": ["hình", "răng cưa"],
    "chiều này": ["chiều nay"],
    "nhiêu": ["nhiều"],
    "ngươi": ["con người"],
    "thơi tiết": ["thời tiết"],
    "bênh viện": ["bệnh viện"],
    "sưc khỏe": ["sức khỏe"],
    "sức khoẻ": ["sức khỏe"],
    "khoẻ": ["khỏe"],
    "trương học": ["trường học"],
    "tiêng anh": ["tiếng anh"],
    "tiêng việt": ["tiếng việt"],
    "điện thoai": ["điện thoại"],
    "máy tính bảng": ["máy tính bảng"],
    "chúng tồi": ["chúng tôi (đại từ)"],
}

SAFE_PHRASE_MAP: Dict[str, List[str]] = {
    # Pronouns & possessives
    "tôi": ["mình"],
    "của tôi": ["mình"],
    "của mình": ["mình"],
    "của bạn": ["bạn"],
    "của anh ấy": ["anh trai"],
    "của anh ta": ["anh trai"],
    "của cô ấy": ["cô"],
    "của chị ấy": ["chị"],
    "của ông ấy": ["ông"],
    "của bà ấy": ["bà"],
    "của họ": ["họ (đại từ)"],
    "của chúng tôi": ["chúng tôi (đại từ)"],
    "của chúng ta": ["chúng tôi (đại từ)"],
    "chúng ta": ["chúng tôi (đại từ)"],
    "chúng tôi": ["chúng tôi (đại từ)"],
    "chúng mình": ["chúng tôi (đại từ)"],
    "họ": ["họ (đại từ)"],
    "anh ấy": ["anh trai"],
    "anh ta": ["anh trai"],
    "cô ấy": ["cô"],
    "chị ấy": ["chị"],
    "ông ấy": ["ông"],
    "bà ấy": ["bà"],
    "chú ấy": ["chú"],
    "bạn ấy": ["bạn"],
    "cậu ấy": ["bạn"],
    # Multi-word pronoun-attached tokens
    "cho tôi": ["cho", "mình"],
    "cho bạn": ["cho", "bạn"],
    "cho anh ấy": ["cho", "anh trai"],
    "cho cô ấy": ["cho", "cô"],
    "cho chúng tôi": ["cho", "chúng tôi (đại từ)"],
    "cho chúng ta": ["cho", "chúng tôi (đại từ)"],
    "cho họ": ["cho", "họ (đại từ)"],
    "với tôi": ["cùng với (giới từ)", "mình"],
    "với bạn": ["cùng với (giới từ)", "bạn"],
    "với anh ấy": ["cùng với (giới từ)", "anh trai"],
    "với cô ấy": ["cùng với (giới từ)", "cô"],
    "với chúng tôi": ["cùng với (giới từ)", "chúng tôi (đại từ)"],
    "với chúng ta": ["cùng với (giới từ)", "chúng tôi (đại từ)"],
    "với họ": ["cùng với (giới từ)", "họ (đại từ)"],
    "giúp tôi": ["giúp đỡ", "mình"],
    "giúp bạn": ["giúp đỡ", "bạn"],
    "mẹ tôi": ["mẹ", "mình"],
    "mẹ bạn": ["mẹ", "bạn"],
    "bố tôi": ["bố", "mình"],
    "bố bạn": ["bố", "bạn"],
    "ba tôi": ["ba (cha)", "mình"],
    "ba bạn": ["ba (cha)", "bạn"],
    "nhà tôi": ["nhà cửa", "mình"],
    "nhà bạn": ["nhà cửa", "bạn"],
    "tên tôi": ["tên", "mình"],
    "tên bạn": ["tên", "bạn"],
    "của anh": ["anh trai"],
    "của chị": ["chị"],
    "của cô": ["cô"],
    "của ông": ["ông"],
    "của bà": ["bà"],
    "của mẹ": ["mẹ"],
    "của bố": ["bố"],
    "của ba": ["ba (cha)"],
    # Questions
    "có không?": ["có … không?"],
    "có không": ["có … không?"],
    "có ... không?": ["có … không?"],
    "có ... không": ["có … không?"],
    "có...không?": ["có … không?"],
    "có...không": ["có … không?"],
    "gì?": ["cái gì?"],
    "gì": ["cái gì?"],
    "cái gì": ["cái gì?"],
    "tại sao?": ["vì sao?"],
    "vì sao": ["vì sao?"],
    "mấy?": ["mấy"],
    "ở đâu?": ["ở đâu"],
    "ai?": ["ai"],
    "khi nào?": ["khi nào"],
    "bao giờ": ["bao giờ?"],
    "bao nhiêu": ["bao nhiêu?"],
    "mấy giờ": ["mấy giờ?"],
    "như thế nào?": ["thế nào?"],
    "như thế nào": ["thế nào?"],
    "thế nào": ["thế nào?"],
    "làm sao?": ["thế nào?"],
    "làm thế nào?": ["thế nào?"],
    "thì sao?": ["thế nào?"],
    "ra sao?": ["thế nào?"],
    "là gì": ["là gì?"],
    "tên là gì": ["tên là gì?"],
    "còn bạn": ["còn bạn?"],
    "phải không": ["phải không?"],
    "đúng không": ["đúng không?"],
    "muốn không": ["muốn không?"],
    "cần không": ["cần không?"],
    "nên không": ["nên không?"],
    "mệt không": ["mệt không?"],
    "đói không": ["đói không?"],
    "sợ không": ["sợ không?"],
    "đẹp không": ["đẹp không?"],
    # Negations
    "không thích": ["thích", "không"],
    "không thể": ["có thể", "không"],
    # Core lexical canonicalizations
    "người": ["con người"],
    "nói": ["nói chuyện"],
    "vâng": ["đúng"],
    "mọi người": ["tất cả"],
    "phía tây": ["phương tây"],
    "phía đông": ["phương đông"],
    "miền đông": ["phương đông"],
    "trẻ em": ["trẻ con"],
    "đứa trẻ": ["trẻ con"],
    "bọn trẻ": ["trẻ con"],
    "con nít": ["trẻ con"],
    "xe hơi": ["ô tô"],
    "lái xe hơi": ["ô tô", "lái xe"],
    "đạp xe": ["xe đạp", "đi"],
    "phút": ["một phút"],
    "giây": ["một giây"],
    "hột": ["hạt"],
    "nhà": ["nhà cửa"],
    "màu": ["màu sắc"],
    "màu xanh lá": ["màu xanh lá cây"],
    "đỏ": ["màu đỏ"],
    "đen": ["màu đen"],
    "trắng": ["màu trắng"],
    "tím": ["màu tím"],
    "hồng": ["màu hồng"],
    "xám": ["màu xám"],
    "nâu": ["màu nâu"],
    "điều đó": ["đó"],
    "cái đó": ["đó"],
    "thứ đó": ["đó"],
    "việc đó": ["đó"],
    "chuyện đó": ["đó"],
    "làn gió": ["gió"],
    "rất nhiều": ["nhiều"],
    "nhiều người": ["con người", "nhiều"],
    "nhiều hơn": ["nhiều hơn"],
    "tốt bụng": ["tốt", "bụng"],
    "động vật": ["con vật"],
    "câu hỏi": ["hỏi"],
    "trả lời": ["trả lời"],
    "bài tập": ["bài tập"],
    "cảm ơn bạn": ["cảm ơn", "bạn"],
    "xin lỗi bạn": ["xin lỗi", "bạn"],
    "chào bạn": ["chào", "bạn"],
    "chào buổi sáng": ["chào", "buổi sáng"],
    "chào buổi chiều": ["chào", "buổi chiều"],
    "chào buổi tối": ["chào", "buổi tối"],
    "tạm biệt": ["tạm biệt"],
    "vui lòng": ["xin"],
    "làm ơn": ["xin"],
    "tất nhiên": ["chắc chắn"],
    "chắc chắn rồi": ["chắc chắn"],
    "được rồi": [],
    "hiểu rồi": ["hiểu"],
    "biết rồi": ["biết"],
    "ăn tối": ["buổi tối", "ăn"],
    "ăn sáng": ["buổi sáng", "ăn"],
    "ăn trưa": ["buổi trưa", "ăn"],
    "đi ngủ": ["đi", "ngủ"],
    "đi học": ["đi", "học"],
    "đi làm": ["đi", "làm việc"],
    "đi bộ": ["đi bộ"],
    "mua sắm": ["mua"],
    "trò chuyện": ["nói chuyện"],
    "tiếng anh": ["tiếng anh"],
    "tiếng việt": ["tiếng việt"],
    "thứ 2": ["thứ hai"],
    "thứ 3": ["thứ ba"],
    "thứ 4": ["thứ tư"],
    "thứ 5": ["thứ năm"],
    "thứ 6": ["thứ sáu"],
    "thứ 7": ["thứ bảy"],
    "chủ nhật": ["chủ nhật"],
    "ở nhà": ["ở", "nhà cửa"],
    "bên ngoài": ["bên ngoài"],
    "bên trong": ["bên trong"],
    "bên trên": ["bên trên"],
    "bên dưới": ["bên dưới"],
    "bên cạnh": ["bên cạnh"],
    "trong": ["bên trong"],
    "ngoài": ["bên ngoài"],
    "trên": ["bên trên"],
    "dưới": ["bên dưới"],
    "cạnh": ["bên cạnh"],
    "đồ ăn": ["đồ ăn"],
    "thức ăn": ["thức ăn"],
    "nước uống": ["nước", "uống"],
    "đồ uống": ["nước", "uống"],
    "căn hộ": ["nhà cửa"],
    "món quà": ["quà"],
    "chiếc thuyền": ["thuyền"],
    "quả trứng": ["trứng"],
    "cây bút": ["bút"],
    "quyển sách": ["sách"],
    "cuốn sách": ["sách"],
    "bộ phim": ["phim"],
    "bài hát": ["hát"],
    "bản nhạc": ["bản nhạc"],
    "nghe nhạc": ["nghe", "âm nhạc"],
    "tập thể dục": ["thể dục"],
    "chơi thể thao": ["thể thao", "chơi"],
    "chơi đá bóng": ["đá bóng", "chơi"],
    "bánh kẹp thịt": ["bánh hamburger"],
    "khoai tây chiên": ["khoai tây", "chiên"],
    "rẻ hơn": ["rẻ"],
    "đắt hơn": ["đắt"],
    "tốt hơn": ["tốt"],
    "nhanh hơn": ["nhanh"],
    "chậm hơn": ["chậm"],
    "lớn hơn": ["to"],
    "nhỏ hơn": ["nhỏ hơn"],
    "to hơn": ["to"],
    "cao hơn": ["cao"],
    "xa hơn": ["xa"],
    "gần hơn": ["gần"],
    "rất tốt": ["tốt"],
    "rất ngon": ["ngon"],
    "rất đẹp": ["đẹp"],
    "rất vui": ["vui"],
    "rất buồn": ["buồn"],
    "rất thích": ["thích"],
    "rất lớn": ["to"],
    "rất nhỏ": ["nhỏ"],
    "rất lạnh": ["lạnh"],
    "rất nóng": ["nóng"],
    "rất mệt": ["mệt"],
    "rất đói": ["đói"],
    "rất bận": ["bận"],
    "rất khó": ["khó"],
    "rất dễ": ["dễ"],
    "rất xa": ["xa"],
    "rất gần": ["gần"],
    "rất nhanh": ["nhanh"],
    "rất chậm": ["chậm"],
    "rất đắt": ["đắt"],
    "rất rẻ": ["rẻ"],
    "rất quan trọng": ["quan trọng"],
    "rất tiện lợi": ["thuận tiện"],
    "tiện lợi": ["thuận tiện"],
    "thật tuyệt": ["tốt"],
    "tuyệt vời": ["tốt"],
    "thật sự": ["thực sự"],
    "khác nhau": ["khác"],
    "mỗi ngày": ["hàng ngày"],
    "lập gia đình": ["kết hôn"],
    "giữ gìn": ["gìn giữ"],
    "hàng hóa": ["vật"],
    "nhắc bạn": ["nhắc nhở", "bạn"],
    "nhắc tôi": ["nhắc nhở", "mình"],
    "bưu kiện": ["bưu kiện"],
    "người dân": ["nhân dân"],
    "rửa sạch": ["rửa", "sạch"],
    "tối nay": ["buổi tối", "hôm nay"],
    "sáng nay": ["buổi sáng", "hôm nay"],
    "chiều nay": ["buổi chiều", "hôm nay"],
    "trưa nay": ["buổi trưa", "hôm nay"],
    "đêm nay": ["ban đêm", "hôm nay"],
    "tối mai": ["ngày mai", "buổi tối"],
    "sáng mai": ["ngày mai", "buổi sáng"],
    "chiều mai": ["ngày mai", "buổi chiều"],
    "tối qua": ["hôm qua", "buổi tối"],
    "sáng qua": ["hôm qua", "buổi sáng"],
    "thác nước": ["thác", "nước"],
    "cậu bé": ["bé trai"],
    "cùng nhau": ["cùng"],
    "mọi thứ": ["tất cả"],
    "vui vẻ": ["vui"],
    "quay lại": ["trở lại"],
    "môn": ["môn học"],
}

# Transparent Vietnamese classifier / light-verb / modifier prefixes for T2b exact head extraction
TRANSPARENT_PREFIXES_1W: Set[str] = {
    "làm", "gây", "hóa", "bị", "được",
    "cái", "chiếc", "con", "bộ", "câu", "cuốn", "quyển", "quả", "trái", "cây",
    "tờ", "tấm", "bức", "món", "đôi", "cặp", "sự", "việc", "nỗi", "niềm",
    "loại", "thứ", "môn", "bài", "phòng", "căn", "ngôi", "tòa", "khu", "đống", "bó",
    "đội", "mặc", "đeo", "rất", "hơi", "quá", "thật",
}

TRANSPARENT_PREFIXES_2W: Set[str] = {
    "làm bài", "đi làm", "một bộ", "một cái", "một chiếc", "một con", "một quả",
    "một cuốn", "một quyển", "một bức", "một món", "một tờ", "khu vực",
}

# Transparent 1-word classifier/hypernym wrappers allowed in T2c unused safe RAG containment
TRANSPARENT_RAG_WRAPPERS: Set[str] = {
    "con", "cái", "chiếc", "quả", "trái", "cây", "cánh", "môn", "bài", "người",
    "bức", "tờ", "tấm", "củ", "hạt", "hoa", "lá", "nước", "bánh", "món", "tây",
    "học", "nhà", "xe", "máy", "bãi",
}

# Vietnamese number words (for safe compound number decomposition & preventing T2b truncation)
VI_TENS_WORD_MAP: Dict[str, str] = {
    "hai mươi": "20",
    "ba mươi": "30",
    "bốn mươi": "40",
    "năm mươi": "50",
    "sáu mươi": "60",
    "bảy mươi": "70",
    "tám mươi": "80",
    "chín mươi": "90",
}

VI_UNIT_WORD_MAP: Dict[str, str] = {
    "một": "1", "mốt": "1", "hai": "2", "ba": "3", "bốn": "4", "tư": "4",
    "năm": "5", "lăm": "5", "sáu": "6", "bảy": "7", "tám": "8", "chín": "9",
}

VI_NUM_WORDS_ALL: Set[str] = {
    "không", "linh", "lẻ", "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỉ", "tỷ",
    *VI_UNIT_WORD_MAP.keys(),
}

DROPPABLE_FUNC_WORDS: Set[str] = {
    "của", "và", "rồi", "những", "các", "sẽ", "đã", "đang", "rất", "quá", "này",
    "nhé", "nhỉ", "ạ", "ơi", "à", "ừ", "ồ", "ôi", "thì", "mà", "cứ", "ấy",
    "thôi", "đấy", "chứ", "cái", "chiếc", "thưa", "wow", "oh", "uh", "um",
    "à...", "ừm", "vậy", "thế", "nào đó", "cũng được",
}

FIDELITY_STOPWORDS: Set[str] = {
    "là", "của", "và", "các", "những", "thì", "mà", "đã", "đang", "sẽ",
    "rất", "quá", "lắm", "nhé", "nhỉ", "ạ", "ơi", "à", "ừ", "ồ", "ôi",
    "thưa", "vâng", "dạ", "cái", "chiếc", "nhưng", "với", "cho", "từ",
    "để", "này", "ấy", "thôi", "đấy", "chứ", "được", "bị", "vào", "ra",
    "một", "có", "ở", "trong", "trên", "dưới", "ngoài", "cũng", "vẫn",
    "hãy", "vui", "lòng", "xin", "hơn", "nhất", "rồi", "vậy", "thế",
}

FILLER_DROPPABLE: Set[str] = DROPPABLE_FUNC_WORDS | FIDELITY_STOPWORDS

# Core operators excluded as targets of statistical PMI alignment
PMI_EXCLUDED_TARGETS: Set[str] = {
    "mình", "bạn", "không", "có", "là", "đi", "cho", "nhiều", "đến", "ở",
    "của", "và", "đó", "đây", "rất", "một", "1", "0 (số không)",
    "chúng tôi (đại từ)", "họ (đại từ)", "anh trai", "có … không?",
}

_IY_MAP_Y2I = str.maketrans("yýỳỷỹỵ", "iíìỉĩị")


# ---------------------------------------------------------------------------
# Normalization, Trap Checking & Number Decomposition Helpers
# ---------------------------------------------------------------------------

def norm_iy(text: str) -> str:
    """Normalize orthography and unify open-syllable Vietnamese i/y spelling (kỳ/kì, lý/lí, sĩ/sỹ)."""
    s = norm_ortho(text)
    s = re.sub(
        r"\b([bcdfghklmnpqrstvxđ]+)([yýỳỷỹỵ])\b",
        lambda m: m.group(1) + m.group(2).translate(_IY_MAP_Y2I),
        s,
    )
    return s


def norm_hyphen_space(text: str) -> str:
    """Unify hyphens/underscores/slashes with single spaces after orthography normalization."""
    s = norm_ortho(text)
    s = re.sub(r"[-_/]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_diacritics_and_hyphens(text: str) -> str:
    """Strip Vietnamese diacritics and unify hyphens/spaces for strict unique typo lookup."""
    s = unicodedata.normalize("NFD", str(text or "").lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d")
    s = re.sub(r"[-_/]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def strip_edges(tok: str) -> str:
    return re.sub(r'^[\s\.,;:!\?"“”\'`\(\)\[\]]+|[\s\.,;:!\?"“”\'`\(\)\[\]]+$', "", str(tok or "")).strip()


def check_rag_homonym_traps(sentence: str, gloss_seq: Sequence[str]) -> List[str]:
    """Detect the 5 context-dependent RAG homonym traps."""
    s = norm_ortho(sentence)
    g_set = {norm_ortho(g) for g in gloss_seq}
    hits: List[str] = []

    if _LBL_QUY_GIA in g_set and _QUARTER_TIME_RE.search(s) and not _PRECIOUS_CTX_RE.search(s):
        hits.append("RAG_TRAP:quý giá (quarter time)")
    if _LBL_SOI_DONG in g_set and _BOILING_COOK_RE.search(s) and not _LIVELY_CTX_RE.search(s):
        hits.append("RAG_TRAP:sôi động (boiling/cooking)")
    if _LBL_LAN_SONG in g_set and _VAPOR_SMOKE_RE.search(s) and not _WAVE_CTX_RE.search(s):
        hits.append("RAG_TRAP:làn sóng (vapor/smoke/cloud/fog)")
    if (
        _LBL_COI_XAY_GIO in g_set
        and re.search(r"\bxay\b", s)
        and _BLENDER_FOOD_RE.search(s)
        and not _WINDMILL_CTX_RE.search(s)
    ):
        hits.append("RAG_TRAP:cối xay gió (food/drink blender)")
    if _LBL_TUOI_THAM in g_set and _FOOD_PRODUCE_RE.search(s) and not _BLOSSOM_FRESH_RE.search(s):
        hits.append("RAG_TRAP:tươi thắm (fresh food/produce)")
    return hits


def check_extended_h11_traps(sentence: str, gloss_seq: Sequence[str]) -> List[str]:
    """Check all context-gated H11 false-friend traps."""
    s = norm_ortho(sentence)
    g_norms = [norm_ortho(g) for g in gloss_seq]
    g_set = set(g_norms)
    hits: List[str] = []

    for trap_lbl, ctx_re in GLOBAL_TRAP_CHECKS:
        if trap_lbl in g_set and not ctx_re.search(s):
            hits.append(f"TRAP:{trap_lbl}")

    if "phải không?" in g_set and "?" not in sentence and not re.search(r"\b(phải không|đúng không)\b", s):
        hits.append("TRAP:phải không? (declarative)")
    if "tên là gì?" in g_set and "?" not in sentence and not re.search(r"\b(tên là gì|tên gì)\b", s):
        hits.append("TRAP:tên là gì? (declarative)")
    if "đôi" in g_set and "đôi khi" in s and not re.search(
        r"\b(một đôi|hai đôi|đôi giày|đôi dép|đôi tất|đôi vớ|đôi đũa|đôi mắt|đôi tay|đôi chân|"
        r"đôi tai|đôi môi|đôi cánh|đôi bạn|đôi vợ chồng|sinh đôi|cặp đôi|chia đôi|gấp đôi|cắt đôi)\b",
        s,
    ):
        hits.append("TRAP:đôi (from đôi khi)")
    if "bất thường" in g_set and "bất thường" not in s and "bất ngờ" in s:
        hits.append("TRAP:bất thường (from bất ngờ)")
    if (
        "em bé" in g_set
        and re.search(r"\b(em yêu|vợ|chồng|người yêu|anh yêu|hẹn hò|cưới|kết hôn|bạn gái)\b", s)
        and not re.search(r"\b(em bé|trẻ sơ sinh|trẻ con|trẻ em|đứa bé|bé con|bồng bé|sinh em bé)\b", s)
    ):
        hits.append("TRAP:em bé (adult em)")
    if (
        "anh trai" in g_set
        and re.search(
            r"\b(nước anh|ở anh|tại anh|sang anh|đến anh|tiếng anh|người anh|anh quốc|vương quốc anh|london|luân đôn)\b",
            s,
        )
        and not re.search(r"\b(anh trai|anh ấy|anh ta|ông anh|anh cả|anh hai)\b", s)
    ):
        hits.append("TRAP:anh trai (UK country)")
    for gn in g_set:
        if gn in PROVINCE_CITY_LABELS and gn not in s:
            if not (gn == "sài gòn" and ("tp hcm" in s or "tp.hcm" in s or "hồ chí minh" in s)):
                hits.append(f"TRAP:province_hallucination:{gn}")
    if (g_set & {"chúng tôi (đại từ)", "chúng em"}) and not re.search(
        r"\b(chúng tôi|chúng ta|chúng mình|chúng em|chúng con|bọn tôi|bọn mình|bọn tớ|tụi tôi|tụi mình|ta)\b",
        s,
    ):
        if re.search(r"\bchúng\b(?!\s+(?:tôi|ta|mình|em|con))", s) or "các em" in s:
            hits.append("TRAP:chúng tôi/chúng em (inanimate/mismatch)")
    return hits


def is_label_trapped_in_sentence(label: str, sentence: str) -> bool:
    """Single-label check combining extended H11 + 5 RAG homonym traps."""
    if check_rag_homonym_traps(sentence, [label]):
        return True
    if check_extended_h11_traps(sentence, [label]):
        return True
    return False


def decompose_number_token(
    tok: str,
    canon_norm_to_exact: Dict[str, str],
    alias_norm_to_canon: Dict[str, str],
) -> Optional[List[str]]:
    """
    H04 rules for decomposing integer numbers not directly in bank/alias:
      - 2.000 / 2,000 -> check bank/alias ('hai ngàn', etc.)
      - 13..19 -> ['10', unit]
      - 30, 50, 60 -> [tens, '0 (số không)'] (NEVER 3 | 10)
      - General multi-digit integer -> exact digits in order (mapping '0' -> '0 (số không)')
    """
    t = tok.strip()
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", t):
        plain = t.replace(".", "").replace(",", "")
        if plain in canon_norm_to_exact:
            return [canon_norm_to_exact[plain]]
        if plain in alias_norm_to_canon:
            return [alias_norm_to_canon[plain]]
        t = plain
    if not t.isdigit():
        return None
    if t in canon_norm_to_exact:
        return [canon_norm_to_exact[t]]
    if t in alias_norm_to_canon:
        return [alias_norm_to_canon[t]]
    val = int(t)
    if 13 <= val <= 19:
        return ["10", str(val % 10)]
    if val in (30, 50, 60):
        return [str(val // 10), "0 (số không)"]
    if 2 <= len(t) <= 6:
        return ["0 (số không)" if ch == "0" else ch for ch in t]
    return None


def compute_train_pmi_table(
    train_files: Sequence[Path],
    canonical_csv: Path,
) -> Tuple[Dict[str, List[List[Any]]], int]:
    """
    Build high-precision phrase -> canonical_gloss PMI alignment table strictly from
    training splits (0% val/test leakage). Used by `scripts/build_pmi_table.py`.
    Returns `(pmi_map_json_serializable, n_train_sentences)`.
    """
    with open(canonical_csv, encoding="utf-8-sig", newline="") as f:
        canon_norm_to_exact = {norm_ortho(row["canonical_label"]): row["canonical_label"] for row in csv.DictReader(f)}

    rows: List[dict] = []
    for p in train_files:
        p_path = Path(p)
        if p_path.exists():
            with open(p_path, encoding="utf-8") as f:
                rows.extend(json.loads(ln) for ln in f if ln.strip())
    if not rows:
        return {}, 0

    n_rows = len(rows)
    src_cnt: Counter[str] = Counter()
    gloss_cnt: Counter[str] = Counter()
    pair_cnt: Dict[str, Counter[str]] = defaultdict(Counter)

    for r in rows:
        sent = str(r.get("input_text") or r.get("sentence") or "").strip()
        ws = tokenize_words(sent)
        if not ws:
            continue
        phrases: Set[str] = set()
        for w in ws:
            if len(w) >= 2 and w not in FILLER_DROPPABLE:
                phrases.add(w)
        for i in range(len(ws) - 1):
            phrases.add(f"{ws[i]} {ws[i + 1]}")
        gs = {
            norm_ortho(g)
            for g in r.get("gloss_sequence", [])
            if norm_ortho(g) in canon_norm_to_exact
        }
        for ph in phrases:
            src_cnt[ph] += 1
            for g in gs:
                pair_cnt[ph][g] += 1
        for g in gs:
            gloss_cnt[g] += 1

    pmi_map: Dict[str, List[List[Any]]] = {}
    for ph, g_counts in pair_cnt.items():
        c_src = src_cnt[ph]
        is_unigram = " " not in ph
        min_pair = 3 if is_unigram else 2
        min_prob = 0.55 if is_unigram else 0.45
        min_pmi = 3.2 if is_unigram else 2.8
        if c_src < min_pair:
            continue
        cands: List[Tuple[str, float, int, int]] = []
        for g, c_pg in g_counts.items():
            if c_pg < min_pair or g in PMI_EXCLUDED_TARGETS:
                continue
            p_g_given_p = c_pg / c_src
            if p_g_given_p < min_prob:
                continue
            pmi = math.log((c_pg * n_rows + 1e-6) / (c_src * gloss_cnt[g] + 1.0))
            if pmi < min_pmi:
                continue
            score = round(p_g_given_p * pmi, 4)
            cands.append((canon_norm_to_exact[g], score, int(c_pg), int(c_src)))
        if cands:
            cands.sort(key=lambda x: (-x[1], -x[2], x[0]))
            pmi_map[ph] = [[lbl, sc, c_pg, c_src] for lbl, sc, c_pg, c_src in cands[:5]]

    sorted_pmi_map = {k: pmi_map[k] for k in sorted(pmi_map.keys())}
    return sorted_pmi_map, n_rows


# ---------------------------------------------------------------------------
# Main 4-Tier OOV Fallback Engine
# ---------------------------------------------------------------------------

class VSLOOVFallback:
    """Precision-First 4-Tier Deterministic CPU OOV Fallback over the closed 6,841 VSL canonical bank."""

    def __init__(
        self,
        canonical_csv: Optional[Path] = None,
        alias_csv: Optional[Path] = None,
        default_variant_csv: Optional[Path] = None,
        pmi_table_path: Optional[Path] = None,
        retriever: Optional[VSLRetriever] = None,
        sim_threshold: float = 0.75,
        filler_drop_threshold: float = 0.45,
    ):
        self.sim_threshold = float(sim_threshold)
        self.filler_drop_threshold = float(filler_drop_threshold)

        canonical_csv = Path(canonical_csv) if canonical_csv is not None else DEFAULT_ASSETS_DIR / "canonical_labels.csv"
        alias_csv = Path(alias_csv) if alias_csv is not None else DEFAULT_ASSETS_DIR / "alias_map.csv"
        default_variant_csv = (
            Path(default_variant_csv) if default_variant_csv is not None else DEFAULT_ASSETS_DIR / "default_variant.csv"
        )
        pmi_table_path = Path(pmi_table_path) if pmi_table_path is not None else DEFAULT_ASSETS_DIR / "train_pmi_table.json"

        self.ret = retriever if retriever is not None else VSLRetriever(
            canonical_csv=canonical_csv,
            alias_csv=alias_csv,
            default_variant_csv=default_variant_csv,
        )

        self.labels: List[str] = list(self.ret.labels)
        self.bank_ids: List[str] = list(self.ret.bank_ids)
        self.canon_norm_to_exact: Dict[str, str] = {norm_ortho(lbl): lbl for lbl in self.labels}

        # Tier-1a exact orthographic / i-y / hyphen / question-mark lookup tables
        self.canon_iy_to_exact: Dict[str, str] = {}
        self.canon_hyphen_to_exact: Dict[str, str] = {}
        self.canon_noq_to_exact: Dict[str, str] = {}
        for lbl in self.labels:
            k_iy = norm_iy(lbl)
            if k_iy not in self.canon_iy_to_exact:
                self.canon_iy_to_exact[k_iy] = lbl
            k_hy = norm_hyphen_space(lbl)
            if k_hy and k_hy not in self.canon_hyphen_to_exact and k_hy not in self.canon_norm_to_exact:
                self.canon_hyphen_to_exact[k_hy] = lbl
            ln = norm_ortho(lbl)
            if ln.endswith("?"):
                k_noq = ln.rstrip("?").strip()
                if k_noq and k_noq not in self.canon_noq_to_exact and k_noq not in self.canon_norm_to_exact:
                    self.canon_noq_to_exact[k_noq] = lbl

        # Safe alias lookup (strictly excludes BANNED_AUTO_MAP_SOURCES & ambiguous homonyms)
        self.banned_sources: Set[str] = set(BANNED_AUTO_MAP_SOURCES)
        self.ambiguous_homonyms: Set[str] = {
            hb for hb in self.ret.homonym_groups if hb not in self.canon_norm_to_exact
        }

        self.safe_alias: Dict[str, str] = {}
        if alias_csv.exists():
            with open(alias_csv, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    a = norm_ortho(row.get("alias", ""))
                    bid = str(row.get("bank_id", ""))
                    lbl = self.ret.bid_to_label.get(bid)
                    if not a or not lbl:
                        continue
                    if a not in self.banned_sources and a not in self.ambiguous_homonyms:
                        self.safe_alias[a] = lbl

        if default_variant_csv.exists():
            with open(default_variant_csv, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    base = norm_ortho(row.get("base_label", ""))
                    if base in self.canon_norm_to_exact:
                        exact_base = self.canon_norm_to_exact[base]
                        for v_lbl in str(row.get("all_variant_labels", "")).split(";"):
                            vn = norm_ortho(v_lbl)
                            if vn and vn not in self.canon_norm_to_exact:
                                self.safe_alias[vn] = exact_base

        # Safe parenthetical & phrase maps
        self.safe_paren: Dict[str, str] = {
            norm_ortho(k): v
            for k, v in SAFE_UNIQUE_PAREN_MAP.items()
            if norm_ortho(v) in self.canon_norm_to_exact
        }
        self.safe_phrase: Dict[str, List[str]] = {}
        for d_src in (VERIFIED_TYPO_MAP, SAFE_PHRASE_MAP):
            for k, vals in d_src.items():
                kn = norm_ortho(k)
                if kn in self.banned_sources:
                    continue
                valid_vals = [
                    self.canon_norm_to_exact[norm_ortho(v)]
                    for v in vals
                    if norm_ortho(v) in self.canon_norm_to_exact
                ]
                if len(valid_vals) == len(vals):
                    self.safe_phrase[kn] = valid_vals

        # Tier-1c: Load pre-computed train-only statistical PMI table (0% val/test leakage)
        self.pmi_map: Dict[str, List[Tuple[str, float, int, int]]] = self._load_pmi_table(pmi_table_path)

        # Tier-2a: Strict Near-Exact Typo indexes
        nodiac_buckets: Dict[str, List[str]] = defaultdict(list)
        self.canon_by_syl: Dict[int, List[Tuple[str, Tuple[str, ...], str]]] = defaultdict(list)
        for lbl in self.labels:
            base = re.sub(r"\s*\([^)]*\)", "", lbl).strip()
            base_norm = norm_ortho(base)
            nd = strip_diacritics_and_hyphens(base)
            if len(nd) >= 5 and (" " in nd or "-" in lbl):
                nodiac_buckets[nd].append(lbl)
            ws = tuple(tokenize_words(norm_hyphen_space(base)))
            if len(base_norm) >= 5 and (len(ws) >= 2 or "-" in lbl):
                self.canon_by_syl[len(ws)].append((base_norm, ws, lbl))

        self.unique_nodiac_to_exact: Dict[str, str] = {
            nd: lbls[0] for nd, lbls in nodiac_buckets.items() if len(lbls) == 1
        }

    def _load_pmi_table(self, pmi_table_path: Path) -> Dict[str, List[Tuple[str, float, int, int]]]:
        if not pmi_table_path.exists():
            return {}
        data = json.loads(pmi_table_path.read_text(encoding="utf-8"))
        raw_map = data.get("pmi_map", data) if isinstance(data, dict) else {}
        out: Dict[str, List[Tuple[str, float, int, int]]] = {}
        for phrase, entries in raw_map.items():
            parsed: List[Tuple[str, float, int, int]] = []
            for item in entries:
                if len(item) >= 4:
                    lbl, sc, c_pg, c_src = str(item[0]), float(item[1]), int(item[2]), int(item[3])
                    if norm_ortho(lbl) in self.canon_norm_to_exact:
                        parsed.append((self.canon_norm_to_exact[norm_ortho(lbl)], sc, c_pg, c_src))
            if parsed:
                out[str(phrase)] = parsed
        return out

    def is_in_vocab(self, tok: str) -> bool:
        return norm_ortho(tok) in self.canon_norm_to_exact

    def _is_candidate_safe(self, label: str, sentence: str) -> bool:
        """Strictly reject any H11 trap, 5 RAG homonym traps, context-gated label, or hallucinated country/province."""
        ln = norm_ortho(label)
        sn = norm_ortho(sentence)
        if ln not in self.canon_norm_to_exact:
            return False
        bid = self.ret.label_to_bid.get(ln)
        if bid and not self.ret.is_label_allowed_in_context(bid, sn):
            return False
        if is_label_trapped_in_sentence(label, sentence):
            return False
        if ln == _LBL_YEU_QUY and _QUARTER_TIME_RE.search(sn) and not _PRECIOUS_CTX_RE.search(sn):
            return False
        if ln == _LBL_TUOI_CUOI and _FOOD_PRODUCE_RE.search(sn) and not _BLOSSOM_FRESH_RE.search(sn):
            return False
        if ln in COUNTRY_LABELS and ln not in sn:
            base = re.sub(r"\s*\([^)]*\)", "", ln).strip()
            if base not in sn:
                return False
        if ln in PROVINCE_CITY_LABELS and ln not in sn:
            if not (ln == "sài gòn" and ("tp hcm" in sn or "tp.hcm" in sn or "hồ chí minh" in sn)):
                return False
        return True

    def _decompose_vi_number_phrase(self, tn: str) -> Optional[List[str]]:
        """Decompose Vietnamese compound number phrases (e.g. 'hai mươi lăm' -> ['20', '5']) safely."""
        ws = tokenize_words(tn)
        if len(ws) < 2 or not all(w in VI_NUM_WORDS_ALL for w in ws):
            return None
        if len(ws) == 3:
            tens_key = f"{ws[0]} {ws[1]}"
            unit_key = ws[2]
            if tens_key in VI_TENS_WORD_MAP and unit_key in VI_UNIT_WORD_MAP:
                t_val = VI_TENS_WORD_MAP[tens_key]
                u_val = VI_UNIT_WORD_MAP[unit_key]
                t_lbl = self.canon_norm_to_exact.get(t_val) or self.safe_alias.get(t_val)
                u_lbl = self.canon_norm_to_exact.get(u_val) or self.safe_alias.get(u_val)
                if t_lbl and u_lbl:
                    return [t_lbl, u_lbl]
                full_num = str(int(t_val) + int(u_val))
                return decompose_number_token(full_num, self.canon_norm_to_exact, self.safe_alias)
        if len(ws) == 2 and ws[0] == "mười" and ws[1] in VI_UNIT_WORD_MAP:
            return ["10", VI_UNIT_WORD_MAP[ws[1]]]
        return None

    # -----------------------------------------------------------------------
    # Tier 1: Deterministic Norm + Safe Lexicon + Train-Only PMI
    # -----------------------------------------------------------------------

    def _resolve_tier1(
        self,
        oov_tok: str,
        sentence: str,
        candidates_top25: Optional[Sequence[str]] = None,
        existing_gloss_norms: Optional[Set[str]] = None,
    ) -> Optional[Tuple[List[str], str, float]]:
        raw = str(oov_tok or "").strip()
        cleaned = strip_edges(raw)
        tn = norm_ortho(cleaned)
        if not tn:
            return [], "T1a_empty_punct_drop", 1.0

        # T1a: Exact canonical / i-y variant / hyphen-space norm / question-mark canonical
        if tn in self.canon_norm_to_exact:
            lbl = self.canon_norm_to_exact[tn]
            if self._is_candidate_safe(lbl, sentence):
                return [lbl], "T1a_exact_norm", 1.0

        tiy = norm_iy(cleaned)
        if tiy in self.canon_iy_to_exact:
            lbl = self.canon_iy_to_exact[tiy]
            if self._is_candidate_safe(lbl, sentence):
                return [lbl], "T1a_iy_ortho", 0.99

        thy = norm_hyphen_space(cleaned)
        if thy in self.canon_hyphen_to_exact:
            lbl = self.canon_hyphen_to_exact[thy]
            if self._is_candidate_safe(lbl, sentence):
                return [lbl], "T1a_hyphen_norm", 0.98

        if tn in self.canon_noq_to_exact and ("?" in sentence or "?" in raw):
            lbl = self.canon_noq_to_exact[tn]
            if self._is_candidate_safe(lbl, sentence):
                return [lbl], "T1a_qmark_norm", 0.98

        # T1b: Safe parenthetical / alias / default_variant / phrase / number / VSL bridge
        if tn in self.safe_paren:
            lbl = self.safe_paren[tn]
            if self._is_candidate_safe(lbl, sentence):
                return [lbl], "T1b_safe_paren", 0.97

        if tn in self.safe_alias:
            lbl = self.safe_alias[tn]
            if self._is_candidate_safe(lbl, sentence):
                return [lbl], "T1b_safe_alias", 0.96

        if tn in self.safe_phrase:
            lbls = self.safe_phrase[tn]
            if any(lbl.endswith("?") for lbl in lbls) and ("?" not in sentence and "?" not in raw):
                pass
            elif all(self._is_candidate_safe(lbl, sentence) for lbl in lbls):
                return list(lbls), "T1b_safe_phrase", 0.95

        num_parts = decompose_number_token(tn, self.canon_norm_to_exact, self.safe_alias)
        if num_parts is None:
            num_parts = self._decompose_vi_number_phrase(tn)
        if num_parts and all(self._is_candidate_safe(lbl, sentence) for lbl in num_parts):
            return num_parts, "T1b_number_decomp", 0.95

        if tn in VI_TO_VSL_BRIDGES and tn not in self.banned_sources:
            for tgt in VI_TO_VSL_BRIDGES[tn]:
                tgt_n = norm_ortho(tgt)
                if tgt_n in self.canon_norm_to_exact:
                    lbl = self.canon_norm_to_exact[tgt_n]
                    if lbl.endswith("?") and ("?" not in sentence and "?" not in raw):
                        continue
                    if self._is_candidate_safe(lbl, sentence):
                        return [lbl], "T1b_vsl_bridge", 0.92

        # T1c: Train-only statistical PMI alignment (0% val/test leakage)
        if tn in self.pmi_map:
            rag_set = {norm_ortho(c) for c in (candidates_top25 or [])}
            is_unigram = " " not in tn
            has_rag_wrapper = (
                is_unigram
                and self._resolve_tier2c_rag(oov_tok, sentence, candidates_top25, existing_gloss_norms) is not None
            )
            for lbl, pmi_sc, c_pg, c_src in self.pmi_map[tn]:
                if is_unigram and has_rag_wrapper and norm_ortho(lbl) not in rag_set:
                    continue
                if self._is_candidate_safe(lbl, sentence):
                    conf = round(min(0.94, 0.72 + 0.04 * pmi_sc), 4)
                    return [lbl], f"T1c_train_pmi({c_pg}/{c_src},pmi={pmi_sc:.2f})", conf

        return None

    # -----------------------------------------------------------------------
    # Tier 2a: Strict Near-Exact Typo
    # -----------------------------------------------------------------------

    def _resolve_tier2a_typo(self, oov_tok: str, sentence: str) -> Optional[Tuple[List[str], str, float]]:
        cleaned = strip_edges(oov_tok)
        tn = norm_ortho(cleaned)
        nd = strip_diacritics_and_hyphens(cleaned)
        ws = tuple(tokenize_words(norm_hyphen_space(cleaned)))

        if len(tn) < 5:
            return None

        if len(nd) >= 5 and (" " in nd or "-" in cleaned) and nd in self.unique_nodiac_to_exact:
            cand = self.unique_nodiac_to_exact[nd]
            if self._is_candidate_safe(cand, sentence):
                return [cand], "T2a_near_exact_nodiac", 0.93

        if len(ws) >= 2 or "-" in cleaned:
            matches: List[str] = []
            for c_base, c_ws, c_lbl in self.canon_by_syl.get(len(ws), []):
                if abs(len(c_base) - len(tn)) > 1:
                    continue
                if _lev_dist(tn, c_base) != 1:
                    continue
                if len(c_ws) != len(ws):
                    continue
                if not all(
                    a and b and a[0] == b[0] and _lev_dist(a, b) <= 1
                    for a, b in zip(ws, c_ws)
                ):
                    continue
                if self._is_candidate_safe(c_lbl, sentence):
                    matches.append(c_lbl)
            if len(matches) == 1:
                return [matches[0]], "T2a_near_exact_lev1", 0.90

        return None

    # -----------------------------------------------------------------------
    # Tier 2b: Controlled Exact Component Split
    # -----------------------------------------------------------------------

    def _resolve_tier2b_component_split(self, oov_tok: str, sentence: str) -> Optional[Tuple[List[str], str, float]]:
        ws = tokenize_words(strip_edges(oov_tok))
        if len(ws) < 2:
            return None
        if all(w in VI_NUM_WORDS_ALL for w in ws):
            return None

        # 2b-1: Full exact 2-way partition [A, B]
        for split_i in range(1, len(ws)):
            left = " ".join(ws[:split_i])
            right = " ".join(ws[split_i:])
            ln, rn = norm_ortho(left), norm_ortho(right)
            if ln in self.banned_sources or rn in self.banned_sources:
                continue
            if ln in FILLER_DROPPABLE or rn in FILLER_DROPPABLE:
                continue
            l_lbl = self.canon_norm_to_exact.get(ln)
            r_lbl = self.canon_norm_to_exact.get(rn)
            if l_lbl and r_lbl and l_lbl != r_lbl:
                if len(ws) == 2 and ws[0][:2] == ws[1][:2] and len(ws[0]) >= 2:
                    continue
                if self._is_candidate_safe(l_lbl, sentence) and self._is_candidate_safe(r_lbl, sentence):
                    return [l_lbl, r_lbl], "T2b_exact_full_split", 0.88

        # 2b-2: Transparent 2-word prefix + exact standalone canonical head
        if len(ws) >= 3:
            p2 = f"{ws[0]} {ws[1]}"
            if p2 in TRANSPARENT_PREFIXES_2W:
                rest = norm_ortho(" ".join(ws[2:]))
                if rest in self.canon_norm_to_exact and rest not in self.banned_sources and rest not in FILLER_DROPPABLE:
                    lbl = self.canon_norm_to_exact[rest]
                    if self._is_candidate_safe(lbl, sentence):
                        return [lbl], "T2b_exact_prefix_head", 0.86

        # 2b-3: Transparent 1-word classifier/light-verb prefix + exact standalone canonical head
        if ws[0] in TRANSPARENT_PREFIXES_1W:
            rest = norm_ortho(" ".join(ws[1:]))
            if rest in self.canon_norm_to_exact and rest not in self.banned_sources and rest not in FILLER_DROPPABLE:
                lbl = self.canon_norm_to_exact[rest]
                if self._is_candidate_safe(lbl, sentence):
                    return [lbl], "T2b_exact_prefix_head", 0.86

        return None

    # -----------------------------------------------------------------------
    # Tier 3 (T2c): High-Precision Unused Safe RAG Wrapper Containment
    # -----------------------------------------------------------------------

    def _resolve_tier2c_rag(
        self,
        oov_tok: str,
        sentence: str,
        candidates_top25: Optional[Sequence[str]] = None,
        existing_gloss_norms: Optional[Set[str]] = None,
    ) -> Optional[Tuple[List[str], str, float]]:
        if not candidates_top25:
            return None
        cleaned = strip_edges(oov_tok)
        tn = norm_ortho(cleaned)
        if not tn or tn in self.banned_sources or tn in FILLER_DROPPABLE:
            return None
        ws = tokenize_words(tn)
        if not ws:
            return None

        used = existing_gloss_norms or set()
        for c in candidates_top25:
            cn = norm_ortho(c)
            if cn in used or cn not in self.canon_norm_to_exact:
                continue
            if not self._is_candidate_safe(c, sentence):
                continue
            c_base = norm_ortho(re.sub(r"\s*\([^)]*\)", "", c).strip())
            c_ws = tokenize_words(c_base)
            if len(c_ws) != len(ws) + 1:
                continue
            if c_ws[1:] == ws and c_ws[0] in TRANSPARENT_RAG_WRAPPERS:
                return [self.canon_norm_to_exact[cn]], "T2c_rag_wrapper", 0.84
            if c_ws[:-1] == ws and c_ws[-1] in TRANSPARENT_RAG_WRAPPERS:
                return [self.canon_norm_to_exact[cn]], "T2c_rag_wrapper", 0.84

        return None

    # -----------------------------------------------------------------------
    # Unified 4-Tier Mapper & Sequence Processor
    # -----------------------------------------------------------------------

    def map_oov_token(
        self,
        oov_tok: str,
        sentence: str,
        candidates_top25: Optional[Sequence[str]] = None,
        existing_gloss_norms: Optional[Set[str]] = None,
    ) -> Tuple[List[str], str, float]:
        """Map a single OOV token through Tiers 1 -> 2a -> 2b -> 2c -> 4 (Safe Drop)."""
        t1 = self._resolve_tier1(
            oov_tok,
            sentence,
            candidates_top25=candidates_top25,
            existing_gloss_norms=existing_gloss_norms,
        )
        if t1 is not None:
            return t1

        t2a = self._resolve_tier2a_typo(oov_tok, sentence)
        if t2a is not None:
            return t2a

        t2b = self._resolve_tier2b_component_split(oov_tok, sentence)
        if t2b is not None:
            return t2b

        t2c = self._resolve_tier2c_rag(
            oov_tok,
            sentence,
            candidates_top25=candidates_top25,
            existing_gloss_norms=existing_gloss_norms,
        )
        if t2c is not None:
            return t2c

        return [], "T4_safe_drop", 0.0

    def process_sequence(
        self,
        sentence: str,
        pred_gloss: Sequence[str],
        candidates_top25: Optional[Sequence[str]] = None,
        record_id: str = "",
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        Apply 4-tier OOV fallback to a predicted gloss sequence.
        In-vocab tokens are preserved verbatim; OOV tokens are mapped or safely dropped and logged.
        Includes non-empty sequence safeguard so a valid sentence never collapses to [].
        """
        out_seq: List[str] = []
        logs: List[Dict[str, Any]] = []
        existing_norms: Set[str] = {
            norm_ortho(t) for t in pred_gloss if norm_ortho(t) in self.canon_norm_to_exact
        }

        for tok in pred_gloss:
            tn = norm_ortho(tok)
            if tn in self.canon_norm_to_exact:
                lbl = self.canon_norm_to_exact[tn]
                if out_seq and norm_ortho(out_seq[-1]) == tn and not re.fullmatch(r"\d", tn):
                    continue
                out_seq.append(lbl)
            else:
                mapped, tier, score = self.map_oov_token(
                    tok,
                    sentence,
                    candidates_top25=candidates_top25,
                    existing_gloss_norms=existing_norms,
                )
                added: List[str] = []
                for ml in mapped:
                    mln = norm_ortho(ml)
                    if out_seq and norm_ortho(out_seq[-1]) == mln and not re.fullmatch(r"\d", mln):
                        continue
                    out_seq.append(ml)
                    existing_norms.add(mln)
                    added.append(ml)
                event: Dict[str, Any] = {
                    "oov_tok": tok,
                    "mapped_labels": added,
                    "tier": tier,
                    "score": score,
                }
                if record_id:
                    event["id"] = record_id
                logs.append(event)

        if not out_seq and pred_gloss and candidates_top25:
            for c in candidates_top25:
                cn = norm_ortho(c)
                if cn in self.canon_norm_to_exact and self._is_candidate_safe(c, sentence):
                    lbl = self.canon_norm_to_exact[cn]
                    out_seq.append(lbl)
                    if logs:
                        logs[-1]["mapped_labels"] = [lbl]
                        logs[-1]["tier"] = "T4_nonempty_rag_guard"
                        logs[-1]["score"] = 0.50
                    break

        return out_seq, logs
