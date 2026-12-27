# VSL Text-to-Gloss (`vsl_t2g`)

Module suy luận Python plug-and-play chuyển đổi câu **tiếng Việt → chuỗi ký hiệu (gloss) Ngôn ngữ Ký hiệu Việt Nam (VSL)** chuẩn hóa trên kho đóng **6.841 ký hiệu** (`canonical_labels.csv`), trả sẵn danh sách `bank_id` để nối trực tiếp vào hệ thống render avatar/video VSL.

---

## 1. Tổng quan & Kiến trúc luồng xử lý

```text
  Câu tiếng Việt (str)
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. RAG Top-25 Retriever (CPU — vsl_t2g/retriever.py)                    │
│    • Tier 1: NFC + chuẩn hóa dấu -> Longest-Match / Overlapping N-gram  │
│      trên 6.841 nhãn + 758 alias -> Mở rộng đồng âm -> Quy tắc VSL      │
│      (có … không?, WH, tách số) -> Lọc bẫy theo ngữ cảnh                │
│    • Tier 2: Cầu nối VI->VSL + PyVi + Exact Okapi BM25 + Neo ngữ pháp   │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Top-25 ứng viên từ điển + [SRC:VSL]
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. Qwen3-4B QLoRA 4-bit NF4 + LoRA Adapter (GPU — vsl_t2g/pipeline.py)  │
│    • Adapter mặc định: u2b (Offline BT+DPO) | Hỗ trợ hot-swap: u1b      │
│    • enable_thinking=False, Greedy decoding (do_sample=False, max=128)  │
│    • Parser chuẩn hóa đầu ra (bỏ <think>, cắt <|im_end|>, tách '|')     │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ raw_glosses
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. OOV Fallback 4 tầng + Global Trap Filter (CPU — oov_fallback.py)     │
│    • Tier 1: Chuẩn hóa i/y, gạch nối, alias/cụm, tách số, PMI tập train │
│    • Tier 2: Sửa lỗi gõ gần khớp (nodiac / Lev=1) & tách thành phần     │
│    • Tier 3: Khớp ứng viên RAG Top-25 chưa dùng có 1 từ bao nghĩa       │
│    • Tier 4: Safe Drop từ OOV quá hiếm (+ chốt chặn không để câu rỗng)  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ 100% nhãn nằm trong 6.841 nhãn chuẩn
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. Tra cứu bank_id (canonical_labels.csv)                               │
│    -> TranslationResult(glosses, gloss_str, bank_ids, latency_ms, ...)  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Bên trong module đang dùng những gì?

| Thành phần | Triển khai thực tế trong module | Ghi chú kỹ thuật |
|---|---|---|
| **Mô hình nền (LLM)** | `Qwen/Qwen3-4B` lượng tử hóa **4-bit NF4** (`bitsandbytes`, `bnb_4bit_compute_dtype=bfloat16`, `use_double_quant=True`) | Tắt hoàn toàn chuỗi suy luận (`enable_thinking=False`), giải mã tất định **greedy** (`do_sample=False`, `max_new_tokens=128`, `max_length=512`), prompt mang thẻ nguồn `[SRC:VSL]`. |
| **LoRA Adapter** | PEFT LoRA `r=16`, `lora_alpha=32`, `lora_dropout=0.05` trên 7 linear layers (`q/k/v/o_proj`, `gate/up/down_proj`) | Dung lượng ~126 MB/adapter. Hỗ trợ `switch_variant("u1b" \| "u2b")` trực tiếp qua `PeftModel.load_adapter` / `set_adapter` mà không nạp lại model nền 4-bit. |
| **Truy xuất từ điển (`retriever.py`)** | **2 tầng thuần CPU**: Tier 1 Longest-Match + Overlapping N-gram (tối đa 8-gram) + mở rộng nhóm đồng âm + quy tắc câu hỏi/số + `CONTEXT_GATED_LABELS`; Tier 2 `VI_TO_VSL_BRIDGES` + tách từ `pyvi.ViTokenizer` + **Exact Okapi BM25** (`k1=1.5, b=0.75`) + neo ngữ pháp VSL | Trả về đúng **Top-25** nhãn ứng viên cho mỗi câu. Đạt Micro Recall@25 = `90.34%` / Macro Recall@25 = `91.05%` trên Test-300 (0% rò rỉ nhãn đích). |
| **Kho từ điển đóng (`assets/`)** | `canonical_labels.csv` (**6.841** nhãn chuẩn + `bank_id`), `alias_map.csv` (**758** alias), `default_variant.csv` (**9** biến thể mặc định) | Toàn bộ `bank_id` đầu ra được ánh xạ trực tiếp từ bảng này, khớp 1-1 với kho video/pose ký hiệu. |
| **OOV Fallback 4 tầng (`oov_fallback.py`)** | **Global Trap Filter** (chặn bẫy H11, 5 bẫy đồng âm RAG, tỉnh/quốc gia ảo) + 4 tầng: `T1a/T1b/T1c` → `T2a/T2b` → `T2c_rag_wrapper` → `T4_safe_drop` | Tầng `T1c_train_pmi` nạp sẵn `assets/train_pmi_table.json` (**9.391** cụm, ~507 KB, tiền tính hoàn toàn từ 9.185 câu tập train, **0% leakage** sang val/test). Overhead CPU < 1 ms/câu. |

---

## 3. Nên chọn `u2b` hay `u1b`?

Kết quả thực đo trên tập kiểm thử độc lập **Test-300** (300 câu VSL held-out, NVIDIA A30, `batch_size=8`, cùng bật lớp OOV Fallback 4 tầng):

| Thước đo (Test-300) | `u2b_fb` *(Mặc định — Offline BT+DPO)* | `u1b_fb` *(Tùy chọn — 2-Stage SFT)* | `b0*` *(Mốc gốc không RAG/FB)* |
|---|---:|---:|---:|
| **Token F1 (%)** ↑ | **83.33%** | 82.81% | 75.40% |
| **BT-ROUGE-L (%)** *(bảo toàn nghĩa dịch ngược)* ↑ | **65.14%** | 63.23% | 65.97%\* |
| **BT-chrF++** ↑ | **49.26** | 48.11 | 49.84\* |
| **Gloss BLEU-4** ↑ | 31.01 | **31.67** | 27.34 |
| **Gloss WER (%)** ↓ | 45.65% | **44.91%** | 50.65% |
| **ROUGE-L (F1, %)** ↑ | 71.50% | **71.81%** | 65.97% |
| **Token & Sentence IN_VOCAB (%)** ↑ | **100.00%** *(0 OOV)* | **100.00%** *(0 OOV)* | 92.38% / 67.67% |
| **Tier-1 Pass Rate (%)** ↑ | 96.33% | **96.67%** | 65.67% |
| **H11 Trap-Free Rate (%)** ↑ | **99.00%** | **99.00%** | 100.00% |
| **Avg Latency (ms/câu)** ↓ | **332.49 ms** | 459.59 ms | 377.57 ms |
| **Peak VRAM (GPU)** | **~3.33 GiB** *(3330.1 MiB)* | **~3.33 GiB** *(3330.1 MiB)* | ~2.88 GiB |

*\*Lưu ý về `b0`: Điểm dịch ngược (`BT-ROUGE-L`, `BT-chrF++`) của `b0` cao giả tạo do mô hình giữ sát trật tự SVO tiếng Việt và chép thẳng 130 từ OOV không thực thi được (chỉ 67.67% câu hợp lệ kho đóng). Trong nhóm mô hình đạt 100% IN_VOCAB thực thi được, `u2b_fb` dẫn đầu toàn diện cả các chỉ số bảo toàn ngữ nghĩa dịch ngược lẫn Token F1.*

**Khuyến nghị lựa chọn:**
- **Chọn `u2b` (mặc định):** Khi tích hợp hệ thống dịch/render thực tế ưu tiên **bảo toàn ngữ nghĩa toàn câu** (`BT-ROUGE-L` cao hơn `+1.91%`, `Token F1` cao nhất `83.33%`, ít OOV gốc hơn trước Fallback: 5 vs 8 token/300 câu).
- **Chọn `u1b`:** Khi cần bám sát hơn với trật tự nhãn mẫu theo các thước đo khớp chuỗi trực tiếp (`BLEU-4 = 31.67`, `WER = 44.91%`, `Tier-1 = 96.67%`).

---

## 4. Cài đặt & Chuẩn bị trọng số

### 4.1. Yêu cầu phần cứng & môi trường
- **Python:** 3.10 trở lên.
- **GPU (suy luận 4-bit NF4):** GPU NVIDIA hỗ trợ CUDA với **tối thiểu ~4 GiB VRAM** (thực đo peak **~3.33 GiB** ở `batch_size=8`; chạy rất thoải mái trên RTX 3060/4060, T4, A30...).
- **CPU:** Toàn bộ bộ truy xuất RAG, OOV Fallback và bộ kiểm thử `tests/test_pipeline_cpu.py` chạy trực tiếp trên CPU.

### 4.2. Cài đặt thư viện
```bash
git clone https://github.com/pvq-vn/text-to-gloss.git
cd text-to-gloss
pip install -r requirements.txt
```

### 4.3. Chuẩn bị LoRA Adapter (`u2b` / `u1b`)
- **Cách 1 — Tải từ GitHub Releases (triển khai độc lập):**  
  Tải gói trọng số `u2b` (và tùy chọn `u1b`) trong mục **Releases**, giải nén vào:
  - `weights/u2b/` (gồm `adapter_config.json`, `adapter_model.safetensors`)
  - `weights/u1b/` (tùy chọn, cấu trúc tương tự)

- **Cách 2 — Trỏ trực tiếp trên server AIoT Lab (100% Offline, không cần copy file):**
  ```bash
  export HF_HOME=/mnt/disk1/aiotlab/quyetpv/vsl_t2g/.hf_cache
  export VSL_T2G_ADAPTER_DIR=/mnt/disk1/aiotlab/quyetpv/vsl_t2g/checkpoints
  ```
  *(Xem thêm chi tiết tại [`weights/README.md`](weights/README.md). Module tự nhận cả thư mục con `u2b`/`u2b_dpo` và `u1b`/`u1b_vsl_stage2`.)*

---

## 5. Cách tích hợp (Code mẫu & Output mẫu)

### 5.1. Gọi trực tiếp trong Python
```python
from vsl_t2g import VSLTranslator

# Nạp mô hình nền 4-bit + adapter 1 lần duy nhất khi khởi động service
translator = VSLTranslator(
    model_variant="u2b",              # Mặc định "u2b"; hỗ trợ "u1b"
    base_model="Qwen/Qwen3-4B",       # Hoặc đường dẫn local trên server
    adapter_path=None,                # Mặc định lấy weights/{variant} hoặc $VSL_T2G_ADAPTER_DIR
    device="cuda:0",
    load_in_4bit=True,
    use_oov_fallback=True,
    local_files_only=False,           # Bật True khi chạy 100% offline trên server
)

res = translator.translate("Chúng tôi muốn làm sạch bản thân.")
print(res.gloss_str)   # chúng tôi (đại từ) | bản thân | sạch | muốn
print(res.bank_ids)    # ['gloss_45814e460143f4eb4a37', 'gloss_1fb6875266bae0d47043', ...]

# Dịch theo lô (giữ đúng thứ tự đầu vào)
batch_res = translator.translate_batch(
    ["Nhà của bạn có xe đạp không?", "Cha bạn là công nhân à?"],
    batch_size=8,
)

# Đổi nhanh sang adapter u1b không cần nạp lại Qwen3-4B 4-bit
translator.switch_variant("u1b")
```

### 5.2. Ví dụ JSON đầu ra (`res.to_dict()` / `res.to_json(indent=2)`)
*(Ví dụ thực tế từ câu `vsl_00170` trên Test-300 với adapter `u2b` — `làm sạch` OOV được tầng `T1c_train_pmi` quy đổi sang nhãn chuẩn `sạch` kèm `bank_id` hợp lệ; thời gian `llm_ms` minh họa trên GPU NVIDIA A30):*

```json
{
  "input_text": "Chúng tôi muốn làm sạch bản thân.",
  "glosses": [
    "chúng tôi (đại từ)",
    "bản thân",
    "sạch",
    "muốn"
  ],
  "gloss_str": "chúng tôi (đại từ) | bản thân | sạch | muốn",
  "bank_ids": [
    "gloss_45814e460143f4eb4a37",
    "gloss_1fb6875266bae0d47043",
    "gloss_6132a27fa3cd71bdc1fe",
    "gloss_8d4889e2963a360b1860"
  ],
  "in_vocab_all": true,
  "raw_glosses": [
    "chúng tôi (đại từ)",
    "bản thân",
    "làm sạch",
    "muốn"
  ],
  "fallback_events": [
    {
      "oov_tok": "làm sạch",
      "mapped_labels": [
        "sạch"
      ],
      "tier": "T1c_train_pmi(2/2,pmi=6.77)",
      "score": 0.94
    }
  ],
  "rag_candidates": [
    "chúng tôi (2 người) (đại từ)",
    "chúng tôi (3 người) (đại từ)",
    "chúng tôi (4 người) (đại từ)",
    "chúng tôi (5 người) (đại từ)",
    "chúng tôi (đại từ)",
    "muốn",
    "sạch",
    "bản thân",
    "mình",
    "bài làm",
    "dám làm",
    "làm bếp",
    "làm cỏ",
    "làm duyên",
    "làm khuy",
    "làm luật",
    "làm lại",
    "làm mai",
    "làm nũng",
    "làm quen",
    "làm ruộng",
    "không",
    "có",
    "bạn",
    "đi"
  ],
  "latency_ms": {
    "total_ms": 349.12,
    "rag_ms": 16.0,
    "llm_ms": 332.49,
    "fallback_ms": 0.63
  },
  "model_variant": "u2b"
}
```

### 5.3. Chạy nhanh qua CLI & Kiểm thử CPU
```bash
# Dịch 1 câu đơn
python scripts/demo_cli.py "Nhà của bạn có xe đạp không?"

# Dịch 1 câu và xuất JSON đầy đủ
python scripts/demo_cli.py "Cha bạn là công nhân à?" --json

# Chế độ tương tác từng dòng trên terminal (hỗ trợ /switch u1b, /switch u2b, /json, /rag)
python scripts/demo_cli.py --interactive

# Chạy 100% offline trên server AIoT Lab
VSL_T2G_ADAPTER_DIR=/mnt/disk1/aiotlab/quyetpv/vsl_t2g/checkpoints \
python scripts/demo_cli.py --interactive --local-files-only

# Kiểm thử tự động trọn luồng trên CPU (không cần GPU/trọng số)
python -m unittest tests/test_pipeline_cpu.py -v
```

---

## 6. Cấu trúc thư mục & Chức năng từng file

```text
text-to-gloss/
├── README.md                     # Tài liệu bàn giao tích hợp (file này)
├── requirements.txt              # Thư viện tối thiểu cho suy luận
├── .gitignore                    # Loại trừ cache, .venv và file trọng số (*.safetensors, weights/*)
├── vsl_t2g/
│   ├── __init__.py               # Export VSLTranslator, TranslationResult, VSLConfig...
│   ├── config.py                 # Cấu hình mặc định (u2b/u1b, prompt chuẩn, phân giải env var)
│   ├── retriever.py              # Bộ truy xuất RAG Top-25 2 tầng trên CPU (Longest-Match + PyVi/BM25)
│   ├── oov_fallback.py           # Lớp OOV Fallback 4 tầng + Global Trap Filter (nạp train_pmi_table.json)
│   └── pipeline.py               # Class VSLTranslator: nạp QLoRA 1 lần, translate(), translate_batch(), switch_variant()
├── assets/
│   ├── canonical_labels.csv      # 6.841 nhãn chuẩn VSL + bank_id
│   ├── alias_map.csv             # 758 alias hỗ trợ truy xuất & chuẩn hóa
│   ├── default_variant.csv       # 9 biến thể mặc định ưu tiên theo chất lượng pose
│   └── train_pmi_table.json      # 9.391 cụm PMI tiền tính từ tập train (tầng T1c, 0% leakage)
├── weights/
│   └── README.md                 # Hướng dẫn đặt trọng số adapter u2b / u1b hoặc trỏ biến môi trường
├── scripts/
│   ├── build_pmi_table.py        # Script tái tạo assets/train_pmi_table.json khi cập nhật tập train
│   └── demo_cli.py               # CLI dịch câu đơn hoặc tương tác từng dòng trên terminal
└── tests/
    └── test_pipeline_cpu.py      # Kiểm thử tự động CPU (mock LLM để test đủ RAG -> parse -> Fallback -> bank_id)
```

---

## 7. Giới hạn hiện tại & Lưu ý khi test

1. **Bẫy đồng âm RAG còn xác suất nhỏ (~1% trên Test-300):**  
   Trong 3/300 câu Test-300, LLM vẫn có thể chọn nhầm 3 nhãn đồng âm có trong kho 6.841 từ ứng viên RAG: `quý giá` (nhầm từ *quý* thời gian/tài chính như *"quý này"*), `sôi động` (nhầm từ *nước sôi*), và `làn sóng` (nhầm từ *làn hơi nước*). Do đây là nhãn hợp lệ trong từ điển, lớp OOV Fallback không can thiệp.
2. **Cơ chế `T4_safe_drop` với từ OOV quá hiếm:**  
   Khi LLM sinh ra từ không có trong 6.841 ký hiệu và không đủ độ tin cậy ở 3 tầng đầu (ví dụ `sắc bén`, `gãy đổ`, `phàn nàn`), tầng 4 sẽ **chủ động lược bỏ** thay vì ép sang một ký hiệu sai nghĩa. Nhờ vậy đầu ra luôn đạt **100% `in_vocab_all`** và không làm lỗi bộ render, nhưng câu chứa nhiều từ hiếm/chuyên ngành có thể mất chi tiết bổ nghĩa đó. Có thể kiểm tra `res.raw_glosses` và `res.fallback_events` khi debug.
3. **Miền ngôn ngữ đầu vào:**  
   Mô hình tối ưu cho **tiếng Việt chuẩn** (có dấu đầy đủ, câu giao tiếp/học đường/đời sống/tin tức cơ bản). Câu không dấu, viết tắt dày đặc, tiếng lóng hoặc tên riêng nước ngoài chưa có trong 6.841 ký hiệu có thể bị bỏ qua hoặc dịch xấp xỉ.
4. **Ngữ pháp VSL trên câu ghép dài:**  
   Các quy tắc trật tự VSL (từ hỏi WH cuối câu, phủ định sau vị ngữ, hậu giới từ không gian) hoạt động ổn định trên câu đơn; trên câu ghép dài nhiều mệnh đề vẫn có xác suất nhỏ giữ trật tự SVO giống tiếng Việt nói.
