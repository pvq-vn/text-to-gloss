# Trọng số LoRA Adapter (`weights/`)

Thư mục này dùng để đặt các LoRA adapter (`u2b` và `u1b`) của mô hình `Qwen/Qwen3-4B` khi chạy suy luận.  
Toàn bộ file trọng số (`*.safetensors`, `*.bin`, `weights/*`) đều được loại trừ trong `.gitignore` (trừ file `README.md` này) để giữ repository Git gọn nhẹ.

## 1. Cấu trúc thư mục kỳ vọng

```text
weights/
├── README.md
├── u2b/                           # Mặc định (Offline BT+DPO, ~126 MB)
│   ├── adapter_config.json
│   └── adapter_model.safetensors
└── u1b/                           # Tùy chọn (2-Stage SFT, ~126 MB)
    ├── adapter_config.json
    └── adapter_model.safetensors
```

*(Có thể copy kèm các file tokenizer nếu muốn, nhưng tối thiểu chỉ cần `adapter_config.json` và `adapter_model.safetensors` vì tokenizer được nạp từ `base_model`.)*

## 2. Ba cách cấp đường dẫn adapter cho `VSLTranslator`

1. **Cách mặc định (đặt vào `weights/`):**  
   Tải gói trọng số từ **GitHub Releases** (hoặc copy từ server AIoT Lab) và giải nén vào `weights/u2b/` và `weights/u1b/`. Sau đó khởi tạo bình thường:
   ```python
   from vsl_t2g import VSLTranslator
   translator = VSLTranslator(model_variant="u2b")
   ```

2. **Dùng biến môi trường `VSL_T2G_ADAPTER_DIR` (tiện cho server AIoT Lab, không cần copy lại file):**
   ```bash
   # Trỏ tới thư mục cha chứa u2b/ và u1b/ (hoặc thư mục checkpoints/ gốc chứa u2b_dpo/ và u1b_vsl_stage2/)
   export VSL_T2G_ADAPTER_DIR=/mnt/disk1/aiotlab/quyetpv/vsl_t2g/checkpoints
   ```
   Module tự nhận cả hai quy ước đặt tên thư mục con:
   - `u2b` hoặc `u2b_dpo`
   - `u1b` hoặc `u1b_vsl_stage2`

3. **Truyền tường minh `adapter_path` trong code:**
   ```python
   translator = VSLTranslator(
       model_variant="u2b",
       base_model="/path/to/local/Qwen3-4B",
       adapter_path="/mnt/disk1/aiotlab/quyetpv/vsl_t2g/checkpoints/u2b_dpo",
       local_files_only=True,
   )
   ```

## 3. Chạy 100% Offline (không tải HuggingFace)

Nếu server đã cache sẵn `Qwen/Qwen3-4B`, đặt `HF_HOME` trỏ tới cache sẵn có hoặc truyền đường dẫn thư mục cục bộ của `Qwen3-4B` vào `base_model` kèm `local_files_only=True`:

```bash
export HF_HOME=/mnt/disk1/aiotlab/quyetpv/vsl_t2g/.hf_cache
export VSL_T2G_ADAPTER_DIR=/mnt/disk1/aiotlab/quyetpv/vsl_t2g/checkpoints
```
