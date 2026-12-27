#!/usr/bin/env python3
"""
Interactive & single-sentence CLI for VSL Text-to-Gloss inference.

Examples:
  # Dịch 1 câu đơn (mặc định dùng u2b + OOV Fallback)
  python scripts/demo_cli.py "Nhà của bạn có xe đạp không?"

  # Xuất đầy đủ JSON (gồm glosses, bank_ids, fallback_events, latency_ms)
  python scripts/demo_cli.py "Cha bạn là công nhân à?" --json

  # Chế độ tương tác từng dòng trên terminal
  python scripts/demo_cli.py --interactive

  # Chạy 100% offline trên server AIoT Lab
  VSL_T2G_ADAPTER_DIR=/mnt/disk1/aiotlab/quyetpv/vsl_t2g/checkpoints \
  python scripts/demo_cli.py --interactive --local-files-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from vsl_t2g import DEFAULT_BASE_MODEL, DEFAULT_MODEL_VARIANT, TranslationResult, VSLTranslator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CLI dịch tiếng Việt sang chuỗi ký hiệu (gloss) VSL + bank_id."
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Câu tiếng Việt cần dịch. Nếu bỏ trống sẽ vào chế độ tương tác (--interactive).",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Chế độ tương tác từng dòng trên terminal.",
    )
    parser.add_argument(
        "--variant",
        choices=["u2b", "u1b"],
        default=DEFAULT_MODEL_VARIANT,
        help="Chọn adapter LoRA: u2b (mặc định, Offline BT+DPO) hoặc u1b (2-Stage SFT).",
    )
    parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help="HuggingFace ID hoặc đường dẫn local của Qwen3-4B (mặc định: Qwen/Qwen3-4B).",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Đường dẫn thư mục LoRA adapter (mặc định dùng weights/{variant} hoặc VSL_T2G_ADAPTER_DIR).",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Thiết bị chạy mô hình (mặc định: cuda:0).",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Tắt lượng tử hóa 4-bit NF4 (dùng bf16 trên GPU hoặc fp32 trên CPU).",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Tắt lớp OOV Fallback 4 tầng (trả trực tiếp đầu ra thô của Qwen3-4B).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Chỉ nạp model/tokenizer từ cache local (100%% offline, không gọi HuggingFace Hub).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="In kết quả dưới dạng JSON đầy đủ.",
    )
    parser.add_argument(
        "--show-rag",
        action="store_true",
        help="Hiển thị thêm danh sách Top-25 ứng viên RAG đã đưa vào prompt.",
    )
    return parser.parse_args()


def print_result(res: TranslationResult, as_json: bool = False, show_rag: bool = False) -> None:
    if as_json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return

    lat = res.latency_ms
    print(f"\n[Input]    {res.input_text}")
    print(f"[Model]    {res.model_variant} | in_vocab_all={res.in_vocab_all}")
    print(f"[Gloss]    {res.gloss_str or '<EMPTY>'}")
    print(f"[Bank IDs] {', '.join(res.bank_ids) if res.bank_ids else '<EMPTY>'}")
    if res.raw_glosses != res.glosses:
        print(f"[Raw LLM]  {' | '.join(res.raw_glosses)}")
    if res.fallback_events:
        ev_strs = [
            f"{e['oov_tok']} -> {' | '.join(e['mapped_labels']) if e['mapped_labels'] else '<DROP>'} ({e['tier']})"
            for e in res.fallback_events
        ]
        print(f"[Fallback] {'; '.join(ev_strs)}")
    if show_rag:
        print(f"[RAG-25]   {'; '.join(res.rag_candidates)}")
    print(
        f"[Latency]  total={lat['total_ms']:.2f} ms "
        f"(rag={lat['rag_ms']:.2f} ms, llm={lat['llm_ms']:.2f} ms, fallback={lat['fallback_ms']:.2f} ms)"
    )


def run_interactive(translator: VSLTranslator, as_json: bool, show_rag: bool) -> None:
    print("\n=== VSL Text-to-Gloss Interactive CLI ===")
    print(f"Adapter đang nạp: {translator.model_variant} ({translator.adapter_path})")
    print("Lệnh nhanh: /switch u1b | /switch u2b | /json | /rag | /quit\n")

    json_mode = as_json
    rag_mode = show_rag
    while True:
        try:
            line = input("VI> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not line:
            continue
        low = line.lower()
        if low in ("/quit", "/exit", "quit", "exit"):
            break
        if low == "/json":
            json_mode = not json_mode
            print(f"JSON output mode = {json_mode}")
            continue
        if low == "/rag":
            rag_mode = not rag_mode
            print(f"Show RAG-25 mode = {rag_mode}")
            continue
        if low.startswith("/switch"):
            parts = line.split()
            if len(parts) < 2 or parts[1] not in ("u1b", "u2b"):
                print("Cú pháp: /switch u1b  hoặc  /switch u2b")
                continue
            target_variant = parts[1]
            try:
                translator.switch_variant(target_variant)
                print(f"Đã chuyển nhanh sang adapter '{translator.model_variant}' ({translator.adapter_path}).")
            except Exception as exc:
                print(f"[Lỗi chuyển adapter] {exc}")
            continue

        res = translator.translate(line)
        print_result(res, as_json=json_mode, show_rag=rag_mode)


def main() -> None:
    args = parse_args()
    translator = VSLTranslator(
        model_variant=args.variant,
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        device=args.device,
        load_in_4bit=not args.no_4bit,
        use_oov_fallback=not args.no_fallback,
        local_files_only=args.local_files_only,
    )

    if args.text and not args.interactive:
        res = translator.translate(args.text)
        print_result(res, as_json=args.json, show_rag=args.show_rag)
    else:
        if args.text:
            res = translator.translate(args.text)
            print_result(res, as_json=args.json, show_rag=args.show_rag)
        run_interactive(translator, as_json=args.json, show_rag=args.show_rag)


if __name__ == "__main__":
    main()
