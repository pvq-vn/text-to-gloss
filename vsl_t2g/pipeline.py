"""
End-to-End VSL Text-to-Gloss Inference Pipeline (`VSLTranslator`).

Reproduces 100% of the evaluated benchmark pipeline (`u2b_fb` / `u1b_fb`):
  Vietnamese text
    -> RAG Top-25 (`VSLRetriever`)
    -> Qwen3-4B QLoRA 4-bit NF4 + LoRA adapter (`[SRC:VSL]`, `enable_thinking=False`, greedy)
    -> Deterministic gloss parsing (`clean_generated_gloss`)
    -> 4-Tier Precision-First OOV Fallback (`VSLOOVFallback`)
    -> Canonical `bank_id` mapping (`canonical_labels.csv`)
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .config import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_BASE_MODEL,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_PROMPT_LENGTH,
    DEFAULT_MODEL_VARIANT,
    DEFAULT_SOURCE_TAG,
    DEFAULT_TOP_K,
    ENV_BASE_MODEL,
    SUPPORTED_VARIANTS,
    SYSTEM_PROMPT_RAG,
    resolve_adapter_path,
)
from .oov_fallback import VSLOOVFallback
from .retriever import VSLRetriever, norm_ortho

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
SPECIAL_CUT_RE = re.compile(r"<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>")


def nfc_clean(text: Any) -> str:
    """Normalize Unicode NFC and collapse whitespace."""
    s = unicodedata.normalize("NFC", str(text or ""))
    s = s.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def clean_generated_gloss(raw_text: str) -> List[str]:
    """
    Deterministically post-process raw Qwen3-4B output into a clean list of gloss labels:
      - Strip any accidental `<think>...</think>` (or unclosed `<think>...`)
      - Cut at `<|im_end|>` / `<|endoftext|>` / `<|im_start|>`
      - Take the first non-empty line, strip optional `Gloss:`/`VSL:` prefix or outer quotes
      - Split by `|` and normalize NFC + whitespace
    Exact parity with `src/06_evaluate.py`.
    """
    s = str(raw_text or "")
    s = THINK_BLOCK_RE.sub("", s)
    if "<think>" in s.lower():
        idx = s.lower().find("<think>")
        s = s[:idx]
    s = SPECIAL_CUT_RE.split(s, maxsplit=1)[0]

    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    first_line = lines[0] if lines else ""
    first_line = re.sub(r"^(gloss|vsl)\s*:\s*", "", first_line, flags=re.IGNORECASE).strip()
    if len(first_line) >= 2 and first_line[0] == first_line[-1] and first_line[0] in ("'", '"', "`"):
        first_line = first_line[1:-1].strip()

    glosses: List[str] = []
    for part in first_line.split("|"):
        tok = nfc_clean(part)
        if tok:
            glosses.append(tok)
    return glosses


def format_vsl_messages(
    input_text: str,
    rag_candidates: Sequence[str],
    source_tag: str = DEFAULT_SOURCE_TAG,
) -> List[Dict[str, str]]:
    """
    Build exact chat messages matching `src/04_train_sft.py` and `src/06_evaluate.py`.
    """
    inp = str(input_text or "").strip()
    cands_str = "; ".join(str(c).strip() for c in rag_candidates if str(c).strip())
    user_txt = f"{source_tag}\nCâu tiếng Việt: {inp}\nỨng viên từ điển: {cands_str}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT_RAG},
        {"role": "user", "content": user_txt},
    ]


def build_prompt_string(tokenizer: Any, prompt_msgs: List[Dict[str, str]]) -> str:
    """
    Render Qwen3 chat prompt with thinking strictly disabled (`enable_thinking=False`).
    Exact parity with `src/04_train_sft.py`.
    """
    try:
        return tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def _format_fallback_chat_prompt(prompt_msgs: List[Dict[str, str]]) -> str:
    """Lightweight deterministic chat template string used only in mock CPU testing mode."""
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in prompt_msgs]
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "\n".join(parts)


@dataclass
class TranslationResult:
    """Structured translation output ready for downstream VSL avatar/video rendering."""

    input_text: str
    glosses: List[str]
    gloss_str: str
    bank_ids: List[str]
    in_vocab_all: bool
    raw_glosses: List[str]
    fallback_events: List[Dict[str, Any]]
    rag_candidates: List[str]
    latency_ms: Dict[str, float]
    model_variant: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


class VSLTranslator:
    """
    Plug-and-play Vietnamese Text-to-VSL Gloss Translator.

    Loads the 4-bit NF4 `Qwen/Qwen3-4B` base model and LoRA adapter (`u2b` or `u1b`) ONCE,
    then serves fast single-sentence (`translate`) and batched (`translate_batch`) inference.
    Supports hot-swapping between `u2b` and `u1b` via `switch_variant(...)` without reloading
    the 4-bit base model.
    """

    def __init__(
        self,
        model_variant: str = DEFAULT_MODEL_VARIANT,
        base_model: str = DEFAULT_BASE_MODEL,
        adapter_path: Optional[Union[str, Path]] = None,
        device: str = "cuda:0",
        load_in_4bit: bool = True,
        use_oov_fallback: bool = True,
        local_files_only: bool = False,
        *,
        top_k: int = DEFAULT_TOP_K,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        max_prompt_length: int = DEFAULT_MAX_PROMPT_LENGTH,
        source_tag: str = DEFAULT_SOURCE_TAG,
        cache_dir: Optional[Union[str, Path]] = None,
        assets_dir: Optional[Union[str, Path]] = None,
        _mock_generator: Optional[Callable[[List[str]], List[str]]] = None,
        _mock_tokenizer: Optional[Any] = None,
    ):
        if adapter_path is None and model_variant not in SUPPORTED_VARIANTS:
            raise ValueError(
                f"Unsupported model_variant='{model_variant}'. Expected one of {SUPPORTED_VARIANTS} "
                "or provide an explicit `adapter_path`."
            )

        self.model_variant = model_variant
        env_base = os.environ.get(ENV_BASE_MODEL, "").strip()
        self.base_model_id = (
            env_base if (base_model == DEFAULT_BASE_MODEL and env_base) else str(base_model)
        )
        self.device = str(device)
        self.load_in_4bit = bool(load_in_4bit)
        self.use_oov_fallback = bool(use_oov_fallback)
        self.local_files_only = bool(local_files_only)
        self.top_k = int(top_k)
        self.max_new_tokens = int(max_new_tokens)
        self.max_prompt_length = int(max_prompt_length)
        self.source_tag = str(source_tag)
        self.cache_dir = str(Path(cache_dir).expanduser()) if cache_dir is not None else None

        assets_path = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        self.assets_dir = assets_path

        # 1. Initialize CPU dictionary retriever + 4-tier OOV fallback (shares the same index)
        self.retriever = VSLRetriever(
            canonical_csv=assets_path / "canonical_labels.csv",
            alias_csv=assets_path / "alias_map.csv",
            default_variant_csv=assets_path / "default_variant.csv",
        )
        self.oov_fallback = VSLOOVFallback(
            canonical_csv=assets_path / "canonical_labels.csv",
            alias_csv=assets_path / "alias_map.csv",
            default_variant_csv=assets_path / "default_variant.csv",
            pmi_table_path=assets_path / "train_pmi_table.json",
            retriever=self.retriever,
        )

        # 2. Initialize LLM (or attach CPU mock generator for unit tests)
        self._mock_generator = _mock_generator
        self._tokenizer: Any = _mock_tokenizer
        self._base_model: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._eos_ids: List[int] = []
        self._loaded_adapters: Dict[str, Path] = {}
        self.adapter_path: Optional[Path] = (
            Path(adapter_path).expanduser()
            if adapter_path is not None
            else resolve_adapter_path(model_variant, adapter_path=None, allow_direct_env_dir=True)
        )

        if self._mock_generator is None:
            self._load_model_and_adapter()
        else:
            self._loaded_adapters[self.model_variant] = self.adapter_path

    def _resolve_device_map(self) -> Any:
        dev = self.device.strip().lower()
        if dev == "auto":
            return "auto"
        if dev == "cuda":
            return {"": 0}
        if dev.startswith("cuda:"):
            idx_str = dev.split(":", 1)[1]
            if not idx_str.isdigit():
                raise ValueError(f"Invalid CUDA device '{self.device}'. Expected e.g. 'cuda:0'.")
            return {"": int(idx_str)}
        if dev == "cpu":
            if self.load_in_4bit:
                raise ValueError(
                    "4-bit NF4 quantization (bitsandbytes) requires a CUDA GPU. "
                    "Pass `load_in_4bit=False` to run on CPU, or set `device='cuda:0'`."
                )
            return {"": "cpu"}
        return {"": self.device}

    def _load_model_and_adapter(self) -> None:
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_TORCH", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        if self.adapter_path is None or not (self.adapter_path / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"LoRA adapter for variant '{self.model_variant}' not found at '{self.adapter_path}'. "
                f"Expected 'adapter_config.json' inside the directory. "
                f"Place the adapter in `weights/{self.model_variant}/`, pass `adapter_path=...`, "
                f"or set environment variable `VSL_T2G_ADAPTER_DIR`."
            )

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._torch = torch
        tok_kwargs: Dict[str, Any] = {"local_files_only": self.local_files_only}
        if self.cache_dir:
            tok_kwargs["cache_dir"] = self.cache_dir

        tokenizer = AutoTokenizer.from_pretrained(self.base_model_id, **tok_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        self._tokenizer = tokenizer

        eos_ids: List[int] = []
        if tokenizer.eos_token_id is not None:
            eos_ids.append(int(tokenizer.eos_token_id))
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
            eos_ids.append(im_end_id)
        self._eos_ids = eos_ids

        device_map = self._resolve_device_map()
        model_kwargs: Dict[str, Any] = {
            "device_map": device_map,
            "local_files_only": self.local_files_only,
        }
        if self.cache_dir:
            model_kwargs["cache_dir"] = self.cache_dir

        if self.load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = bnb_cfg
            model_kwargs["torch_dtype"] = torch.bfloat16
        else:
            model_kwargs["torch_dtype"] = (
                torch.bfloat16 if self.device.strip().lower().startswith("cuda") else torch.float32
            )

        base_model = AutoModelForCausalLM.from_pretrained(self.base_model_id, **model_kwargs)
        base_model.eval()
        self._base_model = base_model

        peft_model = PeftModel.from_pretrained(
            base_model,
            str(self.adapter_path),
            adapter_name=self.model_variant,
            is_trainable=False,
        )
        peft_model.set_adapter(self.model_variant)
        peft_model.eval()
        self._model = peft_model
        self._loaded_adapters[self.model_variant] = self.adapter_path

    @property
    def loaded_variants(self) -> List[str]:
        """List of LoRA adapter variants currently loaded in memory."""
        return list(self._loaded_adapters.keys())

    def switch_variant(
        self,
        model_variant: str,
        adapter_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Switch active LoRA adapter between `'u2b'` and `'u1b'` without reloading the 4-bit base model.
        Loaded adapters stay cached in PEFT (~130 MB VRAM each) so subsequent switches are instant.
        """
        if adapter_path is None and model_variant not in SUPPORTED_VARIANTS:
            raise ValueError(
                f"Unsupported model_variant='{model_variant}'. Expected one of {SUPPORTED_VARIANTS} "
                "or provide an explicit `adapter_path`."
            )

        if model_variant == self.model_variant and adapter_path is None:
            return

        target_path = resolve_adapter_path(
            model_variant,
            adapter_path=adapter_path,
            allow_direct_env_dir=False,
        )

        if self._mock_generator is not None:
            self.model_variant = model_variant
            self.adapter_path = target_path
            self._loaded_adapters[model_variant] = target_path
            return

        if not (target_path / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"LoRA adapter for variant '{model_variant}' not found at '{target_path}'. "
                f"Place the adapter in `weights/{model_variant}/` or pass `adapter_path=...`."
            )

        cached_path = self._loaded_adapters.get(model_variant)
        if cached_path is None or cached_path.resolve() != target_path.resolve():
            if model_variant in self._loaded_adapters and hasattr(self._model, "delete_adapter"):
                self._model.delete_adapter(model_variant)
            self._model.load_adapter(str(target_path), adapter_name=model_variant, is_trainable=False)
            self._loaded_adapters[model_variant] = target_path

        self._model.set_adapter(model_variant)
        self._model.eval()
        self.model_variant = model_variant
        self.adapter_path = target_path

    def _render_prompt(self, text: str, rag_candidates: Sequence[str]) -> str:
        msgs = format_vsl_messages(text, rag_candidates, source_tag=self.source_tag)
        if self._tokenizer is not None:
            return build_prompt_string(self._tokenizer, msgs)
        return _format_fallback_chat_prompt(msgs)

    def _input_device(self) -> Any:
        if self.device.strip().lower() == "auto":
            return self._model.device
        return self.device

    def _generate_raw_batch(self, prompts: List[str]) -> Tuple[List[str], float]:
        """Run deterministic greedy decoding for a batch of prompts. Returns `(raw_outputs, elapsed_ms)`."""
        if not prompts:
            return [], 0.0

        if self._mock_generator is not None:
            t0 = time.perf_counter()
            raw_outs = list(self._mock_generator(prompts))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if len(raw_outs) != len(prompts):
                raise RuntimeError(
                    f"Mock generator returned {len(raw_outs)} outputs for {len(prompts)} prompts."
                )
            return raw_outs, dt_ms

        torch = self._torch
        target_dev = self._input_device()
        use_cuda_sync = torch.cuda.is_available() and str(target_dev).startswith("cuda")

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "eos_token_id": self._eos_ids,
            "pad_token_id": self._tokenizer.pad_token_id,
            "use_cache": True,
        }

        with torch.inference_mode():
            enc = self._tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_prompt_length,
            ).to(target_dev)
            input_len = enc["input_ids"].shape[1]

            if use_cuda_sync:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_ids = self._model.generate(**enc, **gen_kwargs)
            if use_cuda_sync:
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            gen_only = out_ids[:, input_len:]
            decoded = self._tokenizer.batch_decode(gen_only, skip_special_tokens=False)

        return decoded, dt_ms

    def _postprocess_one(
        self,
        input_text: str,
        rag_candidates: List[str],
        raw_output: str,
        rag_ms: float,
        llm_ms: float,
    ) -> TranslationResult:
        t_fb0 = time.perf_counter()
        raw_glosses = clean_generated_gloss(raw_output)

        if self.use_oov_fallback:
            final_glosses, fallback_events = self.oov_fallback.process_sequence(
                sentence=input_text,
                pred_gloss=raw_glosses,
                candidates_top25=rag_candidates,
            )
        else:
            final_glosses = list(raw_glosses)
            fallback_events = []

        bank_ids: List[str] = []
        all_in_vocab = len(final_glosses) > 0
        for g in final_glosses:
            bid = self.retriever.label_to_bank_id(g)
            if bid is None:
                all_in_vocab = False
                bank_ids.append("")
            else:
                bank_ids.append(bid)

        fallback_ms = (time.perf_counter() - t_fb0) * 1000.0
        total_ms = rag_ms + llm_ms + fallback_ms

        return TranslationResult(
            input_text=input_text,
            glosses=final_glosses,
            gloss_str=" | ".join(final_glosses),
            bank_ids=bank_ids,
            in_vocab_all=all_in_vocab,
            raw_glosses=raw_glosses,
            fallback_events=fallback_events,
            rag_candidates=rag_candidates,
            latency_ms={
                "total_ms": round(total_ms, 2),
                "rag_ms": round(rag_ms, 2),
                "llm_ms": round(llm_ms, 2),
                "fallback_ms": round(fallback_ms, 2),
            },
            model_variant=self.model_variant,
        )

    def _empty_result(self, input_text: str) -> TranslationResult:
        return TranslationResult(
            input_text=input_text,
            glosses=[],
            gloss_str="",
            bank_ids=[],
            in_vocab_all=False,
            raw_glosses=[],
            fallback_events=[],
            rag_candidates=[],
            latency_ms={"total_ms": 0.0, "rag_ms": 0.0, "llm_ms": 0.0, "fallback_ms": 0.0},
            model_variant=self.model_variant,
        )

    def translate(self, text: str) -> TranslationResult:
        """Translate a single Vietnamese sentence into canonical VSL glosses + bank_ids."""
        clean_in = nfc_clean(text)
        if not clean_in:
            return self._empty_result(str(text or ""))

        t_rag0 = time.perf_counter()
        rag_candidates = self.retriever.retrieve_labels(clean_in, top_k=self.top_k, extra_hint=None)
        prompt = self._render_prompt(clean_in, rag_candidates)
        rag_ms = (time.perf_counter() - t_rag0) * 1000.0

        raw_outs, llm_ms = self._generate_raw_batch([prompt])
        return self._postprocess_one(
            input_text=clean_in,
            rag_candidates=rag_candidates,
            raw_output=raw_outs[0],
            rag_ms=rag_ms,
            llm_ms=llm_ms,
        )

    def translate_batch(self, texts: Sequence[str], batch_size: int = 8) -> List[TranslationResult]:
        """Translate a batch of Vietnamese sentences efficiently while preserving exact input order."""
        bs = max(1, int(batch_size))
        n = len(texts)
        results: List[Optional[TranslationResult]] = [None] * n

        active_indices: List[int] = []
        active_texts: List[str] = []
        active_cands: List[List[str]] = []
        active_prompts: List[str] = []
        active_rag_ms: List[float] = []

        for idx, raw_text in enumerate(texts):
            clean_in = nfc_clean(raw_text)
            if not clean_in:
                results[idx] = self._empty_result(str(raw_text or ""))
                continue
            t_rag0 = time.perf_counter()
            cands = self.retriever.retrieve_labels(clean_in, top_k=self.top_k, extra_hint=None)
            prompt = self._render_prompt(clean_in, cands)
            rag_ms = (time.perf_counter() - t_rag0) * 1000.0

            active_indices.append(idx)
            active_texts.append(clean_in)
            active_cands.append(cands)
            active_prompts.append(prompt)
            active_rag_ms.append(rag_ms)

        for start in range(0, len(active_indices), bs):
            end = min(start + bs, len(active_indices))
            chunk_prompts = active_prompts[start:end]
            raw_outs, batch_llm_ms = self._generate_raw_batch(chunk_prompts)
            per_item_llm_ms = batch_llm_ms / max(1, len(chunk_prompts))

            for offset, raw_out in enumerate(raw_outs):
                k = start + offset
                orig_idx = active_indices[k]
                results[orig_idx] = self._postprocess_one(
                    input_text=active_texts[k],
                    rag_candidates=active_cands[k],
                    raw_output=raw_out,
                    rag_ms=active_rag_ms[k],
                    llm_ms=per_item_llm_ms,
                )

        return [r for r in results if r is not None]
