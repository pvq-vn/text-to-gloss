"""Default configuration, paths, and exact prompt templates for VSL Text-to-Gloss."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
DEFAULT_ASSETS_DIR = REPO_ROOT / "assets"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "weights"

DEFAULT_MODEL_VARIANT = "u2b"
SUPPORTED_VARIANTS: Tuple[str, ...] = ("u2b", "u1b")

ENV_ADAPTER_DIR = "VSL_T2G_ADAPTER_DIR"
ENV_BASE_MODEL = "VSL_T2G_BASE_MODEL"

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B"
DEFAULT_TOP_K = 25
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_MAX_PROMPT_LENGTH = 512
DEFAULT_SOURCE_TAG = "[SRC:VSL]"

# Exact system prompt used during QLoRA SFT (u1b) and Offline BT+DPO (u2b) training & evaluation.
SYSTEM_PROMPT_RAG = (
    "Bạn là hệ thống dịch câu tiếng Việt sang chuỗi ký hiệu (gloss) Ngôn ngữ Ký hiệu Việt Nam (VSL) "
    "theo kho 6.841 ký hiệu chuẩn. Ưu tiên chọn nhãn chuẩn từ danh sách ứng viên từ điển cho sẵn, "
    'giữ nguyên ngoặc phân biệt nghĩa (nếu có). Chỉ xuất chuỗi gloss phân cách bằng " | ", không giải thích.'
)

# Fallback directory names when pointing VSL_T2G_ADAPTER_DIR to either weights/ or lab checkpoints/
VARIANT_SUBDIR_ALIASES: Dict[str, Tuple[str, ...]] = {
    "u2b": ("u2b", "u2b_dpo"),
    "u1b": ("u1b", "u1b_vsl_stage2"),
}


def resolve_adapter_path(
    model_variant: str = DEFAULT_MODEL_VARIANT,
    adapter_path: Optional[Union[str, Path]] = None,
    allow_direct_env_dir: bool = True,
) -> Path:
    """
    Resolve the LoRA adapter directory in priority order:
      1. Explicit `adapter_path` argument.
      2. Environment variable `VSL_T2G_ADAPTER_DIR`:
         - If it directly contains `adapter_config.json` and `allow_direct_env_dir=True`, use it directly.
         - If it is a parent directory containing `<variant>/` (or lab alias `u2b_dpo`/`u1b_vsl_stage2`),
           select the matching subdirectory.
         - When switching variants and `VSL_T2G_ADAPTER_DIR` pointed to a single adapter dir,
           check sibling directories under `env_dir.parent`.
      3. Local repository default `weights/{model_variant}`.
    """
    if adapter_path is not None:
        return Path(adapter_path).expanduser()

    aliases = VARIANT_SUBDIR_ALIASES.get(model_variant, (model_variant,))
    env_dir = os.environ.get(ENV_ADAPTER_DIR, "").strip()
    if env_dir:
        env_path = Path(env_dir).expanduser()
        is_single_adapter = (env_path / "adapter_config.json").exists()
        if is_single_adapter:
            if allow_direct_env_dir:
                return env_path
            for sub in aliases:
                sib = env_path.parent / sub
                if (sib / "adapter_config.json").exists():
                    return sib
        else:
            for sub in aliases:
                cand = env_path / sub
                if (cand / "adapter_config.json").exists():
                    return cand
            for sub in aliases:
                cand = env_path / sub
                if cand.exists():
                    return cand
            return env_path / model_variant

    for sub in aliases:
        cand = DEFAULT_WEIGHTS_DIR / sub
        if (cand / "adapter_config.json").exists():
            return cand
    return DEFAULT_WEIGHTS_DIR / model_variant


@dataclass
class VSLConfig:
    """Runtime configuration for VSLTranslator."""

    model_variant: str = DEFAULT_MODEL_VARIANT
    base_model: str = DEFAULT_BASE_MODEL
    adapter_path: Optional[Union[str, Path]] = None
    device: str = "cuda:0"
    load_in_4bit: bool = True
    use_oov_fallback: bool = True
    local_files_only: bool = False
    top_k: int = DEFAULT_TOP_K
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    max_prompt_length: int = DEFAULT_MAX_PROMPT_LENGTH
    source_tag: str = DEFAULT_SOURCE_TAG
    assets_dir: Path = DEFAULT_ASSETS_DIR
    cache_dir: Optional[Union[str, Path]] = None

    @property
    def canonical_csv(self) -> Path:
        return Path(self.assets_dir) / "canonical_labels.csv"

    @property
    def alias_csv(self) -> Path:
        return Path(self.assets_dir) / "alias_map.csv"

    @property
    def default_variant_csv(self) -> Path:
        return Path(self.assets_dir) / "default_variant.csv"

    @property
    def pmi_table_json(self) -> Path:
        return Path(self.assets_dir) / "train_pmi_table.json"
