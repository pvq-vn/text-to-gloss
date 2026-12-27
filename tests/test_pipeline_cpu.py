#!/usr/bin/env python3
"""
Self-contained CPU unit & integration tests for `vsl_t2g`.

Runs 100% on CPU with ZERO GPU, ZERO internet, ZERO external repo dependency.
Mocks only the Qwen3-4B raw text generation step to test the full pipeline end-to-end:
  Vietnamese text -> RAG Top-25 -> Prompt format (enable_thinking=False) -> Mock LLM
  -> Gloss parser -> 4-Tier OOV Fallback + Global Trap Filter -> canonical bank_id mapping.

Run:
  python -m unittest tests/test_pipeline_cpu.py -v
  # or:
  pytest tests/test_pipeline_cpu.py -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vsl_t2g import (
    SYSTEM_PROMPT_RAG,
    TranslationResult,
    VSLOOVFallback,
    VSLRetriever,
    VSLTranslator,
)
from vsl_t2g.config import DEFAULT_ASSETS_DIR, ENV_ADAPTER_DIR, resolve_adapter_path
from vsl_t2g.oov_fallback import check_extended_h11_traps, check_rag_homonym_traps
from vsl_t2g.pipeline import build_prompt_string, clean_generated_gloss, format_vsl_messages


class _FakeTokenizer:
    """Minimal tokenizer stub to assert exact `apply_chat_template(..., enable_thinking=False)` call."""

    def __init__(self) -> None:
        self.calls: List[Dict] = []

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
            }
        )
        return (
            f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
            f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )


class TestAssetsAndConfig(unittest.TestCase):
    def test_bundled_assets_exist_and_counts(self) -> None:
        ret = VSLRetriever()
        self.assertEqual(len(ret.bank_ids), 6841)
        self.assertEqual(len(ret.labels), 6841)
        self.assertEqual(len(ret._alias_rows), 758)
        self.assertEqual(len(ret._default_rows), 9)

        pmi_path = DEFAULT_ASSETS_DIR / "train_pmi_table.json"
        self.assertTrue(pmi_path.exists(), "Missing assets/train_pmi_table.json")
        pmi_data = json.loads(pmi_path.read_text(encoding="utf-8"))
        pmi_map = pmi_data["pmi_map"]
        self.assertEqual(pmi_map["làm sạch"][0][0], "sạch")
        self.assertEqual(pmi_map["công nhân"][0][0], "lao động")
        self.assertEqual(pmi_map["bất ngờ"][0][0], "ngạc nhiên")

    def test_resolve_adapter_path_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            u2b_dir = root / "u2b_dpo"
            u1b_dir = root / "u1b_vsl_stage2"
            u2b_dir.mkdir()
            u1b_dir.mkdir()
            (u2b_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (u1b_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

            old_env = os.environ.get(ENV_ADAPTER_DIR)
            try:
                # 1. Explicit adapter_path wins
                explicit = root / "custom_adapter"
                self.assertEqual(resolve_adapter_path("u2b", adapter_path=explicit), explicit)

                # 2. Parent directory via VSL_T2G_ADAPTER_DIR auto-resolves lab aliases
                os.environ[ENV_ADAPTER_DIR] = str(root)
                self.assertEqual(resolve_adapter_path("u2b"), u2b_dir)
                self.assertEqual(resolve_adapter_path("u1b"), u1b_dir)

                # 3. Direct adapter dir via VSL_T2G_ADAPTER_DIR resolves direct on init & sibling on switch
                os.environ[ENV_ADAPTER_DIR] = str(u2b_dir)
                self.assertEqual(resolve_adapter_path("u2b", allow_direct_env_dir=True), u2b_dir)
                self.assertEqual(resolve_adapter_path("u1b", allow_direct_env_dir=False), u1b_dir)
            finally:
                if old_env is None:
                    os.environ.pop(ENV_ADAPTER_DIR, None)
                else:
                    os.environ[ENV_ADAPTER_DIR] = old_env


class TestRetrieverRAG25(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = VSLRetriever()

    def test_yes_no_structural_cues_and_top25_budget(self) -> None:
        cands = self.retriever.retrieve_labels("Nhà của bạn có xe đạp không?", top_k=25)
        self.assertEqual(len(cands), 25)
        self.assertIn("nhà cửa", cands)
        self.assertIn("xe đạp", cands)
        self.assertIn("có … không?", cands)
        for lbl in cands:
            self.assertIsNotNone(self.retriever.label_to_bank_id(lbl))

    def test_context_gated_false_friend_blocking(self) -> None:
        cands_money = self.retriever.retrieve_labels("Anh ấy thanh toán 20 đô la.", top_k=25)
        self.assertNotIn("anh (nước anh)", cands_money)
        self.assertNotIn("la", cands_money)
        self.assertNotIn("toán", cands_money)
        self.assertIn("anh trai", cands_money)

        cands_concessive = self.retriever.retrieve_labels("Mặc dù trời mưa nhưng vui lòng đi sớm.", top_k=25)
        self.assertNotIn("mặc", cands_concessive)
        self.assertNotIn("dù", cands_concessive)
        self.assertNotIn("vui", cands_concessive)

    def test_numeric_decomposition_cues(self) -> None:
        cands_19 = self.retriever.retrieve_labels("Tôi 19 tuổi.", top_k=25)
        self.assertIn("10", cands_19)
        self.assertIn("9", cands_19)
        self.assertIn("tuổi", cands_19)


class TestPromptAndParser(unittest.TestCase):
    def test_prompt_format_and_disable_thinking(self) -> None:
        msgs = format_vsl_messages("Bạn khỏe không?", ["bạn", "khỏe", "có … không?"])
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], SYSTEM_PROMPT_RAG)
        self.assertEqual(msgs[1]["role"], "user")
        self.assertEqual(
            msgs[1]["content"],
            "[SRC:VSL]\nCâu tiếng Việt: Bạn khỏe không?\nỨng viên từ điển: bạn; khỏe; có … không?",
        )

        fake_tok = _FakeTokenizer()
        rendered = build_prompt_string(fake_tok, msgs)
        self.assertEqual(len(fake_tok.calls), 1)
        self.assertFalse(fake_tok.calls[0]["enable_thinking"])
        self.assertTrue(fake_tok.calls[0]["add_generation_prompt"])
        self.assertFalse(fake_tok.calls[0]["tokenize"])
        self.assertIn("[SRC:VSL]", rendered)

    def test_clean_generated_gloss_strips_think_and_special_tokens(self) -> None:
        raw = "<think>suy nghĩ nội bộ</think>\nGloss: bạn | con vật | thích | cái gì?<|im_end|><|endoftext|>\nGiải thích thêm"
        self.assertEqual(clean_generated_gloss(raw), ["bạn", "con vật", "thích", "cái gì?"])

        raw_unclosed = "mình | tuổi | 10 | 9 <think>unclosed reasoning"
        self.assertEqual(clean_generated_gloss(raw_unclosed), ["mình", "tuổi", "10", "9"])


class TestOOVFallback4Tiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = VSLRetriever()
        cls.fallback = VSLOOVFallback(retriever=cls.retriever)

    def test_tier1_norm_lexicon_number_and_pmi(self) -> None:
        # T1b safe phrase & H04 number decomposition
        mapped_num, tier_num, _ = self.fallback.map_oov_token("30", "30 giây.")
        self.assertEqual(mapped_num, ["3", "0 (số không)"])
        self.assertEqual(tier_num, "T1b_number_decomp")

        mapped_vi_num, tier_vi_num, _ = self.fallback.map_oov_token("hai mươi lăm", "Đó là lúc 3:25.")
        self.assertEqual(mapped_vi_num, ["hai mươi", "5"])
        self.assertTrue(all(self.fallback.is_in_vocab(tok) for tok in mapped_vi_num))
        self.assertEqual(tier_vi_num, "T1b_number_decomp")

        # T1c train-only PMI exact mappings verified on Test-300
        for oov, sent, expected in [
            ("làm sạch", "Chúng tôi muốn làm sạch bản thân.", ["sạch"]),
            ("công nhân", "Cha bạn là công nhân à?", ["lao động"]),
            ("bất ngờ", "Anh ấy tặng một món quà bất ngờ.", ["ngạc nhiên"]),
        ]:
            mapped, tier, score = self.fallback.map_oov_token(oov, sent)
            self.assertEqual(mapped, expected)
            self.assertTrue(tier.startswith("T1c_train_pmi"), f"Expected T1c_train_pmi for {oov}, got {tier}")
            self.assertGreater(score, 0.7)

    def test_tier2_typo_and_component_split(self) -> None:
        # T2a unique diacritic-free typo
        mapped_typo, tier_typo, _ = self.fallback.map_oov_token("banh mi", "Tôi ăn bánh mì.")
        self.assertEqual(mapped_typo, ["bánh mì"])
        self.assertEqual(tier_typo, "T2a_near_exact_nodiac")

        # T2b transparent prefix + exact canonical head
        mapped_head, tier_head, _ = self.fallback.map_oov_token("đội mũ", "Trời nắng nên nhớ đội mũ.")
        self.assertEqual(mapped_head, ["mũ"])
        self.assertEqual(tier_head, "T2b_exact_prefix_head")

    def test_tier3_rag_wrapper_and_tier4_safe_drop(self) -> None:
        # Tier 3 (T2c): unused safe RAG wrapper
        mapped_rag, tier_rag, _ = self.fallback.map_oov_token(
            "hóa",
            "Tôi học môn Hóa.",
            candidates_top25=["mình", "học", "hóa học"],
            existing_gloss_norms={"mình", "học"},
        )
        self.assertEqual(mapped_rag, ["hóa học"])
        self.assertEqual(tier_rag, "T2c_rag_wrapper")

        # Tier 4: rare OOV tokens are safely dropped instead of hallucinating false friends
        for oov, sent in [
            ("sắc bén", "Lưỡi dao này cắt rất sắc bén."),
            ("gãy đổ", "Cơn giông bão khiến cây cối gãy đổ."),
            ("phàn nàn", "Bạn có phàn nàn gì không?"),
        ]:
            mapped_drop, tier_drop, _ = self.fallback.map_oov_token(oov, sent)
            self.assertEqual(mapped_drop, [])
            self.assertEqual(tier_drop, "T4_safe_drop")

    def test_tier4_nonempty_safeguard(self) -> None:
        out_seq, events = self.fallback.process_sequence(
            sentence="Lưỡi dao rất sắc bén.",
            pred_gloss=["sắc bén"],
            candidates_top25=["dao", "cắt"],
        )
        self.assertEqual(out_seq, ["dao"])
        self.assertEqual(events[0]["tier"], "T4_nonempty_rag_guard")

    def test_global_trap_filter(self) -> None:
        self.assertTrue(check_rag_homonym_traps("Doanh thu quý này tăng.", ["quý giá"]))
        self.assertTrue(check_rag_homonym_traps("Ấm nước đang sôi bốc hơi nước.", ["sôi động", "làn sóng"]))
        self.assertTrue(check_extended_h11_traps("Anh ấy đi học.", ["anh (nước anh)"]))
        self.assertFalse(self.fallback._is_candidate_safe("anh (nước anh)", "Anh ấy đi học."))
        self.assertFalse(self.fallback._is_candidate_safe("quý giá", "Doanh thu quý này tăng gấp ba."))
        self.assertFalse(self.fallback._is_candidate_safe("hà nội", "Tôi đi siêu thị mua táo."))


class TestVSLTranslatorEndToEndCPU(unittest.TestCase):
    def _build_mock_translator(self, responses: Dict[str, str], use_oov_fallback: bool = True):
        captured_prompts: List[str] = []
        fake_tok = _FakeTokenizer()

        def mock_gen(prompts: List[str]) -> List[str]:
            outs: List[str] = []
            for p in prompts:
                captured_prompts.append(p)
                matched = None
                for sent_key, raw_out in responses.items():
                    if f"Câu tiếng Việt: {sent_key}\n" in p:
                        matched = raw_out
                        break
                if matched is None:
                    raise AssertionError(f"Unexpected prompt in mock generator: {p}")
                outs.append(matched)
            return outs

        translator = VSLTranslator(
            model_variant="u2b",
            use_oov_fallback=use_oov_fallback,
            _mock_generator=mock_gen,
            _mock_tokenizer=fake_tok,
        )
        return translator, captured_prompts, fake_tok

    def test_single_translate_in_vocab_and_oov_fallback_and_bank_ids(self) -> None:
        s1 = "Bạn thích con vật gì?"
        s2 = "Chúng tôi muốn làm sạch bản thân."
        s3 = "Lưỡi dao này cắt rất sắc bén."
        responses = {
            s1: "<think></think>bạn | con vật | thích | cái gì?<|im_end|>",
            s2: "chúng tôi (đại từ) | bản thân | làm sạch | muốn<|im_end|>",
            s3: "dao | cắt | sắc bén<|im_end|>",
        }
        tr, prompts, fake_tok = self._build_mock_translator(responses, use_oov_fallback=True)

        # 1. Clean in-vocab sentence
        r1 = tr.translate(s1)
        self.assertIsInstance(r1, TranslationResult)
        self.assertEqual(r1.input_text, s1)
        self.assertEqual(r1.glosses, ["bạn", "con vật", "thích", "cái gì?"])
        self.assertEqual(r1.gloss_str, "bạn | con vật | thích | cái gì?")
        self.assertEqual(len(r1.bank_ids), 4)
        self.assertTrue(all(bid.startswith("gloss_") for bid in r1.bank_ids))
        self.assertTrue(r1.in_vocab_all)
        self.assertEqual(r1.raw_glosses, r1.glosses)
        self.assertEqual(r1.fallback_events, [])
        self.assertEqual(len(r1.rag_candidates), 25)
        self.assertEqual(r1.model_variant, "u2b")
        self.assertEqual(set(r1.latency_ms.keys()), {"total_ms", "rag_ms", "llm_ms", "fallback_ms"})
        # Verify enable_thinking=False was passed to tokenizer
        self.assertFalse(fake_tok.calls[0]["enable_thinking"])

        # 2. OOV resolved by T1c_train_pmi (làm sạch -> sạch)
        r2 = tr.translate(s2)
        self.assertEqual(r2.raw_glosses, ["chúng tôi (đại từ)", "bản thân", "làm sạch", "muốn"])
        self.assertEqual(r2.glosses, ["chúng tôi (đại từ)", "bản thân", "sạch", "muốn"])
        self.assertTrue(r2.in_vocab_all)
        self.assertEqual(len(r2.bank_ids), 4)
        self.assertTrue(all(bid.startswith("gloss_") for bid in r2.bank_ids))
        self.assertEqual(len(r2.fallback_events), 1)
        self.assertEqual(r2.fallback_events[0]["oov_tok"], "làm sạch")
        self.assertEqual(r2.fallback_events[0]["mapped_labels"], ["sạch"])
        self.assertTrue(r2.fallback_events[0]["tier"].startswith("T1c_train_pmi"))

        # 3. Rare OOV safely dropped by T4_safe_drop (sắc bén -> dropped)
        r3 = tr.translate(s3)
        self.assertEqual(r3.raw_glosses, ["dao", "cắt", "sắc bén"])
        self.assertEqual(r3.glosses, ["dao", "cắt"])
        self.assertTrue(r3.in_vocab_all)
        self.assertEqual(len(r3.bank_ids), 2)
        self.assertEqual(r3.fallback_events[0]["tier"], "T4_safe_drop")

        # 4. JSON serialization check
        as_dict = json.loads(r2.to_json())
        self.assertEqual(as_dict["gloss_str"], r2.gloss_str)
        self.assertEqual(as_dict["bank_ids"], r2.bank_ids)
        self.assertEqual(len(prompts), 3)

    def test_translate_without_oov_fallback(self) -> None:
        s = "Cha bạn là công nhân à?"
        tr, _, _ = self._build_mock_translator(
            {s: "ba (cha) | bạn | là | công nhân | có … không?<|im_end|>"},
            use_oov_fallback=False,
        )
        res = tr.translate(s)
        self.assertFalse(res.in_vocab_all)
        self.assertEqual(res.glosses, ["ba (cha)", "bạn", "là", "công nhân", "có … không?"])
        self.assertEqual(res.fallback_events, [])
        self.assertEqual(res.bank_ids[3], "")
        self.assertTrue(res.bank_ids[0].startswith("gloss_"))

    def test_translate_batch_and_switch_variant(self) -> None:
        s1 = "Bạn sẽ rất vui."
        s2 = "Cha bạn là công nhân à?"
        s3 = "Tôi 19 tuổi."
        responses = {
            s1: "bạn | vui<|im_end|>",
            s2: "ba (cha) | bạn | công nhân | có … không?<|im_end|>",
            s3: "mình | tuổi | 10 | 9<|im_end|>",
        }
        tr, _, _ = self._build_mock_translator(responses, use_oov_fallback=True)

        # Include empty sentence in the middle to verify order preservation
        batch = tr.translate_batch([s1, "   ", s2, s3], batch_size=2)
        self.assertEqual(len(batch), 4)
        self.assertEqual(batch[0].glosses, ["bạn", "vui"])
        self.assertEqual(batch[1].glosses, [])
        self.assertEqual(batch[1].in_vocab_all, False)
        self.assertEqual(batch[2].glosses, ["ba (cha)", "bạn", "lao động", "có … không?"])
        self.assertTrue(batch[2].in_vocab_all)
        self.assertEqual(batch[3].glosses, ["mình", "tuổi", "10", "9"])
        self.assertTrue(batch[3].in_vocab_all)

        # Hot-switch adapter variant
        tr.switch_variant("u1b")
        self.assertEqual(tr.model_variant, "u1b")
        r_u1b = tr.translate(s1)
        self.assertEqual(r_u1b.model_variant, "u1b")

        tr.switch_variant("u2b")
        self.assertEqual(tr.model_variant, "u2b")

        with self.assertRaises(ValueError):
            tr.switch_variant("invalid_variant")


if __name__ == "__main__":
    unittest.main()
