import json
from pathlib import Path

import sentencepiece as spm
import torch
from loguru import logger

from translation.utils import tokenize
from translation.dataset import BOS_ID, EOS_ID, PAD_ID
from translation.model import TransformerMT

SPM_MODEL_PATH = "data/models/spm.model"
CHECKPOINT_PATH = "data/models/transformer_mt.pt"
PHRASE_TABLE_PATH = "data/models/phrase_table.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class NeuralTranslator:
    def __init__(self, checkpoint_path: str = CHECKPOINT_PATH,
                 spm_model_path: str = SPM_MODEL_PATH,
                 phrase_table_path: str = PHRASE_TABLE_PATH):
        self.sp = spm.SentencePieceProcessor(model_file=spm_model_path)

        self.morfessor_model = None
        config_path = Path(spm_model_path.rsplit(".", 1)[0] + "_config.json")
        if config_path.exists():
            config = json.loads(config_path.read_text())
            if config.get("use_morfessor"):
                from translation.cree_morfessor import get_model
                self.morfessor_model = get_model()
                logger.info("Morfessor pre-segmentation enabled for Cree input (matches training config)")

        ckpt = torch.load(checkpoint_path, map_location=DEVICE)
        model_config = ckpt.get("model_config", {})
        self.model = TransformerMT(vocab_size=ckpt["vocab_size"], **model_config).to(DEVICE)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.max_len = int(model_config.get("max_len", 256))

        self.phrase_table = {}
        pt_path = Path(phrase_table_path)
        if pt_path.exists():
            with open(pt_path, "r", encoding="utf-8") as f:
                self.phrase_table = json.load(f)
            logger.info(f"Loaded phrase table ({len(self.phrase_table)} entries)")

    def translate(self, cree_text: str, beam_size: int = 8, max_len: int = 100,
                  min_len: int = 2, length_penalty: float = 1.65,
                  no_repeat_ngram: int = 4, length_ratio: float = 3.0) -> str:
        normalized = " ".join(tokenize(cree_text))
        if normalized in self.phrase_table:
            return self.phrase_table[normalized]
        return self._beam_search(cree_text, beam_size, max_len, min_len,
                                 length_penalty, no_repeat_ngram, length_ratio)

    def _rank(self, seq: list[int], score: float, length_penalty: float) -> float:
        return score / (len(seq) ** length_penalty)

    def _banned(self, seq: list[int], n: int) -> set[int]:
        if n <= 0 or len(seq) < n:
            return set()
        prefix = tuple(seq[len(seq) - n + 1:]) if n > 1 else ()
        banned: set[int] = set()
        for i in range(len(seq) - n + 1):
            gram = tuple(seq[i:i + n - 1])
            if gram == prefix and i + n - 1 < len(seq):
                banned.add(seq[i + n - 1])
        return banned

    @torch.no_grad()
    def _beam_search(self, text: str, beam_size: int, max_len: int, min_len: int = 2,
                     length_penalty: float = 1.0, no_repeat_ngram: int = 0,
                     length_ratio: float = 3.0) -> str:
        if self.morfessor_model is not None:
            from translation.cree_morfessor import segment_cree_text
            text = segment_cree_text(text, self.morfessor_model)
        src_ids = [BOS_ID] + self.sp.encode(text.strip(), out_type=int) + [EOS_ID]
        if len(src_ids) > self.max_len:
            src_ids = src_ids[: self.max_len - 1] + [EOS_ID]
            logger.warning(f"Source longer than the model's {self.max_len} tokens; "
                           f"translated the first {self.max_len - 2} tokens")
        budget = min(max_len, max(min_len + 2, int(length_ratio * len(src_ids)) + 12))
        src = torch.tensor([src_ids], dtype=torch.long, device=DEVICE)
        memory, src_pad_mask = self.model.encode(src)

        beams = [([BOS_ID], 0.0)]
        for step in range(budget):
            live = [(seq, score) for seq, score in beams if seq[-1] != EOS_ID]
            if not live:
                break

            tgt = torch.tensor([seq for seq, _ in live], dtype=torch.long, device=DEVICE)
            logits = self.model.decode_step(
                tgt,
                memory.expand(len(live), -1, -1),
                src_pad_mask.expand(len(live), -1),
            )
            log_probs = torch.log_softmax(logits[:, -1, :], dim=-1)
            if step < min_len:
                log_probs[:, EOS_ID] = -1e9
            if no_repeat_ngram:
                for row, (seq, _score) in enumerate(live):
                    banned = self._banned(seq, no_repeat_ngram)
                    if banned:
                        log_probs[row, list(banned)] = -1e9

            candidates = [(seq, score) for seq, score in beams if seq[-1] == EOS_ID]
            topk = log_probs.topk(beam_size)
            for row, (seq, score) in enumerate(live):
                for lp, idx in zip(topk.values[row].tolist(), topk.indices[row].tolist()):
                    candidates.append((seq + [idx], score + lp))

            candidates.sort(key=lambda c: self._rank(c[0], c[1], length_penalty), reverse=True)
            beams = candidates[:beam_size]

        finished = [b for b in beams if b[0][-1] == EOS_ID]
        pool = finished if finished else beams
        best_seq = max(pool, key=lambda c: self._rank(c[0], c[1], length_penalty))[0]
        piece_ids = [i for i in best_seq if i not in (BOS_ID, EOS_ID, PAD_ID)]
        translation = self.sp.decode(piece_ids)

        if not translation.strip():
            fallback_seq = max(
                beams,
                key=lambda c: len([i for i in c[0] if i not in (BOS_ID, EOS_ID, PAD_ID)]),
            )[0]
            piece_ids = [i for i in fallback_seq if i not in (BOS_ID, EOS_ID, PAD_ID)]
            translation = self.sp.decode(piece_ids)

        return translation

if __name__ == "__main__":
    translator = NeuralTranslator()
    test_lines = [
        "nêhiyawêwin katawasisin",
        "kihci kiskinwahamâtowikamik",
        "kwâyas kanawêyimisok",
    ]
    for line in test_lines:
        print(f"{line!r} -> {translator.translate(line)!r}")
