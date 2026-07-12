"""
inference.py
Loads both trained models (Hindi->Maithili and Maithili->Hindi) once at
startup, and exposes a single translate(text, direction) function.
"""
import json
import re
import torch

from model import Seq2SeqModel
from tokenizer import SimpleTokenizer, pad_sequences

ARTIFACTS_DIR = "artifacts"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_text(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


class DirectionEngine:
    """Holds everything needed to translate in one direction."""

    def __init__(self, direction: str):
        self.direction = direction

        with open(f"{ARTIFACTS_DIR}/config_{direction}.json", encoding="utf-8") as f:
            self.config = json.load(f)

        self.tokenizer_src = SimpleTokenizer.from_keras_json(
            f"{ARTIFACTS_DIR}/tokenizer_src_{direction}.json"
        )
        self.tokenizer_tgt = SimpleTokenizer.from_keras_json(
            f"{ARTIFACTS_DIR}/tokenizer_tgt_{direction}.json"
        )

        self.model = Seq2SeqModel(
            src_vocab=self.config["src_vocab"],
            tgt_vocab=self.config["tgt_vocab"],
            emb_proj_dim=self.config["EMB_PROJ_DIM"],
            hidden_dim=self.config["HIDDEN_DIM"],
            kg_dim=self.config["KG_DIM"],
        ).to(DEVICE)

        state_dict = torch.load(
            f"{ARTIFACTS_DIR}/model_{direction}.pt", map_location=DEVICE
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.max_len_src = self.config["MAX_LEN_SRC"]
        self.max_len_tgt = self.config["MAX_LEN_TGT"]

        self.start_idx = self.tokenizer_tgt.word_index.get("starttoken")
        if self.start_idx is None:
            raise ValueError(f"'starttoken' missing from target vocab for {direction}")

    def translate(self, sentence: str) -> str:
        sentence = preprocess_text(sentence)
        sentence_wrapped = f"starttoken {sentence} endtoken"

        seq = self.tokenizer_src.texts_to_sequences([sentence_wrapped])
        src = pad_sequences(seq, maxlen=self.max_len_src, padding="post", truncating="post")
        src_t = torch.LongTensor(src).to(DEVICE)

        decoded = []
        with torch.no_grad():
            enc_out = self.model.encode(src_t)
            cur = torch.LongTensor([[self.start_idx]]).to(DEVICE)

            for _ in range(self.max_len_tgt):
                logits = self.model.decode(enc_out, cur, src_t)
                next_id = int(logits[:, -1, :].argmax(dim=-1).item())
                word = self.tokenizer_tgt.index_word.get(next_id, "")

                if word in ("endtoken", "", "<OOV>"):
                    break
                if len(decoded) >= 2 and decoded[-1] == decoded[-2] == word:
                    break
                decoded.append(word)

                cur = torch.cat([cur, torch.LongTensor([[next_id]]).to(DEVICE)], dim=1)

        return " ".join(decoded).strip()


class TranslationService:
    """
    Lazily loads each direction's model on first use, instead of loading
    both at startup. On memory-constrained free hosting (e.g. 512MB), this
    matters: a cold instance that only ever receives hin2mai requests never
    pays the cost of loading the mai2hin weights at all.
    """

    def __init__(self):
        self._engines = {}

    def _get_engine(self, direction: str) -> DirectionEngine:
        if direction not in self._engines:
            print(f"Loading {direction} model (first use)...")
            self._engines[direction] = DirectionEngine(direction)
        return self._engines[direction]

    def translate(self, text: str, direction: str) -> str:
        if direction not in ("hin2mai", "mai2hin"):
            raise ValueError(f"Unknown direction: {direction}")
        engine = self._get_engine(direction)
        return engine.translate(text)
