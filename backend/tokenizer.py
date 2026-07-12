"""
tokenizer.py
Minimal reimplementation of keras.preprocessing.text.Tokenizer's
texts_to_sequences / sequences_to_texts, using ONLY the saved word_index
JSON. This avoids installing full TensorFlow (multi-GB) in the deployed
backend just to run a dict lookup.

This is behaviorally exact for our case because the tokenizers were trained
with filters='' and lower=False (see training notebook), which means Keras'
internal cleaning step does nothing — it just splits on a single space.
"""
import json


class SimpleTokenizer:
    def __init__(self, word_index: dict, oov_token: str = "<OOV>"):
        self.word_index = word_index
        self.oov_token = oov_token
        self.oov_index = word_index.get(oov_token)
        self.index_word = {v: k for k, v in word_index.items()}

    @classmethod
    def from_keras_json(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        config = raw["config"]
        word_index = json.loads(config["word_index"])
        oov_token = config.get("oov_token", "<OOV>")
        return cls(word_index, oov_token)

    def texts_to_sequences(self, texts):
        sequences = []
        for text in texts:
            tokens = text.split(" ")
            seq = []
            for tok in tokens:
                if tok == "":
                    continue
                idx = self.word_index.get(tok)
                if idx is not None:
                    seq.append(idx)
                elif self.oov_index is not None:
                    seq.append(self.oov_index)
            sequences.append(seq)
        return sequences


def pad_sequences(sequences, maxlen, padding="post", truncating="post"):
    out = []
    for seq in sequences:
        if len(seq) > maxlen:
            seq = seq[:maxlen] if truncating == "post" else seq[-maxlen:]
        pad_len = maxlen - len(seq)
        if pad_len > 0:
            seq = seq + [0] * pad_len if padding == "post" else [0] * pad_len + seq
        out.append(seq)
    return out
