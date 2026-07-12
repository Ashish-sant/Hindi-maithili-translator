"""
model.py
Exact architecture definitions from the training notebook (xLSTM fallback
+ Seq2SeqModel). These MUST match the training code structurally, or the
saved state_dict from Kaggle won't load into this class correctly.
"""
import torch
import torch.nn as nn


class xLSTMApproxBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hx=None):
        out, (hn, cn) = self.lstm(x, hx)
        gate = torch.sigmoid(self.gate_proj(out))
        out = out * gate
        out = self.norm(out)
        out = self.dropout(out)
        return out, (hn, cn)


class xLSTMApproxStack(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_layers=2, dropout=0.1):
        super().__init__()
        blocks = []
        cur_in = input_dim
        for _ in range(n_layers):
            blocks.append(xLSTMApproxBlock(cur_in, hidden_dim, dropout=dropout))
            cur_in = hidden_dim
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        out = x
        for blk in self.blocks:
            out, _ = blk(out)
        return out


class Seq2SeqModel(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, emb_proj_dim=256, hidden_dim=256,
                 n_blocks=2, dropout=0.2, kg_dim=256):
        super().__init__()

        # NOTE: at inference time we don't have the original KG-initialized
        # embedding matrix (that was only needed at training time to seed
        # weights) — we just need matching-shaped nn.Embedding layers so the
        # trained state_dict loads correctly. torch.load will overwrite
        # these random weights with the actual trained ones.
        self.enc_emb = nn.Embedding(src_vocab, kg_dim)
        self.dec_emb = nn.Embedding(tgt_vocab, kg_dim)

        self.enc_proj = nn.Linear(kg_dim, emb_proj_dim)
        self.dec_proj = nn.Linear(kg_dim, emb_proj_dim)

        self.encoder_blocks = xLSTMApproxStack(emb_proj_dim, hidden_dim, n_layers=n_blocks, dropout=dropout)
        self.decoder_blocks = xLSTMApproxStack(emb_proj_dim, hidden_dim, n_layers=n_blocks, dropout=dropout)

        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8, batch_first=True)
        self.output_linear = nn.Linear(hidden_dim, tgt_vocab)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src_tokens):
        emb = self.enc_emb(src_tokens)
        proj = self.enc_proj(emb)
        proj = self.dropout(proj)
        return self.encoder_blocks(proj)

    def decode(self, enc_out, tgt_tokens, src_tokens):
        emb = self.dec_emb(tgt_tokens)
        proj = self.dec_proj(emb)
        proj = self.dropout(proj)
        dec_out = self.decoder_blocks(proj)

        src_mask = (src_tokens == 0).bool()
        attn_out, _ = self.attn(dec_out, enc_out, enc_out, key_padding_mask=src_mask)

        out = dec_out + attn_out
        out = self.norm(out)
        return self.output_linear(out)

    def forward(self, src_tokens, tgt_tokens):
        enc_out = self.encode(src_tokens)
        return self.decode(enc_out, tgt_tokens, src_tokens)
