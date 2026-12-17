# -*- coding: utf-8 -*-
"""June-era opponent deck estimator (GRU over the sequence of revealed opponent cards).
Head A: per-card presence probabilities; Head B: deck composition buckets. It was used to
sample opponent hands/decks for MCTS determinization (alphazero.py) and was dropped when the
project moved to a search-free policy. Verbatim from alphazero.py. See docs/hand-belief.md.
"""
import torch


class Completer(torch.nn.Module):
    def __init__(s, fdim, dcard, hid, nA, nB):
        super().__init__()
        s.card  = torch.nn.Sequential(torch.nn.Linear(fdim, dcard), torch.nn.ReLU(), torch.nn.Linear(dcard, dcard))
        s.gru   = torch.nn.GRU(dcard, hid, batch_first=True)
        s.headA = torch.nn.Linear(hid, nA)
        s.headB = torch.nn.Linear(hid, nB)
    def forward(s, rows, feat_t):
        cv = s.card(feat_t[rows]); h, _ = s.gru(cv); return s.headA(h), s.headB(h)


class DeckEstimator:
    def __init__(self, model, feat_t, meta):
        self.model = model; self.feat_t = feat_t
        self.id2row = {int(k): v for k, v in meta['id2row'].items()}
        self.vocabA = meta['vocabA']
        self.bucket_cols = meta['bucket_cols']
        self.cfg = meta['config']

    def belief(self, revealed_ids):
        rows = torch.tensor([[self.id2row.get(int(c), 0) for c in revealed_ids[:self.cfg['MAX_LEN']]]],
                            dtype=torch.long)
        if rows.numel() == 0:
            rows = torch.zeros((1, 1), dtype=torch.long)
        with torch.no_grad():
            logA, predB = self.model(rows, self.feat_t)
        pA   = torch.sigmoid(logA)[0, -1].numpy()
        comp = predB[0, -1].numpy()
        return pA, comp


