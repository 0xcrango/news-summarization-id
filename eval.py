"""Eval rouge on a held-out split.

usage: python eval.py --ckpt ckpt/ --data data/ --split test
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-src", type=int, default=512)
    ap.add_argument("--max-tgt", type=int, default=128)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    path = os.path.join(args.data, f"{args.split}.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]

    preds, refs = [], []
    for i in range(0, len(rows), args.bs):
        batch = rows[i : i + args.bs]
        enc = tok([r["src"] for r in batch],
                  max_length=args.max_src, truncation=True,
                  padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_length=args.max_tgt,
                                 num_beams=args.num_beams,
                                 no_repeat_ngram_size=3)
        preds.extend(tok.batch_decode(out, skip_special_tokens=True))
        refs.extend([r["tgt"] for r in batch])
        print(f"{i+len(batch)}/{len(rows)}", end="\r")

    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    agg = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for p, r in zip(preds, refs):
        s = scorer.score(r, p)
        for k in agg:
            agg[k] += s[k].fmeasure
    n = max(len(preds), 1)
    for k in agg:
        agg[k] = round(agg[k] / n * 100, 2)
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
