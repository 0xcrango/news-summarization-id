"""Single-article inference.

usage:
  python infer.py --ckpt ckpt/ --text "Jakarta - ..."
  python infer.py --ckpt ckpt/ --text "..." --mode headline
"""
import argparse
import sys

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


HEAD_PREFIX = "ringkas judul: "
SUMM_PREFIX = "ringkas: "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--mode", default="summary", choices=["summary", "headline"])
    ap.add_argument("--max-src", type=int, default=512)
    ap.add_argument("--max-tgt", type=int, default=128)
    ap.add_argument("--num-beams", type=int, default=4)
    args = ap.parse_args()

    if args.text is None and args.file is None:
        text = sys.stdin.read()
    elif args.file:
        text = open(args.file, encoding="utf-8").read()
    else:
        text = args.text

    prefix = HEAD_PREFIX if args.mode == "headline" else SUMM_PREFIX
    if args.mode == "headline":
        args.max_tgt = min(args.max_tgt, 32)

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    enc = tok(prefix + text, max_length=args.max_src,
              truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_length=args.max_tgt,
                             num_beams=args.num_beams,
                             no_repeat_ngram_size=3)
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
