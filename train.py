"""Fine-tune IndoBART / mT5 for Indonesian news summarization.

usage: python train.py --model indobenchmark/indobart-v2 --data data/ --out ckpt/
"""
import argparse
import json
import os

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


class JsonlDS(Dataset):
    def __init__(self, path, tok, max_src=512, max_tgt=128):
        self.rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        self.tok = tok
        self.max_src = max_src
        self.max_tgt = max_tgt

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = self.tok(r["src"], max_length=self.max_src, truncation=True)
        with self.tok.as_target_tokenizer():
            y = self.tok(r["tgt"], max_length=self.max_tgt, truncation=True)
        x["labels"] = y["input_ids"]
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="indobenchmark/indobart-v2")
    ap.add_argument("--data", default="data/")
    ap.add_argument("--out", default="ckpt/")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-src", type=int, default=512)
    ap.add_argument("--max-tgt", type=int, default=128)
    ap.add_argument("--fp16", action="store_true", default=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    train_ds = JsonlDS(os.path.join(args.data, "train.jsonl"), tok, args.max_src, args.max_tgt)
    val_ds = JsonlDS(os.path.join(args.data, "validation.jsonl"), tok, args.max_src, args.max_tgt)

    collator = DataCollatorForSeq2Seq(tok, model=model)
    targs = Seq2SeqTrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        fp16=args.fp16 and torch.cuda.is_available(),
        predict_with_generate=True,
        generation_max_length=args.max_tgt,
        report_to=[],
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tok,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
