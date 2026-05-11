"""Pull IndoNLG / Liputan6 / IndoSum and dump JSONL splits to --out."""
import argparse
import json
import os


def _from_hf(dataset_name: str, out_dir: str):
    from datasets import load_dataset
    if dataset_name == "liputan6":
        ds = load_dataset("id_liputan6", "canonical")
        src, tgt = "clean_article", "clean_summary"
    elif dataset_name == "indosum":
        ds = load_dataset("SEACrowd/indosum")
        src, tgt = "document", "summary"
    elif dataset_name == "xlsum-id":
        ds = load_dataset("csebuetnlp/xlsum", "indonesian")
        src, tgt = "text", "summary"
    else:
        raise ValueError(dataset_name)

    os.makedirs(out_dir, exist_ok=True)
    for split in ds:
        path = os.path.join(out_dir, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for row in ds[split]:
                fh.write(json.dumps({
                    "src": row[src],
                    "tgt": row[tgt],
                }, ensure_ascii=False) + "\n")
        print(f"{split}: {len(ds[split])} -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="liputan6",
                    choices=["liputan6", "indosum", "xlsum-id"])
    ap.add_argument("--out", default="data/")
    args = ap.parse_args()
    _from_hf(args.dataset, args.out)


if __name__ == "__main__":
    main()
