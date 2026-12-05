#!/usr/bin/env python3
"""Zero-dependency local WordPiece tokenizer diagnostic: mBERT vs sindhi-mbert-base-136k-cpt."""

import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import argparse
import csv
import json
import unicodedata
import urllib.request
from pathlib import Path

MODELS = [
    ("mBERT (Base)", "google-bert/bert-base-multilingual-cased"),
    ("Sindhi-mBERT-136K-CPT (Ours)", "Kashif786/sindhi-mbert-base-136k-cpt"),
]


def is_bert_punctuation(cp: int) -> bool:
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(chr(cp)).startswith("P")


def basic_pretokenize(text: str) -> list[str]:
    """BERT BasicTokenizer whitespace + punctuation splitting (case-preserving)."""
    tokens: list[str] = []
    for raw_tok in text.strip().split():
        buf: list[str] = []
        for ch in raw_tok:
            if is_bert_punctuation(ord(ch)):
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch)
        if buf:
            tokens.append("".join(buf))
    return tokens


def wordpiece_tokenize_word(
    word: str,
    vocab: dict[str, int],
    unk_token: str = "[UNK]",
    prefix: str = "##",
    max_chars: int = 100,
) -> list[str]:
    """Greedy longest-match-first WordPiece tokenization for a single pre-token."""
    if len(word) > max_chars:
        return [unk_token]
    if word in vocab:
        return [word]

    sub_tokens: list[str] = []
    start = 0
    n = len(word)
    while start < n:
        end = n
        cur_substr = None
        while start < end:
            substr = word[start:end]
            if start > 0:
                substr = prefix + substr
            if substr in vocab:
                cur_substr = substr
                break
            end -= 1
        if cur_substr is None:
            return [unk_token]
        sub_tokens.append(cur_substr)
        start = end
    return sub_tokens


def download_tokenizer_json(model_id: str, cache_dir: Path) -> Path:
    safe_name = model_id.replace("/", "__") + ".tokenizer.json"
    out_path = cache_dir / safe_name
    if out_path.exists() and out_path.stat().st_size > 1000:
        return out_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{model_id}/raw/main/tokenizer.json"
    req = urllib.request.Request(url, headers={"User-Agent": "SiHSOLD-Diag/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        out_path.write_bytes(resp.read())
    return out_path


def load_vocab(tokenizer_json_path: Path) -> tuple[dict[str, int], str, str, int]:
    data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    model_cfg = data.get("model", {})
    vocab: dict[str, int] = dict(model_cfg.get("vocab", {}))
    # Include vocabulary-extended added_tokens (non-special Sindhi words & ## subwords)
    for item in data.get("added_tokens", []):
        if not item.get("special", False):
            content = item.get("content", "")
            if content and content not in vocab:
                vocab[content] = int(item.get("id", len(vocab)))
    unk_token = model_cfg.get("unk_token", "[UNK]")
    prefix = model_cfg.get("continuing_subword_prefix", "##")
    max_chars = int(model_cfg.get("max_input_chars_per_word", 100))
    return vocab, unk_token, prefix, max_chars


def analyze_corpus(
    texts: list[str],
    vocab: dict[str, int],
    unk_token: str,
    prefix: str,
    max_chars: int,
) -> dict:
    total_words = 0
    total_subwords = 0
    split_words = 0
    unk_words = 0
    seq_lengths: list[int] = []

    for text in texts:
        pre_tokens = basic_pretokenize(text)
        seq_subwords = 0
        for w in pre_tokens:
            total_words += 1
            pieces = wordpiece_tokenize_word(w, vocab, unk_token=unk_token, prefix=prefix, max_chars=max_chars)
            n_pieces = len(pieces)
            total_subwords += n_pieces
            seq_subwords += n_pieces
            if n_pieces >= 2:
                split_words += 1
            if unk_token in pieces:
                unk_words += 1
        seq_lengths.append(seq_subwords + 2)  # + [CLS], [SEP]

    return {
        "vocab_size": len(vocab),
        "num_sentences": len(texts),
        "total_words": total_words,
        "total_subwords": total_subwords,
        "tokens_per_word_fertility": round(total_subwords / max(total_words, 1), 4),
        "split_word_ratio": round(split_words / max(total_words, 1), 4),
        "unk_word_ratio": round(unk_words / max(total_words, 1), 6),
        "avg_seq_tokens": round(sum(seq_lengths) / max(len(seq_lengths), 1), 2),
        "max_seq_tokens": max(seq_lengths, default=0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Local WordPiece diagnostic for mBERT vs Sindhi-mBERT-136K-CPT.")
    parser.add_argument("--full-csv", type=Path, default=Path("data/processed/sihsold_clean.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/splits/test.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/tokenizers"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/tokenizer_diagnostic.json"))
    args = parser.parse_args()

    full_rows = list(csv.DictReader(args.full_csv.open("r", encoding="utf-8-sig", newline="")))
    test_rows = list(csv.DictReader(args.test_csv.open("r", encoding="utf-8-sig", newline="")))
    full_texts = [r["text_norm"] for r in full_rows]
    test_texts = [r["text_norm"] for r in test_rows]

    loaded_models = {}
    results = {"full_5k": {}, "test_750": {}, "sample_word_splits": []}

    for label, model_id in MODELS:
        tok_path = download_tokenizer_json(model_id, args.cache_dir)
        vocab, unk_tok, prefix, max_chars = load_vocab(tok_path)
        loaded_models[label] = (model_id, vocab, unk_tok, prefix, max_chars)
        results["full_5k"][model_id] = analyze_corpus(full_texts, vocab, unk_tok, prefix, max_chars)
        results["test_750"][model_id] = analyze_corpus(test_texts, vocab, unk_tok, prefix, max_chars)

    # Compute token reduction from base mBERT -> Sindhi-mBERT-136K-CPT
    base_id = MODELS[0][1]
    ours_id = MODELS[1][1]
    for split_key in ("full_5k", "test_750"):
        b_fert = results[split_key][base_id]["tokens_per_word_fertility"]
        o_fert = results[split_key][ours_id]["tokens_per_word_fertility"]
        results[f"{split_key}_token_reduction_pct"] = round(((b_fert - o_fert) / max(b_fert, 1e-9)) * 100.0, 2)

    # Concrete Sindhi words/phrases from test.csv showing fragmentation vs intact tokens
    probe_words = [
        "سياستدان",
        "لوڊشيڊنگ",
        "يونيورسٽي",
        "بيوقوفي",
        "ڳوٺاڻي",
        "ڇوڪرا",
        "محنت",
        "سماج",
    ]
    # Also verify probes exist or pick real words from test_texts
    test_vocab_words = set()
    for t in test_texts:
        for w in basic_pretokenize(t):
            if len(w) >= 4 and not is_bert_punctuation(ord(w[0])):
                test_vocab_words.add(w)
    probes = [w for w in probe_words if w in test_vocab_words]
    if len(probes) < 8:
        extra = sorted(w for w in test_vocab_words if w not in probes and len(w) >= 6)[: 8 - len(probes)]
        probes.extend(extra)

    for w in probes[:8]:
        entry = {"word": w}
        for label, model_id in MODELS:
            _, vocab, unk_tok, prefix, max_chars = loaded_models[label]
            entry[model_id] = wordpiece_tokenize_word(w, vocab, unk_token=unk_tok, prefix=prefix, max_chars=max_chars)
        results["sample_word_splits"].append(entry)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
