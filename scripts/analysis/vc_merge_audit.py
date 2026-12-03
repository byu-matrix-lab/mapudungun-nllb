"""Audit of the Morfessor-VC merge rule (review notes/mapudungun_nllb_vocab_review_v1.md, Issue 1).

cascade_merge_word accepts a merge if "▁"+candidate OR the bare candidate is an NLLB piece.
Segmented text puts a space before every morph, so NLLB's SentencePiece sees every morph as
word-initial and looks up "▁"+morph. A merge accepted only via the bare form may therefore
not become one piece. On the paper's training data (Morfessor segmentation reproduced as in
v2_segmentation_stats.py) this counts:
  - merges accepted via the "▁" form vs. via the bare form only;
  - how many merged units NLLB actually encodes as a single piece;
  - fertility and boundaries under the current rule vs. the "▁"-only rule;
  - NLLB pieces that mix letters and '@' (the related check: does "mapu@@" split as ▁mapu + @@?).
Also checks review Issue 2 (does add_special_tokens drop NLLB's language codes from the special list?).
Writes results/vc_merge_audit.json. Diagnostic only; not merged into paper_stats.json.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import morfessor
import sentencepiece as spm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "analysis"))
sys.path.insert(0, str(REPO / "scripts" / "tokenization"))
import segment_morfessor as sm  # noqa: E402
import segment_morfessor_vc as vc  # noqa: E402
import v2_segmentation_stats as v2s  # noqa: E402

OUT = REPO / "results" / "vc_merge_audit.json"


def merge(morphs, vocab, prefix_only):
    """cascade_merge_word, recording which test let each merge through."""
    kinds, units = Counter(), []
    result = list(morphs)
    i = 0
    while i < len(result) - 1:
        cand = result[i] + result[i + 1]
        if "▁" + cand in vocab:
            kinds["prefix"] += 1
        elif not prefix_only and cand in vocab:
            kinds["bare_only"] += 1
        else:
            i += 1
            continue
        result[i] = cand
        del result[i + 1]
        units.append(cand)
    return result, kinds, units


def main():
    train = v2s.read("train")
    model = morfessor.MorfessorIO().read_binary_model_file(str(v2s.MORFESSOR_MODEL))
    morf = [sm.segment_line(l, model).rstrip("\n") for l in train]
    sp = spm.SentencePieceProcessor()
    sp.Load(str(v2s.NLLB_SP))
    vocab = vc.build_vocab_set(sp)

    # sanity: our replica of the current rule must reproduce the paper's Morfessor-VC lines
    current_lines = [vc.cascade_line(l, vocab).rstrip("\n") for l in morf]

    out = {}
    for name, prefix_only in (("current_rule", False), ("prefix_only_rule", True)):
        kinds, unit_counts, lines = Counter(), Counter(), []
        for line in morf:
            words = []
            for w in vc.parse_morfessor_line(line):
                r, k, u = merge(w, vocab, prefix_only)
                kinds += k
                unit_counts.update(u)
                words.append(r)
            lines.append(vc.render_line(words).rstrip("\n"))
        if not prefix_only:
            same = sum(a == b for a, b in zip(lines, current_lines))
            assert same == len(lines), f"replica differs from cascade_line on {len(lines) - same} lines"
        # merged units as NLLB will see them: word-initial, i.e. encode(unit) gives "▁"+...
        single = {u: len(sp.encode(u, out_type=str)) == 1 for u in unit_counts}
        nllb_tokens = sum(len(sp.encode(l, out_type=str)) for l in lines)
        out[name] = {
            "merges_total": sum(kinds.values()),
            "merges_via_prefix": kinds["prefix"],
            "merges_via_bare_only": kinds["bare_only"],
            "distinct_merged_units": len(unit_counts),
            "merged_tokens_single_piece": sum(c for u, c in unit_counts.items() if single[u]),
            "merged_tokens_multi_piece": sum(c for u, c in unit_counts.items() if not single[u]),
            "boundaries": sum(vc.boundary_count(l) for l in lines),
            "presegment_fertility": round(v2s.fertility(lines, train), 4),
            "nllb_pieces_per_word": round(nllb_tokens / sum(len(r.split()) for r in train), 4),
            "lines_changed_vs_current": sum(a != b for a, b in zip(lines, current_lines)),
            "top_multi_piece_units": [u for u, _ in Counter({u: c for u, c in unit_counts.items()
                                                              if not single[u]}).most_common(15)],
        }
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "top_multi_piece_units"}), flush=True)
    out["morfessor_boundaries"] = sum(vc.boundary_count(l) for l in morf)
    out["n_train_lines"] = len(train)

    # related check: how NLLB tokenizes "@@"-marked morphs
    at_mixed = Counter()
    for l in current_lines:
        for p in sp.encode(l, out_type=str):
            if "@" in p and re.search(r"[^\W\d_]", p):
                at_mixed[p] += 1
    out["at_marker"] = {"pieces_mixing_letters_and_at": sum(at_mixed.values()),
                        "examples": [p for p, _ in at_mixed.most_common(10)],
                        "mapu@@": sp.encode("mapu@@", out_type=str)}
    print("at_marker", out["at_marker"], flush=True)

    # Issue 2: does adding arn_Latn replace the language-code special-token list?
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(v2s.NLLB_TOKENIZER))
    before = len(tok.additional_special_tokens)
    tok.add_special_tokens({"additional_special_tokens": ["arn_Latn"]})
    after = len(tok.additional_special_tokens)
    tok.src_lang, tok.tgt_lang = "arn_Latn", "spa_Latn"
    labels = tok("x", text_target="hola")["labels"]
    out["issue2"] = {"additional_special_before": before, "after": after,
                     "decoded_label_skip_special": tok.decode(labels, skip_special_tokens=True)}
    print("issue2", out["issue2"], flush=True)

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
