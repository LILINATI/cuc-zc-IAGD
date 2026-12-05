#!/usr/bin/env python3
"""Evaluate one checkpoint: keepall (default) + legacy break.

GPU forward can be cached so Metric / decode changes recompute without the model.

Examples
--------
# Full eval + write cache next to the checkpoint
python eval_f1.py --dataset electronics --seed 0 \\
  --model_dir ../checkpoints/electronics/seed0 --save_cache

# Only rescore from cache (CPU, seconds)
python eval_f1.py --dataset electronics --seed 0 \\
  --model_dir ../checkpoints/electronics/seed0 --from_cache
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parent
RELEASE = CODE.parent
sys.path.insert(0, str(CODE))

from data import DataIterator, load_data_instances  # noqa: E402
from prepare_vocab import VocabHelp  # noqa: E402
import __main__

__main__.VocabHelp = VocabHelp

from main import load_dataset_vocabs, load_external_features_from_dir  # noqa: E402

try:
    from main import _compat_patch_loaded_model
except ImportError:  # pragma: no cover
    def _compat_patch_loaded_model(model):
        return model

try:
    from main import _compat_remote_deberta_modules
except ImportError:  # pragma: no cover
    def _compat_remote_deberta_modules(model):
        return model

try:
    from main import _patch_deberta_stable_dropout
except ImportError:  # pragma: no cover
    def _patch_deberta_stable_dropout():
        return None

try:
    from main import apply_test_overrides
except ImportError:  # pragma: no cover
    def apply_test_overrides(model, args):
        for layer in getattr(model, "gcn_layers", []) or []:
            diff = getattr(layer, "diffusion", None)
            if diff is None:
                continue
            diff.iterations = int(args.diffusion_iter)
            diff.alpha = float(args.ppr_alpha)
            diff.k = int(args.topk)


CACHE_NAME = "pred_cache_test.pt"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


utils_keepall = _load_mod(CODE / "utils.py", "utils_keepall")
utils_legacy = _load_mod(CODE / "utils_legacy_break.py", "utils_legacy_break")


def pack(metric):
    precision, recall, f1, _, _ = metric.score_uniontags_print()
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f1_percent": round(float(f1) * 100, 2),
    }


def make_args(dataset, seed, alpha, t_diff, model_dir, data_prefix, bert_path):
    return Namespace(
        prefix=str(data_prefix).rstrip("/") + "/",
        model_dir=str(model_dir).rstrip("/") + "/",
        task="triplet",
        mode="test",
        dataset=dataset,
        noise_type="none",
        noise_rate=1.0,
        max_sequence_len=512,
        device="cuda" if torch.cuda.is_available() else "cpu",
        bert_model_path=str(bert_path),
        bert_feature_dim=768,
        batch_size=2,
        epochs=10,
        class_num=10,
        seed=seed,
        learning_rate=5e-4,
        bert_lr=2e-5,
        adam_epsilon=1e-8,
        weight_decay=0.0,
        emb_dropout=0.5,
        num_layers=1,
        pooling="avg",
        gcn_dim=300,
        relation_constraint=True,
        symmetry_decoding=False,
        external_feature_dir=str(Path(data_prefix) / dataset / "llm_feature"),
        external_feature_dim=768,
        noise_scale=0.03,
        noise_decay=0.3,
        accumulation_steps=2,
        appnp_steps=3,
        appnp_alpha=0.75,
        bottleneck_ratio=0.75,
        t0=5,
        tmult=2,
        min_lr=1e-6,
        label_smoothing=0.01,
        use_implicit_enhancement=True,
        use_hybrid_diffusion=True,
        use_semantic_view=True,
        use_syntax_view=True,
        use_position_view=True,
        use_adaptive_weights=True,
        use_topk=True,
        use_mask_injection=True,
        diffusion_mode="hybrid",
        track_oversmooth=False,
        topk=20,
        ppr_alpha=alpha,
        diffusion_iter=t_diff,
        paper_hparams=False,
        no_instance_cache=False,
        save_test_json=False,
        dump_predictions=False,
    )


def default_cache_path(model_dir: Path) -> Path:
    return model_dir / CACHE_NAME


def save_pred_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_pred_cache(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def run_forward(args) -> dict:
    """GPU/CPU model forward → lists needed by Metric."""
    _patch_deberta_stable_dropout()
    ckpt = Path(args.model_dir) / "berttriplet.pt"
    model = torch.load(str(ckpt), weights_only=False, map_location=args.device)
    _compat_patch_loaded_model(model)
    _compat_remote_deberta_modules(model)
    apply_test_overrides(model, args)
    model.eval()

    external = load_external_features_from_dir(args.external_feature_dir).get("test")
    packs = json.load(open(args.prefix + args.dataset + "/test.json", encoding="utf-8"))
    post_vocab, deprel_vocab, postag_vocab, synpost_vocab = load_dataset_vocabs(
        args.prefix, args.dataset
    )
    instances = load_data_instances(
        packs, post_vocab, deprel_vocab, postag_vocab, synpost_vocab, external, args
    )
    dataset_iter = DataIterator(instances, args)

    all_preds, all_labels, all_lengths = [], [], []
    all_sens_lengths, all_token_ranges = [], []
    with torch.no_grad():
        for i in range(dataset_iter.batch_count):
            batch = dataset_iter.get_batch(i)
            (
                _,
                _,
                tokens,
                lengths,
                masks,
                sens_lens,
                token_ranges,
                _,
                implicit_ids,
                tags,
                word_pair_position,
                word_pair_deprel,
                word_pair_pos,
                word_pair_synpost,
                _,
                external_features,
            ) = batch
            preds = model(
                tokens,
                masks,
                implicit_ids,
                word_pair_position,
                word_pair_deprel,
                word_pair_pos,
                word_pair_synpost,
                external_global_feature=external_features,
            )[-1]
            preds = torch.argmax(F.softmax(preds, dim=-1), dim=3)
            all_preds.append(preds)
            all_labels.append(tags)
            all_lengths.append(lengths)
            all_sens_lengths.extend(sens_lens)
            all_token_ranges.extend(token_ranges)

    return {
        "preds": torch.cat(all_preds, dim=0).cpu().tolist(),
        "labels": torch.cat(all_labels, dim=0).cpu().tolist(),
        "lengths": torch.cat(all_lengths, dim=0).cpu().tolist(),
        "sens_lengths": list(all_sens_lengths),
        "token_ranges": list(all_token_ranges),
    }


def score_lists(args, preds, labels, lengths, sens_lengths, token_ranges):
    legacy = pack(
        utils_legacy.Metric(args, preds, labels, lengths, sens_lengths, token_ranges)
    )
    keepall = pack(
        utils_keepall.Metric(args, preds, labels, lengths, sens_lengths, token_ranges)
    )
    return legacy, keepall


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["electronics", "fashion", "home", "Beauty"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--ppr_alpha", type=float, default=0.15)
    ap.add_argument("--diffusion_iter", type=int, default=10)
    ap.add_argument("--data_prefix", default=str(RELEASE / "data" / "DM"))
    ap.add_argument(
        "--bert_model_path",
        default=str(RELEASE / "data" / "local" / "deberta-v3-base"),
    )
    ap.add_argument("--out_json", default=None)
    ap.add_argument(
        "--cache_path",
        default=None,
        help=f"Prediction cache path (default: <model_dir>/{CACHE_NAME})",
    )
    ap.add_argument(
        "--save_cache",
        action="store_true",
        help="After forward, write pred cache for fast rescoring",
    )
    ap.add_argument(
        "--from_cache",
        action="store_true",
        help="Skip model forward; load preds from cache and only run Metric",
    )
    args_cli = ap.parse_args()

    model_dir = Path(args_cli.model_dir)
    cache_path = Path(args_cli.cache_path) if args_cli.cache_path else default_cache_path(model_dir)

    args = make_args(
        args_cli.dataset,
        args_cli.seed,
        args_cli.ppr_alpha,
        args_cli.diffusion_iter,
        model_dir,
        args_cli.data_prefix,
        args_cli.bert_model_path,
    )

    if args_cli.from_cache:
        if not cache_path.is_file():
            raise SystemExit(f"--from_cache but missing {cache_path}")
        blob = load_pred_cache(cache_path)
        meta = blob.get("meta") or {}
        for key in ("dataset", "seed", "ppr_alpha", "diffusion_iter"):
            if key in meta and getattr(args_cli, key if key != "ppr_alpha" else "ppr_alpha", None) is not None:
                # light consistency check
                expect = meta[key]
                got = getattr(args_cli, key) if key != "diffusion_iter" else args_cli.diffusion_iter
                if key == "ppr_alpha":
                    got = args_cli.ppr_alpha
                if key == "diffusion_iter":
                    got = args_cli.diffusion_iter
                if key == "dataset":
                    got = args_cli.dataset
                if key == "seed":
                    got = args_cli.seed
                if expect != got:
                    print(f"[warn] cache meta {key}={expect} vs cli {got}", flush=True)
        lists = {k: blob[k] for k in ("preds", "labels", "lengths", "sens_lengths", "token_ranges")}
        print(f"[cache] loaded {cache_path}  n={len(lists['preds'])}", flush=True)
    else:
        if not (model_dir / "berttriplet.pt").is_file():
            raise SystemExit(f"missing {model_dir / 'berttriplet.pt'}")
        lists = run_forward(args)
        if args_cli.save_cache or args_cli.cache_path:
            payload = {
                "meta": {
                    "dataset": args_cli.dataset,
                    "seed": args_cli.seed,
                    "ppr_alpha": args_cli.ppr_alpha,
                    "diffusion_iter": args_cli.diffusion_iter,
                    "model_dir": str(model_dir),
                    "format": "iagd_pred_cache_v1",
                },
                **lists,
            }
            save_pred_cache(cache_path, payload)
            print(f"[cache] wrote {cache_path}", flush=True)

    legacy, keepall = score_lists(
        args,
        lists["preds"],
        lists["labels"],
        lists["lengths"],
        lists["sens_lengths"],
        lists["token_ranges"],
    )

    row = {
        "dataset": args.dataset,
        "seed": args.seed,
        "ppr_alpha": args.ppr_alpha,
        "diffusion_iter": args.diffusion_iter,
        "model_dir": str(model_dir),
        "original": legacy,
        "keepall": keepall,
        "pred_cache": str(cache_path) if cache_path.is_file() else None,
        "note": "original = legacy early-break; keepall = release default",
    }
    out = Path(args_cli.out_json) if args_cli.out_json else model_dir / "dual_f1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"EVAL dataset={args.dataset} seed={args.seed} "
        f"legacyF1={legacy['f1_percent']} keepallF1={keepall['f1_percent']} -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
