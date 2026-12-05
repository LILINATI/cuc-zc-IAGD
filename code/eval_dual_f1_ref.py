#!/usr/bin/env python3
"""同一权重：原 utils vs keepall utils 双路 F1；并汇总扩散步节点平均余弦（同质化）。"""
import argparse
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "retune" / "core"
sys.path.insert(0, str(CORE))

import utils as utils_orig
from data import DataIterator, load_data_instances
from prepare_vocab import VocabHelp
import __main__

__main__.VocabHelp = VocabHelp
from main import load_dataset_vocabs, load_external_features_from_dir  # noqa: E402

# 远程 core/main.py 可能偏旧，缺兼容补丁；本地实现兜底
try:
    from main import _compat_patch_loaded_model
except ImportError:
    def _compat_patch_loaded_model(model):
        return model

try:
    from main import _compat_remote_deberta_modules
except ImportError:
    def _compat_remote_deberta_modules(model):
        return model

try:
    from main import _patch_deberta_stable_dropout
except ImportError:
    def _patch_deberta_stable_dropout():
        return None

try:
    from main import apply_test_overrides
except ImportError:
    def apply_test_overrides(model, args):
        for name in (
            "use_implicit_enhancement",
            "use_hybrid_diffusion",
            "use_semantic_view",
            "use_syntax_view",
            "use_position_view",
            "use_mask_injection",
            "use_adaptive_weights",
            "use_topk",
            "track_oversmooth",
            "diffusion_mode",
        ):
            if hasattr(args, name):
                setattr(model, name, getattr(args, name))
        for layer in getattr(model, "gcn_layers", []) or []:
            if hasattr(args, "use_adaptive_weights"):
                layer.use_adaptive_weights = args.use_adaptive_weights
            diff = getattr(layer, "diffusion", None)
            if diff is None:
                continue
            diff.iterations = int(args.diffusion_iter)
            diff.alpha = float(args.ppr_alpha)
            diff.k = int(args.topk)
            if hasattr(diff, "use_topk"):
                diff.use_topk = bool(args.use_topk)
            if hasattr(diff, "diffusion_mode"):
                diff.diffusion_mode = args.diffusion_mode
            if hasattr(diff, "track_oversmooth"):
                diff.track_oversmooth = bool(args.track_oversmooth)
        print(
            f"inference overrides(local): T={args.diffusion_iter} "
            f"alpha={args.ppr_alpha} K={args.topk} track={args.track_oversmooth}"
        )

spec = importlib.util.spec_from_file_location(
    "utils_keepall", Path(__file__).resolve().parent / "utils.py"
)
utils_keepall = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils_keepall)


def pack(metric):
    precision, recall, f1, _, _ = metric.score_uniontags_print()
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f1_percent": round(float(f1) * 100, 2),
    }


def make_args(dataset, seed, alpha, t_diff, model_dir, data_prefix, bert_path, track_os):
    return Namespace(
        prefix=str(data_prefix).rstrip("/") + "/",
        model_dir=str(model_dir).rstrip("/") + "/",
        task="triplet",
        mode="test",
        dataset=dataset,
        noise_type="none",
        noise_rate=1.0,
        max_sequence_len=512,
        device="cuda",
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
        track_oversmooth=track_os,
        topk=20,
        ppr_alpha=alpha,
        diffusion_iter=t_diff,
        paper_hparams=False,
        no_instance_cache=False,
        save_test_json=False,
        dump_predictions=False,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ppr_alpha", type=float, required=True)
    ap.add_argument("--diffusion_iter", type=int, required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_prefix", default=str(ROOT / "data" / "DM"))
    ap.add_argument("--bert_model_path", default=str(CORE / "local" / "deberta-v3-base"))
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--track_oversmooth", type=int, default=1)
    args_cli = ap.parse_args()

    args = make_args(
        args_cli.dataset,
        args_cli.seed,
        args_cli.ppr_alpha,
        args_cli.diffusion_iter,
        args_cli.model_dir,
        args_cli.data_prefix,
        args_cli.bert_model_path,
        bool(args_cli.track_oversmooth),
    )
    _patch_deberta_stable_dropout()
    model = torch.load(
        args.model_dir + "berttriplet.pt", weights_only=False, map_location=args.device
    )
    _compat_patch_loaded_model(model)
    _compat_remote_deberta_modules(model)
    apply_test_overrides(model, args)
    model.eval()
    model.oversmooth_metrics = {"layer_sims_batches": []}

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
            ) = dataset_iter.get_batch(i)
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

    preds = torch.cat(all_preds, dim=0).cpu().tolist()
    labels = torch.cat(all_labels, dim=0).cpu().tolist()
    lengths = torch.cat(all_lengths, dim=0).cpu().tolist()
    old = pack(
        utils_orig.Metric(args, preds, labels, lengths, all_sens_lengths, all_token_ranges)
    )
    new = pack(
        utils_keepall.Metric(
            args, preds, labels, lengths, all_sens_lengths, all_token_ranges
        )
    )

    oversmooth = None
    batches = getattr(model, "oversmooth_metrics", {}).get("layer_sims_batches") or []
    if batches:
        max_t = max(len(b) for b in batches)
        mean_curve = []
        for t in range(max_t):
            vals = [b[t] for b in batches if len(b) > t]
            mean_curve.append(float(np.mean(vals)) if vals else 0.0)
        oversmooth = {
            "mean_pairwise_cosine_by_step": mean_curve,
            "num_batches": len(batches),
            "diffusion_iter": args.diffusion_iter,
            "ppr_alpha": args.ppr_alpha,
            "topk": args.topk,
            "delta_first_last": float(mean_curve[-1] - mean_curve[0]) if len(mean_curve) >= 2 else None,
        }
        os_path = Path(args.model_dir) / f"oversmooth_{args.dataset}.json"
        os_path.write_text(json.dumps(oversmooth, indent=2), encoding="utf-8")

    row = {
        "dataset": args.dataset,
        "seed": args.seed,
        "ppr_alpha": args.ppr_alpha,
        "diffusion_iter": args.diffusion_iter,
        "model_dir": args.model_dir,
        "original": old,
        "keepall": new,
        "oversmooth": oversmooth,
    }
    out = Path(args_cli.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cos = None if not oversmooth else oversmooth["mean_pairwise_cosine_by_step"]
    print(
        f"DUAL dataset={args.dataset} T={args.diffusion_iter} "
        f"origF1={old['f1_percent']:.2f} keepallF1={new['f1_percent']:.2f} "
        f"cos0={None if not cos else round(cos[0],4)} cosT={None if not cos else round(cos[-1],4)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
