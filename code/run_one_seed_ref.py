# 只读复测。不改原评测代码，不写模型目录。
# 同一趟前向，分别用原来的 find_triplet 和本目录放开隐式条数的版本算 F1。

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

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
from main import (
    _compat_patch_loaded_model,
    _compat_remote_deberta_modules,
    _patch_deberta_stable_dropout,
    apply_test_overrides,
    load_dataset_vocabs,
    load_external_features_from_dir,
)

spec = importlib.util.spec_from_file_location(
    "utils_keepall", Path(__file__).resolve().parent / "utils.py"
)
utils_keepall = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils_keepall)

JOBS = [
    ("electronics", 49, 0.15, ROOT / "retune/runs/main_5seeds_20261127_122944/electronics/seed49"),
    ("fashion", 49, 0.15, ROOT / "retune/runs/main_5seeds_20261127_122944/fashion/seed49"),
    ("home", 49, 0.15, ROOT / "retune/runs/main_5seeds_20261127_122944/home/seed49"),
    ("Beauty", 5003, 0.22, ROOT / "retune/runs/beauty_focus_20261128/a022/Beauty/seed5003"),
]


def make_args(dataset, seed, alpha, model_dir):
    return Namespace(
        prefix=str(ROOT / "data" / "DM") + "/",
        model_dir=str(model_dir).rstrip("/") + "/",
        task="triplet",
        mode="test",
        dataset=dataset,
        noise_type="none",
        noise_rate=1.0,
        max_sequence_len=512,
        device="cuda",
        bert_model_path=str(CORE / "local" / "deberta-v3-base"),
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
        external_feature_dir=str(ROOT / "data" / "DM" / dataset / "llm_feature"),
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
        diffusion_iter=10,
        paper_hparams=False,
        no_instance_cache=True,
        save_test_json=False,
        dump_predictions=False,
    )


def pack(metric):
    precision, recall, f1, _, _ = metric.score_uniontags_print()
    ie = metric.score_implicit_explicit()
    out = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_percent": round(f1 * 100, 2),
    }
    for cat in ("EE", "IA", "IO", "II"):
        p, r, f, ng, np_ = ie[cat]
        out[cat] = {
            "precision": p,
            "recall": r,
            "f1": f,
            "f1_percent": round(f * 100, 2),
            "n_gold": ng,
            "n_pred": np_,
        }
    return out


def run_one(dataset, seed, alpha, model_dir):
    args = make_args(dataset, seed, alpha, model_dir)
    print(f"\n===== {dataset} seed={seed} alpha={alpha} =====", flush=True)
    _patch_deberta_stable_dropout()
    model = torch.load(
        args.model_dir + "berttriplet.pt", weights_only=False, map_location=args.device
    )
    _compat_patch_loaded_model(model)
    _compat_remote_deberta_modules(model)
    apply_test_overrides(model, args)
    model.eval()

    external = load_external_features_from_dir(args.external_feature_dir).get("test")
    packs = json.load(open(args.prefix + dataset + "/test.json", encoding="utf-8"))
    post_vocab, deprel_vocab, postag_vocab, synpost_vocab = load_dataset_vocabs(
        args.prefix, dataset
    )
    instances = load_data_instances(
        packs, post_vocab, deprel_vocab, postag_vocab, synpost_vocab, external, args
    )
    dataset_iter = DataIterator(instances, args)

    all_preds, all_labels, all_lengths = [], [], []
    all_sens_lengths, all_token_ranges = [], []
    with torch.no_grad():
        for i in range(dataset_iter.batch_count):
            _, _, tokens, lengths, masks, sens_lens, token_ranges, _, implicit_ids, tags, \
                word_pair_position, word_pair_deprel, word_pair_pos, word_pair_synpost, _, external_features = dataset_iter.get_batch(i)
            preds = model(
                tokens, masks, implicit_ids, word_pair_position, word_pair_deprel,
                word_pair_pos, word_pair_synpost, external_global_feature=external_features,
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
    old = pack(utils_orig.Metric(args, preds, labels, lengths, all_sens_lengths, all_token_ranges))
    new = pack(utils_keepall.Metric(args, preds, labels, lengths, all_sens_lengths, all_token_ranges))
    row = {
        "dataset": dataset,
        "seed": seed,
        "ppr_alpha": alpha,
        "model_dir": str(model_dir),
        "original": old,
        "keepall": new,
    }
    print(
        f"original F1={old['f1_percent']:.2f}  goldIA={old['IA']['n_gold']}  "
        f"keepall F1={new['f1_percent']:.2f}  goldIA={new['IA']['n_gold']}  "
        f"predIA={new['IA']['n_pred']}",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return row


def main():
    rows = [run_one(*job) for job in JOBS]
    out = Path(__file__).resolve().parent / "one_seed_f1.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nsaved {out}", flush=True)


if __name__ == "__main__":
    main()
