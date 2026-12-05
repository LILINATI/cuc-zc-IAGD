#coding utf-8

import json, os, csv
import random
import argparse
import time
import torch
import torch.nn.functional as F
from torch import optim
from tqdm import trange
from torch.utils.tensorboard import SummaryWriter

from data import load_data_instances, DataIterator, label2id
from model import EMCGCN
import utils

# 添加布尔值解析辅助函数
def str2bool(v):
    """将字符串转换为布尔值，用于argparse"""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def _jsonable(v):
    return isinstance(v, (str, int, float, bool, type(None), list, dict))


import numpy as np

from prepare_vocab import VocabHelp
#from transformers.optimization import AdamW
#from transformers import AdamW
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from transformers import get_cosine_with_hard_restarts_schedule_with_warmup
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

def load_or_build_vocab(vocab_path, data_dir=None, kind='post'):
    """加载词表；若缺失则从数据目录现建（兼容 D1/D2 缺 vocab_post/postag）。"""
    if os.path.exists(vocab_path):
        return VocabHelp.load_vocab(vocab_path)
    print(f"警告: 词表不存在 {vocab_path}，尝试从数据自动构建 ({kind})")
    from collections import Counter
    counter = Counter()
    packs = []
    if data_dir:
        for split in ('train.json', 'dev.json', 'test.json'):
            fp = os.path.join(data_dir, split)
            if os.path.exists(fp):
                packs.extend(json.load(open(fp, encoding='utf-8')))
    if kind == 'post':
        for p in packs:
            tokens = p['sentence'].split()
            n = len(tokens)
            for i in range(n):
                for j in range(n):
                    counter[abs(i - j)] += 1
    elif kind == 'postag':
        for p in packs:
            tags = p.get('postag', [])
            n = len(tags)
            for i in range(n):
                for j in range(n):
                    counter[tuple(sorted([tags[i], tags[j]]))] += 1
    else:
        counter['<dummy>'] += 1
    vocab = VocabHelp(counter, specials=['<pad>', '<unk>'])
    try:
        os.makedirs(os.path.dirname(vocab_path) or '.', exist_ok=True)
        vocab.save_vocab(vocab_path)
        print(f"已写入词表: {vocab_path}")
    except Exception as e:
        print(f"词表落盘失败（仍可本进程使用）: {e}")
    return vocab


def load_dataset_vocabs(prefix, dataset):
    data_dir = prefix + dataset
    post_vocab = load_or_build_vocab(data_dir + '/vocab_post.vocab', data_dir, 'post')
    deprel_vocab = VocabHelp.load_vocab(data_dir + '/vocab_deprel.vocab')
    postag_vocab = load_or_build_vocab(data_dir + '/vocab_postag.vocab', data_dir, 'postag')
    synpost_vocab = VocabHelp.load_vocab(data_dir + '/vocab_synpost.vocab')
    return post_vocab, deprel_vocab, postag_vocab, synpost_vocab


def load_external_features_from_dir(feature_dir):
    """从文件夹加载所有外部特征文件"""
    if not feature_dir or not os.path.exists(feature_dir):
        print(f"警告: 外部特征文件夹不存在: {feature_dir}")
        return {}
    
    # 定义预期的文件名
    expected_files = {
        'train': 'train_ext.json',
        'dev': 'dev_ext.json', 
        'test': 'test_ext.json'
    }
    
    external_features = {}
    
    for mode, filename in expected_files.items():
        file_path = os.path.join(feature_dir, filename)
        if not os.path.exists(file_path):
            print(f"警告: 外部特征文件不存在: {file_path}")
            external_features[mode] = None
            continue
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                features = json.load(f)
            external_features[mode] = features
            print(f"成功加载外部特征: {file_path}, 样本数: {len(features)}")
        except Exception as e:
            print(f"加载外部特征失败 {file_path}: {e}")
            external_features[mode] = None
    
    return external_features

def add_gradient_noise(model, epoch, scale, decay_exponent):
#向 model 的所有 grad 中加噪声。
    # 计算当前噪声标准差
    sigma = scale / ( (1 + epoch) ** decay_exponent )
    for p in model.parameters():
        if p.grad is not None:
            p.grad.add_(torch.randn_like(p.grad) * sigma)

def get_bert_optimizer(model, args):
    # # Prepare optimizer and schedule (linear warmup and decay)
    no_decay = ['bias', 'LayerNorm.weight']
    diff_part = ["bert.embeddings", "bert.encoder"]

    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if
                    not any(nd in n for nd in no_decay) and any(nd in n for nd in diff_part)],
            "weight_decay": args.weight_decay,
            "lr": args.bert_lr
        },
        {
            "params": [p for n, p in model.named_parameters() if
                    any(nd in n for nd in no_decay) and any(nd in n for nd in diff_part)],
            "weight_decay": 0.0,
            "lr": args.bert_lr
        },
        {
            "params": [p for n, p in model.named_parameters() if
                    not any(nd in n for nd in no_decay) and not any(nd in n for nd in diff_part)],
            "weight_decay": args.weight_decay,
            "lr": args.learning_rate
        },
        {
            "params": [p for n, p in model.named_parameters() if
                    any(nd in n for nd in no_decay) and not any(nd in n for nd in diff_part)],
            "weight_decay": 0.0,
            "lr": args.learning_rate
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, eps=args.adam_epsilon)
    #optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    return optimizer

def train(args):
    tb_log_dir = os.path.join(args.model_dir, "runs", f"{args.task}_{int(time.time())}")
    writer = SummaryWriter(log_dir=tb_log_dir)

    # load dataset
    train_sentence_packs = json.load(open(args.prefix + args.dataset + '/train.json', encoding='utf-8'))
    random.shuffle(train_sentence_packs)
    dev_sentence_packs = json.load(open(args.prefix + args.dataset + '/dev.json', encoding='utf-8'))
    test_sentence_packs = json.load(open(args.prefix + args.dataset + '/test.json', encoding='utf-8'))

    post_vocab, deprel_vocab, postag_vocab, synpost_vocab = load_dataset_vocabs(
        args.prefix, args.dataset)
    args.post_size = len(post_vocab)
    args.deprel_size = len(deprel_vocab)
    args.postag_size = len(postag_vocab)
    args.synpost_size = len(synpost_vocab)

    print("正在加载外部特征...")
    external_features = load_external_features_from_dir(args.external_feature_dir)
    if not args.use_implicit_enhancement:
        print("消融实验：外部特征已加载，但在模型中不使用（use_implicit_enhancement=False）")

    instances_train = load_data_instances(
        train_sentence_packs, post_vocab, deprel_vocab, postag_vocab, synpost_vocab,
        external_features.get('train'), args, cache_split='train')
    instances_dev = load_data_instances(
        dev_sentence_packs, post_vocab, deprel_vocab, postag_vocab, synpost_vocab,
        external_features.get('dev'), args, cache_split='dev')
    random.shuffle(instances_train)
    instances_test = load_data_instances(
        test_sentence_packs, post_vocab, deprel_vocab, postag_vocab, synpost_vocab,
        external_features.get('test'), args, cache_split='test')
    testset = DataIterator(instances_test, args)
    
    trainset = DataIterator(instances_train, args)
    devset = DataIterator(instances_dev, args)

    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)
    model = EMCGCN(args).to(args.device)
    optimizer = get_bert_optimizer(model, args)
    # 计算总步数
    num_train_steps = trainset.batch_count * args.epochs
    # 前 10% 的步数用于 Warmup
    num_warmup_steps = int(0.1 * num_train_steps)
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_train_steps
    )
    '''
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=args.t0,           # 例如 args.t0=10
        T_mult=args.tmult,     # 例如 args.tmult=2
        eta_min=args.min_lr    # 例如 args.min_lr=1e-6
    )
    '''
    weight = torch.zeros(args.class_num).float().cuda()
    weight[0] = 1.0
    weight[1:7] = 1.0
    weight[7:] = 2.0
    print(weight)

    best_joint_f1 = 0
    best_joint_epoch = 0
    train_losses = []
    dev_f1s = []
    # retune: 与原库不同 —— 按 best-dev 同步记录同 epoch 的 test（原库 best_test_* 实际是末轮）
    best_ckpt_test = {}
    last_epoch_test = {}
    test_precisions = []  # 修复：定义测试精度列表
    test_recalls = []     # 修复：定义测试召回列表
    test_f1s = []  # 存储每轮测试F1

    # 开训即落盘全量超参，便于对照
    os.makedirs(args.model_dir, exist_ok=True)
    with open(os.path.join(args.model_dir, 'run_config.json'), 'w', encoding='utf-8') as f:
        json.dump({k: (v if _jsonable(v) else str(v)) for k, v in vars(args).items()}, f, indent=2, ensure_ascii=False)
    
    for i in range(args.epochs):
        print('Epoch:{}'.format(i))

        optimizer.zero_grad()
        for j in trange(trainset.batch_count):
            _, sentences, tokens, lengths, masks, _, _, aspect_tags, implicit_ids, tags, word_pair_position, \
            word_pair_deprel, word_pair_pos, word_pair_synpost, tags_symmetry, external_features_batch = trainset.get_batch(j)
            tags_flatten = tags.reshape([-1])
            tags_symmetry_flatten = tags_symmetry.reshape([-1])
            if args.relation_constraint:
                predictions = model(tokens, masks, implicit_ids, word_pair_position, word_pair_deprel, word_pair_pos, word_pair_synpost, external_global_feature=external_features_batch)
                biaffine_pred, deprel_pred, synpost, final_pred = predictions[0], predictions[1], predictions[2], predictions[3]
                l_ba = 0.10 * F.cross_entropy(biaffine_pred.reshape([-1, biaffine_pred.shape[3]]), tags_symmetry_flatten, ignore_index=-1)
                #l_rpd = 0.01 * F.cross_entropy(post_pred.reshape([-1, post_pred.shape[3]]), tags_symmetry_flatten, ignore_index=-1)
                l_dep = 0.01 * F.cross_entropy(deprel_pred.reshape([-1, deprel_pred.shape[3]]), tags_symmetry_flatten, ignore_index=-1)
                #l_psc = 0.01 * F.cross_entropy(postag.reshape([-1, postag.shape[3]]), tags_symmetry_flatten, ignore_index=-1)
                l_tbd = 0.01 * F.cross_entropy(synpost.reshape([-1, synpost.shape[3]]), tags_symmetry_flatten, ignore_index=-1)

                if args.symmetry_decoding:
                    l_p = F.cross_entropy(final_pred.reshape([-1, final_pred.shape[3]]), tags_symmetry_flatten, weight=weight, ignore_index=-1)
                else:
                    l_p = F.cross_entropy(final_pred.reshape([-1, final_pred.shape[3]]), tags_flatten, weight=weight, ignore_index=-1)

                loss = l_p
            else:
                preds = model(tokens, masks, implicit_ids, word_pair_position, word_pair_deprel, word_pair_pos, word_pair_synpost, external_global_feature=external_features_batch)[-1]
                preds_flatten = preds.reshape([-1, preds.shape[3]])
                if args.symmetry_decoding:
                    loss = F.cross_entropy(preds_flatten, tags_symmetry_flatten, weight=weight, ignore_index=-1)
                else:
                    loss = F.cross_entropy(preds_flatten, tags_flatten, weight=weight, ignore_index=-1)

            loss = loss / args.accumulation_steps  # 梯度累积
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            if (j + 1) % args.accumulation_steps == 0 or j == trainset.batch_count - 1:
                optimizer.step()
                scheduler.step()  # 必须在这里更新步数
                optimizer.zero_grad()
             
            global_step = i * trainset.batch_count + j
            writer.add_scalar("train/loss", loss.item(), global_step)
            train_losses.append(loss.item())
            
        #scheduler.step()
        #current_lr = scheduler.get_last_lr()[0]
        #writer.add_scalar("train/lr", current_lr, i)
        #print(f"[Epoch {i:2d}] lr = {current_lr:.6e}")

        joint_precision, joint_recall, joint_f1 = eval(model, devset, args)

        writer.add_scalar("dev/precision", joint_precision, i)
        writer.add_scalar("dev/recall", joint_recall, i)
        writer.add_scalar("dev/f1", joint_f1, i)
        dev_f1s.append(joint_f1)

        # 测试集评估
        test_precision, test_recall, test_f1 = eval(model, testset, args)
        test_precisions.append(test_precision)  # 修复：添加精度
        test_recalls.append(test_recall)         # 修复：添加召回
        test_f1s.append(test_f1)                # 添加F1
        writer.add_scalar("test/precision", test_precision, i)
        writer.add_scalar("test/recall", test_recall, i)
        writer.add_scalar("test/f1", test_f1, i)

        last_epoch_test = {
            'precision': test_precision,
            'recall': test_recall,
            'f1': test_f1,
            'epoch': i,
        }
        if joint_f1 > best_joint_f1:
            model_path = args.model_dir + 'bert' + args.task + '.pt'
            torch.save(model, model_path)
            best_joint_f1 = joint_f1
            best_joint_epoch = i
            best_ckpt_test = {
                'precision': test_precision,
                'recall': test_recall,
                'f1': test_f1,
                'epoch': i,
            }
        print('best epoch: {}\tbest dev {} f1: {:.5f}\n\n'.format(best_joint_epoch, args.task, best_joint_f1))
        print(f'test results - P: {test_precision:.5f}, R: {test_recall:.5f}, F1: {test_f1:.5f}\n')
    # 关闭TensorBoard writer
    writer.close()
    
    print("\n训练完成!")
    metric_name = "Triplet F1"
    best_epoch_display = best_joint_epoch + 1  # 从1开始显示
    print(f"最佳模型: Epoch {best_epoch_display}, Dev {metric_name} = {best_joint_f1:.5f}")
    
    # 打印 best-dev 同 epoch 的 test（正式上报口径）；同时保留末轮对照原库日志
    print("\n===== Best-Dev Checkpoint Test Results =====")
    print(f"Epoch: {best_ckpt_test.get('epoch', best_joint_epoch) + 1}")
    print(f"Precision: {best_ckpt_test.get('precision', 0):.5f}")
    print(f"Recall: {best_ckpt_test.get('recall', 0):.5f}")
    print(f"F1: {best_ckpt_test.get('f1', 0):.5f}")
    print("\n===== Last-Epoch Test Results (legacy-compatible) =====")
    print(f"Epoch: {last_epoch_test.get('epoch', args.epochs - 1) + 1}")
    print(f"Precision: {last_epoch_test.get('precision', 0):.5f}")
    print(f"Recall: {last_epoch_test.get('recall', 0):.5f}")
    print(f"F1: {last_epoch_test.get('f1', 0):.5f}")

    # 将训练过程的指标保存到本地，方便后续使用 matplotlib 画图
    metrics_record = {
        'train_losses': train_losses,
        'dev_f1s': dev_f1s,
        'test_f1s': test_f1s,
        'test_precisions': test_precisions,
        'test_recalls': test_recalls,
        'best_epoch': best_joint_epoch,
        'best_dev_f1': best_joint_f1,
        # 正式口径：best-dev 同 epoch 的 test
        'best_ckpt_test_f1': best_ckpt_test.get('f1'),
        'best_ckpt_test': best_ckpt_test,
        # 兼容原库字段名（原库实为末轮）；另存 last_epoch_* 避免混淆
        'best_test_f1': best_ckpt_test.get('f1'),
        'last_epoch_test_f1': last_epoch_test.get('f1'),
        'last_epoch_test': last_epoch_test,
        'pipeline': 'retune',
        'config': {
            'dataset': args.dataset,
            'task': args.task,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'bert_lr': args.bert_lr,
            'seed': args.seed,
            'topk': args.topk,
            'ppr_alpha': args.ppr_alpha,
            'diffusion_iter': args.diffusion_iter,
            'use_implicit_enhancement': args.use_implicit_enhancement,
            'use_hybrid_diffusion': args.use_hybrid_diffusion,
            'use_semantic_view': args.use_semantic_view,
            'use_syntax_view': args.use_syntax_view,
            'use_position_view': args.use_position_view,
            'use_adaptive_weights': args.use_adaptive_weights,
            'use_topk': args.use_topk,
            'use_mask_injection': args.use_mask_injection,
            'diffusion_mode': args.diffusion_mode,
            'accumulation_steps': args.accumulation_steps,
            'noise_scale': args.noise_scale,
        }
    }
    
    # 根据当前的数据集名称命名文件
    record_file = os.path.join(args.model_dir, f'training_metrics_{args.dataset}.json')
    with open(record_file, 'w', encoding='utf-8') as f:
        json.dump(metrics_record, f, indent=4)
    print(f"训练指标已保存至: {record_file}")
    print(f"TensorBoard日志: {tb_log_dir}")

def eval(model, dataset, args, FLAG=False):
    model.eval()
    use_cuda = str(getattr(args, 'device', '')).startswith('cuda') and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    model.oversmooth_metrics = {'layer_sims_batches': []}
    if hasattr(model, 'analysis_metrics'):
        model.analysis_metrics = {'bert_norm': [], 'llm_norm': [], 'llm_ratio': [], 'cos_sim': []}
    with torch.no_grad():
        all_ids = []
        all_sentences = []
        all_preds = []
        all_labels = []
        all_lengths = []
        all_sens_lengths = []
        all_token_ranges = []
        forward_s = 0.0
        for i in range(dataset.batch_count):
            sentence_ids, sentences, tokens, lengths, masks, sens_lens, token_ranges, aspect_tags, implicit_ids, tags, \
            word_pair_position, word_pair_deprel, word_pair_pos, word_pair_synpost, tags_symmetry, external_features = dataset.get_batch(i)
            
            if hasattr(args, 'noise_type') and args.noise_type != 'none':
                noise_rate = getattr(args, 'noise_rate', 1.0)
                
                # 获取总特征数量，计算需要破坏的数量
                flat_features = external_features.view(-1, external_features.size(-1)).clone()
                num_features = flat_features.size(0)
                num_corrupt = int(num_features * noise_rate)
                
                if num_corrupt > 0:
                    # 随机选择要破坏的索引
                    indices_to_corrupt = torch.randperm(num_features)[:num_corrupt]
                    
                    if args.noise_type == 'shuffle':
                        # 仅打乱被选中的这些特征片段
                        shuffled_indices = indices_to_corrupt[torch.randperm(num_corrupt)]
                        flat_features[indices_to_corrupt] = flat_features[shuffled_indices]
                        
                    elif args.noise_type == 'random':
                        # 仅被选中的特征被替换为其均值方差的高斯噪声
                        mean = flat_features.mean()
                        std = flat_features.std()
                        noise_tensor = torch.randn(num_corrupt, flat_features.size(-1), device=flat_features.device) * std + mean
                        flat_features[indices_to_corrupt] = noise_tensor
                        
                external_features = flat_features.view(external_features.size())

            if use_cuda:
                torch.cuda.synchronize()
            t_forward = time.perf_counter()
            preds = model(tokens, masks, implicit_ids, word_pair_position, word_pair_deprel, word_pair_pos, word_pair_synpost, external_global_feature=external_features)[-1]
            if use_cuda:
                torch.cuda.synchronize()
            forward_s += time.perf_counter() - t_forward
            preds = F.softmax(preds, dim=-1)
            preds = torch.argmax(preds, dim=3)
            all_preds.append(preds)
            all_labels.append(tags)
            all_lengths.append(lengths)
            all_sens_lengths.extend(sens_lens)
            all_token_ranges.extend(token_ranges)
            all_ids.extend(sentence_ids)
            all_sentences.extend(sentences)

        all_preds = torch.cat(all_preds, dim=0).cpu().tolist()
        all_labels = torch.cat(all_labels, dim=0).cpu().tolist()
        all_lengths = torch.cat(all_lengths, dim=0).cpu().tolist()

        metric = utils.Metric(args, all_preds, all_labels, all_lengths, all_sens_lengths, all_token_ranges, ignore_index=-1)
        precision, recall, f1, all_golden_result, all_predicted_result= metric.score_uniontags_print()
        aspect_results = metric.score_aspect()
        opinion_results = metric.score_opinion()
        print('Aspect term\tP:{:.5f}\tR:{:.5f}\tF1:{:.5f}'.format(aspect_results[0], aspect_results[1],
                                                                  aspect_results[2]))
        print('Opinion term\tP:{:.5f}\tR:{:.5f}\tF1:{:.5f}'.format(opinion_results[0], opinion_results[1],
                                                                   opinion_results[2]))
        print(args.task + '\t\tP:{:.5f}\tR:{:.5f}\tF1:{:.5f}\n'.format(precision, recall, f1))

        # 隐式 vs 显式场景细分评估
        if args.task == 'triplet':
            ie_results = metric.score_implicit_explicit()
            label_map = {
                'EE': '显式方面+显式观点 (EE)',
                'IA': '隐式方面+显式观点 (IA)',
                'IO': '显式方面+隐式观点 (IO)',
                'II': '隐式方面+隐式观点 (II)',
            }
            print('--- Implicit / Explicit Breakdown ---')
            print('{:<28} {:>6}  {:>6}  {:>8} {:>8} {:>8}'.format(
                'Category', 'Gold', 'Pred', 'P', 'R', 'F1'))
            for cat in ['EE', 'IA', 'IO', 'II']:
                p_, r_, f1_, n_gold, n_pred = ie_results[cat]
                print('{:<28} {:>6}  {:>6}  {:>8.5f} {:>8.5f} {:>8.5f}'.format(
                    label_map[cat], n_gold, n_pred, p_, r_, f1_))
            print()

        n_sent = max(len(all_ids), 1)
        ms_per = forward_s * 1000.0 / n_sent
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else 0.0
        n_params = sum(p.numel() for p in model.parameters())
        print(f"INFER_TIME_MS_PER_SENT {ms_per:.4f} N {len(all_ids)} FORWARD_S {forward_s:.3f}")
        print(f"PEAK_GPU_MB {peak_mb:.1f}")
        print(f"N_PARAMS {n_params}")

        if getattr(args, 'save_test_json', False) or getattr(args, 'dump_predictions', False):
            ie_payload = {}
            if args.task == 'triplet':
                for cat in ['EE', 'IA', 'IO', 'II']:
                    p_, r_, f1_, n_gold, n_pred = ie_results[cat]
                    ie_payload[cat] = {
                        'precision': float(p_),
                        'recall': float(r_),
                        'f1': float(f1_),
                        'n_gold': int(n_gold),
                        'n_pred': int(n_pred),
                    }
            metrics_payload = {
                'dataset': args.dataset,
                'precision': float(precision),
                'recall': float(recall),
                'f1': float(f1),
                'precision_percent': round(float(precision) * 100, 2),
                'recall_percent': round(float(recall) * 100, 2),
                'f1_percent': round(float(f1) * 100, 2),
                'n_sentences': len(all_ids),
                'forward_s': float(forward_s),
                'ms_per_sentence': float(ms_per),
                'peak_gpu_mb': float(peak_mb),
                'n_params': int(n_params),
                'diffusion_iter': int(getattr(args, 'diffusion_iter', 0)),
                'ppr_alpha': float(getattr(args, 'ppr_alpha', 0)),
                'topk': int(getattr(args, 'topk', 0)),
                'use_semantic_view': bool(args.use_semantic_view),
                'use_syntax_view': bool(args.use_syntax_view),
                'use_position_view': bool(args.use_position_view),
                'use_adaptive_weights': bool(args.use_adaptive_weights),
                'use_topk': bool(args.use_topk),
                'use_mask_injection': bool(args.use_mask_injection),
                'implicit_explicit': ie_payload,
            }
            metrics_path = os.path.join(args.model_dir, 'test_metrics.json')
            with open(metrics_path, 'w', encoding='utf-8') as f:
                json.dump(metrics_payload, f, indent=2)
            print(f'saved: {metrics_path}')

        if getattr(args, 'dump_predictions', False):
            records = []
            for i, sid in enumerate(all_ids):
                gold = [[int(x) for x in t] for t in all_golden_result[i]]
                pred = [[int(x) for x in t] for t in all_predicted_result[i]]
                sen_len = int(all_sens_lengths[i])
                records.append({
                    'id': sid,
                    'sen_length': sen_len,
                    'sep_pos': sen_len + 1,
                    'gold': gold,
                    'pred': pred,
                })
            pred_path = os.path.join(args.model_dir, 'predictions.json')
            with open(pred_path, 'w', encoding='utf-8') as f:
                json.dump(records, f)
            print(f'saved: {pred_path}')

        if FLAG:
            metric.tagReport()

        import numpy as np
        if hasattr(model, 'analysis_metrics') and len(model.analysis_metrics['bert_norm']) > 0:
            avg_bert_norm = np.mean(model.analysis_metrics['bert_norm'])
            avg_llm_norm = np.mean(model.analysis_metrics['llm_norm'])
            avg_llm_ratio = np.mean(model.analysis_metrics['llm_ratio'])
            avg_cos_sim = np.mean(model.analysis_metrics['cos_sim'])
            
            print('\n--- LLM Prior Knowledge Contribution Analysis ---')
            print(f'Average BERT Norm: {avg_bert_norm:.4f}')
            print(f'Average LLM Norm:  {avg_llm_norm:.4f}')
            print(f'Average LLM Ratio: {avg_llm_ratio:.2f}%')
            print(f'Average Cosine Sim:{avg_cos_sim:.4f}\n')
            
            # 将收集到的一批统计数据保存到 JSON 记录里
            llm_log_file = os.path.join(args.model_dir, f'llm_contribution_{args.dataset}.json')
            log_data = []
            if os.path.exists(llm_log_file):
                with open(llm_log_file, 'r', encoding='utf-8') as f:
                    try:
                        log_data = json.load(f)
                    except json.JSONDecodeError:
                        log_data = []
                        
            log_data.append({
                'bert_norm': float(avg_bert_norm),
                'llm_norm': float(avg_llm_norm),
                'llm_ratio': float(avg_llm_ratio),
                'cos_sim': float(avg_cos_sim),
                'f1_score': f1  # 顺便记录这一轮的 F1 用于相关性分析
            })
            
            with open(llm_log_file, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, indent=4)
            
            # 清空缓存以便下一次 eval 使用
            model.analysis_metrics = {'bert_norm': [], 'llm_norm': [], 'llm_ratio': [], 'cos_sim': []}

        # 过平滑：汇总各 batch 扩散步上的平均节点余弦相似度
        if hasattr(model, 'oversmooth_metrics') and model.oversmooth_metrics.get('layer_sims_batches'):
            batches = model.oversmooth_metrics['layer_sims_batches']
            max_t = max(len(b) for b in batches)
            mean_curve = []
            for t in range(max_t):
                vals = [b[t] for b in batches if len(b) > t]
                mean_curve.append(float(np.mean(vals)) if vals else 0.0)
            os_path = os.path.join(args.model_dir, f'oversmooth_{args.dataset}.json')
            os_payload = {
                'mean_pairwise_cosine_by_step': mean_curve,
                'num_batches': len(batches),
                'diffusion_iter': getattr(args, 'diffusion_iter', None),
                'diffusion_mode': getattr(args, 'diffusion_mode', 'hybrid'),
                'topk': getattr(args, 'topk', None),
                'ppr_alpha': getattr(args, 'ppr_alpha', None),
                'f1': float(f1),
            }
            with open(os_path, 'w', encoding='utf-8') as f:
                json.dump(os_payload, f, indent=4)
            print('\n--- Over-smoothing (mean pairwise cosine) ---')
            print('steps:', ', '.join(f'{v:.4f}' for v in mean_curve))
            print(f'saved: {os_path}\n')
            model.oversmooth_metrics = {'layer_sims_batches': []}

        '''
        # 将结果保存到文件
        with open("../savemodel/res14_true.txt", "w", encoding="utf-8") as file: 
            for i in range(len(all_ids)):
                file.write(f"Sentence ID: {all_ids[i]}\n")
                file.write(f"Sentence: {all_sentences[i]}\n")
                file.write("Golden Triplets:\n")
                for triplet in all_golden_result[i]:
                    file.write(f"{triplet}\n")
                file.write("\n")
        with open("../savemodel/res14_pred.txt", "w", encoding="utf-8") as file: 
            for i in range(len(all_ids)):
                file.write(f"Sentence ID: {all_ids[i]}\n")
                file.write(f"Sentence: {all_sentences[i]}\n")
                #file.write("Golden Triplets:\n")
                #for triplet in all_golden_result[i]:
                    #file.write(f"{triplet}\n")
                file.write("Predicted Triplets:\n")
                for triplet in all_predicted_result[i]:
                    file.write(f"{triplet}\n")
                file.write("\n")
        '''
    model.train()
    return precision, recall, f1


def apply_test_overrides(model, args):
    """把本次测试命令的 T / α / K / 视图开关写进已加载模块。

    torch.load 会恢复训练时写在模块上的普通属性，CLI 默认值不会自动盖掉它们。
    只在 mode=test 里调用，避免训练中途改结构。
    """
    for name in (
        'use_implicit_enhancement',
        'use_hybrid_diffusion',
        'use_semantic_view',
        'use_syntax_view',
        'use_position_view',
        'use_mask_injection',
        'use_adaptive_weights',
        'use_topk',
        'track_oversmooth',
        'diffusion_mode',
    ):
        if hasattr(args, name):
            setattr(model, name, getattr(args, name))

    for layer in getattr(model, 'gcn_layers', []) or []:
        if hasattr(args, 'use_adaptive_weights'):
            layer.use_adaptive_weights = args.use_adaptive_weights
        diff = getattr(layer, 'diffusion', None)
        if diff is None:
            continue
        diff.iterations = int(args.diffusion_iter)
        diff.alpha = float(args.ppr_alpha)
        diff.k = int(args.topk)
        diff.use_topk = bool(args.use_topk)
        diff.diffusion_mode = args.diffusion_mode
        diff.track_oversmooth = bool(args.track_oversmooth)

    print(
        "inference overrides: "
        f"T={args.diffusion_iter} alpha={args.ppr_alpha} K={args.topk} "
        f"use_topk={args.use_topk} sem={args.use_semantic_view} "
        f"syn={args.use_syntax_view} pos={args.use_position_view} "
        f"adapt={args.use_adaptive_weights} mask={args.use_mask_injection} "
        f"implicit={args.use_implicit_enhancement} track={args.track_oversmooth}"
    )


def _compat_remote_deberta_modules(model):
    """旧版 DeBERTa 权重没有新代码里的可选子模块。缺的按关闭处理。"""
    for mod in model.modules():
        if mod.__class__.__name__ != "DebertaV2Embeddings":
            continue
        if not hasattr(mod, "token_type_embeddings"):
            mod.token_type_embeddings = None
        if not hasattr(mod, "embed_proj"):
            mod.embed_proj = None
        if not hasattr(mod, "position_biased_input"):
            mod.position_biased_input = getattr(mod, "position_embeddings", None) is not None
        if not hasattr(mod, "position_ids") and getattr(mod, "position_embeddings", None) is not None:
            n = mod.position_embeddings.num_embeddings
            mod.register_buffer("position_ids", torch.arange(n).expand(1, -1), persistent=False)


def _compat_patch_loaded_model(model):
    """旧 checkpoint 缺新消融字段时补默认值（与当年训练行为一致）。"""
    defaults = {
        'use_mask_injection': True,
        'use_semantic_view': True,
        'use_syntax_view': True,
        'use_position_view': True,
        'use_adaptive_weights': True,
        'use_topk': True,
        'diffusion_mode': 'hybrid',
        'track_oversmooth': False,
    }
    for k, v in defaults.items():
        if not hasattr(model, k):
            setattr(model, k, v)
    for layer in getattr(model, 'gcn_layers', []) or []:
        if not hasattr(layer, 'use_adaptive_weights'):
            setattr(layer, 'use_adaptive_weights', True)
        if not hasattr(layer, '_track_os'):
            setattr(layer, '_track_os', False)
        diff = getattr(layer, 'diffusion', None)
        if diff is not None:
            if not hasattr(diff, 'use_topk'):
                setattr(diff, 'use_topk', True)
            if not hasattr(diff, 'diffusion_mode'):
                setattr(diff, 'diffusion_mode', 'hybrid')
            if not hasattr(diff, 'track_oversmooth'):
                setattr(diff, 'track_oversmooth', False)


def _patch_deberta_stable_dropout():
    """远程 checkpoint 用旧版 DeBERTa 的 StableDropout 序列化。评测时该层处于 eval，直接返回输入。"""
    import transformers.models.deberta_v2.modeling_deberta_v2 as deberta_v2
    if hasattr(deberta_v2, "StableDropout"):
        return

    class StableDropout(torch.nn.Module):
        def __init__(self, drop_prob):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            if self.training and self.drop_prob > 0:
                return torch.nn.functional.dropout(x, self.drop_prob, True)
            return x

        def clear_context(self):
            return None

        def init_context(self, reuse_mask=True, scale=1):
            return None

    deberta_v2.StableDropout = StableDropout


def test(args):
    print("Evaluation on testset:")
    _patch_deberta_stable_dropout()
    model_path = args.model_dir + 'bert' + args.task + '.pt'
    #model = torch.load(model_path).to(args.device)
    model = torch.load(model_path, weights_only=False, map_location=args.device)
    _compat_patch_loaded_model(model)
    _compat_remote_deberta_modules(model)
    # ckpt may pickle args.device=cuda; keep CLI device for CPU-only hosts
    if hasattr(model, "args"):
        model.args.device = args.device
    apply_test_overrides(model, args)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"N_PARAMS {n_params}")

    external_features = load_external_features_from_dir(args.external_feature_dir)
    test_external_features = external_features.get('test')
    if not args.use_implicit_enhancement:
        print("消融实验：外部特征已加载，但在模型中不使用（use_implicit_enhancement=False）")

    sentence_packs = json.load(open(args.prefix + args.dataset + '/test.json', encoding='utf-8'))
    post_vocab, deprel_vocab, postag_vocab, synpost_vocab = load_dataset_vocabs(
        args.prefix, args.dataset)
    instances = load_data_instances(
        sentence_packs, post_vocab, deprel_vocab, postag_vocab, synpost_vocab,
        test_external_features, args, cache_split='test')
    testset = DataIterator(instances, args)
    eval(model, testset, args, False)


if __name__ == '__main__':
    # torch.set_printoptions(precision=None, threshold=float("inf"), edgeitems=None, linewidth=None, profile=None)
    parser = argparse.ArgumentParser()

    parser.add_argument('--prefix', type=str, default="../data/DM/",
                        help='dataset and embedding path prefix')
    parser.add_argument('--model_dir', type=str, default="../savemodel",
                        help='model path prefix')
    parser.add_argument('--task', type=str, default="triplet", choices=["triplet", "quad"],
                        help='option: pair, triplet')
    parser.add_argument('--mode', type=str, default="train", choices=["train", "test"],
                        help='option: train, test')
    parser.add_argument('--dataset', type=str, default="Rest", choices=["Rest", "laptop", "rest15", "rest16", "res14", "lap14", "res15", "res16", "fashion", "electronics", "Beauty", "home"],
                        help='dataset')
    parser.add_argument('--noise_type', type=str, default="none", choices=["none", "shuffle", "random"],
                        help='用于消融实验：对注入的 LLM 外部特征施加噪声的方式')
    parser.add_argument('--noise_rate', type=float, default=1.0,
                        help='用于消融实验：要施加噪声/破坏的特征比例 (0.0 到 1.0)')
    parser.add_argument('--max_sequence_len', type=int, default=512,
                        help='max length of a sentence')
    parser.add_argument('--device', type=str, default="cuda",
                        help='gpu or cpu')

    parser.add_argument('--bert_model_path', type=str,
                        default="./local/deberta-v3-base",
                        help='pretrained bert model path')
    
    parser.add_argument('--bert_feature_dim', type=int, default=768,
                        help='dimension of pretrained bert feature')

    parser.add_argument('--batch_size', type=int, default=16,
                        help='bathc size')
    parser.add_argument('--epochs', type=int, default=10,
                        help='training epoch number')
    parser.add_argument('--class_num', type=int, default=len(label2id),
                        help='label number')
    parser.add_argument('--seed', default=1000, type=int)
    parser.add_argument('--learning_rate', default=1e-3, type=float)
    parser.add_argument('--bert_lr', default=2e-5, type=float)
    parser.add_argument("--adam_epsilon", default=1e-8, type=float, help="Epsilon for Adam optimizer.")
    parser.add_argument("--weight_decay", default=0.0, type=float, help="Weight deay if we apply some.")

    parser.add_argument('--emb_dropout', type=float, default=0.5)
    parser.add_argument('--num_layers', type=int, default=1)

    parser.add_argument('--pooling', default='avg', type=str, help='[max, avg, sum]')
    parser.add_argument('--gcn_dim', type=int, default=300, help='dimension of GCN')
    parser.add_argument('--relation_constraint', default=True, action='store_true')
    parser.add_argument('--symmetry_decoding', default=False, action='store_true')
    
    parser.add_argument('--external_feature_dir', type=str, default='../data/DM/electronics/llm_feature', help='外部特征文件夹路径')
    parser.add_argument('--external_feature_dim', type=int, default=768, help='外部特征维度')

    parser.add_argument("--noise_scale", type=float, default=0.03,
                    help="initial noise scale for gradient noise")
    parser.add_argument("--noise_decay", type=float, default=0.3,
                    help="decay exponent for gradient noise over epochs")
    parser.add_argument('--accumulation_steps', type=int, default=2, help='梯度累积步数')

    parser.add_argument('--appnp_steps', type=int, default=3)
    parser.add_argument('--appnp_alpha', type=float, default=0.75)
    parser.add_argument('--bottleneck_ratio', type=float, default=0.75)
    
    parser.add_argument('--t0', type=int, default=5,  help='CosineWarmRestarts T_0 (epochs)')
    parser.add_argument('--tmult',  type=int,   default=2,     help='Cycle length multiplier')
    parser.add_argument('--min_lr', type=float, default=1e-6,  help='Minimum learning rate')
    parser.add_argument('--label_smoothing', type=float, default=0.01, help='标签平滑系数')
    
    # 消融实验参数（使用str2bool避免argparse的bool类型陷阱）
    parser.add_argument('--use_implicit_enhancement', type=str2bool, default=True, 
                        help='是否使用隐式增强（外部特征+隐式掩码）')
    parser.add_argument('--use_hybrid_diffusion', type=str2bool, default=True, 
                        help='是否使用混合图扩散策略')
    parser.add_argument('--use_semantic_view', type=str2bool, default=True,
                        help='是否使用语义 Biaffine 视图')
    parser.add_argument('--use_syntax_view', type=str2bool, default=True,
                        help='是否使用句法依存视图')
    parser.add_argument('--use_position_view', type=str2bool, default=True,
                        help='是否使用相对位置/句法距离视图')
    parser.add_argument('--use_adaptive_weights', type=str2bool, default=True,
                        help='True=可学习关系加权；False=三视图均值融合')
    parser.add_argument('--use_topk', type=str2bool, default=True,
                        help='是否对邻接做 Top-K 稀疏化')
    parser.add_argument('--use_mask_injection', type=str2bool, default=True,
                        help='True=仅隐式位注入 LLM 先验；False=全局注入')
    parser.add_argument('--diffusion_mode', type=str, default='hybrid',
                        choices=['hybrid', 'ppr', 'gcn'],
                        help='扩散核：hybrid/ppr=带重启迭代；gcn=单步传播')
    parser.add_argument('--track_oversmooth', type=str2bool, default=False,
                        help='评测时记录各扩散步节点平均余弦相似度')

    # 参数分析：top-K稀疏化 & PPR扩散保留率 & 扩散迭代次数
    parser.add_argument('--topk', type=int, default=20,
                        help='HybridDiffusion top-K稀疏化邻居数（含自环）')
    parser.add_argument('--ppr_alpha', type=float, default=0.15,
                        help='PPR扩散中保留初始特征的比例 α（传送概率）')
    parser.add_argument('--diffusion_iter', type=int, default=10,
                        help='PPR扩散迭代次数')
    parser.add_argument('--paper_hparams', type=str2bool, default=False,
                        help='若 True：覆盖为论文字面 K=5,γ=0.25,T=20,lr=1e-3')
    parser.add_argument('--no_instance_cache', type=str2bool, default=False,
                        help='若 True：禁用 instance 磁盘缓存（默认缓存 tokenize 结果供复用）')
    parser.add_argument('--save_test_json', type=str2bool, default=False,
                        help='测试时把 P/R/F1 与显隐式分解写入 model_dir/test_metrics.json')
    parser.add_argument('--dump_predictions', type=str2bool, default=False,
                        help='测试时把每句 gold/pred 三元组写入 model_dir/predictions.json')

    args = parser.parse_args()

    if args.paper_hparams:
        args.topk = 5
        args.ppr_alpha = 0.25
        args.diffusion_iter = 20
        args.learning_rate = 1e-3
        print('已启用 paper_hparams: topk=5, ppr_alpha=0.25, diffusion_iter=20, lr=1e-3')

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    if args.task == 'triplet':
        args.class_num = len(label2id)

    if args.mode == 'train':
        train(args)
        test(args)
    else:
        test(args)
