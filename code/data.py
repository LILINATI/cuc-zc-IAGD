import math
import os
import torch
import numpy as np
from collections import OrderedDict, defaultdict
#from transformers import BertTokenizer
from transformers import AutoTokenizer

sentiment2id = {'negative': 3, 'neutral': 4, 'positive': 5}

label = ['N', 'B-A', 'I-A', 'A', 'B-O', 'I-O', 'O', 'negative', 'neutral', 'positive']
# label2id = {'N': 0, 'B-A': 1, 'I-A': 2, 'A': 3, 'B-O': 4, 'I-O': 5, 'O': 6, 'negative': 7, 'neutral': 8, 'positive': 9}

label2id, id2label = OrderedDict(), OrderedDict()
for i, v in enumerate(label):
    label2id[v] = i
    id2label[i] = v

# 从数据中提取span索引从0开始；但在tags标索引从1开始
def get_spans(tags):
    '''for BIO tag'''
    tags = tags.strip().split()
    length = len(tags)
    spans = []
    start = -1
    for i in range(length):
        if tags[i].endswith('B'):
            if start != -1:
                spans.append([start, i - 1])
            start = i
        elif tags[i].endswith('O'):
            if start != -1:
                spans.append([start, i - 1])
                start = -1
    if start != -1:
        spans.append([start, length-1])

    return spans


def get_evaluate_spans(tags, length, token_range):
    '''for BIO tag'''
    spans = []
    start = -1
    for i in range(length):
        l, r = token_range[i]
        if tags[l] == -1:
            continue
        elif tags[l] == 1:
            if start != -1:
                spans.append([start, i - 1])
            start = i
        elif tags[l] == 0:
            if start != -1:
                spans.append([start, i - 1])
                start = -1
    if start != -1:
        spans.append([start, length - 1])
    return spans


class Instance(object):
    def __init__(self, tokenizer, sentence_pack, post_vocab, deprel_vocab, postag_vocab, synpost_vocab, external_feature, args):
        self.id = sentence_pack['id']
        self.sentence = sentence_pack['sentence']
        self.tokens = self.sentence.strip().split()
        self.postag = sentence_pack['postag']
        self.head = sentence_pack['head']
        self.deprel = sentence_pack['deprel']
        self.sen_length = len(self.tokens)
        self.token_range = []
        self.token_range_all = []
        self.bert_tokens = tokenizer.encode(self.sentence)

        self.length = len(self.bert_tokens)
        self.bert_tokens_padding = torch.zeros(args.max_sequence_len).long()
        self.aspect_tags = torch.zeros(args.max_sequence_len).long()
        self.opinion_tags = torch.zeros(args.max_sequence_len).long()
        self.tags = torch.zeros(args.max_sequence_len, args.max_sequence_len).long()
        self.tags_symmetry = torch.zeros(args.max_sequence_len, args.max_sequence_len).long()
        self.mask = torch.zeros(args.max_sequence_len)
        #新增im指示
        self.implicit_ids = torch.zeros(args.max_sequence_len, dtype=torch.long)
        #self.implicit_ids = [0] * args.max_sequence_len
        self.external_feature = external_feature

        for i in range(self.length):
            self.bert_tokens_padding[i] = self.bert_tokens[i]
        self.mask[:self.length] = 1

        token_start = 1
        for i, w, in enumerate(self.tokens):
            token_end = token_start + len(tokenizer.encode(w, add_special_tokens=False))
            self.token_range.append([token_start, token_end-1])
            token_start = token_end
        self.token_range_all = [[0, 0]] + self.token_range + [[self.length - 1, self.length - 1]]
        assert self.length == self.token_range[-1][-1]+2

        self.aspect_tags[self.length:] = -1
        self.aspect_tags[0] = -1
        self.aspect_tags[self.length-1] = -1

        self.opinion_tags[self.length:] = -1
        self.opinion_tags[0] = -1
        self.opinion_tags[self.length - 1] = -1

        self.tags[:, :] = -1
        self.tags_symmetry[:, :] = -1
        for i in range(1, self.length-1):
            for j in range(i, self.length-1):
                self.tags[i][j] = 0
        # asqp: quadruples | triples
        # D2: aspect_tags|target_tags
        for triple in sentence_pack['triples']:
            aspect = triple['target_tags']
            opinion = triple['opinion_tags']
            aspect_span = get_spans(aspect)
            opinion_span = get_spans(opinion)

            '''set tag for aspect'''
            for l, r in aspect_span:
                start = self.token_range[l][0]
                end = self.token_range[r][1]
                for i in range(start, end+1):
                    for j in range(i, end+1):
                        if j == start:
                            self.tags[i][j] = label2id['B-A']
                        elif j == i:
                            self.tags[i][j] = label2id['I-A']
                        else:
                            self.tags[i][j] = label2id['A']

                for i in range(l, r+1):
                    set_tag = 1 if i == l else 2
                    al, ar = self.token_range[i]
                    self.aspect_tags[al] = set_tag
                    self.aspect_tags[al+1:ar+1] = -1
                    '''mask positions of sub words'''
                    self.tags[al+1:ar+1, :] = -1
                    self.tags[:, al+1:ar+1] = -1

            '''set tag for opinion'''
            for l, r in opinion_span:
                start = self.token_range[l][0]
                end = self.token_range[r][1]
                for i in range(start, end+1):
                    for j in range(i, end+1):
                        if j == start:
                            self.tags[i][j] = label2id['B-O']
                        elif j == i:
                            self.tags[i][j] = label2id['I-O']
                        else:
                            self.tags[i][j] = label2id['O']

                for i in range(l, r+1):
                    set_tag = 1 if i == l else 2
                    pl, pr = self.token_range[i]
                    self.opinion_tags[pl] = set_tag
                    self.opinion_tags[pl+1:pr+1] = -1
                    self.tags[pl+1:pr+1, :] = -1
                    self.tags[:, pl+1:pr+1] = -1

            for al, ar in aspect_span:
                for pl, pr in opinion_span:
                    for i in range(al, ar+1):
                        for j in range(pl, pr+1):
                            sal, sar = self.token_range[i]
                            spl, spr = self.token_range[j]
                            self.tags[sal:sar+1, spl:spr+1] = -1
                            if args.task == 'pair':
                                if i > j:
                                    self.tags[spl][sal] = 7
                                else:
                                    self.tags[sal][spl] = 7
                            elif args.task == 'triplet':
                                if i > j:
                                    self.tags[spl][sal] = label2id[triple['sentiment']]
                                else:
                                    self.tags[sal][spl] = label2id[triple['sentiment']]
                            elif args.task == 'quad':
                                if i > j:
                                    self.tags[spl][sal] = label2id[triple['sentiment']]
                                else:
                                    self.tags[sal][spl] = label2id[triple['sentiment']]

            # ---------- 新增：处理隐式方面 ----------
            is_implicit_aspect = False
            if len(aspect_span) == 0:  # 无显式方面术语
                aspect_span = [[0, 0]]  
                is_implicit_aspect = True
                self.implicit_ids[0] = 1
                self.tags[0, 0] = 1  # B-A
                # 标记[CLS]位置为B-A
                self.aspect_tags[0] = 1  

            # ---------- 新增：处理隐式观点 ----------
            is_implicit_opinion = False
            if len(opinion_span) == 0:  # 无显式观点术语
                opinion_span = [[self.length-1, self.length-1]]  
                is_implicit_opinion = True
                self.implicit_ids[self.length-1] = 2
                self.tags[self.length-1, self.length-1] = 4  # B-O
                # 标记[SEP]位置为B-O
                self.opinion_tags[self.length-1] = 4  
            
            if is_implicit_aspect: 
                sal, sar = 0,0   
                for pl, pr in opinion_span:
                    if is_implicit_opinion:  
                        spl, spr = self.length-1, self.length-1
                        self.tags[sal][spl] = label2id.get(triple['sentiment'], triple['sentiment'])
                        #self.tags[spl][sal] = label2id.get(triple['sentiment'], triple['sentiment'])
                    else:
                        for j in range(pl, pr + 1):
                            spl, spr = self.token_range[j]
                            self.tags[sal:sar+1, spl:spr+1] = -1
                            self.tags[sal][spl] = label2id.get(triple['sentiment'], triple['sentiment'])
                            #self.tags[spl][sal] = label2id.get(triple['sentiment'], triple['sentiment'])    
            
            if is_implicit_opinion:
                spl, spr =self.length-1,self.length-1
                for al, ar in aspect_span:
                    if is_implicit_aspect :  continue
                    else:
                        for i in range(al, ar + 1):
                            sal, sar = self.token_range[i]
                            self.tags[sal:sar+1, spl:spr+1] = -1 
                            self.tags[sal][spl] = label2id.get(triple['sentiment'], triple['sentiment'])
                            #self.tags[spl][sal] = label2id.get(triple['sentiment'], triple['sentiment'])

        for i in range(self.length):
            for j in range(i, self.length):
                self.tags_symmetry[i][j] = self.tags[i][j]
                self.tags_symmetry[j][i] = self.tags_symmetry[i][j]
        '''
        #打印信息
        debug_file = open("data_tags_aos_Rest.txt", "a", encoding="utf-8")
        debug_file.write(f"Sentence ID: {self.id}\n")
        debug_file.write(f"Sentence: {self.sentence}\n")
        debug_file.write(f"token_range: {self.token_range}\n")
        debug_file.write(f"token_range_all: {self.token_range_all}\n")
        debug_file.write(f"length: {self.length}\n")
        debug_file.write("tags_symmetry矩阵:\n")
        for i in range(self.length):
                for j in range(self.length):
                    debug_file.write(f"{self.tags_symmetry[i][j]} ")
                debug_file.write("\n")
        '''

        '''1. generate position index of the word pair'''
        self.word_pair_position = torch.zeros(args.max_sequence_len, args.max_sequence_len).long()
        for i in range(len(self.tokens)):
            start, end = self.token_range[i][0], self.token_range[i][1]
            for j in range(len(self.tokens)):
                s, e = self.token_range[j][0], self.token_range[j][1]
                for row in range(start, end + 1):
                    for col in range(s, e + 1):
                        self.word_pair_position[row][col] = post_vocab.stoi.get(abs(row - col), post_vocab.unk_index)
        
        """2. generate deprel index of the word pair"""
        self.word_pair_deprel = torch.zeros(args.max_sequence_len, args.max_sequence_len).long()
        for i in range(len(self.tokens)):
            start = self.token_range[i][0]
            end = self.token_range[i][1]
            for j in range(start, end + 1):
                s, e = self.token_range[self.head[i] - 1] if self.head[i] != 0 else (0, 0)
                for k in range(s, e + 1):
                    self.word_pair_deprel[j][k] = deprel_vocab.stoi.get(self.deprel[i])
                    self.word_pair_deprel[k][j] = deprel_vocab.stoi.get(self.deprel[i])
                    self.word_pair_deprel[j][j] = deprel_vocab.stoi.get('self')
        
        """3. generate POS tag index of the word pair"""
        self.word_pair_pos = torch.zeros(args.max_sequence_len, args.max_sequence_len).long()
        for i in range(len(self.tokens)):
            start, end = self.token_range[i][0], self.token_range[i][1]
            for j in range(len(self.tokens)):
                s, e = self.token_range[j][0], self.token_range[j][1]
                for row in range(start, end + 1):
                    for col in range(s, e + 1):
                        self.word_pair_pos[row][col] = postag_vocab.stoi.get(tuple(sorted([self.postag[i], self.postag[j]])))
                        
        """4. generate synpost index of the word pair"""
        self.word_pair_synpost = torch.zeros(args.max_sequence_len, args.max_sequence_len).long()
        tmp = [[0]*len(self.tokens) for _ in range(len(self.tokens))]
        for i in range(len(self.tokens)):
            j = self.head[i]
            if j == 0:
                continue
            tmp[i][j - 1] = 1
            tmp[j - 1][i] = 1

        tmp_dict = defaultdict(list)
        for i in range(len(self.tokens)):
            for j in range(len(self.tokens)):
                if tmp[i][j] == 1:
                    tmp_dict[i].append(j)
            
        word_level_degree = [[4]*len(self.tokens) for _ in range(len(self.tokens))]

        for i in range(len(self.tokens)):
            node_set = set()
            word_level_degree[i][i] = 0
            node_set.add(i)
            for j in tmp_dict[i]:
                if j not in node_set:
                    word_level_degree[i][j] = 1
                    node_set.add(j)
                for k in tmp_dict[j]:
                    if k not in node_set:
                        word_level_degree[i][k] = 2
                        node_set.add(k)
                        for g in tmp_dict[k]:
                            if g not in node_set:
                                word_level_degree[i][g] = 3
                                node_set.add(g)
        
        for i in range(len(self.tokens)):
            start, end = self.token_range[i][0], self.token_range[i][1]
            for j in range(len(self.tokens)):
                s, e = self.token_range[j][0], self.token_range[j][1]
                for row in range(start, end + 1):
                    for col in range(s, e + 1):
                        self.word_pair_synpost[row][col] = synpost_vocab.stoi.get(word_level_degree[i][j], synpost_vocab.unk_index)


def _instance_cache_paths(args, split):
    """按 dataset + max_len + bert 路径生成缓存目录；多种子/双超参共用。"""
    import hashlib
    bert = os.path.basename(str(args.bert_model_path).rstrip("/")) or "bert"
    raw = f"{args.dataset}|{args.max_sequence_len}|{bert}|ext"
    dig = hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]
    cache_dir = os.path.join(args.prefix, args.dataset, "instance_cache", dig)
    return cache_dir, os.path.join(cache_dir, f"{split}.pt")


def load_data_instances(
    sentence_packs,
    post_vocab,
    deprel_vocab,
    postag_vocab,
    synpost_vocab,
    external_features,
    args,
    cache_split=None,
):
    """构建 Instance 列表。cache_split 非空时读写磁盘缓存（只 tokenize 一次，后续复用）。"""
    use_cache = bool(cache_split) and not getattr(args, "no_instance_cache", False)
    cache_dir = cache_path = None
    if use_cache:
        cache_dir, cache_path = _instance_cache_paths(args, cache_split)
        if os.path.isfile(cache_path) and os.path.getsize(cache_path) > 1000:
            print(f"加载 instance 缓存: {cache_path}")
            instances = torch.load(cache_path, map_location="cpu", weights_only=False)
            print("instance_len=", len(instances))
            return instances

    def _build():
        # use_fast=False：避免多进程同时 slow→fast 转换把 CPU 打满
        tokenizer = AutoTokenizer.from_pretrained(args.bert_model_path, use_fast=False)
        out = []
        for idx, sentence_pack in enumerate(sentence_packs):
            ext_feature = external_features[idx] if external_features else None
            out.append(
                Instance(
                    tokenizer,
                    sentence_pack,
                    post_vocab,
                    deprel_vocab,
                    postag_vocab,
                    synpost_vocab,
                    ext_feature,
                    args,
                )
            )
        return out

    if use_cache:
        os.makedirs(cache_dir, exist_ok=True)
        lock_path = os.path.join(cache_dir, f".{cache_split}.lock")
        # 简单文件锁：多 worker 同时缺缓存时只有一个构建
        with open(lock_path, "w") as lf:
            try:
                import fcntl
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            except Exception:
                pass
            if os.path.isfile(cache_path) and os.path.getsize(cache_path) > 1000:
                print(f"加载 instance 缓存(等锁后): {cache_path}")
                instances = torch.load(cache_path, map_location="cpu", weights_only=False)
            else:
                print(f"构建 instance 并写入缓存: {cache_path}")
                instances = _build()
                tmp = cache_path + ".tmp"
                torch.save(instances, tmp)
                os.replace(tmp, cache_path)
            try:
                import fcntl
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
    else:
        instances = _build()

    print("instance_len=", len(instances))
    if external_features:
        print(f"成功加载外部特征的样本数: {len(instances)}")
    return instances


class DataIterator(object):
    def __init__(self, instances, args):
        self.instances = instances
        self.args = args
        self.batch_count = math.ceil(len(instances)/args.batch_size)

    def get_batch(self, index):
        sentence_ids = []
        sentences = []
        sens_lens = []
        token_ranges = []
        token_ranges_all = []
        bert_tokens = []
        lengths = []
        masks = []
        aspect_tags = []
        opinion_tags = []
        tags = []
        tags_symmetry = []
        word_pair_position = []
        word_pair_deprel = []
        word_pair_pos = []
        word_pair_synpost = []
        implicit_mat = []
        external_features_batch = []

        for i in range(index * self.args.batch_size,
                       min((index + 1) * self.args.batch_size, len(self.instances))):
            sentence_ids.append(self.instances[i].id)
            sentences.append(self.instances[i].sentence)
            sens_lens.append(self.instances[i].sen_length)
            token_ranges.append(self.instances[i].token_range)
            token_ranges_all.append(self.instances[i].token_range_all)
            bert_tokens.append(self.instances[i].bert_tokens_padding)
            lengths.append(self.instances[i].length)
            masks.append(self.instances[i].mask)
            aspect_tags.append(self.instances[i].aspect_tags)
            opinion_tags.append(self.instances[i].opinion_tags)
            tags.append(self.instances[i].tags)
            tags_symmetry.append(self.instances[i].tags_symmetry)
            implicit_mat.append(self.instances[i].implicit_ids)

            word_pair_position.append(self.instances[i].word_pair_position)
            word_pair_deprel.append(self.instances[i].word_pair_deprel)
            word_pair_pos.append(self.instances[i].word_pair_pos)
            word_pair_synpost.append(self.instances[i].word_pair_synpost)

            ext = self.instances[i].external_feature
            if ext is None:
                dim = getattr(self.args, 'external_feature_dim', 768)
                ext = [0.0] * dim
            external_features_batch.append(torch.tensor(ext, dtype=torch.float))

        bert_tokens = torch.stack(bert_tokens).to(self.args.device)
        lengths = torch.tensor(lengths).to(self.args.device)
        masks = torch.stack(masks).to(self.args.device)
        aspect_tags = torch.stack(aspect_tags).to(self.args.device)
        opinion_tags = torch.stack(opinion_tags).to(self.args.device)
        tags = torch.stack(tags).to(self.args.device)
        tags_symmetry = torch.stack(tags_symmetry).to(self.args.device)
        implicit_mat = torch.stack(implicit_mat).to(self.args.device)

        word_pair_position = torch.stack(word_pair_position).to(self.args.device)
        word_pair_deprel = torch.stack(word_pair_deprel).to(self.args.device)
        word_pair_pos = torch.stack(word_pair_pos).to(self.args.device)
        word_pair_synpost = torch.stack(word_pair_synpost).to(self.args.device)

        external_features_tensor = torch.stack(external_features_batch).to(self.args.device)
       

        return sentence_ids, sentences, bert_tokens, lengths, masks, sens_lens, token_ranges_all, aspect_tags, implicit_mat, tags, \
            word_pair_position, word_pair_deprel, word_pair_pos, word_pair_synpost, tags_symmetry, external_features_tensor
