"""
Prepare vocabulary and initial word vectors.
"""
import json
import tqdm
import pickle
import argparse
import numpy as np
from collections import Counter
from collections import defaultdict

# 初始化词汇表，添加特殊标记 <pad> 和 <unk>，并按频率排序词汇；每个VocabHelp对象都包含下面两个核心属性。
# itos：index-to-string，是一个列表，存储从索引到词汇的映射。
# stoi：string-to-index，是一个字典，存储从词汇到索引的映射。
class VocabHelp(object):
    def __init__(self, counter, specials=['<pad>', '<unk>']):
        self.pad_index = 0
        self.unk_index = 1
        counter = counter.copy()
        self.itos = list(specials)
        for tok in specials:
            del counter[tok]
        
        # sort by frequency, then alphabetically 按首字母顺序和频次排序
        words_and_frequencies = sorted(counter.items(), key=lambda tup: tup[0])
        words_and_frequencies.sort(key=lambda tup: tup[1], reverse=True)    # words_and_frequencies is a tuple

        for word, freq in words_and_frequencies:
            self.itos.append(word)

        # stoi is simply a reverse dict for itos
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def __eq__(self, other):     #判断VocabHelp对象是否相等
        if self.stoi != other.stoi:
            return False
        if self.itos != other.itos:
            return False
        return True

    def __len__(self):            #长度
        return len(self.itos)

    def extend(self, v):          #扩展VocabHelp对象
        words = v.itos
        for w in words:
            if w not in self.stoi:
                self.itos.append(w)
                self.stoi[w] = len(self.itos) - 1
        return self

    @staticmethod
    def load_vocab(vocab_path: str):            #从文件中加载词汇表。pickle.load() 用于从文件中读取序列化的数据，并将其反序列化为 Python 对象。
        with open(vocab_path, "rb") as f:
            return pickle.load(f)

    def save_vocab(self, vocab_path):           #将词汇表保存到文件。pickle.dump() 用于将 Python 对象序列化并保存到文件中。
        with open(vocab_path, "wb") as f:
            pickle.dump(self, f)


# 用于解析命令行参数，配置数据目录、输出词汇表目录以及是否转换为小写。
def parse_args():
    parser = argparse.ArgumentParser(description='Prepare vocab.')
    parser.add_argument('--data_dir', default='../data/DM/Beauty', help='data directory.')
    parser.add_argument('--vocab_dir', default='../data/DM/Beauty', help='Output vocab directory.')
    parser.add_argument('--lower', default=False, help='If specified, lowercase all words.')
    args = parser.parse_args()
    return args

def main():
    args = parse_args()

    # input files
    train_file = args.data_dir + '/train.json'
    dev_file = args.data_dir + '/dev.json'
    test_file = args.data_dir + '/test.json'

    # output files
    # token
    vocab_tok_file = args.vocab_dir + '/vocab_tok.vocab'
    # position
    vocab_post_file = args.vocab_dir + '/vocab_post.vocab'
    # deprel
    vocab_deprel_file = args.vocab_dir + '/vocab_deprel.vocab'
    # postag
    vocab_postag_file = args.vocab_dir + '/vocab_postag.vocab'
    # syn_post
    vocab_synpost_file = args.vocab_dir + '/vocab_synpost.vocab'

    # load files
    # 通过load_tokens函数提取到单词列表、依存关系类型列表、词性组合列表、词性标注列表和最大句子长度。同理验证集和测试集。
    print("loading files...")
    train_tokens, train_deprel, train_postag, train_postag_ca, train_max_len = load_tokens(train_file)
    dev_tokens, dev_deprel, dev_postag, dev_postag_ca, dev_max_len = load_tokens(dev_file)
    test_tokens, test_deprel, test_postag, test_postag_ca, test_max_len = load_tokens(test_file)

    # lower tokens 如果指定 `--lower=True`，将所有单词转换为小写
    if args.lower:
        train_tokens, dev_tokens, test_tokens = [[t.lower() for t in tokens] for tokens in\
                (train_tokens, dev_tokens, test_tokens)]

    # counters 统计各元素出现频率，返回一个字典（键是元素，值是出现的次数）
    token_counter = Counter(train_tokens + dev_tokens + test_tokens)
    deprel_counter = Counter(train_deprel + dev_deprel + test_deprel)
    postag_counter = Counter(train_postag + dev_postag + test_postag)
    postag_ca_counter = Counter(train_postag_ca + dev_postag_ca + test_postag_ca)
    # deprel_counter['ROOT'] = 1
    deprel_counter['self'] = 1
    # 手动添加依存关系“self”，将其频率设置为 1
    
    max_len = max(train_max_len, dev_max_len, test_max_len)
    # post_counter = Counter(list(range(-max_len, max_len)))
    post_counter = Counter(list(range(0, max_len))) #用于构建位置词汇表，表示词汇在句子中的位置信息（距离某个特定词汇的位置）
    syn_post_counter = Counter(list(range(0, 5))) #用于构建句法位置词汇表，表示词汇在句法树中的位置信息（距离根节点的深度）


    # build vocab
    print("building vocab...")
    token_vocab  = VocabHelp(token_counter, specials=['<pad>', '<unk>'])
    post_vocab   = VocabHelp(post_counter, specials=['<pad>', '<unk>'])
    deprel_vocab = VocabHelp(deprel_counter, specials=['<pad>', '<unk>'])
    postag_vocab = VocabHelp(postag_counter, specials=['<pad>', '<unk>'])
    syn_post_vocab = VocabHelp(syn_post_counter, specials=['<pad>', '<unk>'])
    print("token_vocab: {}, post_vocab: {}, syn_post_vocab: {}, deprel_vocab: {}, postag_vocab: {}".format(len(token_vocab), len(post_vocab), len(syn_post_vocab), len(deprel_vocab), len(postag_vocab)))

    print("dumping to files...")
    # token_vocab.save_vocab(vocab_tok_file)
    post_vocab.save_vocab(vocab_post_file)
    deprel_vocab.save_vocab(vocab_deprel_file)
    postag_vocab.save_vocab(vocab_postag_file)
    syn_post_vocab.save_vocab(vocab_synpost_file)
    print("all done.")

def load_tokens(filename):
    with open(filename, encoding='utf-8') as infile:
        data = json.load(infile)
        tokens = []
        deprel = []
        postag = [] #存储所有句子中单词对的词性组合。
        postag_ca = []
        
        max_len = 0
        for d in data:
            sentence = d['sentence'].split() #句子中的word
            tokens.extend(sentence)
            deprel.extend(d['deprel']) #句子中的依赖类型
            postag_ca.extend(d['postag']) #句子中每个word的词性+标点符号
            # postag.extend(d['postag'])
            n = len(d['postag'])
            tmp_pos = []
            for i in range(n):
                for j in range(n):
                    tup = tuple(sorted([d['postag'][i], d['postag'][j]]))
                    tmp_pos.append(tup)
            postag.extend(tmp_pos)
            
            max_len = max(len(sentence), max_len)
    print("{} tokens from {} examples loaded from {}.".format(len(tokens), len(data), filename)) #打印加载的单词数量、句子数量和文件名。
    return tokens, deprel, postag, postag_ca, max_len
    #返回提取的单词列表、依存关系类型列表、词性组合列表、词性标注列表和最大句子长度。


if __name__ == '__main__':
    main()
