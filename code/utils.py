import numpy as np
from sklearn import metrics
from data import label2id, id2label

idlist = [0,1,2,3,4,5,6]

def get_aspects(tags, length, token_range, ignore_index=-1):
    spans = []
    start, end = -1, -1
    # --- 隐式方面检测（[CLS]标签为B-A）---
    if tags[0][0] != ignore_index and id2label.get(tags[0][0], '') == 'B-A':
            spans.append([0, 0])  # 隐式方面跨度

    for i in range(1,length+1):
        l, r = token_range[i]
        if tags[l][l] == ignore_index or tags[l][l] not in idlist:
            continue
        label = id2label[tags[l][l]]
        if label == 'B-A':
            if start != -1:
                spans.append([start, end])
            start, end = i, i
        elif label == 'I-A':
            end = i
        else:
            if start != -1:
                spans.append([start, end])
                start, end = -1, -1
    if start != -1:
        spans.append([start, length])
    
    return spans


def get_opinions(tags, length, token_range, ignore_index=-1):
    spans = []
    start, end = -1, -1

    imo=token_range[-1][-1]
    sep_pos = length+1
    if tags[imo][imo] != ignore_index and id2label.get(tags[imo][imo], '') == 'B-O':
        spans.append([sep_pos, sep_pos])  # 隐式观点跨度
    
    for i in range(1, length+1):
        l, r = token_range[i]
        if tags[l][l] == ignore_index or tags[l][l] not in idlist:
            continue
        label = id2label[tags[l][l]]
        if label == 'B-O':
            if start != -1:
                spans.append([start, end])
            start, end = i, i
        elif label == 'I-O':
            end = i
        else:
            if start != -1:
                spans.append([start, end])
                start, end = -1, -1
    if start != -1:
        spans.append([start, length])
    
    return spans


class Metric():
    def __init__(self, args, predictions, goldens, bert_lengths, sen_lengths, tokens_ranges, ignore_index=-1):
        self.args = args
        self.predictions = predictions
        self.goldens = goldens
        self.bert_lengths = bert_lengths
        self.sen_lengths = sen_lengths
        self.tokens_ranges = tokens_ranges
        self.ignore_index = -1
        self.data_num = len(self.predictions)

    def get_spans(self, tags, length, token_range, type):
        spans = []
        start = -1
        for i in range(length):
            l, r = token_range[i]
            if tags[l][l] == self.ignore_index:
                continue
            elif tags[l][l] == type:
                if start == -1:
                    start = i
            elif tags[l][l] != type:
                if start != -1:
                    spans.append([start, i - 1])
                    start = -1
        if start != -1:
            spans.append([start, length - 1])
        return spans

    def find_pair(self, tags, length, aspect_spans, opinion_spans, token_ranges):
        pairs = []
        for al, ar in aspect_spans:
            for pl, pr in opinion_spans:
                tag_num = [0] * 4
                for i in range(al, ar + 1):
                    for j in range(pl, pr + 1):
                        a_start = token_ranges[i][0]
                        o_start = token_ranges[j][0]
                        if al < pl:
                            tag_num[int(tags[a_start][o_start])] += 1
                        else:
                            tag_num[int(tags[o_start][a_start])] += 1
                if tag_num[3] == 0: continue
                sentiment = -1
                pairs.append([al, ar, pl, pr, sentiment])
        return pairs

    def find_triplet(self, tags, length, aspect_spans, opinion_spans, token_ranges, flag):
        """先显式后隐式。隐式方面按每条未占用的观点各留一条，不再在第一条后停止。"""
        triplets_utm = []
        sep_pos = length + 1  # [SEP]位置
        
        # 分离显式和隐式span
        implicit_aspect = any(al == 0 and ar == 0 for al, ar in aspect_spans)
        aspect_spans_em = [span for span in aspect_spans if span != [0, 0]]
        implicit_opinion = any(pl == sep_pos and pr == sep_pos for pl, pr in opinion_spans)
        opinion_spans_em = [span for span in opinion_spans if span != [sep_pos, sep_pos]]
        
        # 记录已匹配的元素（使用元组而不是列表）
        matched_aspects = set()
        matched_opinions = set()
        
        # === 阶段1：显式-显式匹配（最高优先级） ===
        for al, ar in aspect_spans_em:
            for pl, pr in opinion_spans_em:
                sentiment = self._get_dominant_sentiment(tags, al, ar, pl, pr, token_ranges)
                if sentiment != -1:
                    triplets_utm.append([al, ar, pl, pr, sentiment])
                    # 使用 tuple() 将列表转换为可哈希的元组
                    matched_aspects.add(tuple([al, ar]))
                    matched_opinions.add(tuple([pl, pr]))
        
        # === 阶段2：隐式方面 + 未匹配的显式观点 ===
        if implicit_aspect:
            al, ar = 0, 0
            # 只考虑未被显式匹配的观点（使用元组进行比较）
            unmatched_opinions = [op for op in opinion_spans_em if tuple(op) not in matched_opinions]
            
            for pl, pr in unmatched_opinions:
                sentiment = self._get_dominant_sentiment(tags, al, ar, pl, pr, token_ranges)
                if sentiment != -1:
                    triplets_utm.append([al, ar, pl, pr, sentiment])
                    # 标记该观点已被使用
                    matched_opinions.add(tuple([pl, pr]))
        
        # === 阶段3：未匹配的显式方面 + 隐式观点 ===
        if implicit_opinion:
            pl, pr = sep_pos, sep_pos
            # 只考虑未被显式匹配的方面（使用元组进行比较）
            unmatched_aspects = [asp for asp in aspect_spans_em if tuple(asp) not in matched_aspects]
            
            for al, ar in unmatched_aspects:
                if al == 0:  # 避免与隐式方面冲突
                    continue
                sentiment = self._get_dominant_sentiment(tags, al, ar, pl, pr, token_ranges)
                if sentiment != -1:
                    triplets_utm.append([al, ar, pl, pr, sentiment])
                    # 标记该方面已被使用
                    matched_aspects.add(tuple([al, ar]))
        
        # === 阶段4：隐式-隐式匹配（最低优先级） ===
        if implicit_aspect and implicit_opinion:
            # 只有当没有任何显式匹配时才考虑隐式-隐式
            if len(triplets_utm) == 0:
                al, ar = 0, 0
                pl, pr = sep_pos, sep_pos
                sentiment = self._get_direct_sentiment(tags, 0, token_ranges[-1][-1])
                if sentiment != -1:
                    triplets_utm.append([al, ar, pl, pr, sentiment])
        
        return triplets_utm

    def _get_dominant_sentiment(self, tags, al, ar, pl, pr, token_ranges):
        """获取主导情感标签（简化版）"""
        sentiment_counts = {7: 0, 8: 0, 9: 0}  # negative, neutral, positive
        
        # 统计两个span间的情感标签
        for i in range(al, ar + 1):
            for j in range(pl, pr + 1):
                a_start = token_ranges[i][0]
                o_start = token_ranges[j][0]
                
                if al < pl:
                    tag_val = tags[a_start][o_start]
                else:
                    tag_val = tags[o_start][a_start]
                
                if 7 <= tag_val <= 9:
                    sentiment_counts[tag_val] += 1
        
        # 返回出现次数最多的情感
        if sum(sentiment_counts.values()) == 0:
            return -1
        
        return max(sentiment_counts, key=sentiment_counts.get)

    def _get_direct_sentiment(self, tags, pos1, pos2):
        """直接获取两个位置间的情感标签"""
        tag_val1 = tags[pos1][pos2]
        tag_val2 = tags[pos2][pos1]
        
        for tag_val in [tag_val1, tag_val2]:
            if 7 <= tag_val <= 9:
                return tag_val
        return -1
    def score_aspect(self):
        assert len(self.predictions) == len(self.goldens)
        golden_set = set()
        predicted_set = set()
        for i in range(self.data_num):
            golden_aspect_spans = get_aspects(self.goldens[i], self.sen_lengths[i], self.tokens_ranges[i])
            for spans in golden_aspect_spans:
                golden_set.add(str(i) + '-' + '-'.join(map(str, spans)))

            predicted_aspect_spans = get_aspects(self.predictions[i], self.sen_lengths[i], self.tokens_ranges[i])
            for spans in predicted_aspect_spans:
                predicted_set.add(str(i) + '-' + '-'.join(map(str, spans)))

        correct_num = len(golden_set & predicted_set)
        precision = correct_num / len(predicted_set) if len(predicted_set) > 0 else 0
        recall = correct_num / len(golden_set) if len(golden_set) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        return precision, recall, f1

    def score_opinion(self):
        assert len(self.predictions) == len(self.goldens)
        golden_set = set()
        predicted_set = set()
        for i in range(self.data_num):
            golden_opinion_spans = get_opinions(self.goldens[i], self.sen_lengths[i], self.tokens_ranges[i])
            for spans in golden_opinion_spans:
                golden_set.add(str(i) + '-' + '-'.join(map(str, spans)))

            predicted_opinion_spans = get_opinions(self.predictions[i], self.sen_lengths[i], self.tokens_ranges[i])
            for spans in predicted_opinion_spans:
                predicted_set.add(str(i) + '-' + '-'.join(map(str, spans)))

        correct_num = len(golden_set & predicted_set)
        precision = correct_num / len(predicted_set) if len(predicted_set) > 0 else 0
        recall = correct_num / len(golden_set) if len(golden_set) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        return precision, recall, f1

    def score_uniontags(self):
        assert len(self.predictions) == len(self.goldens)
        golden_set = set()
        predicted_set = set()
        for i in range(self.data_num):
            golden_aspect_spans = get_aspects(self.goldens[i], self.sen_lengths[i], self.tokens_ranges[i])
            golden_opinion_spans = get_opinions(self.goldens[i], self.sen_lengths[i], self.tokens_ranges[i])
            if self.args.task == 'pair':
                golden_tuples = self.find_pair(self.goldens[i], self.sen_lengths[i], golden_aspect_spans, golden_opinion_spans, self.tokens_ranges[i])
            elif self.args.task == 'triplet':
                golden_tuples = self.find_triplet(self.goldens[i], self.sen_lengths[i], golden_aspect_spans, golden_opinion_spans, self.tokens_ranges[i], flag=0)
            for pair in golden_tuples:
                golden_set.add(str(i) + '-' + '-'.join(map(str, pair)))

            predicted_aspect_spans = get_aspects(self.predictions[i], self.sen_lengths[i], self.tokens_ranges[i])
            predicted_opinion_spans = get_opinions(self.predictions[i], self.sen_lengths[i], self.tokens_ranges[i])
            if self.args.task == 'pair':
                predicted_tuples = self.find_pair(self.predictions[i], self.sen_lengths[i], predicted_aspect_spans, predicted_opinion_spans, self.tokens_ranges[i])
            elif self.args.task == 'triplet':
                predicted_tuples = self.find_triplet(self.predictions[i], self.sen_lengths[i], predicted_aspect_spans, predicted_opinion_spans, self.tokens_ranges[i], flag=1)
            for pair in predicted_tuples:
                predicted_set.add(str(i) + '-' + '-'.join(map(str, pair)))
            
        correct_num = len(golden_set & predicted_set)
        precision = correct_num / len(predicted_set) if len(predicted_set) > 0 else 0
        recall = correct_num / len(golden_set) if len(golden_set) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        return precision, recall, f1, golden_set, predicted_set

    
    def score_uniontags_print(self):
        assert len(self.predictions) == len(self.goldens)
        golden_set = set()
        predicted_set = set()
        all_golden_triplets = []
        all_predicted_triplets = []
        for i in range(self.data_num):
            golden_aspect_spans = get_aspects(self.goldens[i], self.sen_lengths[i], self.tokens_ranges[i])
            golden_opinion_spans = get_opinions(self.goldens[i], self.sen_lengths[i], self.tokens_ranges[i])
            if self.args.task == 'pair':
                golden_tuples = self.find_pair(self.goldens[i], self.sen_lengths[i], golden_aspect_spans, golden_opinion_spans, self.tokens_ranges[i])
            elif self.args.task == 'triplet':
                golden_tuples = self.find_triplet(self.goldens[i], self.sen_lengths[i], golden_aspect_spans, golden_opinion_spans, self.tokens_ranges[i], flag=0)
            for pair in golden_tuples:
                golden_set.add(str(i) + '-' + '-'.join(map(str, pair)))

            predicted_aspect_spans = get_aspects(self.predictions[i], self.sen_lengths[i], self.tokens_ranges[i])
            predicted_opinion_spans = get_opinions(self.predictions[i], self.sen_lengths[i], self.tokens_ranges[i])
            if self.args.task == 'pair':
                predicted_tuples = self.find_pair(self.predictions[i], self.sen_lengths[i], predicted_aspect_spans, predicted_opinion_spans, self.tokens_ranges[i])
            elif self.args.task == 'triplet':
                predicted_tuples = self.find_triplet(self.predictions[i], self.sen_lengths[i], predicted_aspect_spans, predicted_opinion_spans, self.tokens_ranges[i], flag=1)
            for pair in predicted_tuples:
                predicted_set.add(str(i) + '-' + '-'.join(map(str, pair)))
            
            all_golden_triplets.append(golden_tuples)
            all_predicted_triplets.append(predicted_tuples)

        correct_num = len(golden_set & predicted_set)
        precision = correct_num / len(predicted_set) if len(predicted_set) > 0 else 0
        recall = correct_num / len(golden_set) if len(golden_set) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        return precision, recall, f1, all_golden_triplets, all_predicted_triplets

    def score_implicit_explicit(self):
        """
        将三元组按隐式/显式类型分为四类，分别计算 P/R/F1：
          EE : 显式方面 + 显式观点
          IA : 隐式方面 + 显式观点  (aspect span = [0, 0])
          IO : 显式方面 + 隐式观点  (opinion span = [sep_pos, sep_pos])
          II : 隐式方面 + 隐式观点
        """
        def classify(al, ar, pl, pr, sep_pos):
            imp_a = (al == 0 and ar == 0)
            imp_o = (pl == sep_pos and pr == sep_pos)
            if imp_a and imp_o:  return 'II'
            elif imp_a:          return 'IA'
            elif imp_o:          return 'IO'
            else:                return 'EE'

        golden_sets  = {'EE': set(), 'IA': set(), 'IO': set(), 'II': set()}
        predict_sets = {'EE': set(), 'IA': set(), 'IO': set(), 'II': set()}

        for i in range(self.data_num):
            sep_pos = self.sen_lengths[i] + 1

            # ---- golden ----
            g_asp = get_aspects(self.goldens[i], self.sen_lengths[i], self.tokens_ranges[i])
            g_opi = get_opinions(self.goldens[i], self.sen_lengths[i], self.tokens_ranges[i])
            g_tri = self.find_triplet(self.goldens[i], self.sen_lengths[i],
                                      g_asp, g_opi, self.tokens_ranges[i], flag=0)
            for t in g_tri:
                al, ar, pl, pr, _ = t
                cat = classify(al, ar, pl, pr, sep_pos)
                golden_sets[cat].add(str(i) + '-' + '-'.join(map(str, t)))

            # ---- predicted ----
            p_asp = get_aspects(self.predictions[i], self.sen_lengths[i], self.tokens_ranges[i])
            p_opi = get_opinions(self.predictions[i], self.sen_lengths[i], self.tokens_ranges[i])
            p_tri = self.find_triplet(self.predictions[i], self.sen_lengths[i],
                                      p_asp, p_opi, self.tokens_ranges[i], flag=1)
            for t in p_tri:
                al, ar, pl, pr, _ = t
                cat = classify(al, ar, pl, pr, sep_pos)
                predict_sets[cat].add(str(i) + '-' + '-'.join(map(str, t)))

        results = {}
        for cat in ['EE', 'IA', 'IO', 'II']:
            g = golden_sets[cat]
            p = predict_sets[cat]
            correct   = len(g & p)
            precision = correct / len(p) if p else 0.0
            recall    = correct / len(g) if g else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            results[cat] = (precision, recall, f1, len(g), len(p))
        return results

    def tagReport(self):
        print(len(self.predictions))
        print(len(self.goldens))

        golden_tags = []
        predict_tags = []
        for i in range(self.data_num):
            for r in range(102):
                for c in range(r, 102):
                    if self.goldens[i][r][c] == -1:
                        continue
                    golden_tags.append(self.goldens[i][r][c])
                    predict_tags.append(self.predictions[i][r][c])
        
        print(len(golden_tags))
        print(len(predict_tags))
        target_names = ['N', 'B-A', 'I-A', 'A', 'B-O', 'I-O', 'O', 'negative', 'neutral', 'positive']
        print(metrics.classification_report(golden_tags, predict_tags, target_names=target_names, digits=4))



