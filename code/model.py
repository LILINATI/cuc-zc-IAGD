import torch
import torch.nn
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class LayerNorm(nn.Module):
    "Construct a layernorm module (See citation for details)."

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class RefiningStrategy(nn.Module):
    def __init__(self, hidden_dim, edge_dim, dim_e, dropout_ratio=0.5):
        super(RefiningStrategy, self).__init__()
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.dim_e = dim_e
        self.dropout = dropout_ratio
        self.W = nn.Linear(self.hidden_dim * 2 + self.edge_dim * 3, self.dim_e)

    def forward(self, edge, node1, node2):
        batch, seq, seq, edge_dim = edge.shape
        node = torch.cat([node1, node2], dim=-1)

        edge_diag = torch.diagonal(edge, offset=0, dim1=1, dim2=2).permute(0, 2, 1).contiguous()
        edge_i = edge_diag.unsqueeze(1).expand(batch, seq, seq, edge_dim)
        edge_j = edge_i.permute(0, 2, 1, 3).contiguous()
        edge = self.W(torch.cat([edge, edge_i, edge_j, node], dim=-1))
        return edge


def _mean_pairwise_cosine(H, mask=None):
    """Mean pairwise cosine similarity among valid nodes. H: [B, L, D]."""
    batch, seq, dim = H.shape
    sims = []
    for b in range(batch):
        if mask is not None:
            valid = mask[b].bool()
            Hb = H[b][valid]
        else:
            Hb = H[b]
        n = Hb.size(0)
        if n < 2:
            continue
        Hb = F.normalize(Hb, p=2, dim=-1)
        sim = torch.matmul(Hb, Hb.t())
        # upper triangle without diagonal
        idx = torch.triu_indices(n, n, offset=1, device=H.device)
        sims.append(sim[idx[0], idx[1]].mean())
    if not sims:
        return 0.0
    return torch.stack(sims).mean().item()


class HybridDiffusion(nn.Module):
    """混合扩散模块：Top-K 稀疏 + PPR；支持消融与过平滑追踪。"""

    def __init__(self, alpha, iterations, k, use_topk=True, diffusion_mode='hybrid',
                 track_oversmooth=False):
        super(HybridDiffusion, self).__init__()
        self.alpha = alpha
        self.iterations = iterations
        self.k = k
        self.use_topk = use_topk
        self.diffusion_mode = diffusion_mode  # hybrid | ppr | gcn
        self.track_oversmooth = track_oversmooth
        self.last_layer_sims = None  # list of float, length = iterations+1 (incl t=0)

    def _build_transition(self, A):
        batch, seq, _ = A.shape
        diag_mask = torch.eye(seq, device=A.device).unsqueeze(0)
        original_diag = A * diag_mask
        non_diag = A * (1 - diag_mask)

        if getattr(self, 'use_topk', True) and self.k > 1:
            k_eff = min(self.k - 1, seq - 1)
            k_eff = max(k_eff, 1)
            topk_values, topk_indices = torch.topk(non_diag, k_eff, dim=-1)
            sparse_A = torch.zeros_like(A)
            sparse_A.scatter_(-1, topk_indices, topk_values)
            sparse_A = sparse_A + original_diag
        else:
            sparse_A = A

        A_no_selfloop = sparse_A * (1 - diag_mask)
        row_sum = torch.clamp(A_no_selfloop.sum(dim=-1, keepdim=True), min=1e-6)
        transition_matrix = A_no_selfloop / row_sum
        return transition_matrix, sparse_A

    def forward(self, A, X, node_mask=None):
        """
        A: [batch, seq, seq]
        X: [batch, seq, dim]
        node_mask: optional [batch, seq] for oversmooth stats
        """
        transition_matrix, _ = self._build_transition(A)
        mode = getattr(self, 'diffusion_mode', 'hybrid')
        track = getattr(self, 'track_oversmooth', False)

        if mode == 'gcn':
            # single-step normalized propagation (no restart)
            H = torch.bmm(transition_matrix, X)
            if track and not self.training:
                self.last_layer_sims = [
                    _mean_pairwise_cosine(X, node_mask),
                    _mean_pairwise_cosine(H, node_mask),
                ]
            return H

        # ppr / hybrid: iterative with restart to X
        H = X
        sims = []
        if track and not self.training:
            sims.append(_mean_pairwise_cosine(H, node_mask))

        iters = self.iterations if mode in ('hybrid', 'ppr') else 1
        for _ in range(iters):
            H = (1 - self.alpha) * torch.bmm(transition_matrix, H) + self.alpha * X
            if track and not self.training:
                sims.append(_mean_pairwise_cosine(H, node_mask))

        if track and not self.training:
            self.last_layer_sims = sims
        return H


class GraphConvLayer(nn.Module):
    """集成关系加权平均的图卷积层。"""

    def __init__(self, device, gcn_dim, edge_dim, dep_embed_dim, pooling='avg',
                 use_hybrid_diffusion=True, topk=20, ppr_alpha=0.15, diffusion_iter=10,
                 use_adaptive_weights=True, use_topk=True, diffusion_mode='hybrid',
                 track_oversmooth=False):
        super(GraphConvLayer, self).__init__()
        self.gcn_dim = gcn_dim
        self.edge_dim = edge_dim
        self.dep_embed_dim = dep_embed_dim
        self.device = device
        self.pooling = pooling
        self.use_hybrid_diffusion = use_hybrid_diffusion
        self.use_adaptive_weights = use_adaptive_weights

        self.relation_weights = nn.Parameter(torch.ones(edge_dim))

        if self.use_hybrid_diffusion:
            self.diffusion = HybridDiffusion(
                alpha=ppr_alpha, iterations=diffusion_iter, k=topk,
                use_topk=use_topk, diffusion_mode=diffusion_mode,
                track_oversmooth=track_oversmooth)
        else:
            self.diffusion = None

        self.layernorm = LayerNorm(self.gcn_dim)
        self.highway = RefiningStrategy(gcn_dim, self.edge_dim, self.dep_embed_dim, dropout_ratio=0.5)

    def forward(self, weight_prob_softmax, weight_adj, gcn_inputs, self_loop, node_mask=None):
        batch, seq, _, edge_dim = weight_prob_softmax.shape

        weight_prob_softmax = weight_prob_softmax.permute(0, 3, 1, 2)  # [B, E, L, L]

        if getattr(self, 'use_adaptive_weights', True):
            weights = F.softmax(self.relation_weights, dim=0)
        else:
            weights = torch.ones_like(self.relation_weights) / self.relation_weights.numel()
        weights = weights.view(1, edge_dim, 1, 1)
        A_weighted = (weight_prob_softmax * weights).sum(dim=1)  # [B, L, L]

        if self.use_hybrid_diffusion and self.diffusion is not None:
            diffused_nodes = self.diffusion(A_weighted, gcn_inputs, node_mask=node_mask)
        else:
            row_sum = torch.clamp(A_weighted.sum(dim=-1, keepdim=True), min=1e-6)
            A_normalized = A_weighted / row_sum
            diffused_nodes = torch.bmm(A_normalized, gcn_inputs)
            if hasattr(self, 'diffusion') and self.diffusion is not None:
                pass
            # optional oversmooth for gcn fallback
            if not self.training and getattr(self, '_track_os', False):
                self._gcn_sims = [
                    _mean_pairwise_cosine(gcn_inputs, node_mask),
                    _mean_pairwise_cosine(diffused_nodes, node_mask),
                ]

        node_outputs = self.layernorm(diffused_nodes)

        node_outputs1 = node_outputs.unsqueeze(1).expand(batch, seq, seq, self.gcn_dim)
        node_outputs2 = node_outputs1.permute(0, 2, 1, 3).contiguous()
        edge_outputs = self.highway(weight_adj, node_outputs1, node_outputs2)

        return node_outputs, edge_outputs


class Biaffine(nn.Module):
    def __init__(self, args, in1_features, in2_features, out_features, bias=(True, True)):
        super(Biaffine, self).__init__()
        self.args = args
        self.in1_features = in1_features
        self.in2_features = in2_features
        self.out_features = out_features
        self.bias = bias
        self.linear_input_size = in1_features + int(bias[0])
        self.linear_output_size = out_features * (in2_features + int(bias[1]))
        self.linear = torch.nn.Linear(in_features=self.linear_input_size,
                                    out_features=self.linear_output_size,
                                    bias=False)

    def forward(self, input1, input2):
        batch_size, len1, dim1 = input1.size()
        batch_size, len2, dim2 = input2.size()
        if self.bias[0]:
            ones = torch.ones(batch_size, len1, 1).to(self.args.device)
            input1 = torch.cat((input1, ones), dim=2)
            dim1 += 1
        if self.bias[1]:
            ones = torch.ones(batch_size, len2, 1).to(self.args.device)
            input2 = torch.cat((input2, ones), dim=2)
            dim2 += 1
        affine = self.linear(input1)
        affine = affine.view(batch_size, len1 * self.out_features, dim2)
        input2 = torch.transpose(input2, 1, 2)
        biaffine = torch.bmm(affine, input2)
        biaffine = torch.transpose(biaffine, 1, 2)
        biaffine = biaffine.contiguous().view(batch_size, len2, len1, self.out_features)
        return biaffine


class EMCGCN(torch.nn.Module):
    def __init__(self, args):
        super(EMCGCN, self).__init__()
        self.args = args
        self.bert = AutoModel.from_pretrained(args.bert_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(args.bert_model_path)
        self.dropout_output = torch.nn.Dropout(args.emb_dropout)

        self.deprel_emb = torch.nn.Embedding(args.deprel_size, args.class_num, padding_idx=0)
        self.synpost_emb = torch.nn.Embedding(args.synpost_size, args.class_num, padding_idx=0)

        self.triplet_biaffine = Biaffine(args, args.gcn_dim, args.gcn_dim, args.class_num, bias=(True, True))
        self.ap_fc = nn.Linear(args.bert_feature_dim, args.gcn_dim)
        self.op_fc = nn.Linear(args.bert_feature_dim, args.gcn_dim)
        self.dense = nn.Linear(args.bert_feature_dim, args.gcn_dim)
        self.global_feature_proj = nn.Linear(args.external_feature_dim, args.bert_feature_dim)

        self.num_layers = args.num_layers
        self.gcn_layers = nn.ModuleList()
        self.layernorm = LayerNorm(args.bert_feature_dim)

        self.use_implicit_enhancement = args.use_implicit_enhancement
        self.use_hybrid_diffusion = args.use_hybrid_diffusion
        self.use_semantic_view = getattr(args, 'use_semantic_view', True)
        self.use_syntax_view = getattr(args, 'use_syntax_view', True)
        self.use_position_view = getattr(args, 'use_position_view', True)
        self.use_mask_injection = getattr(args, 'use_mask_injection', True)
        self.use_adaptive_weights = getattr(args, 'use_adaptive_weights', True)
        self.use_topk = getattr(args, 'use_topk', True)
        self.diffusion_mode = getattr(args, 'diffusion_mode', 'hybrid')
        self.track_oversmooth = getattr(args, 'track_oversmooth', False)

        for i in range(self.num_layers):
            self.gcn_layers.append(
                GraphConvLayer(
                    args.device, args.gcn_dim, 3 * args.class_num, args.class_num, args.pooling,
                    use_hybrid_diffusion=args.use_hybrid_diffusion,
                    topk=args.topk, ppr_alpha=args.ppr_alpha,
                    diffusion_iter=args.diffusion_iter,
                    use_adaptive_weights=self.use_adaptive_weights,
                    use_topk=self.use_topk,
                    diffusion_mode=self.diffusion_mode,
                    track_oversmooth=self.track_oversmooth,
                ))

        self.implicit_emb = nn.Embedding(3, args.bert_feature_dim, padding_idx=0)
        self.sentence_proj = nn.Linear(args.bert_feature_dim, args.bert_feature_dim)

    def forward(self, tokens, masks, implicit_ids, word_pair_position, word_pair_deprel,
                word_pair_pos, word_pair_synpost, external_global_feature):
        bert_output = self.bert(tokens, masks)
        bert_feature = bert_output.last_hidden_state
        bert_feature = self.dropout_output(bert_feature)

        if self.use_implicit_enhancement:
            implicit_vectors = self.implicit_emb(implicit_ids)
            bert_feature = bert_feature + implicit_vectors

            pooled_proj = self.global_feature_proj(external_global_feature)
            pooled_expand = pooled_proj.unsqueeze(1).expand(-1, bert_feature.size(1), -1)

            if getattr(self, 'use_mask_injection', True):
                implicit_mask = (implicit_ids > 0).unsqueeze(-1).float()
                implicit_mask = implicit_mask.expand(-1, -1, bert_feature.size(2))
            else:
                # 消融：全局注入（无 mask）
                implicit_mask = masks.unsqueeze(-1).expand(-1, -1, bert_feature.size(2)).float()

            if not self.training:
                valid_mask = (implicit_ids > 0)
                if valid_mask.any():
                    valid_bert_feats = bert_feature[valid_mask]
                    valid_llm_feats = pooled_expand[valid_mask]
                    bert_l2_norm = torch.norm(valid_bert_feats, p=2, dim=-1).mean().item()
                    llm_l2_norm = torch.norm(valid_llm_feats, p=2, dim=-1).mean().item()
                    total_norm = bert_l2_norm + llm_l2_norm
                    llm_ratio = (llm_l2_norm / total_norm) * 100 if total_norm > 0 else 0
                    cos_sim = F.cosine_similarity(valid_bert_feats, valid_llm_feats, dim=-1).mean().item()
                    if not hasattr(self, 'analysis_metrics'):
                        self.analysis_metrics = {
                            'bert_norm': [], 'llm_norm': [], 'llm_ratio': [], 'cos_sim': []}
                    self.analysis_metrics['bert_norm'].append(bert_l2_norm)
                    self.analysis_metrics['llm_norm'].append(llm_l2_norm)
                    self.analysis_metrics['llm_ratio'].append(llm_ratio)
                    self.analysis_metrics['cos_sim'].append(cos_sim)

            bert_feature = bert_feature + pooled_expand * implicit_mask

        batch, seq = masks.shape
        tensor_masks = masks.unsqueeze(1).expand(batch, seq, seq).unsqueeze(-1)

        word_pair_deprel_emb = self.deprel_emb(word_pair_deprel)
        word_pair_synpost_emb = self.synpost_emb(word_pair_synpost)

        ap_node = F.relu(self.ap_fc(bert_feature))
        op_node = F.relu(self.op_fc(bert_feature))
        biaffine_edge = self.triplet_biaffine(ap_node, op_node)
        gcn_input = F.relu(self.dense(bert_feature))
        gcn_outputs = gcn_input

        # 视图消融：关闭的视图置零（旧 ckpt 可能无这些字段）
        if not getattr(self, 'use_semantic_view', True):
            biaffine_edge = torch.zeros_like(biaffine_edge)
        if not getattr(self, 'use_syntax_view', True):
            word_pair_deprel_emb = torch.zeros_like(word_pair_deprel_emb)
        if not getattr(self, 'use_position_view', True):
            word_pair_synpost_emb = torch.zeros_like(word_pair_synpost_emb)

        biaffine_edge_softmax = F.softmax(biaffine_edge, dim=-1) * tensor_masks
        word_pair_deprel_emb_softmax = F.softmax(word_pair_deprel_emb, dim=-1) * tensor_masks
        word_pair_synpost_emb_softmax = F.softmax(word_pair_synpost_emb, dim=-1) * tensor_masks

        self_loop = []
        for _ in range(batch):
            self_loop.append(torch.eye(seq))
        self_loop = torch.stack(self_loop).to(self.args.device).unsqueeze(1).expand(
            batch, 3 * self.args.class_num, seq, seq) * tensor_masks.permute(0, 3, 1, 2).contiguous()

        weight_prob = torch.cat([biaffine_edge, word_pair_deprel_emb, word_pair_synpost_emb], dim=-1)
        weight_prob_softmax = torch.cat(
            [biaffine_edge_softmax, word_pair_deprel_emb_softmax, word_pair_synpost_emb_softmax], dim=-1)

        weight_prob_list = [biaffine_edge, word_pair_deprel_emb, word_pair_synpost_emb]

        for _layer in range(self.num_layers):
            gcn_outputs, weight_prob = self.gcn_layers[_layer](
                weight_prob_softmax, weight_prob, gcn_outputs, self_loop, node_mask=masks)
            weight_prob_list.append(weight_prob)

            # 收集过平滑曲线
            if getattr(self, 'track_oversmooth', False) and not self.training:
                diff = self.gcn_layers[_layer].diffusion
                if diff is not None and diff.last_layer_sims is not None:
                    if not hasattr(self, 'oversmooth_metrics'):
                        self.oversmooth_metrics = {'layer_sims_batches': []}
                    self.oversmooth_metrics['layer_sims_batches'].append(diff.last_layer_sims)

        return weight_prob_list
