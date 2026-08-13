"""
CompGCN: Composition-Based Multi-Relational Graph Convolutional Networks
Vashishth et al., ICLR 2020

CompGCN is a GNN-based model that jointly learns entity and relation embeddings
through a composition function applied during neighbourhood aggregation.

Forward pass for an entity v:
    h_v^{l+1} = f( sum_{(u,r) in N(v)} W_lambda(r) * phi(h_u^l, h_r^l) )

where phi is a composition function (subtract / multiply / circular correlation)
and lambda(r) distinguishes original / inverse / self-loop relation types.

Key properties
- GNN-based: uses graph structure for richer entity representations.
- Generalises many KGE methods through choice of phi and scoring function.
- Relation embeddings are updated as: h_r^{l+1} = W_rel * h_r^l.
- Pairs naturally with any decoder (DistMult, TransE, etc.).

This implementation uses the DistMult decoder by default (as in the paper)
and supports the three composition functions: sub, mult, corr.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter


ComposeOp = Literal['sub', 'mult', 'corr']

# Relation type tags used during aggregation
_ORIG = 0   # original direction
_INV  = 1   # inverse direction (automatically created)
_SELF = 2   # self-loop


def _circular_corr(h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Circular correlation: h ★ r via FFT."""
    H = torch.fft.rfft(h, dim=-1)
    R = torch.fft.rfft(r, dim=-1)
    return torch.fft.irfft(torch.conj(H) * R, n=h.shape[-1], dim=-1)


def compose(h: torch.Tensor, r: torch.Tensor, op: ComposeOp) -> torch.Tensor:
    if op == 'sub':
        return h - r
    elif op == 'mult':
        return h * r
    elif op == 'corr':
        return _circular_corr(h, r)
    else:
        raise ValueError(f"Unknown composition op: {op}")


class CompGCNLayer(nn.Module):
    """
    Single CompGCN message-passing layer.

    Aggregates from (original + inverse) neighbours and adds self-loop.
    Relation embeddings are linearly transformed: h_r' = W_rel * h_r.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_relations: int,
        compose_op: ComposeOp = 'sub',
        dropout: float = 0.1,
        use_bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.compose_op = compose_op

        # Three weight matrices for original / inverse / self-loop
        self.W_orig = nn.Linear(in_channels, out_channels, bias=False)
        self.W_inv  = nn.Linear(in_channels, out_channels, bias=False)
        self.W_self = nn.Linear(in_channels, out_channels, bias=False)

        # Relation transform
        self.W_rel  = nn.Linear(in_channels, out_channels, bias=False)

        self.bias = nn.Parameter(torch.zeros(out_channels)) if use_bias else None
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_channels)

    def forward(
        self,
        x: torch.Tensor,           # [N, in_channels]  entity embeddings
        rel_emb: torch.Tensor,     # [R, in_channels]  relation embeddings
        edge_index: torch.Tensor,  # [2, E]
        edge_type: torch.Tensor,   # [E]  (original relation indices 0..R-1)
        num_nodes: int,
        num_relations: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns updated (entity_emb, relation_emb)."""

        # ── Build augmented edge set with inverse edges ───────────────
        src = edge_index[0]   # [E]
        dst = edge_index[1]   # [E]

        # Inverse edges: swap src/dst, map relation r → r + num_relations
        inv_src   = dst
        inv_dst   = src
        inv_etype = edge_type + num_relations

        aug_src   = torch.cat([src, inv_src])                          # [2E]
        aug_dst   = torch.cat([dst, inv_dst])                          # [2E]
        aug_etype = torch.cat([edge_type, inv_etype])                  # [2E]

        # ── Gather neighbour entity + relation embeddings ─────────────
        # All relation embeddings: [orig | inverse copies]
        rel_emb_aug = torch.cat([rel_emb, rel_emb], dim=0)            # [2R, d]
        neigh_emb = x[aug_src]                                         # [2E, d]
        edge_rel_emb = rel_emb_aug[aug_etype]                         # [2E, d]

        # ── Compose ───────────────────────────────────────────────────
        composed = compose(neigh_emb, edge_rel_emb, self.compose_op)  # [2E, d]
        composed = self.dropout(composed)

        # ── Separate original vs inverse messages ─────────────────────
        E = edge_index.size(1)
        # Original edges → W_orig
        orig_msg  = self.W_orig(composed[:E])
        orig_agg  = scatter(orig_msg, aug_dst[:E], dim=0,
                            dim_size=num_nodes, reduce='mean')

        # Inverse edges → W_inv
        inv_msg   = self.W_inv(composed[E:])
        inv_agg   = scatter(inv_msg, aug_dst[E:], dim=0,
                            dim_size=num_nodes, reduce='mean')

        # Self-loop → W_self
        self_agg  = self.W_self(x)                                    # [N, out]

        # ── Aggregate & normalise ─────────────────────────────────────
        h_new = orig_agg + inv_agg + self_agg
        if self.bias is not None:
            h_new = h_new + self.bias
        h_new = self.norm(F.relu(h_new))

        # ── Update relation embeddings ────────────────────────────────
        rel_new = self.W_rel(rel_emb)                                  # [R, out]

        return h_new, rel_new


class CompGCNEncoder(nn.Module):
    """
    Multi-layer CompGCN encoder.

    Args:
        num_nodes      : Number of entities.
        num_relations  : Number of (original) relation types.
        embedding_dim  : Initial embedding dimension.
        hidden_dim     : Hidden / output dimension after GCN layers.
        compose_op     : Composition function ('sub', 'mult', 'corr').
        num_layers     : Number of CompGCN layers (default 2).
        dropout        : Dropout rate.
        **kwargs       : Absorbs num_bases, use_layer_norm, etc.
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        embedding_dim: int = 128,
        hidden_dim: int | None = None,
        compose_op: ComposeOp = 'sub',
        num_layers: int = 2,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_relations = num_relations
        self.compose_op = compose_op
        out_dim = hidden_dim if hidden_dim else embedding_dim

        # Learnable initial embeddings
        self.entity_embeddings  = nn.Embedding(num_nodes, embedding_dim)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)

        # GCN layers
        dims = [embedding_dim] + [out_dim] * num_layers
        self.layers = nn.ModuleList([
            CompGCNLayer(
                in_channels=dims[i],
                out_channels=dims[i + 1],
                num_relations=num_relations,
                compose_op=compose_op,
                dropout=dropout,
            )
            for i in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.entity_embeddings.weight)
        nn.init.xavier_uniform_(self.relation_embeddings.weight)

    def forward(
        self,
        edge_index: torch.Tensor,   # [2, E]
        edge_type: torch.Tensor,    # [E]
    ) -> torch.Tensor:
        """Returns final entity embeddings [N, hidden_dim]."""
        x = self.entity_embeddings.weight
        r = self.relation_embeddings.weight

        for layer in self.layers:
            x, r = layer(
                x, r, edge_index, edge_type,
                self.num_nodes, self.num_relations
            )
        return x

    def get_relation_embeddings(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """Run forward and return relation embeddings [R, hidden_dim]."""
        x = self.entity_embeddings.weight
        r = self.relation_embeddings.weight
        for layer in self.layers:
            x, r = layer(x, r, edge_index, edge_type,
                         self.num_nodes, self.num_relations)
        return r

    # score_all_tails  is defined on the decoder
    def score_all_tails(
        self,
        head_emb: torch.Tensor,
        rel_idx: torch.Tensor,
        all_entity_emb: torch.Tensor,
    ) -> torch.Tensor:
        """DistMult scoring for all tails. [B, N]"""
        # Need current relation embeddings — stored after last forward call
        raise NotImplementedError(
            "Use CompGCNModel.forward() which caches relation embeddings."
        )


class CompGCNDecoder(nn.Module):
    """
    DistMult decoder for CompGCN.
    Uses the relation embeddings produced by the last encoder forward pass.
    """

    def __init__(self, encoder: CompGCNEncoder):
        super().__init__()
        self.encoder = encoder
        self._cached_rel_emb: torch.Tensor | None = None

    def set_relation_embeddings(self, rel_emb: torch.Tensor) -> None:
        """Cache relation embeddings from the last encoder pass."""
        self._cached_rel_emb = rel_emb

    def forward(self, head_emb, tail_emb, rel_idx):
        r = self._cached_rel_emb[rel_idx]
        return (head_emb * r * tail_emb).sum(dim=-1)

    def score_all_tails(self, head_emb, rel_idx, all_entity_emb):
        r = self._cached_rel_emb[rel_idx]   # [B, d]
        hr = head_emb * r                   # [B, d]
        return hr @ all_entity_emb.t()      # [B, N]


class CompGCNModel(nn.Module):
    """
    Self-contained CompGCN model.
    forward(edge_index, edge_type, head_idx, tail_idx, rel_idx) -> [B]
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        embedding_dim: int = 128,
        hidden_dim: int | None = None,
        compose_op: ComposeOp = 'sub',
        num_layers: int = 2,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.encoder = CompGCNEncoder(
            num_nodes=num_nodes,
            num_relations=num_relations,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            compose_op=compose_op,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.decoder = CompGCNDecoder(self.encoder)

    def forward(self, edge_index, edge_type, head_indices,
                tail_indices, relation_types):
        # Run encoder, caching relation embeddings for decoder
        x = self.encoder.entity_embeddings.weight
        r = self.encoder.relation_embeddings.weight
        for layer in self.encoder.layers:
            x, r = layer(x, r, edge_index, edge_type,
                         self.encoder.num_nodes,
                         self.encoder.num_relations)
        # Cache updated relation embeddings
        self.decoder.set_relation_embeddings(r)

        head_emb = x[head_indices]
        tail_emb = x[tail_indices]
        return self.decoder(head_emb, tail_emb, relation_types)
