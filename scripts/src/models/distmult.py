"""
DistMult: Embedding Entities and Relations for Learning and Inference in KGs
Yang et al., ICLR 2015

Score function: <h, r, t>  =  sum_i(h_i * r_i * t_i)
Element-wise tri-linear product using a diagonal relation matrix.

Key properties
- Very fast; only three embedding lookups and an element-wise product.
- Symmetric: score(h, r, t) == score(t, r, h), which biases toward
  symmetric relations.  Asymmetric relations are harder to capture.
- Typically requires regularisation (L2 or DURA) to avoid degenerate solutions.
- Despite its simplicity, competitive on many standard benchmarks.

Note: This is the same decoder that already exists in rgcn.py (LinkPredictor).
Here we expose a self-contained standalone model that can also be used
as an encoder-free baseline (no graph convolution).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistMultEncoder(nn.Module):
    """
    DistMult entity + relation embeddings (pure embedding lookup, no GNN).

    Args:
        num_nodes      : Number of entities.
        num_relations  : Number of relation types.
        embedding_dim  : Embedding dimension.
        dropout        : Dropout rate.
        **kwargs       : Absorbs hidden_dim, num_bases, etc.
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        embedding_dim: int = 128,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim

        self.entity_embeddings = nn.Embedding(num_nodes, embedding_dim)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.entity_embeddings.weight.data.unsqueeze(0)).squeeze(0)
        nn.init.xavier_uniform_(self.relation_embeddings.weight.data.unsqueeze(0)).squeeze(0)

    # ------------------------------------------------------------------
    def forward(
        self,
        edge_index: torch.Tensor,   # ignored
        edge_type: torch.Tensor,    # ignored
    ) -> torch.Tensor:
        """Return entity embeddings [N, d]."""
        return self.entity_embeddings.weight

    def score_triples(
        self,
        head_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        tail_idx: torch.Tensor,
    ) -> torch.Tensor:
        """DistMult score: sum(h * r * t). [B]"""
        h = self.dropout(self.entity_embeddings(head_idx))
        r = self.dropout(self.relation_embeddings(rel_idx))
        t = self.dropout(self.entity_embeddings(tail_idx))
        return (h * r * t).sum(dim=-1)

    def score_all_tails(
        self,
        head_emb: torch.Tensor,         # [B, d]
        rel_idx: torch.Tensor,          # [B]
        all_entity_emb: torch.Tensor,   # [N, d]
    ) -> torch.Tensor:
        """Score every entity as tail. Returns [B, N]."""
        r = self.relation_embeddings(rel_idx)   # [B, d]
        hr = head_emb * r                       # [B, d]
        # [B, d] @ [d, N]  →  [B, N]
        return hr @ all_entity_emb.t()


class DistMultDecoder(nn.Module):
    """Decoder wrapper that matches the EncoderDecoderModel interface."""

    def __init__(self, encoder: DistMultEncoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, head_emb, tail_emb, rel_idx):
        r = self.encoder.relation_embeddings(rel_idx)
        return (head_emb * r * tail_emb).sum(dim=-1)

    def score_all_tails(self, head_emb, rel_idx, all_entity_emb):
        return self.encoder.score_all_tails(head_emb, rel_idx, all_entity_emb)


class DistMultModel(nn.Module):
    """Self-contained DistMult model."""

    def __init__(self, num_nodes, num_relations, embedding_dim=128,
                 dropout=0.1, **kwargs):
        super().__init__()
        self.encoder = DistMultEncoder(
            num_nodes=num_nodes,
            num_relations=num_relations,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.decoder = DistMultDecoder(self.encoder)

    def forward(self, edge_index, edge_type, head_indices,
                tail_indices, relation_types):
        all_emb = self.encoder(edge_index, edge_type)
        head_emb = all_emb[head_indices]
        tail_emb = all_emb[tail_indices]
        return self.decoder(head_emb, tail_emb, relation_types)
