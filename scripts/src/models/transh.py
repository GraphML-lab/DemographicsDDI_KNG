"""
TransH: Knowledge Graph Embedding by Translating on Hyperplanes
Wang et al., AAAI 2014

Score function: -|| h_perp + d_r - t_perp ||_2^2
where h_perp and t_perp are the projections of h and t onto a relation-
specific hyperplane defined by normal vector w_r.

Key properties
- Extends TransE to handle 1-to-N, N-to-1 and N-to-N relations.
- Each relation has both a translation vector d_r and a normal vector w_r.
- Constraints:  ||w_r|| = 1,  ||d_r|| ≤ 1,  |w_r · e| ≤ ε for all entities.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransHEncoder(nn.Module):
    """
    TransH entity + relation hyperplane embeddings.

    Args:
        num_nodes      : Total number of entities.
        num_relations  : Total number of relation types.
        embedding_dim  : Dimension for entity, translation, and normal embeddings.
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

        # Entity embeddings
        self.entity_embeddings = nn.Embedding(num_nodes, embedding_dim)

        # Per-relation translation vector d_r
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)

        # Per-relation hyperplane normal vector w_r (kept unit-norm)
        self.normal_vectors = nn.Embedding(num_relations, embedding_dim)

        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        scale = 6.0 / self.embedding_dim ** 0.5
        for emb in (self.entity_embeddings, self.relation_embeddings, self.normal_vectors):
            nn.init.uniform_(emb.weight, -scale, scale)

        # Normalise normals to unit length
        with torch.no_grad():
            self.normal_vectors.weight.data = F.normalize(
                self.normal_vectors.weight.data, p=2, dim=-1
            )

    # ------------------------------------------------------------------
    def _project(
        self,
        entity_emb: torch.Tensor,     # [..., d]
        normal: torch.Tensor,         # [..., d]  unit vectors
    ) -> torch.Tensor:
        """Project entity onto the hyperplane perpendicular to normal."""
        # e_perp = e - (e · w) * w
        dot = (entity_emb * normal).sum(dim=-1, keepdim=True)   # [..., 1]
        return entity_emb - dot * normal

    # ------------------------------------------------------------------
    def forward(
        self,
        edge_index: torch.Tensor,  # ignored
        edge_type: torch.Tensor,   # ignored
    ) -> torch.Tensor:
        """Return entity embeddings (normalised). [num_nodes, d]"""
        return F.normalize(self.entity_embeddings.weight, p=2, dim=-1)

    def score_triples(
        self,
        head_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        tail_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        TransH score: -|| h_perp + d_r - t_perp ||_2^2   Higher = more plausible.
        """
        h = self.dropout(F.normalize(self.entity_embeddings(head_idx), p=2, dim=-1))
        t = self.dropout(F.normalize(self.entity_embeddings(tail_idx), p=2, dim=-1))
        d = self.dropout(self.relation_embeddings(rel_idx))
        w = F.normalize(self.normal_vectors(rel_idx), p=2, dim=-1)

        h_perp = self._project(h, w)
        t_perp = self._project(t, w)

        return -torch.sum((h_perp + d - t_perp) ** 2, dim=-1)

    def score_all_tails(
        self,
        head_emb: torch.Tensor,         # [B, d]  pre-normalised
        rel_idx: torch.Tensor,          # [B]
        all_entity_emb: torch.Tensor,   # [N, d]  pre-normalised
    ) -> torch.Tensor:
        """Score all entities as tail. Returns [B, N]."""
        d = self.relation_embeddings(rel_idx)                         # [B, d]
        w = F.normalize(self.normal_vectors(rel_idx), p=2, dim=-1)   # [B, d]

        # Project head
        h_perp = self._project(head_emb, w)                          # [B, d]

        # Project all entities onto this relation's hyperplane
        # w: [B, d]  →  [B, 1, d]
        # all_entity_emb: [N, d]  →  [1, N, d]
        w_exp = w.unsqueeze(1)                                        # [B, 1, d]
        e_exp = all_entity_emb.unsqueeze(0)                          # [1, N, d]

        dots = (e_exp * w_exp).sum(dim=-1, keepdim=True)             # [B, N, 1]
        t_perp = e_exp - dots * w_exp                                # [B, N, d]

        # [B, 1, d] + [B, 1, d]  =  [B, 1, d]  broadcast to [B, N, d]
        hr = (h_perp + d).unsqueeze(1)                               # [B, 1, d]
        diff = hr - t_perp                                           # [B, N, d]
        return -torch.sum(diff ** 2, dim=-1)                         # [B, N]


class TransHDecoder(nn.Module):
    def __init__(self, encoder: TransHEncoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, head_emb, tail_emb, rel_idx):
        d = self.encoder.relation_embeddings(rel_idx)
        w = F.normalize(self.encoder.normal_vectors(rel_idx), p=2, dim=-1)
        h_perp = self.encoder._project(head_emb, w)
        t_perp = self.encoder._project(tail_emb, w)
        return -torch.sum((h_perp + d - t_perp) ** 2, dim=-1)

    def score_all_tails(self, head_emb, rel_idx, all_entity_emb):
        return self.encoder.score_all_tails(head_emb, rel_idx, all_entity_emb)


class TransHModel(nn.Module):
    """
    Self-contained TransH model.
    forward(edge_index, edge_type, head_idx, tail_idx, rel_idx) -> [B]
    """

    def __init__(self, num_nodes, num_relations, embedding_dim=128,
                 dropout=0.1, **kwargs):
        super().__init__()
        self.encoder = TransHEncoder(
            num_nodes=num_nodes,
            num_relations=num_relations,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.decoder = TransHDecoder(self.encoder)

    def forward(self, edge_index, edge_type, head_indices,
                tail_indices, relation_types):
        all_emb = self.encoder(edge_index, edge_type)
        head_emb = all_emb[head_indices]
        tail_emb = all_emb[tail_indices]
        return self.decoder(head_emb, tail_emb, relation_types)
