"""
TransR: Learning Entity and Relation Embeddings for Knowledge Graph Completion
Lin et al., AAAI 2015

Score function: -|| M_r * h + r - M_r * t ||_2^2
Each relation r has its own projection matrix M_r that maps entity embeddings
from the entity space (dim d) into the relation-specific space (dim k).

Key properties
- More expressive than TransE / TransH (separate entity and relation spaces).
- Higher memory cost: num_relations × d × k projection matrices.
- Use num_bases to reduce cost via basis decomposition (CTransR variant).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransREncoder(nn.Module):
    """
    TransR encoder.

    Args:
        num_nodes      : Total number of entities.
        num_relations  : Total number of relation types.
        embedding_dim  : Entity embedding dimension  d.
        hidden_dim     : Relation / projection space dimension  k.
                         If None, defaults to embedding_dim.
        num_bases      : If set, use basis decomposition to reduce the
                         num_relations projection matrices to num_bases
                         shared matrices + mixing weights.
        dropout        : Dropout rate.
        **kwargs       : Absorbs unused kwargs.
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        embedding_dim: int = 128,
        hidden_dim: int | None = None,
        num_bases: int | None = None,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_relations = num_relations
        self.d = embedding_dim                            # entity space dim
        self.k = hidden_dim if hidden_dim else embedding_dim  # relation space dim
        self.num_bases = num_bases

        self.entity_embeddings = nn.Embedding(num_nodes, self.d)
        self.relation_embeddings = nn.Embedding(num_relations, self.k)

        # Projection matrices M_r  (d → k)
        if num_bases is not None and num_bases < num_relations:
            # Basis decomposition: M_r = sum_b(a_rb * B_b)
            self.basis_matrices = nn.Parameter(
                torch.empty(num_bases, self.d, self.k)
            )
            self.basis_weights = nn.Embedding(num_relations, num_bases)
            self.use_bases = True
        else:
            # Full projection matrices: num_relations × d × k
            self.proj_matrices = nn.Parameter(
                torch.empty(num_relations, self.d, self.k)
            )
            self.use_bases = False

        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    # ------------------------------------------------------------------
    def _reset_parameters(self) -> None:
        scale = 6.0 / self.d ** 0.5
        nn.init.uniform_(self.entity_embeddings.weight, -scale, scale)
        nn.init.uniform_(self.relation_embeddings.weight, -scale, scale)
        if self.use_bases:
            nn.init.xavier_uniform_(self.basis_matrices)
            nn.init.uniform_(self.basis_weights.weight, -scale, scale)
        else:
            nn.init.xavier_uniform_(self.proj_matrices.view(self.num_relations, self.d, self.k))

    # ------------------------------------------------------------------
    def _get_proj_matrices(self, rel_idx: torch.Tensor) -> torch.Tensor:
        """Return projection matrices for given relation indices. [B, d, k]"""
        if self.use_bases:
            # [B, num_bases]  ×  [num_bases, d, k]  →  [B, d, k]
            w = self.basis_weights(rel_idx)          # [B, num_bases]
            # einsum: bm, mdk -> bdk
            M = torch.einsum('bm,mdk->bdk', w, self.basis_matrices)
        else:
            M = self.proj_matrices[rel_idx]          # [B, d, k]
        return M

    def _project_entity(
        self,
        entity_emb: torch.Tensor,   # [B, d]
        M: torch.Tensor,            # [B, d, k]
    ) -> torch.Tensor:
        """Project entity from entity space to relation space. [B, k]"""
        # [B, 1, d] × [B, d, k] → [B, 1, k] → [B, k]
        proj = torch.bmm(entity_emb.unsqueeze(1), M).squeeze(1)
        return F.normalize(proj, p=2, dim=-1)

    # ------------------------------------------------------------------
    def forward(
        self,
        edge_index: torch.Tensor,   # ignored
        edge_type: torch.Tensor,    # ignored
    ) -> torch.Tensor:
        """Return entity embeddings [num_nodes, d]."""
        return F.normalize(self.entity_embeddings.weight, p=2, dim=-1)

    def score_triples(
        self,
        head_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        tail_idx: torch.Tensor,
    ) -> torch.Tensor:
        h = self.dropout(F.normalize(self.entity_embeddings(head_idx), p=2, dim=-1))
        t = self.dropout(F.normalize(self.entity_embeddings(tail_idx), p=2, dim=-1))
        r = self.dropout(self.relation_embeddings(rel_idx))
        M = self._get_proj_matrices(rel_idx)

        h_r = self._project_entity(h, M)
        t_r = self._project_entity(t, M)

        return -torch.sum((h_r + r - t_r) ** 2, dim=-1)

    def score_all_tails(
        self,
        head_emb: torch.Tensor,         # [B, d]
        rel_idx: torch.Tensor,          # [B]
        all_entity_emb: torch.Tensor,   # [N, d]
    ) -> torch.Tensor:
        """Score all entities as tail. Returns [B, N]."""
        r = self.relation_embeddings(rel_idx)   # [B, k]
        M = self._get_proj_matrices(rel_idx)    # [B, d, k]

        # Project head into relation space
        h_r = self._project_entity(head_emb, M)    # [B, k]

        # Project ALL entities into each relation's space
        # all_entity_emb: [N, d]  M: [B, d, k]
        # [B, N, k]  =  [N, d] @ [B, d, k]  (for each b)
        e_exp = all_entity_emb.unsqueeze(0).expand(M.size(0), -1, -1)  # [B, N, d]
        t_r = torch.bmm(e_exp, M)                                       # [B, N, k]
        t_r = F.normalize(t_r, p=2, dim=-1)

        hr_exp = (h_r + r).unsqueeze(1)    # [B, 1, k]
        diff = hr_exp - t_r                 # [B, N, k]
        return -torch.sum(diff ** 2, dim=-1)


class TransRDecoder(nn.Module):
    def __init__(self, encoder: TransREncoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, head_emb, tail_emb, rel_idx):
        r = self.encoder.relation_embeddings(rel_idx)
        M = self.encoder._get_proj_matrices(rel_idx)
        h_r = self.encoder._project_entity(head_emb, M)
        t_r = self.encoder._project_entity(tail_emb, M)
        return -torch.sum((h_r + r - t_r) ** 2, dim=-1)

    def score_all_tails(self, head_emb, rel_idx, all_entity_emb):
        return self.encoder.score_all_tails(head_emb, rel_idx, all_entity_emb)


class TransRModel(nn.Module):
    """Self-contained TransR model."""

    def __init__(self, num_nodes, num_relations, embedding_dim=128,
                 hidden_dim=None, num_bases=None, dropout=0.1, **kwargs):
        super().__init__()
        self.encoder = TransREncoder(
            num_nodes=num_nodes,
            num_relations=num_relations,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_bases=num_bases,
            dropout=dropout,
        )
        self.decoder = TransRDecoder(self.encoder)

    def forward(self, edge_index, edge_type, head_indices,
                tail_indices, relation_types):
        all_emb = self.encoder(edge_index, edge_type)
        head_emb = all_emb[head_indices]
        tail_emb = all_emb[tail_indices]
        return self.decoder(head_emb, tail_emb, relation_types)
