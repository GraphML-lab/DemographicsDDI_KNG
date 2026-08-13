"""
RESCAL: A Three-Way Model for Collective Learning on Multi-Relational Data
Nickel et al., ICML 2011

Score function: h^T * M_r * t
Each relation r has a full d×d matrix M_r (bilinear form).

Key properties
- Most expressive of the classic family: full matrix per relation.
- Memory: num_relations × d^2 parameters for relation matrices.
- Use num_bases (basis decomposition) to control parameter count.
- Subsumes DistMult (diagonal M_r) and HolE.

Note on scale: with d=128 and R=14 relations, the matrices are only
14 × 128^2 ≈ 230K parameters, which is manageable.  For larger R or d,
set num_bases to reduce the parameter count.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RESCALEncoder(nn.Module):
    """
    RESCAL entity embeddings + per-relation bilinear matrices.

    Args:
        num_nodes      : Number of entities.
        num_relations  : Number of relation types.
        embedding_dim  : Entity embedding dimension d.
        num_bases      : If set, factorize M_r = sum_b(a_rb * B_b)
                         where B_b ∈ R^{d×d} are shared bases.
        dropout        : Dropout rate.
        **kwargs       : Absorbs hidden_dim, etc.
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        embedding_dim: int = 128,
        num_bases: int | None = None,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_relations = num_relations
        self.d = embedding_dim
        self.num_bases = num_bases

        self.entity_embeddings = nn.Embedding(num_nodes, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        if num_bases is not None and num_bases < num_relations:
            # Basis decomposition
            self.basis_matrices = nn.Parameter(
                torch.empty(num_bases, embedding_dim, embedding_dim)
            )
            self.basis_weights = nn.Embedding(num_relations, num_bases)
            self.use_bases = True
        else:
            # Full relation matrices: [R, d, d]
            self.relation_matrices = nn.Parameter(
                torch.empty(num_relations, embedding_dim, embedding_dim)
            )
            self.use_bases = False

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.entity_embeddings.weight)
        if self.use_bases:
            for i in range(self.basis_matrices.shape[0]):
                nn.init.xavier_uniform_(self.basis_matrices[i])
            nn.init.xavier_uniform_(self.basis_weights.weight)
        else:
            for i in range(self.num_relations):
                nn.init.xavier_uniform_(self.relation_matrices[i])

    # ------------------------------------------------------------------
    def _get_relation_matrices(self, rel_idx: torch.Tensor) -> torch.Tensor:
        """Return [B, d, d] relation matrices."""
        if self.use_bases:
            w = self.basis_weights(rel_idx)              # [B, num_bases]
            # [B, num_bases] × [num_bases, d, d] → [B, d, d]
            M = torch.einsum('bn,ndd->bdd', w, self.basis_matrices)
        else:
            M = self.relation_matrices[rel_idx]          # [B, d, d]
        return M

    # ------------------------------------------------------------------
    def forward(
        self,
        edge_index: torch.Tensor,   # ignored
        edge_type: torch.Tensor,    # ignored
    ) -> torch.Tensor:
        return self.entity_embeddings.weight

    def score_triples(
        self,
        head_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        tail_idx: torch.Tensor,
    ) -> torch.Tensor:
        """h^T M_r t. [B]"""
        h = self.dropout(self.entity_embeddings(head_idx))   # [B, d]
        t = self.dropout(self.entity_embeddings(tail_idx))   # [B, d]
        M = self._get_relation_matrices(rel_idx)             # [B, d, d]

        # [B, 1, d] × [B, d, d] × [B, d, 1] → [B]
        hM = torch.bmm(h.unsqueeze(1), M)                   # [B, 1, d]
        return (hM * t.unsqueeze(1)).sum(dim=-1).squeeze(1)

    def score_all_tails(
        self,
        head_emb: torch.Tensor,         # [B, d]
        rel_idx: torch.Tensor,          # [B]
        all_entity_emb: torch.Tensor,   # [N, d]
    ) -> torch.Tensor:
        """
        h^T M_r t  for all N tails.  Returns [B, N].
        hM = [B, 1, d] × [B, d, d] → [B, 1, d]
        score = hM @ all_t^T  → [B, N]
        """
        M = self._get_relation_matrices(rel_idx)   # [B, d, d]
        hM = torch.bmm(head_emb.unsqueeze(1), M)  # [B, 1, d]
        return (hM @ all_entity_emb.t()).squeeze(1)


class RESCALDecoder(nn.Module):
    def __init__(self, encoder: RESCALEncoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, head_emb, tail_emb, rel_idx):
        M = self.encoder._get_relation_matrices(rel_idx)
        hM = torch.bmm(head_emb.unsqueeze(1), M)
        return (hM * tail_emb.unsqueeze(1)).sum(dim=-1).squeeze(1)

    def score_all_tails(self, head_emb, rel_idx, all_entity_emb):
        return self.encoder.score_all_tails(head_emb, rel_idx, all_entity_emb)


class RESCALModel(nn.Module):
    """Self-contained RESCAL model."""

    def __init__(self, num_nodes, num_relations, embedding_dim=128,
                 num_bases=None, dropout=0.1, **kwargs):
        super().__init__()
        self.encoder = RESCALEncoder(
            num_nodes=num_nodes,
            num_relations=num_relations,
            embedding_dim=embedding_dim,
            num_bases=num_bases,
            dropout=dropout,
        )
        self.decoder = RESCALDecoder(self.encoder)

    def forward(self, edge_index, edge_type, head_indices,
                tail_indices, relation_types):
        all_emb = self.encoder(edge_index, edge_type)
        head_emb = all_emb[head_indices]
        tail_emb = all_emb[tail_indices]
        return self.decoder(head_emb, tail_emb, relation_types)
