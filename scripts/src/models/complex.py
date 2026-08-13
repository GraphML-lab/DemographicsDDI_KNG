"""
ComplEx: Complex Embeddings for Simple Link Prediction
Trouillon et al., ICML 2016

Score function: Re(<h, r, conj(t)>)
             = Re(sum_k h_k * r_k * conj(t_k))

Entities and relations are embedded in C^d (complex space).
The Hermitian dot product allows asymmetric relation modelling.

Key properties
- Handles asymmetric, anti-symmetric, and symmetric relations.
- Equivalent to using 2d-dimensional real vectors with a specific
  bilinear structure (no extra parameters vs DistMult at same dim).
- Often achieves state-of-the-art with simple L2 regularisation.

Implementation note: we store entity/relation embeddings as real and
imaginary parts separately (two nn.Embedding tables each) so PyTorch
autograd handles everything without complex tensor support.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplExEncoder(nn.Module):
    """
    ComplEx entity and relation embeddings (complex-valued, stored as
    real + imag pairs).

    Args:
        num_nodes      : Number of entities.
        num_relations  : Number of relation types.
        embedding_dim  : Real embedding dimension d
                         (complex dim is also d, so total params = 4*N*d).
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

        # Real and imaginary parts of entity embeddings
        self.entity_re = nn.Embedding(num_nodes, embedding_dim)
        self.entity_im = nn.Embedding(num_nodes, embedding_dim)

        # Real and imaginary parts of relation embeddings
        self.relation_re = nn.Embedding(num_relations, embedding_dim)
        self.relation_im = nn.Embedding(num_relations, embedding_dim)

        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        scale = 1.0 / self.embedding_dim ** 0.5
        for emb in (self.entity_re, self.entity_im,
                    self.relation_re, self.relation_im):
            nn.init.uniform_(emb.weight, -scale, scale)

    # ------------------------------------------------------------------
    def forward(
        self,
        edge_index: torch.Tensor,   # ignored
        edge_type: torch.Tensor,    # ignored
    ) -> torch.Tensor:
        """
        Return concatenated real+imaginary entity embeddings [N, 2d].
        (Used by train.py / evaluate.py for embedding lookup; the decoder
        handles the complex dot product internally.)
        """
        return torch.cat([self.entity_re.weight,
                          self.entity_im.weight], dim=-1)

    def score_triples(
        self,
        head_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        tail_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Re(<h, r, conj(t)>)
        = Re(h) * Re(r) * Re(t)
        + Re(h) * Im(r) * Im(t)
        + Im(h) * Re(r) * Im(t)
        - Im(h) * Im(r) * Re(t)
        """
        h_re = self.dropout(self.entity_re(head_idx))
        h_im = self.dropout(self.entity_im(head_idx))
        r_re = self.dropout(self.relation_re(rel_idx))
        r_im = self.dropout(self.relation_im(rel_idx))
        t_re = self.dropout(self.entity_re(tail_idx))
        t_im = self.dropout(self.entity_im(tail_idx))

        return (
            (h_re * r_re * t_re).sum(-1)
            + (h_re * r_im * t_im).sum(-1)
            + (h_im * r_re * t_im).sum(-1)
            - (h_im * r_im * t_re).sum(-1)
        )

    def score_all_tails(
        self,
        head_emb: torch.Tensor,         # [B, 2d]  concatenated re+im
        rel_idx: torch.Tensor,          # [B]
        all_entity_emb: torch.Tensor,   # [N, 2d]
    ) -> torch.Tensor:
        """Score every entity as tail. Returns [B, N]."""
        d = self.embedding_dim
        h_re, h_im = head_emb[:, :d], head_emb[:, d:]      # [B, d]
        t_re = all_entity_emb[:, :d]                        # [N, d]
        t_im = all_entity_emb[:, d:]                        # [N, d]

        r_re = self.relation_re(rel_idx)                    # [B, d]
        r_im = self.relation_im(rel_idx)                    # [B, d]

        # Re(<h, r, conj(t)>)  where conjugate flips sign of Im(t)
        # = h_re*r_re*t_re + h_re*r_im*t_im + h_im*r_re*t_im - h_im*r_im*t_re
        # Group by tail:
        #   A = h_re*r_re + h_im*r_im  →  needs t_re
        #   B = h_re*r_im - h_im*r_im  →  actually:
        #   A_re = h_re*r_re - h_im*r_im        (real part of h*r)
        #   A_im = h_re*r_im + h_im*r_re        (imag part of h*r)
        # score = A_re @ t_re.T + A_im @ t_im.T

        hr_re = h_re * r_re - h_im * r_im    # [B, d]
        hr_im = h_re * r_im + h_im * r_re    # [B, d]

        # [B, d] @ [d, N]  +  [B, d] @ [d, N]  →  [B, N]
        return hr_re @ t_re.t() + hr_im @ t_im.t()


class ComplExDecoder(nn.Module):
    def __init__(self, encoder: ComplExEncoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, head_emb, tail_emb, rel_idx):
        """head_emb and tail_emb are [B, 2d] concatenated re+im."""
        d = self.encoder.embedding_dim
        h_re, h_im = head_emb[:, :d], head_emb[:, d:]
        t_re, t_im = tail_emb[:, :d], tail_emb[:, d:]
        r_re = self.encoder.relation_re(rel_idx)
        r_im = self.encoder.relation_im(rel_idx)
        return (
            (h_re * r_re * t_re).sum(-1)
            + (h_re * r_im * t_im).sum(-1)
            + (h_im * r_re * t_im).sum(-1)
            - (h_im * r_im * t_re).sum(-1)
        )

    def score_all_tails(self, head_emb, rel_idx, all_entity_emb):
        return self.encoder.score_all_tails(head_emb, rel_idx, all_entity_emb)


class ComplExModel(nn.Module):
    """Self-contained ComplEx model."""

    def __init__(self, num_nodes, num_relations, embedding_dim=128,
                 dropout=0.1, **kwargs):
        super().__init__()
        self.encoder = ComplExEncoder(
            num_nodes=num_nodes,
            num_relations=num_relations,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.decoder = ComplExDecoder(self.encoder)

    def forward(self, edge_index, edge_type, head_indices,
                tail_indices, relation_types):
        all_emb = self.encoder(edge_index, edge_type)   # [N, 2d]
        head_emb = all_emb[head_indices]
        tail_emb = all_emb[tail_indices]
        return self.decoder(head_emb, tail_emb, relation_types)
