"""
HolE: Holographic Embeddings of Knowledge Graphs
Nickel et al., AAAI 2016

Score function: sigma( r · (h ★ t) )
where ★ is the circular correlation operator:
    [h ★ t]_k = sum_i h_i * t_{(i+k) mod d}

Circular correlation is efficiently computed via FFT:
    h ★ t = IFFT(conj(FFT(h)) * FFT(t))

Key properties
- Captures asymmetric relations (h ★ t ≠ t ★ h).
- Compact: same embedding dimension for entities and relations.
- Theoretically subsumes RESCAL while being much more efficient.
- FFT computation means complexity is O(d log d) per triple.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def circular_correlation(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Circular correlation via FFT:  h ★ t = IFFT(conj(FFT(h)) * FFT(t))

    Args:
        h: [B, d] or [d]
        t: [B, d] or [d]  (same shape as h)

    Returns:
        Correlation tensor of same shape.
    """
    # torch.fft.rfft works along the last dimension
    H = torch.fft.rfft(h, dim=-1)
    T = torch.fft.rfft(t, dim=-1)
    # Circular correlation = conj(H) * T in frequency domain
    corr = torch.fft.irfft(torch.conj(H) * T, n=h.shape[-1], dim=-1)
    return corr


class HolEEncoder(nn.Module):
    """
    HolE entity + relation embeddings.

    Args:
        num_nodes      : Number of entities.
        num_relations  : Number of relation types.
        embedding_dim  : Embedding dimension d.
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
        return self.entity_embeddings.weight

    def score_triples(
        self,
        head_idx: torch.Tensor,
        rel_idx: torch.Tensor,
        tail_idx: torch.Tensor,
    ) -> torch.Tensor:
        """HolE score: r · (h ★ t). [B]"""
        h = self.dropout(self.entity_embeddings(head_idx))
        t = self.dropout(self.entity_embeddings(tail_idx))
        r = self.dropout(self.relation_embeddings(rel_idx))

        corr = circular_correlation(h, t)   # [B, d]
        return (r * corr).sum(dim=-1)

    def score_all_tails(
        self,
        head_emb: torch.Tensor,         # [B, d]
        rel_idx: torch.Tensor,          # [B]
        all_entity_emb: torch.Tensor,   # [N, d]
    ) -> torch.Tensor:
        """Score every entity as tail. Returns [B, N].

        Note: circular_correlation(h, t) for all N tails is computed
        efficiently by expanding dims.
        """
        r = self.relation_embeddings(rel_idx)   # [B, d]

        # h ★ t for all tails:
        # FFT(h): [B, d//2+1]   conj(FFT(h)): [B, d//2+1]
        # FFT(all_t): [N, d//2+1]
        # We want [B, N, d//2+1]

        H = torch.fft.rfft(head_emb, dim=-1)            # [B, F]
        T = torch.fft.rfft(all_entity_emb, dim=-1)      # [N, F]

        # [B, 1, F]  ×  [1, N, F]  →  [B, N, F]
        cross = torch.conj(H).unsqueeze(1) * T.unsqueeze(0)
        corr = torch.fft.irfft(cross, n=self.embedding_dim, dim=-1)  # [B, N, d]

        # score = r · corr  →  [B, N]
        return (r.unsqueeze(1) * corr).sum(dim=-1)


class HolEDecoder(nn.Module):
    def __init__(self, encoder: HolEEncoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, head_emb, tail_emb, rel_idx):
        r = self.encoder.relation_embeddings(rel_idx)
        corr = circular_correlation(head_emb, tail_emb)
        return (r * corr).sum(dim=-1)

    def score_all_tails(self, head_emb, rel_idx, all_entity_emb):
        return self.encoder.score_all_tails(head_emb, rel_idx, all_entity_emb)


class HolEModel(nn.Module):
    """Self-contained HolE model."""

    def __init__(self, num_nodes, num_relations, embedding_dim=128,
                 dropout=0.1, **kwargs):
        super().__init__()
        self.encoder = HolEEncoder(
            num_nodes=num_nodes,
            num_relations=num_relations,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.decoder = HolEDecoder(self.encoder)

    def forward(self, edge_index, edge_type, head_indices,
                tail_indices, relation_types):
        all_emb = self.encoder(edge_index, edge_type)
        head_emb = all_emb[head_indices]
        tail_emb = all_emb[tail_indices]
        return self.decoder(head_emb, tail_emb, relation_types)
