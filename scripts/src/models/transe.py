"""
TransE: Translating Embeddings for Modeling Multi-relational Data
Bordes et al., NeurIPS 2013

Score function: -|| h + r - t ||_p
A relation r is modelled as a translation vector: h + r ≈ t when (h, r, t) holds.

Key properties
- Simple and fast; excellent baseline.
- Struggles with 1-to-N, N-to-1, and N-to-N relations because a single
  vector cannot simultaneously satisfy multiple tail translations.

Interface (same as every other encoder in this repo):
    model(edge_index, edge_type, head_idx, tail_idx, rel_idx) -> scores [B]
    model.encoder(edge_index, edge_type)  -> not used (TransE is embedding-only)
    model.score_triples(h, r, t)          -> raw scores [B]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransEEncoder(nn.Module):
    """
    TransE entity + relation embeddings.

    Args:
        num_nodes      : Total number of entities.
        num_relations  : Total number of relation types.
        embedding_dim  : Dimension of entity AND relation embeddings.
        norm           : L-norm used in scoring (1 or 2, default 2).
        margin         : Margin used for margin-ranking loss (stored for
                         reference; actual loss is computed in the trainer).
        dropout        : Dropout applied to embeddings during training.
        **kwargs       : Accepts (and silently ignores) extra kwargs such as
                         hidden_dim, num_bases, use_layer_norm,
                         use_skip_connections so that create_model() in
                         train.py can call every encoder with the same
                         signature.
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        embedding_dim: int = 128,
        norm: int = 2,
        margin: float = 1.0,
        dropout: float = 0.1,
        **kwargs,          # absorb hidden_dim, num_bases, etc.
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.norm = norm
        self.margin = margin

        self.entity_embeddings = nn.Embedding(num_nodes, embedding_dim)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _reset_parameters(self) -> None:
        nn.init.uniform_(
            self.entity_embeddings.weight,
            -6.0 / self.embedding_dim ** 0.5,
            6.0 / self.embedding_dim ** 0.5,
        )
        nn.init.uniform_(
            self.relation_embeddings.weight,
            -6.0 / self.embedding_dim ** 0.5,
            6.0 / self.embedding_dim ** 0.5,
        )
        # Normalise relation embeddings (kept unit-norm during training)
        with torch.no_grad():
            self.relation_embeddings.weight.data = F.normalize(
                self.relation_embeddings.weight.data, p=2, dim=-1
            )

    # ------------------------------------------------------------------
    # Forward  (called by EncoderDecoderModel in train.py as encoder)
    # ------------------------------------------------------------------
    def forward(
        self,
        edge_index: torch.Tensor,   # [2, E]  – ignored; TransE is lookup-only
        edge_type: torch.Tensor,    # [E]     – ignored
    ) -> torch.Tensor:
        """Return all entity embeddings [num_nodes, embedding_dim]."""
        # Normalise entity embeddings to unit sphere (standard TransE practice)
        return F.normalize(self.entity_embeddings.weight, p=2, dim=-1)

    # ------------------------------------------------------------------
    # Scoring helpers (used by the custom decoder below)
    # ------------------------------------------------------------------
    def score_triples(
        self,
        head_idx: torch.Tensor,   # [B]
        rel_idx: torch.Tensor,    # [B]
        tail_idx: torch.Tensor,   # [B]
    ) -> torch.Tensor:
        """
        Compute TransE scores: -|| h + r - t ||_p   (higher = more plausible).

        Returns shape [B].
        """
        h = self.dropout(F.normalize(self.entity_embeddings(head_idx), p=2, dim=-1))
        r = self.dropout(self.relation_embeddings(rel_idx))
        t = self.dropout(F.normalize(self.entity_embeddings(tail_idx), p=2, dim=-1))

        # TransE score: negative distance (higher → more likely)
        return -torch.norm(h + r - t, p=self.norm, dim=-1)

    def score_all_tails(
        self,
        head_emb: torch.Tensor,    # [B, d]  already normalised
        rel_idx: torch.Tensor,     # [B]
        all_entity_emb: torch.Tensor,  # [N, d]  already normalised
    ) -> torch.Tensor:
        """
        Score every entity as tail for each (head, relation) pair.
        Used by evaluate.py for ranking metrics.

        Returns [B, N].
        """
        r = self.relation_embeddings(rel_idx)          # [B, d]
        hr = head_emb + r                              # [B, d]

        # || hr - t ||   broadcast: [B, 1, d] - [1, N, d] → [B, N]
        diff = hr.unsqueeze(1) - all_entity_emb.unsqueeze(0)
        return -torch.norm(diff, p=self.norm, dim=-1)


class TransEDecoder(nn.Module):
    """
    Thin wrapper so TransE fits the encoder/decoder interface used by
    EncoderDecoderModel in train.py.

    The 'encoder' already computed normalised embeddings; here we just
    index them and compute the TransE score.
    """

    def __init__(self, transe_encoder: TransEEncoder):
        super().__init__()
        self.encoder = transe_encoder   # shared reference

    def forward(
        self,
        head_emb: torch.Tensor,   # [B, d]
        tail_emb: torch.Tensor,   # [B, d]
        rel_idx: torch.Tensor,    # [B]
    ) -> torch.Tensor:
        r = self.encoder.relation_embeddings(rel_idx)
        return -torch.norm(head_emb + r - tail_emb, p=self.encoder.norm, dim=-1)

    def score_all_tails(
        self,
        head_emb: torch.Tensor,
        rel_idx: torch.Tensor,
        all_entity_emb: torch.Tensor,
    ) -> torch.Tensor:
        return self.encoder.score_all_tails(head_emb, rel_idx, all_entity_emb)


class TransEModel(nn.Module):
    """
    Self-contained TransE model that matches the forward() signature
    expected by Trainer and ModelEvaluator.

        model(edge_index, edge_type, head_idx, tail_idx, rel_idx) -> [B]
        model.encoder(edge_index, edge_type)                       -> [N, d]
        model.decoder.score_all_tails(h_emb, rel, all_emb)        -> [B, N]
    """

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        embedding_dim: int = 128,
        norm: int = 2,
        margin: float = 1.0,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.encoder = TransEEncoder(
            num_nodes=num_nodes,
            num_relations=num_relations,
            embedding_dim=embedding_dim,
            norm=norm,
            margin=margin,
            dropout=dropout,
        )
        self.decoder = TransEDecoder(self.encoder)

    def forward(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        head_indices: torch.Tensor,
        tail_indices: torch.Tensor,
        relation_types: torch.Tensor,
    ) -> torch.Tensor:
        all_emb = self.encoder(edge_index, edge_type)   # [N, d]
        head_emb = all_emb[head_indices]
        tail_emb = all_emb[tail_indices]
        return self.decoder(head_emb, tail_emb, relation_types)
