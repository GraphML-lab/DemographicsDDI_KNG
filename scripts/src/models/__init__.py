"""
Model Registry for Link Prediction

Available encoders / models:

GNN-based (use graph structure):
- rgcn     : Relational GCN — uses relation types via basis decomposition
- gcn      : Standard GCN — ignores relation types
- gat      : Graph Attention Network — multi-head attention
- graphsage: GraphSAGE — sample and aggregate
- gin      : Graph Isomorphism Network — WL-test equivalent
- compgcn  : Composition-Based Multi-Relational GCN (Vashishth et al., 2020)

Embedding-only (no graph structure):
- mlp      : MLP baseline
- transe_age   : TransE  (Bordes et al., NeurIPS 2013)
- transh   : TransH  (Wang et al., AAAI 2014)
- transr   : TransR  (Lin et al., AAAI 2015)
- distmult : DistMult (Yang et al., ICLR 2015)
- hole     : HolE   (Nickel et al., AAAI 2016)
- complex  : ComplEx (Trouillon et al., ICML 2016)
- rescal   : RESCAL  (Nickel et al., ICML 2011)

All GNN encoders share the same interface:
    encoder(edge_index, edge_type) -> node_embeddings [num_nodes, hidden_dim]

All standalone models share the forward interface expected by Trainer:
    model(edge_index, edge_type, head_idx, tail_idx, rel_idx) -> scores [B]
    model.encoder(edge_index, edge_type)                       -> [N, d]
    model.decoder.score_all_tails(h_emb, rel_idx, all_emb)   -> [B, N]
"""

from .rgcn import PatientPhenotypeRGCN, LinkPredictor, PatientPhenotypeModel
from .mlp import MLPEncoder

# New KGE baseline models
from .transe   import TransEModel,   TransEEncoder
from .transh   import TransHModel,   TransHEncoder
from .transr   import TransRModel,   TransREncoder
from .distmult import DistMultModel, DistMultEncoder
from .hole     import HolEModel,     HolEEncoder
from .complex  import ComplExModel,  ComplExEncoder
from .rescal   import RESCALModel,   RESCALEncoder
# from .compgcn  import CompGCNModel,  CompGCNEncoder

# GNN models (uncomment when their files are added)
# from .gcn      import GCNEncoder
# from .gat      import GATEncoder
# from .graphsage import GraphSAGEEncoder
# from .gin      import GINEncoder

# ---------------------------------------------------------------------------
# Encoder registry — maps CLI name → encoder/model class.
#
# For GNN-based models (rgcn, mlp, compgcn, gcn, …) the registry stores the
# encoder class.  train.py wraps it in EncoderDecoderModel with a separate
# LinkPredictor decoder.
#
# For pure KGE models (transe_age, transh, …) the registry stores the *Model*
# class, which already contains an integrated encoder+decoder.  train.py
# detects this via the IS_KGE_MODEL flag and skips the wrapper.
# ---------------------------------------------------------------------------

ENCODER_REGISTRY = {
    # ── GNN encoders ──────────────────────────────────────────────────────
    'rgcn':      PatientPhenotypeRGCN,
    'mlp':       MLPEncoder,
    # 'compgcn':   CompGCNEncoder,       # GNN; decoder added by train.py
    # 'gcn':       GCNEncoder,
    # 'gat':       GATEncoder,
    # 'graphsage': GraphSAGEEncoder,
    # 'gin':       GINEncoder,

    # ── Standalone KGE models ──────────────────────────────────────────────
    'transe':    TransEModel,
    'transh':    TransHModel,
    'transr':    TransRModel,
    'distmult':  DistMultModel,
    'hole':      HolEModel,
    'complex':   ComplExModel,
    'rescal':    RESCALModel,
}

# Models that are self-contained (encoder + decoder baked in).
# train.py checks this to skip the EncoderDecoderModel wrapper.
KGE_MODELS = {'transe', 'transh', 'transr', 'distmult', 'hole', 'complex', 'rescal'}
# CompGCN is a GNN but also self-contained; add here too.
KGE_MODELS.add('compgcn')


def get_encoder(model_type: str):
    """Return encoder (or standalone model) class by name."""
    key = model_type.lower()
    if key not in ENCODER_REGISTRY:
        raise ValueError(
            f"Unknown model type: '{key}'. "
            f"Available: {sorted(ENCODER_REGISTRY.keys())}"
        )
    return ENCODER_REGISTRY[key]


def is_kge_model(model_type: str) -> bool:
    """Return True if the model is self-contained (no separate decoder needed)."""
    return model_type.lower() in KGE_MODELS


def list_models():
    """List all registered model names."""
    return sorted(ENCODER_REGISTRY.keys())


__all__ = [
    # rgcn / mlp
    'PatientPhenotypeRGCN',
    'LinkPredictor',
    'PatientPhenotypeModel',
    'MLPEncoder',
    # New KGE models
    'TransEModel',   'TransEEncoder',
    'TransHModel',   'TransHEncoder',
    'TransRModel',   'TransREncoder',
    'DistMultModel', 'DistMultEncoder',
    'HolEModel',     'HolEEncoder',
    'ComplExModel',  'ComplExEncoder',
    'RESCALModel',   'RESCALEncoder',
    # 'CompGCNModel',  'CompGCNEncoder',
    # Registry helpers
    'ENCODER_REGISTRY',
    'KGE_MODELS',
    'get_encoder',
    'is_kge_model',
    'list_models',
]