from dataclasses import dataclass
from typing import List, Tuple

# ---------- Search Space ----------
KERNEL_SIZE = [1, 2]
CONV_DEPTH = [2, 3, 4, 5]
FIRST_CHANNEL = [8, 16, 32, 64]
POOLING_TYPE = ["max", "avg"]
CONV_ACTIVATION = ["sigmoid", "tanh", "relu", "elu"]

WORD_EMBEDDING_SIZE = [16, 32, 64, 128]
TEXT_EMBEDDING_SIZE = [64, 128, 256, 512]
TEXT_DEPTH = [1, 2, 3, 4]
DROPOUT = [0.0, 0.1, 0.2, 0.3]

FUSION_MODE = ["cat", "add", "gate", "bilinear"]
EMBEDDING_SIZE = [128, 256, 512, 1024]
FUSION_ACTIVATION = ["sigmoid", "tanh", "relu", "elu"]
HIDDEN_SIZE = [32, 64, 128, 256]

class ArchitectureSearchSpace:
    KERNEL_SIZE = [1, 2]
    CONV_DEPTH = [2, 3, 4, 5]
    POOLING_LAYER = [1, 2, 3, 4, 5]
    FIRST_CHANNEL = [8, 16, 32, 64]
    POOLING_TYPE = ["max", "avg"]
    CONV_ACTIVATION = ["sigmoid", "tanh", "relu", "elu"]

    WORD_EMBEDDING_SIZE = [16, 32, 64, 128]
    TEXT_EMBEDDING_SIZE = [64, 128, 256, 512]
    TEXT_DEPTH = [1, 2, 3, 4]
    DROPOUT = [0.0, 0.1, 0.2, 0.3]

    FUSION_MODE = ["cat", "add", "gate", "bilinear"]
    EMBEDDING_SIZE = [128, 256, 512, 1024]
    FUSION_ACTIVATION = ["sigmoid", "tanh", "relu", "elu"]
    HIDDEN_SIZE = [32, 64, 128, 256]

# ---------- Enumerate possible architectures ----------
def _enumerate_cnn_combos() -> List[Tuple[int, int, int, str, int, str]]:
    """返回 (kernel, depth, channel, pool_type, pool_layer, activation) 合法元组"""
    combos = []
    for k in KERNEL_SIZE:
        for d in CONV_DEPTH:
            for c in FIRST_CHANNEL:
                for pt in POOLING_TYPE:
                    for ac in CONV_ACTIVATION:
                        for pl in range(1, d + 1):   # pooling_layer ∈ [0, depth]
                            combos.append((k, d, c, pt, pl, ac))
    return combos


def _enumerate_text_combos() -> List[Tuple[int, int, int, float]]:
    combos = []
    for w in WORD_EMBEDDING_SIZE:
        for t in TEXT_EMBEDDING_SIZE:
            for d in TEXT_DEPTH:
                for dr in DROPOUT:
                    combos.append((w, t, d, dr))
    return combos


def _enumerate_fusion_combos() -> List[Tuple[str, int, str, int]]:
    combos = []
    for mode in FUSION_MODE:
        if mode == "cat":
            combos.append(("cat", 128, "sigmoid", 64))
        elif mode == "add":
            for dim in EMBEDDING_SIZE:
                combos.append(("add", dim, "sigmoid", 64))
        elif mode == "gate":
            for dim in EMBEDDING_SIZE:
                for ac in FUSION_ACTIVATION:
                    combos.append(("gate", dim, ac, 64))
        elif mode == "bilinear":
            for dim in EMBEDDING_SIZE:
                for ac in FUSION_ACTIVATION:
                    for hid in HIDDEN_SIZE:
                        combos.append(("bilinear", dim, ac, hid))
    return combos


_CNN_COMBOS = _enumerate_cnn_combos()
_TEXT_COMBOS = _enumerate_text_combos()
_FUSION_COMBOS = _enumerate_fusion_combos()

_CNN_COUNT = len(_CNN_COMBOS)
_TEXT_COUNT = len(_TEXT_COMBOS)
_FUSION_COUNT = len(_FUSION_COMBOS)

_TOTAL = _CNN_COUNT * _TEXT_COUNT * _FUSION_COUNT


@dataclass
class ArchitectureConfig:
    kernel_size: int
    conv_depth: int
    first_channel: int
    pooling_type: str
    pooling_layer: int
    conv_ac: str

    word_embedding_size: int
    text_embedding_size: int
    text_depth: int
    dropout: float

    fusion_mode: str
    embedding_size: int
    fusion_ac: str
    hidden_size: int

    id: int = 0

    def __post_init__(self):
        assert 1 <= self.pooling_layer <= self.conv_depth

    def to_dict(self):
        return {
            'kernel_size': self.kernel_size,
            'conv_depth': self.conv_depth,
            'first_channel': self.first_channel,
            'pooling_type': self.pooling_type,
            'pooling_layer': self.pooling_layer,
            'conv_ac': self.conv_ac,
            'word_embedding_size': self.word_embedding_size,
            'text_embedding_size': self.text_embedding_size,
            'text_depth': self.text_depth,
            'dropout': self.dropout,
            'fusion_mode': self.fusion_mode,
            'embedding_size': self.embedding_size,
            'fusion_ac': self.fusion_ac,
            'hidden_size': self.hidden_size,
            'id': self.id
        }


# ---------- Sampling ----------
def sample_architectures_random(cn: int, seed: int) -> List[ArchitectureConfig]:
    import random
    random.seed(seed)
    if cn > _TOTAL:
        cn = _TOTAL
    selected = random.sample(range(_TOTAL), cn)

    arches = []
    id = 0
    for code in selected:
        fus_idx = code % _FUSION_COUNT
        rem = code // _FUSION_COUNT
        txt_idx = rem % _TEXT_COUNT
        cnn_idx = rem // _TEXT_COUNT

        k, d, c, pt, pl, ac = _CNN_COMBOS[cnn_idx]
        w, t, td, dr = _TEXT_COMBOS[txt_idx]
        fm, ed, fa, h = _FUSION_COMBOS[fus_idx]

        id += 1

        arches.append(ArchitectureConfig(
            kernel_size=k, conv_depth=d, first_channel=c,
            pooling_type=pt, pooling_layer=pl, conv_ac=ac,
            word_embedding_size=w, text_embedding_size=t,
            text_depth=td, dropout=dr,
            fusion_mode=fm, embedding_size=ed,
            fusion_ac=fa, hidden_size=h,
            id=id
        ))
    return arches