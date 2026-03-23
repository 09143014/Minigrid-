"""
Search Space
"""

from utils.search_space import ArchitectureSearchSpace, ArchitectureConfig

# -*- coding: utf-8 -*-
import sys
import io

class TransformerSearchSpace:
    """Search space adapter"""

    def __init__(self, rd):
        self.rd = rd
        self.search_space = ArchitectureSearchSpace()

    def get_decision_points(self):
        """Get decision points"""
        return [
            # Image encoder
            ('kernel_size', len(ArchitectureSearchSpace().KERNEL_SIZE)),
            ('conv_depth', len(ArchitectureSearchSpace().CONV_DEPTH)),
            ('first_channel', len(ArchitectureSearchSpace().FIRST_CHANNEL)),
            ('pooling_layer', len(ArchitectureSearchSpace().POOLING_LAYER)),
            ('pooling_type', len(ArchitectureSearchSpace().POOLING_TYPE)),
            ('conv_ac', len(ArchitectureSearchSpace().CONV_ACTIVATION)),

            # Text encoder
            ('word_embedding_size', len(ArchitectureSearchSpace().WORD_EMBEDDING_SIZE)),
            ('text_embedding_size', len(ArchitectureSearchSpace().TEXT_EMBEDDING_SIZE)),
            ('text_depth', len(ArchitectureSearchSpace().TEXT_DEPTH)),
            ('dropout', len(ArchitectureSearchSpace().DROPOUT)),

            # Fusion encoder
            ('fusion_mode', len(ArchitectureSearchSpace().FUSION_MODE)),
            ('embedding_size', len(ArchitectureSearchSpace().EMBEDDING_SIZE)),
            ('fusion_ac', len(ArchitectureSearchSpace().FUSION_ACTIVATION)),
            ('hidden_size', len(ArchitectureSearchSpace().HIDDEN_SIZE)),
        ]

    def decode_architecture(self, decisions):

        if decisions[3] > decisions[1] + 1:
            decisions[3] = decisions[1] + 1

        """Decode architectures"""
        arch_config = ArchitectureConfig(
            kernel_size=ArchitectureSearchSpace().KERNEL_SIZE[decisions[0]],
            conv_depth=ArchitectureSearchSpace().CONV_DEPTH[decisions[1]],
            first_channel=ArchitectureSearchSpace().FIRST_CHANNEL[decisions[2]],
            pooling_layer=ArchitectureSearchSpace().POOLING_LAYER[decisions[3]],
            pooling_type=ArchitectureSearchSpace().POOLING_TYPE[decisions[4]],
            conv_ac=ArchitectureSearchSpace().CONV_ACTIVATION[decisions[5]],

            word_embedding_size=ArchitectureSearchSpace().WORD_EMBEDDING_SIZE[decisions[6]],
            text_embedding_size=ArchitectureSearchSpace().TEXT_EMBEDDING_SIZE[decisions[7]],
            text_depth=ArchitectureSearchSpace().TEXT_DEPTH[decisions[8]],
            dropout=ArchitectureSearchSpace().DROPOUT[decisions[9]],

            fusion_mode=ArchitectureSearchSpace().FUSION_MODE[decisions[10]],
            embedding_size=ArchitectureSearchSpace().EMBEDDING_SIZE[decisions[11]],
            fusion_ac=ArchitectureSearchSpace().FUSION_ACTIVATION[decisions[12]],
            hidden_size=ArchitectureSearchSpace().HIDDEN_SIZE[decisions[13]]
        )

        return {
            'kernel_size': arch_config.kernel_size,
            'conv_depth': arch_config.conv_depth,
            'first_channel': arch_config.first_channel,
            'pooling_layer': arch_config.pooling_layer,
            'pooling_type': arch_config.pooling_type,
            'conv_ac': arch_config.conv_ac,

            'word_embedding_size': arch_config.word_embedding_size,
            'text_embedding_size': arch_config.text_embedding_size,
            'text_depth': arch_config.text_depth,
            'dropout': arch_config.dropout,

            'fusion_mode': arch_config.fusion_mode,
            'embedding_size': arch_config.embedding_size,
            'fusion_ac': arch_config.fusion_ac,
            'hidden_size': arch_config.hidden_size
        }

    def get_init_architecture(self):
        """Set expert-designed architectures as initial architecture"""
        # arch_config = self.search_space.get_random_config()

        return {
            'kernel_size': 2,
            'conv_depth': 3,
            'first_channel': 16,
            'pooling_layer': 1,
            'pooling_type': 'max',
            'conv_ac': 'sigmoid',

            'word_embedding_size': 32,
            'text_embedding_size': 128,
            'text_depth': 1,
            'dropout': 0.0,

            'fusion_mode': 'cat',
            'embedding_size': 128,
            'fusion_ac': 'sigmoid',
            'hidden_size': 64
        }

    def get_random_architecture(self):
        """Get random architectures"""
        arch_config = self.search_space.get_random_config()

        return {
            'kernel_size': arch_config.kernel_size,
            'conv_depth': arch_config.conv_depth,
            'first_channel': arch_config.first_channel,
            'pooling_layer': arch_config.pooling_layer,
            'pooling_type': arch_config.pooling_type,
            'conv_ac': arch_config.conv_ac,

            'word_embedding_size': arch_config.word_embedding_size,
            'text_embedding_size': arch_config.text_embedding_size,
            'text_depth': arch_config.text_depth,
            'dropout': arch_config.dropout,

            'fusion_mode': arch_config.fusion_mode,
            'embedding_size': arch_config.embedding_size,
            'fusion_ac': arch_config.fusion_ac,
            'hidden_size': arch_config.hidden_size
        }