import os
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config import SEED_OFFSET

import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add project root directory to path
sys.path.append(str(Path(__file__).parent))
from utils.search_space import ArchitectureConfig, ArchitectureSearchSpace, get_baseline_config, \
    sample_architectures_random
from result_extractor import extract_results_from_directory

print(" Fixed DARTS Search Starting - Using Consistent Architecture Space...")


def parse_arguments():
    parser = argparse.ArgumentParser(description='Fixed DARTS Search Parameters')
    parser.add_argument('--generations', type=int, default=10,
                        help='Number of DARTS search generations')
    parser.add_argument('--candidates', type=int, default=5,
                        help='Number of DARTS search candidates per generation')
    parser.add_argument('--arch-lr', type=float, default=3e-4,
                        help='Learning rate for architecture parameters')
    parser.add_argument('--weight-lr', type=float, default=3e-4,
                        help='Learning rate for model weights')
    parser.add_argument('--unrolled', action='store_true', default=False,
                        help='Use second-order approximation')
    parser.add_argument('--metric', type=str, default='return',
                        choices=['rR', 'return', 'frames'],
                        help='Performance metric for architecture optimization')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed'),
    parser.add_argument('--randomize-first', action="store_true", default=False,
                        help='Randomize first few architectures for exploration')
    parser.add_argument('--noise-factor', type=float, default=0.1,
                        help='Noise factor for alpha parameters')
    # Parameters for main
    parser.add_argument("--env", required=True, help="Name of the environment (REQUIRED)")
    parser.add_argument("--model", required=True, help="Name of the model (REQUIRED)")
    parser.add_argument("--procs", type=int, default=16, help="Number of processes (default: 16)")
    parser.add_argument("--text", action="store_true", default=False, help="Add a GRU to handle text input")
    parser.add_argument("--memory", action="store_true", default=False, help="Add a LSTM to the model")
    parser.add_argument("--algo", default="ppo", help="Algorithm to use: a2c | ppo (default: ppo)")
    parser.add_argument("--log-interval", type=int, default=1, help="Number of updates between two logs")
    parser.add_argument("--save-interval", type=int, default=10, help="Number of updates between two saves")
    parser.add_argument("--frames", type=int, default=10 ** 7, help="Number of frames of training")
    parser.add_argument("--epochs", type=int, default=4, help="Number of epochs for PPO")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for PPO")
    parser.add_argument("--frames-per-proc", type=int, default=None, help="Frames per process before update")
    parser.add_argument("--discount", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="Lambda coefficient in GAE formula")
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="Entropy term coefficient")
    parser.add_argument("--value-loss-coef", type=float, default=0.5, help="Value loss term coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Maximum norm of gradient")
    parser.add_argument("--optim-eps", type=float, default=1e-8, help="Optimizer epsilon")
    parser.add_argument("--optim-alpha", type=float, default=0.99, help="RMSprop optimizer alpha")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="Clipping epsilon for PPO")
    parser.add_argument("--recurrence", type=int, default=1, help="Time-steps gradient backpropagated")
    parser.add_argument("--episodes", type=int, default=100, help="Number of evaluation episodes")
    parser.add_argument("--argmax", action="store_true", default=False, help="Select action with highest probability")
    parser.add_argument("--worst-episodes-to-show", type=int, default=10, help="Number of worst episodes to show")

    return parser.parse_args()


class DARTSSearchSpace(nn.Module):

    def __init__(self, rd, arch_config_template, config, metric_type='return',
                 noise_factor=0.1, randomize_first=False):
        super().__init__()
        self.template = arch_config_template
        self.metric_type = metric_type
        self.rd = rd
        self.config = config
        self.noise_factor = noise_factor
        self.randomize_first = randomize_first
        self.search_step = 0
        self.training = True

        torch.manual_seed(int(rd))
        np.random.seed(int(rd))

        search_space = ArchitectureSearchSpace()

        self.KERNEL_SIZE = search_space.KERNEL_SIZE
        self.CONV_DEPTH = search_space.CONV_DEPTH
        self.POOLING_LAYER = search_space.POOLING_LAYER
        self.FIRST_CHANNEL = search_space.FIRST_CHANNEL
        self.POOLING_TYPE = search_space.POOLING_TYPE
        self.CONV_ACTIVATION = search_space.CONV_ACTIVATION

        self.WORD_EMBEDDING_SIZE = search_space.WORD_EMBEDDING_SIZE
        self.TEXT_EMBEDDING_SIZE = search_space.TEXT_EMBEDDING_SIZE
        self.TEXT_DEPTH = search_space.TEXT_DEPTH
        self.DROPOUT = search_space.DROPOUT

        self.FUSION_MODE = search_space.FUSION_MODE
        self.EMBEDDING_SIZE = search_space.EMBEDDING_SIZE
        self.FUSION_ACTIVATION = search_space.FUSION_ACTIVATION
        self.HIDDEN_SIZE = search_space.HIDDEN_SIZE

        print(f"KERNEL_SIZE: {self.KERNEL_SIZE}")
        print(f"CONV_DEPTH: {self.CONV_DEPTH}")
        print(f"POOLING_LAYER: {self.POOLING_LAYER}")
        print(f"FIRST_CHANNEL: {self.FIRST_CHANNEL}")
        print(f"POOLING_TYPE: {self.POOLING_TYPE}")
        print(f"CONV_ACTIVATION: {self.CONV_ACTIVATION}")
        print(f"WORD_EMBEDDING_SIZE: {self.WORD_EMBEDDING_SIZE}")
        print(f"TEXT_EMBEDDING_SIZE: {self.TEXT_EMBEDDING_SIZE}")
        print(f"TEXT_DEPTH: {self.TEXT_DEPTH}")
        print(f"DROPOUT: {self.DROPOUT}")
        print(f"FUSION_MODE: {self.FUSION_MODE}")
        print(f"EMBEDDING_SIZE: {self.EMBEDDING_SIZE}")
        print(f"FUSION_ACTIVATION: {self.FUSION_ACTIVATION}")
        print(f"HIDDEN_SIZE: {self.HIDDEN_SIZE}\n")

        self._initialize_alphas()

        self.explored_architectures = {}  # hash -> performance
        self.architecture_history = []  # list of (arch_dict, performance)
        self.current_best_arch = None
        self.current_best_performance = -float('inf')

        self.last_valid_loss = None


    def _initialize_alphas(self):
        self.alphas_kernrl_size = nn.Parameter(torch.randn(len(self.KERNEL_SIZE)) * 0.1)
        self.alphas_conv_depth = nn.Parameter(torch.randn(len(self.CONV_DEPTH)) * 0.1)
        self.alphas_pooling_layer = nn.Parameter(torch.randn(len(self.POOLING_LAYER)) * 0.1)
        self.alphas_first_channel = nn.Parameter(torch.randn(len(self.FIRST_CHANNEL)) * 0.1)
        self.alphas_pooling_type = nn.Parameter(torch.randn(len(self.POOLING_TYPE)) * 0.1)
        self.alphas_conv_ac = nn.Parameter(torch.randn(len(self.CONV_ACTIVATION)) * 0.1)

        self.alphas_word_embedding_size = nn.Parameter(torch.randn(len(self.WORD_EMBEDDING_SIZE)) * 0.1)
        self.alphas_text_embedding_size = nn.Parameter(torch.randn(len(self.TEXT_EMBEDDING_SIZE)) * 0.1)
        self.alphas_text_depth = nn.Parameter(torch.randn(len(self.TEXT_DEPTH)) * 0.1)
        self.alphas_dropout = nn.Parameter(torch.randn(len(self.DROPOUT)) * 0.1)

        self.alphas_fusion_mode = nn.Parameter(torch.randn(len(self.FUSION_MODE)) * 0.1)
        self.alphas_embedding_size = nn.Parameter(torch.randn(len(self.EMBEDDING_SIZE)) * 0.1)
        self.alphas_fusion_ac = nn.Parameter(torch.randn(len(self.FUSION_ACTIVATION)) * 0.1)
        self.alphas_hidden_size = nn.Parameter(torch.randn(len(self.HIDDEN_SIZE)) * 0.1)


    def _sample_architecture_param(self, alpha, choices):
        if self.randomize_first and self.search_step < 3:
            index = np.random.randint(0, len(choices))
            value = choices[index]

            probs = F.softmax(alpha, dim=-1)
            one_hot = torch.zeros_like(probs)
            one_hot[index] = 1.0
            surrogate = torch.sum(one_hot * alpha)

            return index, value, surrogate * 0.0001

        probs = F.softmax(alpha, dim=-1)

        if self.training and self.noise_factor > 0:
            noise = torch.randn_like(probs) * self.noise_factor
            noisy_probs = probs + noise
            noisy_probs = F.softmax(noisy_probs, dim=-1)
        else:
            noisy_probs = probs

        index = noisy_probs.argmax().item()
        value = choices[index]

        if self.training:
            surrogate = torch.sum(probs[index] * alpha[index])
            return index, value, surrogate
        else:
            return index, value, None

    def genotype(self, randomize=False):
        old_randomize = self.randomize_first
        if randomize:
            self.randomize_first = True

        k_idx, kernel_size, _ = self._sample_architecture_param(self.alphas_kernrl_size, self.KERNEL_SIZE)
        d_idx, conv_depth, _ = self._sample_architecture_param(self.alphas_conv_depth, self.CONV_DEPTH)
        fc_idx, first_channel, _ = self._sample_architecture_param(self.alphas_first_channel, self.FIRST_CHANNEL)
        pt_idx, pooling_type, _ = self._sample_architecture_param(self.alphas_pooling_type, self.POOLING_TYPE)
        pl_idx, pooling_layer, _ = self._sample_architecture_param(self.alphas_pooling_layer, self.POOLING_LAYER)
        ca_idx, conv_ac, _ = self._sample_architecture_param(self.alphas_conv_ac, self.CONV_ACTIVATION)

        we_idx, word_embedding_size, _ = self._sample_architecture_param(self.alphas_word_embedding_size,
                                                                         self.WORD_EMBEDDING_SIZE)
        te_idx, text_embedding_size, _ = self._sample_architecture_param(self.alphas_text_embedding_size,
                                                                         self.TEXT_EMBEDDING_SIZE)
        td_idx, text_depth, _ = self._sample_architecture_param(self.alphas_text_depth, self.TEXT_DEPTH)
        dr_idx, dropout, _ = self._sample_architecture_param(self.alphas_dropout, self.DROPOUT)

        fm_idx, fusion_mode, _ = self._sample_architecture_param(self.alphas_fusion_mode, self.FUSION_MODE)
        es_idx, embedding_size, _ = self._sample_architecture_param(self.alphas_embedding_size, self.EMBEDDING_SIZE)
        fa_idx, fusion_ac, _ = self._sample_architecture_param(self.alphas_fusion_ac, self.FUSION_ACTIVATION)
        hs_idx, hidden_size, _ = self._sample_architecture_param(self.alphas_hidden_size, self.HIDDEN_SIZE)

        if pooling_layer > conv_depth:
            pooling_layer = conv_depth

        self.randomize_first = old_randomize

        return ArchitectureConfig(
            kernel_size=kernel_size,
            conv_depth=conv_depth,
            first_channel=first_channel,
            pooling_type=pooling_type,
            pooling_layer=pooling_layer,
            conv_ac=conv_ac,
            word_embedding_size=word_embedding_size,
            text_embedding_size=text_embedding_size,
            text_depth=text_depth,
            dropout=dropout,
            fusion_mode=fusion_mode,
            embedding_size=embedding_size,
            fusion_ac=fusion_ac,
            hidden_size=hidden_size,
        )

    def _hash_architecture(self, arch):
        arch_dict = arch.to_dict()
        return hash(str(arch_dict))

    def compute_validation_metric_from_training(self, experiment_id):
        self.search_step += 1
        self.training = True

        surrogate_values = []

        k_idx, kernel_size, k_surrogate = self._sample_architecture_param(self.alphas_kernrl_size, self.KERNEL_SIZE)
        d_idx, conv_depth, d_surrogate = self._sample_architecture_param(self.alphas_conv_depth, self.CONV_DEPTH)
        fc_idx, first_channel, fc_surrogate = self._sample_architecture_param(self.alphas_first_channel,
                                                                              self.FIRST_CHANNEL)
        pt_idx, pooling_type, pt_surrogate = self._sample_architecture_param(self.alphas_pooling_type,
                                                                             self.POOLING_TYPE)
        pl_idx, pooling_layer, pl_surrogate = self._sample_architecture_param(self.alphas_pooling_layer,
                                                                              self.POOLING_LAYER)
        ca_idx, conv_ac, ca_surrogate = self._sample_architecture_param(self.alphas_conv_ac, self.CONV_ACTIVATION)

        # 文本编码器参数
        we_idx, word_embedding_size, we_surrogate = self._sample_architecture_param(self.alphas_word_embedding_size,
                                                                                    self.WORD_EMBEDDING_SIZE)
        te_idx, text_embedding_size, te_surrogate = self._sample_architecture_param(self.alphas_text_embedding_size,
                                                                                    self.TEXT_EMBEDDING_SIZE)
        td_idx, text_depth, td_surrogate = self._sample_architecture_param(self.alphas_text_depth, self.TEXT_DEPTH)
        dr_idx, dropout, dr_surrogate = self._sample_architecture_param(self.alphas_dropout, self.DROPOUT)

        fm_idx, fusion_mode, fm_surrogate = self._sample_architecture_param(self.alphas_fusion_mode, self.FUSION_MODE)
        es_idx, embedding_size, es_surrogate = self._sample_architecture_param(self.alphas_embedding_size,
                                                                               self.EMBEDDING_SIZE)
        fa_idx, fusion_ac, fa_surrogate = self._sample_architecture_param(self.alphas_fusion_ac, self.FUSION_ACTIVATION)
        hs_idx, hidden_size, hs_surrogate = self._sample_architecture_param(self.alphas_hidden_size, self.HIDDEN_SIZE)

        surrogate_values = [
            k_surrogate, d_surrogate, fc_surrogate, pt_surrogate, pl_surrogate, ca_surrogate,
            we_surrogate, te_surrogate, td_surrogate, dr_surrogate,
            fm_surrogate, es_surrogate, fa_surrogate, hs_surrogate
        ]

        if pooling_layer > conv_depth:
            pooling_layer = conv_depth

        current_genotype = ArchitectureConfig(
            kernel_size=kernel_size,
            conv_depth=conv_depth,
            first_channel=first_channel,
            pooling_type=pooling_type,
            pooling_layer=pooling_layer,
            conv_ac=conv_ac,
            word_embedding_size=word_embedding_size,
            text_embedding_size=text_embedding_size,
            text_depth=text_depth,
            dropout=dropout,
            fusion_mode=fusion_mode,
            embedding_size=embedding_size,
            fusion_ac=fusion_ac,
            hidden_size=hidden_size,
        )

        print(f"      Current architecture: kernel={current_genotype.kernel_size}, depth={current_genotype.conv_depth}, "
              f"channel={current_genotype.first_channel}, pooling={current_genotype.pooling_type}")

        arch_hash = self._hash_architecture(current_genotype)
        if arch_hash in self.explored_architectures:

            if self.search_step < 5 or len(self.explored_architectures) < 10:
                print("      Still train")
            else:
                cached_performance = self.explored_architectures[arch_hash]
                loss_value = -float(cached_performance)
                loss_tensor = torch.tensor(loss_value, requires_grad=True)

                surrogate_sum = sum(s for s in surrogate_values if s is not None)

                return loss_tensor + surrogate_sum

        model = self.config.get("model")
        algo = self.config.get("algo")

        results_dir = f"storage/{model}/{algo}/darts/{experiment_id}"

        cmd = [
            "python", "main.py",
            "--exp_time", experiment_id,
            "--seed", str(int(self.rd-SEED_OFFSET)),  # Set offset as configured

            "--env", str(self.config.get("env")),
            "--model", str(self.config.get("model")),
            "--method", "darts",

            "--procs", str(self.config.get("procs")),
            "--algo", str(self.config.get("algo")),
            "--log-interval", str(self.config.get("log_interval")),
            "--save-interval", str(self.config.get("save_interval")),
            "--frames", str(self.config.get("frames")),
            "--epochs", str(self.config.get("epochs")),
            "--batch-size", str(self.config.get("batch_size")),
            "--discount", str(self.config.get("discount")),
            "--lr", str(self.config.get("lr")),
            "--gae-lambda", str(self.config.get("gae_lambda")),
            "--entropy-coef", str(self.config.get("entropy_coef")),
            "--value-loss-coef", str(self.config.get("value_loss_coef")),
            "--max-grad-norm", str(self.config.get("max_grad_norm")),
            "--optim-eps", str(self.config.get("optim_eps")),
            "--optim-alpha", str(self.config.get("optim_alpha")),
            "--clip-eps", str(self.config.get("clip_eps")),
            "--recurrence", str(self.config.get("recurrence")),
            "--episodes", str(self.config.get("episodes")),
            "--worst-episodes-to-show", str(self.config.get("worst_episodes_to_show")),

            "--kernel-size", str(int(current_genotype.kernel_size)),
            "--conv-depth", str(int(current_genotype.conv_depth)),
            "--first-channel", str(int(current_genotype.first_channel)),
            "--pooling-layer", str(int(current_genotype.pooling_layer)),
            "--pooling-type", current_genotype.pooling_type,
            "--conv-ac", current_genotype.conv_ac,
            "--word-embedding-size", str(int(current_genotype.word_embedding_size)),
            "--text-embedding-size", str(int(current_genotype.text_embedding_size)),
            "--text-depth", str(int(current_genotype.text_depth)),
            "--dropout", str(float(current_genotype.dropout)),
            "--fusion-mode", current_genotype.fusion_mode,
            "--embedding-size", str(int(current_genotype.embedding_size)),
            "--fusion-ac", current_genotype.fusion_ac,
            "--hidden-size", str(int(current_genotype.hidden_size)),
        ]

        if self.config.get("frames_per_proc") is not None:
            cmd.extend(["--frames-per-proc", str(self.config.get("frames_per_proc"))])
        if self.config.get("text"):
            cmd.append("--text")
        if self.config.get("memory"):
            cmd.append("--memory")
        if self.config.get("argmax"):
            cmd.append("--argmax")


        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(f"      Done training")

            time.sleep(1)

            if os.path.exists(results_dir):
                print(f"      Extract from {results_dir}")
                try:
                    metrics = extract_results_from_directory(results_dir, False)

                    if self.metric_type == 'rR':
                        metric_value = metrics.get('rR', -1000)
                    elif self.metric_type == 'return':
                        metric_value = metrics.get('R', -1000)
                    elif self.metric_type == 'frames':
                        metric_value = metrics.get('F', -1000)
                    else:
                        metric_value = -1000

                    print(f"      Extracted {self.metric_type} metric: {metric_value}")

                    self.explored_architectures[arch_hash] = metric_value
                    self.architecture_history.append((current_genotype.to_dict(), metric_value))

                    if metric_value > self.current_best_performance:
                        self.current_best_performance = metric_value
                        self.current_best_arch = current_genotype
                        print(f"      Newest architecture found! Performance: {metric_value:.4f}")

                    self.last_valid_loss = -float(metric_value)

                    loss_tensor = torch.tensor(-float(metric_value), requires_grad=True)

                    surrogate_sum = sum(s for s in surrogate_values if s is not None)

                    return loss_tensor + surrogate_sum

                except Exception as e:
                    print(f"      Warning: error extracting features {e}")
                    import traceback
                    traceback.print_exc()

                    default_loss = 1000.0 if self.last_valid_loss is None else self.last_valid_loss
                    return self._create_fallback_loss(default_loss, surrogate_values)
            else:
                print(f"      Warning: results directory {results_dir} not found")
                import traceback
                traceback.print_exc()

                default_loss = 1000.0 if self.last_valid_loss is None else self.last_valid_loss
                return self._create_fallback_loss(default_loss, surrogate_values)

        except subprocess.CalledProcessError as e:
            print(f"      Warning: experiment {experiment_id} failed training")
            print(f"      Return code: {e.returncode}")
            print(f"      Error output:\n{e.stderr}")
            print(f"      Command output:\n{e.stdout}")
            import traceback
            traceback.print_exc()

            default_loss = 1000.0 if self.last_valid_loss is None else self.last_valid_loss
            return self._create_fallback_loss(default_loss, surrogate_values)

    def _create_fallback_loss(self, loss_value, surrogate_values):
        loss_tensor = torch.tensor(float(loss_value), requires_grad=True)

        surrogate_sum = sum(s for s in surrogate_values if s is not None)

        return loss_tensor + surrogate_sum

    def arch_parameters(self):
        return [
            self.alphas_kernrl_size, self.alphas_conv_depth,
            self.alphas_pooling_layer, self.alphas_first_channel,
            self.alphas_pooling_type, self.alphas_conv_ac,
            self.alphas_word_embedding_size, self.alphas_text_embedding_size,
            self.alphas_text_depth, self.alphas_dropout,
            self.alphas_fusion_mode, self.alphas_embedding_size,
            self.alphas_fusion_ac, self.alphas_hidden_size
        ]

    def get_alpha_probabilities(self):
        return {
            'image_encoder': {
                'kernel_size': F.softmax(self.alphas_kernrl_size, dim=-1).tolist(),
                'conv_depth': F.softmax(self.alphas_conv_depth, dim=-1).tolist(),
                'first_channel': F.softmax(self.alphas_first_channel, dim=-1).tolist(),
                'pooling_layer': F.softmax(self.alphas_pooling_layer, dim=-1).tolist(),
                'pooling_type': F.softmax(self.alphas_pooling_type, dim=-1).tolist(),
                'conv_ac': F.softmax(self.alphas_conv_ac, dim=-1).tolist(),
            },
            'text_encoder': {
                'word_embedding_size': F.softmax(self.alphas_word_embedding_size, dim=-1).tolist(),
                'text_embedding_size': F.softmax(self.alphas_text_embedding_size, dim=-1).tolist(),
                'text_depth': F.softmax(self.alphas_text_depth, dim=-1).tolist(),
                'dropout': F.softmax(self.alphas_dropout, dim=-1).tolist()
            },
            'fusion_encoder': {
                'fusion_mode': F.softmax(self.alphas_fusion_mode, dim=-1).tolist(),
                'embedding_size': F.softmax(self.alphas_embedding_size, dim=-1).tolist(),
                'fusion_ac': F.softmax(self.alphas_fusion_ac, dim=-1).tolist(),
                'hidden_size': F.softmax(self.alphas_hidden_size, dim=-1).tolist()
            }
        }

    def get_architecture_diversity(self):
        if len(self.architecture_history) <= 1:
            return 0.0

        return len(self.explored_architectures) / len(self.architecture_history)

    def get_best_architecture(self):
        if self.current_best_arch is not None:
            return self.current_best_arch

        if len(self.architecture_history) > 0:
            best_idx = 0
            best_performance = -float('inf')
            for i, (arch_dict, perf) in enumerate(self.architecture_history):
                if perf > best_performance:
                    best_performance = perf
                    best_idx = i

            best_arch_dict = self.architecture_history[best_idx][0]
            return ArchitectureConfig(
                kernel_size=best_arch_dict['kernel_size'],
                conv_depth=best_arch_dict['conv_depth'],
                first_channel=best_arch_dict['first_channel'],
                pooling_type=best_arch_dict['pooling_type'],
                pooling_layer=best_arch_dict['pooling_layer'],
                conv_ac=best_arch_dict['conv_ac'],
                word_embedding_size=best_arch_dict['word_embedding_size'],
                text_embedding_size=best_arch_dict['text_embedding_size'],
                text_depth=best_arch_dict['text_depth'],
                dropout=best_arch_dict['dropout'],
                fusion_mode=best_arch_dict['fusion_mode'],
                embedding_size=best_arch_dict['embedding_size'],
                fusion_ac=best_arch_dict['fusion_ac'],
                hidden_size=best_arch_dict['hidden_size'],
            )

        return self.genotype()


class Architect:

    def __init__(self, model, args):
        self.model = model
        self.optimizer = torch.optim.Adam(
            model.arch_parameters(),
            lr=args.arch_lr,
            betas=(0.5, 0.999),
            weight_decay=1e-3
        )
        self.unrolled = args.unrolled
        self.grad_clip = 5.0

    def step(self, experiment_id):
        self.optimizer.zero_grad()

        validation_loss = self.model.compute_validation_metric_from_training(experiment_id)

        loss_value = validation_loss.item()

        validation_loss.backward()

        grad_norm = 0.0
        valid_grads = True
        for p in self.model.arch_parameters():
            if p.grad is None:
                valid_grads = False
                print(f"Warning: parameter {p.shape} has None gradient")
            else:
                grad_norm += p.grad.data.norm(2).item() ** 2

                if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                    print(f"Warning: parameter {p.shape} has NaN or Inf gradient, will be replaced to 0")
                    p.grad.data.zero_()
                    valid_grads = False

        grad_norm = grad_norm ** 0.5
        print(f"Update gradient norm: {grad_norm:.6f}")

        if grad_norm > self.grad_clip:
            print(f"Do gradient cutting: {grad_norm:.4f} -> {self.grad_clip:.4f}")
            for p in self.model.arch_parameters():
                if p.grad is not None:
                    p.grad.data.mul_(self.grad_clip / (grad_norm + 1e-8))

        if valid_grads:
            self.optimizer.step()
            print("Gradient parameters update")

            diversity = self.model.get_architecture_diversity()
            print(f"Current architecture diversity {diversity:.4f}")
        else:
            print("Skip")

            with torch.no_grad():
                for p in self.model.arch_parameters():
                    noise = torch.randn_like(p) * 0.1
                    p.add_(noise)

        return loss_value


class FixedDARTSSearcher:

    def __init__(self, args):
        self.args = args
        self.metric = args.metric
        self.rd = args.seed

        self.path_suffix = f"c{args.candidates}_g{args.generations}/rd{int(args.seed)}"

        model = args.model
        algo = args.algo

        self.base_dir = Path(f"storage/{model}/{algo}/darts") / self.path_suffix
        self.base_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(int(args.seed))
        np.random.seed(int(args.seed))

        template_config = get_baseline_config()

        self.config = {
            'frames': args.frames,
            'episodes': args.episodes,
            'model': args.model,
            'procs': args.procs,
            'epochs': args.epochs,
            'text': args.text,
            'memory': args.memory,
            'argmax': args.argmax,
            'env': args.env,
            'frames_per_proc': args.frames_per_proc,
            'discount': args.discount,
            'worst_episodes_to_show': args.worst_episodes_to_show,
            'recurrence': args.recurrence,
            'clip_eps': args.clip_eps,
            'optim_alpha': args.optim_alpha,
            'optim_eps': args.optim_eps,
            'max_grad_norm': args.max_grad_norm,
            'value_loss_coef': args.value_loss_coef,
            'entropy_coef': args.entropy_coef,
            'gae_lambda': args.gae_lambda,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'algo': args.algo,
            'save_interval': args.save_interval,
            'log_interval': args.log_interval,
        }

        self.search_space = DARTSSearchSpace(
            self.rd, template_config, self.config, args.metric,
            noise_factor=args.noise_factor,
            randomize_first=args.randomize_first
        )

        self.architect = Architect(self.search_space, args)

        self.search_history = []

        print(f" DARTS parameter:")
        print(f"  Generation: {args.generations}")
        print(f"  Candidates: {args.candidates}")
        print(f"  Lr: {args.arch_lr}")
        print(f"  Noise factor: {args.noise_factor}")
        print(f"  Randomize first: {args.randomize_first}")
        print(f"  Metric: {self.metric}")

    def search(self):
        print(f"\n Start DARTS NAS...")
        print(f" Optimization metric: {self.metric}")

        for epoch in range(self.args.generations):
            print(f"\n DARTS search epoch {epoch + 1}/{self.args.generations}")

            self._train_epoch(epoch)

            genotype = self.search_space.genotype()
            print(f" Current most possible arch: {genotype}")

            probabilities = self.search_space.get_alpha_probabilities()
            print(" Arch parameter probabilities")
            for encoder, params in probabilities.items():
                print(f"  {encoder}:")
                for param_name, probs in params.items():
                    max_prob_idx = np.argmax(probs)
                    max_prob = probs[max_prob_idx]
                    print(f"    {param_name}: best={max_prob:.3f} in index {max_prob_idx}")

            diversity = self.search_space.get_architecture_diversity()
            print(f" Current diversity: {diversity:.4f}")

        final_genotype = self.search_space.get_best_architecture()

        print(f"\n DARTS search finished!")
        print(f" Final found arch: {final_genotype}")
        print(f" Optimization metric: {self.metric}")

        self.save_search_results(final_genotype)

        self.analyze_search_results()

        print(f"\n Train final architecture...")
        self.train_final_architecture(final_genotype)

        self.generate_run_script(final_genotype)

        return final_genotype

    def _train_epoch(self, epoch):
        print(f"  DARTS epoch {epoch + 1}: using {self.metric} metric to optimize...")

        for step in range(self.args.candidates):
            experiment_id = f"{self.path_suffix}/darts_search_{epoch:03d}_{step:03d}_{int(time.time() % 10000):04d}"

            print(f"    Search candidate {step + 1}/{self.args.candidates}: {experiment_id}")

            try:
                loss_value = self.architect.step(experiment_id)

                results_dir = f"storage/{self.config.get('model')}/{self.config.get('algo')}/darts/{experiment_id}"
                if os.path.exists(results_dir):
                    try:
                        all_metrics = extract_results_from_directory(
                            results_dir, False
                        )

                        current_arch = self.search_space.genotype()

                        candidate_data = {
                            'generation': epoch,
                            'candidate': step,
                            'experiment_id': experiment_id,
                            'architecture': current_arch.to_dict(),
                            'R': all_metrics.get('R', -1),
                            'rR': all_metrics.get('rR', -1),
                            'F': all_metrics.get('F', -1),
                            'optimization_loss': loss_value,
                            'alpha_probabilities': self.search_space.get_alpha_probabilities(),
                            'timestamp': datetime.now().isoformat()
                        }
                        self.search_history.append(candidate_data)
                    except Exception as e:
                        print(f"      Warning: could not extract metric: {e}")

                print(f"    Architecture loss ({self.metric}): {loss_value:.4f}")

            except Exception as e:
                print(f"    Warning: search {step} failed: {e}")
                import traceback
                traceback.print_exc()
                continue

        print(f"  Epoch {epoch} finished - architecture parameters finished")

    def analyze_search_results(self):
        if not self.search_history:
            print(" No data to analyze")
            return

        print(f"\n DARTS search analysis")
        print("=" * 80)

        import pandas as pd
        df = pd.DataFrame(self.search_history)

        print(f"\n Best candidate analysis:")
        print("-" * 50)

        best_R_idx = df['R'].idxmax()
        best_R = df.loc[best_R_idx]
        print(f" Best return: {best_R['R']:.4f}")
        print(f"   Generation {best_R['generation']}, candidate {best_R['candidate']}")
        print(f"   Experiment: {best_R['experiment_id']}")

        best_rR_idx = df['rR'].idxmax()
        best_rR = df.loc[best_rR_idx]
        print(f" Best reshaped return: {best_rR['rR']:.4f}")
        print(f"   Generation {best_rR['generation']}, candidate {best_rR['candidate']}")
        print(f"   Experiment: {best_rR['experiment_id']}")

        best_F_idx = df['F'].idxmax()
        best_F = df.loc[best_F_idx]
        print(f" Best frames per episode: {best_F['F']:.4f}")
        print(f"   Generation {best_F['generation']}, candidate {best_F['candidate']}")
        print(f"   Experiment: {best_F['experiment_id']}")

        print(f"\n By generation metric:")
        print("-" * 50)
        for gen in range(self.args.generations):
            gen_data = df[df['generation'] == gen]
            if not gen_data.empty:
                print(f"Generation {gen}:")
                print(
                    f"  Return    - mean: {gen_data['R'].mean():.4f}, max: {gen_data['R'].max():.4f}")
                print(
                    f"  Reshaped return   - mean: {gen_data['rR'].mean():.4f}, max: {gen_data['rR'].max():.4f}")
                print(
                    f"  Frames per episode - mean: {gen_data['F'].mean():.4f}, max: {gen_data['F'].max():.4f}")

        print(f"\n Architecture diversity analysis:")
        print("-" * 50)

        architectures = df['architecture'].apply(lambda x: str(x))
        unique_archs = architectures.nunique()
        total_archs = len(architectures)

        print(f" Total archs: {total_archs}")
        print(f" Unique archs: {unique_archs}")

        final_genotype = self.search_space.get_best_architecture()
        print(f"\n🏁 Final found arch:")
        print("-" * 50)
        print(f"Arch: {final_genotype}")

        self.save_detailed_analysis(df, best_R, best_rR, best_F)

        return {
            'best_R': best_R.to_dict(),
            'best_rR': best_rR.to_dict(),
            'best_F': best_F.to_dict(),
            'final_architecture': final_genotype.to_dict()
        }

    def save_detailed_analysis(self, df, best_R, best_rR, best_F):

        results_dir = self.base_dir / "analysis"
        results_dir.mkdir(parents=True, exist_ok=True)

        df.to_csv(results_dir / "search_history.csv", index=False)

        with open(results_dir / "architecture_history.json", "w") as f:
            json.dump(self.search_space.architecture_history, f, indent=2)

        generation_stats = {}
        for gen in df['generation'].unique():
            gen_data = df[df['generation'] == gen]
            generation_stats[int(gen)] = {
                'R': {
                    'mean': float(gen_data['R'].mean()),
                    'max': float(gen_data['R'].max()),
                    'min': float(gen_data['R'].min())
                },
                'rR': {
                    'mean': float(gen_data['rR'].mean()),
                    'max': float(gen_data['rR'].max()),
                    'min': float(gen_data['rR'].min())
                },
                'F': {
                    'mean': float(gen_data['F'].mean()),
                    'max': float(gen_data['F'].max()),
                    'min': float(gen_data['F'].min())
                }
            }

        analysis_summary = {
            "algorithm": "DARTS",
            "search_parameters": {
                "generations": self.args.generations,
                "candidates_per_generation": self.args.candidates,
                "optimization_metric": self.metric,
                "noise_factor": self.args.noise_factor,
                "randomize_first": self.args.randomize_first,
                "total_candidates_evaluated": len(df),
                "uses_utils_architecture_space": True,
                "architecture_space_source": "utils/architecture_space.py"
            },
            "best_candidates": {
                "best_R": {
                    "value": float(best_R['R']),
                    "generation": int(best_R['generation'] + 1),
                    "candidate": int(best_R['candidate'] + 1),
                    "experiment_id": best_R['experiment_id'],
                    "architecture": best_R['architecture']
                },
                "best_rR": {
                    "value": float(best_rR['rR']),
                    "generation": int(best_rR['generation'] + 1),
                    "candidate": int(best_rR['candidate'] + 1),
                    "experiment_id": best_rR['experiment_id'],
                    "architecture": best_rR['architecture']
                },
                "best_F": {
                    "value": float(best_F['F']),
                    "generation": int(best_F['generation'] + 1),
                    "candidate": int(best_F['candidate'] + 1),
                    "experiment_id": best_F['experiment_id'],
                    "architecture": best_F['architecture']
                }
            },
            "generation_stats": generation_stats,
            "architecture_diversity": float(len(set(df['architecture'].apply(str))) / len(df)),
            "analysis_timestamp": datetime.now().isoformat()
        }

        with open(results_dir / "analysis_summary.json", "w") as f:
            json.dump(analysis_summary, f, indent=2)

        print(f" Analysis summary stored to {results_dir}")

    def save_search_results(self, final_genotype):

        results_dir = self.base_dir / "final_results"
        results_dir.mkdir(parents=True, exist_ok=True)

        results = {
            "algorithm": "DARTS",
            "generations": self.args.generations,
            "optimization_metric": self.metric,
            "noise_factor": self.args.noise_factor,
            "randomize_first": self.args.randomize_first,
            "discovered_architecture": final_genotype.to_dict(),
            "search_parameters": {
                "arch_lr": self.args.arch_lr,
                "weight_lr": self.args.weight_lr,
                "unrolled": self.args.unrolled
            },
            "architecture_space_info": {
                "source": "utils/architecture_space.py",
                "image_choices": {
                    "kernel_size": self.search_space.KERNEL_SIZE,
                    "conv_depth": self.search_space.CONV_DEPTH,
                    "first_channel": self.search_space.FIRST_CHANNEL,
                    "pooling_layer": self.search_space.POOLING_LAYER,
                    "pooling_type": self.search_space.POOLING_TYPE,
                    "conv_ac": self.search_space.CONV_ACTIVATION,
                },
                "text_choices": {
                    "word_embedding_size": self.search_space.WORD_EMBEDDING_SIZE,
                    "text_embedding_size": self.search_space.TEXT_EMBEDDING_SIZE,
                    "text_depth": self.search_space.TEXT_DEPTH,
                    "dropout": self.search_space.DROPOUT
                },
                "fusion_choices": {
                    "fusion_mode": self.search_space.FUSION_MODE,
                    "embedding_size": self.search_space.EMBEDDING_SIZE,
                    "fusion_ac": self.search_space.FUSION_ACTIVATION,
                    "hidden_size": self.search_space.HIDDEN_SIZE
                }
            },
            "integration_info": {
                "uses_existing_training": True,
                "uses_result_extractor": True,
                "metric_source": "extract_results_from_directory函数",
            },
            "completion_time": datetime.now().isoformat()
        }

        with open(results_dir / "improved_darts_search_results.json", "w") as f:
            json.dump(results, f, indent=2)

        print(f" DARTS search results saved to {results_dir}")

    def train_final_architecture(self, genotype):
        print(f"\n training...")

        exp_time = f"{self.path_suffix}/final_training_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        cmd = [
            "python", "main.py",
            "--exp_time", exp_time,
            "--seed", str(int(self.args.seed-SEED_OFFSET)),  # Set offset as configured

            "--env", self.args.env,
            "--model", self.args.model,
            "--method", "darts",
            "--procs", str(self.args.procs),
            "--algo", self.args.algo,
            "--log-interval", str(self.args.log_interval),
            "--save-interval", str(self.args.save_interval),
            "--frames", str(self.args.frames),
            "--epochs", str(self.args.epochs),
            "--batch-size", str(self.args.batch_size),
            "--discount", str(self.args.discount),
            "--lr", str(self.args.lr),
            "--gae-lambda", str(self.args.gae_lambda),
            "--entropy-coef", str(self.args.entropy_coef),
            "--value-loss-coef", str(self.args.value_loss_coef),
            "--max-grad-norm", str(self.args.max_grad_norm),
            "--optim-eps", str(self.args.optim_eps),
            "--optim-alpha", str(self.args.optim_alpha),
            "--clip-eps", str(self.args.clip_eps),
            "--recurrence", str(self.args.recurrence),
            "--episodes", str(self.args.episodes),
            "--worst-episodes-to-show", str(self.args.worst_episodes_to_show),

            "--kernel-size", str(genotype.kernel_size),
            "--conv-depth", str(genotype.conv_depth),
            "--first-channel", str(genotype.first_channel),
            "--pooling-layer", str(genotype.pooling_layer),
            "--pooling-type", genotype.pooling_type,
            "--conv-ac", genotype.conv_ac,
            "--word-embedding-size", str(genotype.word_embedding_size),
            "--text-embedding-size", str(genotype.text_embedding_size),
            "--text-depth", str(genotype.text_depth),
            "--dropout", str(genotype.dropout),
            "--fusion-mode", genotype.fusion_mode,
            "--embedding-size", str(genotype.embedding_size),
            "--fusion-ac", genotype.fusion_ac,
            "--hidden-size", str(genotype.hidden_size),
        ]

        if self.args.frames_per_proc is not None:
            cmd.extend(["--frames-per-proc", str(self.args.frames_per_proc)])
        if self.args.text:
            cmd.append("--text")
        if self.args.memory:
            cmd.append("--memory")
        if self.args.argmax:
            cmd.append("--argmax")

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(" Complete final arch train!")

            results_dir = f"storage/{self.args.model}/{self.args.algo}/darts/{exp_time}"
            if os.path.exists(results_dir):
                try:
                    final_metrics = extract_results_from_directory(
                        results_dir, False
                    )
                    print(f" Final performance:")
                    print(f"   Return: {final_metrics.get('R', 'N/A'):.4f}")
                    print(f"   Reshaped return: {final_metrics.get('rR', 'N/A'):.4f}")
                    print(f"   Frames per episode: {final_metrics.get('F', 'N/A'):.4f}")

                    self.final_performance = final_metrics
                except Exception as e:
                    print(f"   Warning: cannot extract final metric: {e}")
        except subprocess.CalledProcessError as e:
            print(f" Error final training: {e}")

    def generate_run_script(self, genotype):
        script = f"""#!/bin/bash

# DARTS final arch
# Time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
# Metric: {self.metric}
# Noise factor: {self.args.noise_factor}
# Randomize generation: {self.args.randomize_first}

python main.py \\
    --exp_time $(date +%Y%m%d%H%M%S) \\
    --seed {int(self.args.seed-SEED_OFFSET)} \\

    --env {self.config.get('env')} \\
    --model {self.config.get('model')} \\
    --procs {self.config.get('procs')} \\
    --algo {self.config.get('algo')} \\
    --log-interval {self.config.get('log_interval')} \\
    --save-interval {self.config.get('save_interval')} \\
    --epochs {self.config.get('epochs')} \\
    --batch-size {self.config.get('batch_size')} \\
    --discount {self.config.get('discount')} \\
    --lr {self.config.get('lr')} \\
    --gae-lambda {self.config.get('gae_lambda')} \\
    --entropy-coef {self.config.get('entropy_coef')} \\
    --value-loss-coef {self.config.get('value_loss_coef')} \\
    --max-grad-norm {self.config.get('max_grad_norm')} \\
    --optim-eps {self.config.get('optim_eps')} \\
    --optim-alpha {self.config.get('optim_alpha')} \\
    --clip-eps {self.config.get('clip_eps')} \\
    --recurrence {self.config.get('recurrence')} \\
    --worst-episodes-to-show {self.config.get('worst_episodes_to_show')} \\ 
    --method darts \\
    --frames {self.config.get('frames', 1000000)} \\
    --episodes {self.config.get('episodes', 100)} \\

    --kernel-size {genotype.kernel_size} \\
    --conv-depth {genotype.conv_depth} \\
    --first-channel {genotype.first_channel} \\
    --pooling-layer {genotype.pooling_layer} \\
    --pooling-type {genotype.pooling_type} \\
    --conv-ac {genotype.conv_ac} \\
    --word-embedding-size {genotype.word_embedding_size} \\
    --text-embedding-size {genotype.text_embedding_size} \\
    --text-depth {genotype.text_depth} \\
    --dropout {genotype.dropout} \\
    --fusion-mode {genotype.fusion_mode} \\
    --embedding-size {genotype.embedding_size} \\
    --fusion-ac {genotype.fusion_ac} \\
    --hidden-size {genotype.hidden_size}  

# Arch details:
# Image encoder: kernel_size={genotype.kernel_size}, conv_depth={genotype.conv_depth}, first_channel={genotype.first_channel}, pooling_type={genotype.pooling_type}, pooling_layer={genotype.pooling_layer}, conv_ac={genotype.conv_ac}
# Text encoder: word_embedding_size={genotype.word_embedding_size}, text_embedding_size={genotype.text_embedding_size}, text_depth={genotype.text_depth}, dropout={genotype.dropout}
# Fusion encoder: fusion_mode={genotype.fusion_mode}, embedding_size={genotype.embedding_size}, fusion_ac={genotype.fusion_ac}, hidden_size={genotype.hidden_size}
"""

        script_path = Path("run_improved_darts_discovered.sh")
        with open(script_path, "w") as f:
            f.write(script)

        os.chmod(script_path, 0o755)

    def validate_consistency(self):

        archs = []
        for i in range(10):
            arch = self.search_space.genotype(randomize=True)
            archs.append(arch)
            print(f" Arch {i + 1}: kernel={arch.kernel_size}, depth={arch.conv_depth}, channel={arch.first_channel}")

        arch_strs = [str(arch.to_dict()) for arch in archs]
        unique_archs = set(arch_strs)

        print(f" Generate {len(unique_archs)} different archs, total {len(archs)}")
        if len(unique_archs) > 5:
            print(f" Diversity good!")
        else:
            print(f" Warning: lack diversity")


if __name__ == "__main__":
    args = parse_arguments()
    searcher = FixedDARTSSearcher(args)

    searcher.validate_consistency()

    discovered_architecture = searcher.search()

    print(f"\n DARTS search completed!")