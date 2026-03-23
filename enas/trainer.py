"""
ENAS Trainer
"""
import os
from pathlib import Path
import torch
import numpy as np
import time
from .controller import ENASController

# -*- coding: utf-8 -*-
import sys
import io

class ENASTrainer:

    def __init__(self, rd, environment_interface, search_space, config, base_output_dir):
        self.env_interface = environment_interface
        self.search_space = search_space
        self.config = config
        self.rd = rd

        # print("Setting ENAS Search Trainer Random Seed!!!")
        torch.manual_seed(int(rd))
        # print(f"torch random seed set to {rd}")
        np.random.seed(int(rd))
        # print(f"numpy random seed set to {rd}")

        # Initialize controller
        self.controller = ENASController(rd, search_space, config.get('controller_dim', 128))

        # Training configs
        self.num_generations = config['num_generations']
        self.candidates_per_generation = config['candidates_per_generation']
        self.optimization_metric = config['performance_metric']

        # Controller optimizer
        self.controller_optimizer = torch.optim.Adam(
            self.controller.parameters(),
            lr=config.get('controller_lr', 3.5e-4)
        )

        # Tracking
        self.baseline = None
        self.best_architecture = None
        self.best_reward = -np.inf
        self.generation_history = []
        self.total_gpu_hours = 0.0

        self.path_suffix = f"c{config['candidates_per_generation']}_g{config['num_generations']}/rd{int(rd)}"
        self.base_dir = base_output_dir
        self.checkpoint_dir = f"{base_output_dir}/checkpoint"
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)

        self.search_history = []

        self.env_interface.base_dir = self.base_dir
        self.env_interface.path_suffix = self.path_suffix
        self.env_interface.generations = config['num_generations']
        self.env_interface.candidates = config['candidates_per_generation']
        self.env_interface.metric = config['performance_metric']



    def search(self):
        """Main search loop"""
        start_time = time.time()

        for gen in range(self.num_generations):
            if gen == self.num_generations:
                break
            print(f"\n ENAS Search Generation {gen + 1}/{self.num_generations}")
            gen_start = time.time()

            # Sample candidates
            candidates = self._sample_candidates(gen)

            # Evaluate candidates
            rewards = []
            candidate_data = []

            j = 0
            for candidate in candidates:
                if j == self.candidates_per_generation:
                    break
                result = self.env_interface.evaluate_architecture(
                    architecture=candidate['architecture'],
                    generation=gen,
                    candidate=j,
                    metric=self.optimization_metric
                )

                reward = result['value']
                metrics = result['metrics']
                gpu_seconds = result['gpu_seconds']

                # Update GPU time
                self.total_gpu_hours += gpu_seconds / 3600

                rewards.append(reward)
                candidate_data.append({
                    'architecture': candidate['architecture'],
                    'reward': reward,
                    'metrics': metrics,
                    'log_probs': candidate['log_probs'],
                    'entropies': candidate['entropies'],
                    'gpu_seconds': gpu_seconds
                })

                # Update newest architecture
                if reward > self.best_reward:
                    self.best_reward = reward
                    self.best_architecture = candidate['architecture']
                    print(f" NEW BEST! Reward: {reward:.4f}")

                j += 1

            # Update controller
            self._update_controller(candidate_data)

            # Save generation history
            self.generation_history.append({
                'generation': gen,
                'candidates': candidates,
                'rewards': rewards,
                'avg_reward': np.mean(rewards),
                'best_reward': np.max(rewards),
                'time_seconds': time.time() - gen_start
            })

            # Save checkpoints
            self._save_checkpoint(gen + 1)

        return self.best_architecture

    def _sample_candidates(self, generation):
        candidates = []
        for candidate_idx in range(self.candidates_per_generation):
            # Sample candidates
            architecture, log_probs, entropies = self.controller.sample_architecture()
            candidates.append(
                {
                    "architecture": architecture,
                    "log_probs": log_probs,
                    "entropies": entropies,
                }
            )

        return candidates

    def _update_controller(self, candidate_data):
        """Update controller based on evaluation results"""
        rewards = [data['reward'] for data in candidate_data]

        if self.baseline is None:
            self.baseline = np.mean(rewards)
        else:
            self.baseline = self.baseline * 0.9 + np.mean(rewards) * 0.1

        advantages = [r - self.baseline for r in rewards]

        loss = 0
        for data, advantage in zip(candidate_data, advantages):
            log_probs = data['log_probs']
            entropies = data['entropies']

            policy_loss = -log_probs.sum() * advantage

            entropy_loss = -0.01 * entropies.sum()

            loss += policy_loss + entropy_loss

        self.controller_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.controller.parameters(), 0.5)
        self.controller_optimizer.step()

    def _save_checkpoint(self, generation):
        """Save checkpoint"""
        checkpoint = {
            'generation': generation,
            'controller_state': self.controller.state_dict(),
            'optimizer_state': self.controller_optimizer.state_dict(),
            'best_architecture': self.best_architecture,
            'best_reward': self.best_reward,
            'generation_history': self.generation_history,
            'total_gpu_hours': self.total_gpu_hours
        }

        checkpoint_path = f"{self.checkpoint_dir}/enas_gen{generation}.pt"
        torch.save(checkpoint, checkpoint_path)
        print(f" Saved checkpoint: {checkpoint_path}")