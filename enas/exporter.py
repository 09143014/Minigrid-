# enas/exporter.py
import os
from pathlib import Path
from datetime import datetime

# -*- coding: utf-8 -*-
import sys
import io


class ArchitectureExporter:
    def __init__(self, config, output_dir="./results/enas/"):
        self.output_dir = output_dir
        self.config = config
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    def export_architecture(self, architecture, performance_data, output_dir="./results/enas/"):
        """Generate architecture report(TXT) and test script(SH)"""
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

        output_files = {}

        # Generate TXT report
        txt_path = f"{self.output_dir}/architecture_report_{timestamp}.txt"
        self._generate_txt_report(txt_path, architecture, performance_data)
        output_files["txt_file"] = str(txt_path)

        # Generate test script
        sh_path = f"{self.output_dir}/run_architecture_{timestamp}.sh"
        script_content = self._generate_script(architecture, performance_data, timestamp)
        with open(sh_path, "w") as f:
            f.write(script_content)
        os.chmod(sh_path, 0o755)
        output_files["sh_file"] = str(sh_path)

        print(f" Export success: TXT report={txt_path}, test script={sh_path}")
        return output_files

    def _generate_txt_report(self, txt_path, arch, performance):
        """Generate architecture report(TXT)"""
        with open(txt_path, "w") as f:
            f.write("=== ENAS architecture search report ===\n")
            f.write(f"Generate time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("\n[Performance Metric]\n")
            for key, value in performance.items():
                f.write(f"- {key}: {value}\n")
            f.write("\n[Architecture Config]\n")
            for key, value in arch.items():
                f.write(f"- {key}: {value}\n")

    def _generate_script(self, arch, performance_data, timestamp):
        """Generate test script"""
        return f"""#!/bin/bash
# Test script for ENAS-searched architecture (generated at {timestamp})
# Performance Metric: {performance_data.get('fitness', 'N/A')}
python main.py \\
    --exp_time $(date +%Y%m%d%H%M%S) \\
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
    --method enas \\
    --seed {self.config.get('seed')} \\
    --frames {self.config.get('frames', 1000000)} \\
    --episodes {self.config.get('episodes', 100)} \\
    --kernel-size {arch['kernel_size']} \\
    --conv-depth {arch['conv_depth']} \\
    --first-channel {arch['first_channel']} \\
    --pooling-layer {arch['pooling_layer']} \\
    --pooling-type {arch['pooling_type']} \\
    --conv-ac {arch['conv_ac']} \\
    --word-embedding-size {arch['word_embedding_size']} \\
    --text-embedding-size {arch['text_embedding_size']} \\
    --text-depth {arch['text_depth']} \\
    --dropout {arch['dropout']} \\
    --fusion-mode {arch['fusion_mode']} \\
    --embedding-size {arch['embedding_size']} \\
    --fusion-ac {arch['fusion_ac']} \\
    --hidden-size {arch['hidden_size']}  \\
"""