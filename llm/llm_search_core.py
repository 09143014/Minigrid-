import os
import re
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from result_extractor import extract_results_from_directory

class LLMSearchCore:
    """Core search logic for LLM architecture search"""

    def __init__(self, rd, config: Dict[str, Any]):
        self.last_arch = {
    # ===== IMAGE ENCODER PARAMETERS =====
    'kernel_size': int,
    'conv_depth': int,
    'first_channel': int,
    'pooling_layer': int,
    'pooling_type': str,
    'conv_ac': str,

    # ===== TEXT ENCODER PARAMETERS =====
    'word_embedding_size': int,
    'text_embedding_size': int,
    'text_depth': int,
    'dropout': float,

    # ===== FUSION ENCODER PARAMETERS =====
    'fusion_mode': str,
    'embedding_size': int,
    'fusion_ac': str,
    'hidden_size': int
}

        self.rd = rd

        self.config = config
        self.results_root_dir, self.relative_dir = self._build_results_directory()
        print(f" Saving results to: {self.results_root_dir}")

    def _build_results_directory(self):

        model = self.config.get('model')
        algo = self.config.get('algo')

        la_value = self.config.get('llm_agent', 'default_la')

        tv_value = self.config.get('temperature_value', 0.0)
        tv_digit = int(round(tv_value * 10))  # 0.7 → 7

        candidate_num = self.config.get('candidate_number', 1)
        generation_num = self.config.get('iteration_number', 0)

        setting_parts = []
        if self.config.get('init_evaluation', False):
            setting_parts.append('ie')
        else:
            setting_parts.append('nie')
        if self.config.get('reward_information', False):
            setting_parts.append('ri')
        if self.config.get('feature_information', False):
            setting_parts.append('fi')
        if self.config.get('single_module_enhanced_evaluation', False):
            setting_parts.append('smee')
        if self.config.get('search_space', False):
            setting_parts.append('usp')
        setting_str = '_'.join(setting_parts)

        base_dir = Path(f"storage/{model}/{algo}/llm")
        full_dir = base_dir / la_value / f"tv{tv_digit}" / \
                   f"c{candidate_num}_g{generation_num}" / setting_str / f"rd{int(self.rd)}"
        relative_dir = f"{la_value}/tv{tv_digit}/c{candidate_num}_g{generation_num}/{setting_str}/rd{int(self.rd)}"

        full_dir.mkdir(parents=True, exist_ok=True)
        return full_dir, relative_dir

    def run_search(self):

        print(f"Run search with rd: {self.rd}")

        """Main search pipeline"""
        try:
            # Check for special pipelines
            if self.config.get('search_space'):
                print("\n SEARCH SPACE CONSTRAINED PIPELINE")
                print("  This pipeline is not yet implemented")
                print("Will use standard pipeline for now")

            if self.config.get('knowledge_repository'):
                print("\n KNOWLEDGE REPOSITORY PIPELINE")
                print(f"Evolution rounds: {self.config['evolution_round']}")
                print(f"Inspiration rounds: {self.config['inspiration_round']}")
                print("  This pipeline is not yet implemented")
                print("Will use standard pipeline for now")

            if self.config['candidate_number'] > 1:
                print(f"\n MULTIPLE CANDIDATES PIPELINE ({self.config['candidate_number']} candidates)")

            # Step 1: Initial evaluation (if enabled)
            if self.config['init_evaluation']:
                print("\n=== STEP 1: Initial Architecture Evaluation ===")
                self._run_initial_evaluation()

            candidate_count = self.config.get('candidate_number', 1)

            # Step 2: Start LLM conversation
            print("\n=== STEP 2: Starting LLM Conversation ===")
            self._initialize_conversation()

            # Step 3: Iterative search
            for iteration in range(self.config['iteration_number']):
                self.current_iteration = iteration + 1
                print(f"\n=== ITERATION {self.current_iteration}/{self.config['iteration_number']} ===")
                try:
                    # Get LLM response
                    llm_response = self._call_llm()

                    if candidate_count > 1:
                        print(f"With {candidate_count} candidates")
                        architectures = self._parse_multiple_architectures(llm_response, candidate_count)
                        candidate_results = []
                        for idx, architecture in enumerate(architectures):
                            fi = True
                            if self.config.get('single_module_enhanced_evaluation') or self.config.get('feature_information')==False:
                                fi = False
                            script_path = self._generate_ttp_experiment_script_cn(architecture,
                                                                               is_baseline=False,
                                                                               candidate_idx=idx,
                                                                                  fi=fi)
                            results = self._run_ttp_experiment(script_path, False)
                            smee_results = None
                            if self.config.get('single_module_enhanced_evaluation') and self.current_iteration < \
                                    self.config['iteration_number']:
                                print(f"\n Running Single Module Enhanced Evaluation (SMEE)")
                                smee_results = self._run_smee_experiments(architecture)
                            candidate_data = {
                                'architecture': architecture,
                                'results': results,
                                'smee_results': smee_results,
                                'script_path': str(script_path)
                            }
                            candidate_results.append(candidate_data)
                            self._store_iteration_results_cn(candidate_results, llm_response)
                            # self._update_conversation_cn(candidate_results)
                    else:
                        print("Without candidate")
                        # Parse architecture from response
                        architecture = self._parse_architecture(llm_response)
                        self.last_arch = architecture
                        if architecture:

                            fi = True
                            if self.config.get('single_module_enhanced_evaluation') or self.config.get('feature_information')==False:
                                fi = False
                            script_path = self._generate_ttp_experiment_script(architecture, fi=fi)
                            results = self._run_ttp_experiment(script_path, False)
                            # Run SMEE if enabled
                            smee_results = None
                            if self.config.get('single_module_enhanced_evaluation') and self.current_iteration < \
                                    self.config['iteration_number']:
                                print(f"\n Running Single Module Enhanced Evaluation (SMEE)")
                                smee_results = self._run_smee_experiments(architecture)
                            # Store results (including SMEE)
                            self._store_iteration_results(architecture, results, llm_response, smee_results)
                            # # Update conversation for next iteration
                            # self._update_conversation(results, smee_results)
                        else:
                            print(
                                f"Failed to parse architecture from LLM response in iteration {self.current_iteration}")
                            self._log_error(f"Architecture parsing failed", llm_response)


                except Exception as e:
                    print(f"Error in iteration {self.current_iteration}: {str(e)}")
                    self._log_error(f"Iteration {self.current_iteration} failed", str(e))

                    # Ask user if they want to continue
                    if not self._handle_error_recovery():
                        break

            # Step 4: Generate final results
            print("\n=== SEARCH COMPLETED ===")
            if candidate_count > 1:
                self._generate_final_results_cn()
            else:
                self._generate_final_results()

        except KeyboardInterrupt:
            print("\nSearch interrupted by user")
            self._save_checkpoint()
        except Exception as e:
            print(f"Fatal error: {str(e)}")
            traceback.print_exc()
            self._save_checkpoint()

    def _run_initial_evaluation(self):
        """Run initial architecture evaluation"""
        print("Running initial baseline evaluation...")

        # Create baseline architecture
        baseline_arch = {
            'kernel_size': 2, 'conv_depth': 3, 'first_channel': 16, 'pooling_layer': 1, 'pooling_type': 'max', 'conv_ac': 'sigmoid',
            'word_embedding_size': 32, 'text_embedding_size': 128, 'text_depth': 1, 'dropout': 0.0,
            'fusion_mode': 'cat', 'embedding_size': 128, 'fusion_ac': 'sigmoid', 'hidden_size': 64
        }

        # Generate and run baseline script
        script_path = self._generate_ttp_experiment_script(baseline_arch, is_baseline=True)
        results = self._run_ttp_experiment(script_path)

        # Store baseline results
        self.baseline_results = results
        self._store_iteration_results(baseline_arch, results, "BASELINE_EVALUATION", None, iteration=0)

        print(f"Baseline evaluation completed: {results}")

    def _generate_ttp_experiment_script(self, architecture: Dict[str, Any], is_baseline: bool = False, fi: bool = False) -> Path:
        """Generate experiment script from architecture"""

        exp_time = datetime.now().strftime('%Y%m%d%H%M%S')
        script_name = f"experiment_iter_{self.current_iteration}_{exp_time}.sh"
        if is_baseline:
            script_name = f"baseline_experiment_{exp_time}.sh"

        # script_path = self.exp_dir / script_name
        script_path = self.results_root_dir / script_name

        # relative_path = self.results_root_dir.relative_to(Path("results/llm"))

        # Generate script content with proper escaping
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        script_content = f"""#!/bin/bash
# LLM Discovered Architecture - Iteration {self.current_iteration} (TTP Mode)
# Generated: {timestamp}
# Architecture Parameters:
# Image Encoder: kernel_size={architecture['kernel_size']}, conv_depth={architecture['conv_depth']}, first_channel={architecture['first_channel']}, pooling_layer={architecture['pooling_layer']}, pooling_type={architecture['pooling_type']}, conv_ac={architecture['conv_ac']}
# Text Encoder: word_embedding_size={architecture['word_embedding_size']}, text_embedding_size={architecture['text_embedding_size']}, text_depth={architecture['text_depth']}, dropout={architecture['dropout']}
# Fusion Encoder: fusion_mode={architecture['fusion_mode']}, embedding_size={architecture['embedding_size']}, fusion_ac={architecture['fusion_ac']}, hidden_size={architecture['hidden_size']}

python main.py \\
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
    --method llm \\
    --exp_time {f"{self.relative_dir}/{exp_time}"} \\
    --seed {self.rd} \\
    --frames {self.config.get('frames', 1000000)} \\
    --episodes {self.config.get('episodes', 100)} \\
    --kernel-size {architecture['kernel_size']} \\
    --conv-depth {architecture['conv_depth']} \\
    --first-channel {architecture['first_channel']} \\
    --pooling-layer {architecture['pooling_layer']} \\
    --pooling-type {architecture['pooling_type']} \\
    --conv-ac {architecture['conv_ac']} \\
    --word-embedding-size {architecture['word_embedding_size']} \\
    --text-embedding-size {architecture['text_embedding_size']} \\
    --text-depth {architecture['text_depth']} \\
    --dropout {architecture['dropout']} \\
    --fusion-mode {architecture['fusion_mode']} \\
    --embedding-size {architecture['embedding_size']} \\
    --fusion-ac {architecture['fusion_ac']} \\
    --hidden-size {architecture['hidden_size']}  \\
"""

        if self.config.get('frames_per_proc') is not None:
            script_content += f"""\n   --frames_per_proc {self.config.get('frames_per_proc')}  \\"""
        if self.config.get('text'):
            script_content += f"""\n   --text  \\"""
        if self.config.get('memory'):
            script_content += f"""\n   --memory  \\"""
        if self.config.get('argmax'):
            script_content += f"""\n   --argmax  \\"""
        if fi:
            script_content += f"""\n   --fi  \\"""

        script_content = script_content.rstrip().rstrip('\\') if script_content else ''


        # Write script file
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)

        # Make script executable
        os.chmod(script_path, 0o755)
        (self.results_root_dir / exp_time).mkdir(parents=True, exist_ok=True)
        print(f" Created results directory: {self.results_root_dir / exp_time}")

        return script_path

    def _run_ttp_experiment(self, script_path: Path, smee: bool = False) -> Dict[str, Any]:
        """Run experiment script and extract results with GPU time tracking"""
        print(f"Running experiment: {script_path}")

        # Extract exp_time from script
        exp_time = self._extract_exp_time_from_script(script_path)
        if not exp_time:
            exp_time = datetime.now().strftime('%Y%m%d%H%M%S')
            print(f" Unable to extract exp_time from script, using current time: {exp_time}")

        # Start GPU monitoring
        gpu_start_time = time.time()
        gpu_monitor = None

        if self.gpu_available:
            gpu_monitor = self._start_gpu_monitoring()

        try:
            # Read the script content and extract the python command
            with open(script_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Extract python command (everything after "python main.py")
            python_cmd_match = re.search(r'python main\.py(.+)', content, re.DOTALL)
            if not python_cmd_match:
                print("Could not extract python command from script")
                return {"status": "failed", "error": "Could not parse script"}

            args_str = python_cmd_match.group(1).strip()
            # Clean up line continuations and extra whitespace
            args_str = re.sub(r'\\\s*\n\s*', ' ', args_str)
            args_str = re.sub(r'\s+', ' ', args_str).strip()

            # Split arguments properly, handling quoted strings
            import shlex
            try:
                args = shlex.split(args_str)
            except ValueError as e:
                print(f"Error parsing arguments: {e}")
                # Fallback: simple split
                args = args_str.split()

            # Build the command
            cmd = ['python', 'main.py'] + args
            print(f"Executing: {' '.join(cmd)}")

            # Run the command in the current directory with configurable timeout
            experiment_start_time = time.time()
            timeout_seconds = self.config.get('timeout', 3600)

            print(f" Experiment timeout set to: {timeout_seconds / 60:.1f} minutes")

            result = subprocess.run(cmd,
                                    capture_output=True,
                                    text=True,
                                    timeout=timeout_seconds,
                                    cwd=os.getcwd())
            experiment_end_time = time.time()

            # Calculate experiment duration
            experiment_duration = experiment_end_time - experiment_start_time

            # Stop GPU monitoring and calculate GPU time
            gpu_time = 0.0
            if gpu_monitor:
                gpu_time = self._stop_gpu_monitoring(gpu_monitor, experiment_duration)
            else:
                # Estimate GPU time as experiment duration if GPU was likely used
                gpu_time = experiment_duration if self.gpu_available else 0.0

            # Log GPU usage
            self._log_gpu_usage(script_path.name, experiment_duration, gpu_time)

            # Update total GPU time
            self.total_gpu_time += gpu_time

            if result.returncode != 0:
                print(f"Experiment failed with return code {result.returncode}")
                print(f"Error output: {result.stderr}")
                if result.stdout:
                    print(f"Stdout: {result.stdout}")
                return {
                    "status": "failed",
                    "error": result.stderr,
                    "stdout": result.stdout,
                    "experiment_duration": experiment_duration,
                    "gpu_time": gpu_time
                }

            print(" Experiment completed successfully")
            print(f"  Experiment duration: {experiment_duration:.2f}s")
            print(f" GPU time: {gpu_time:.2f}s")
            print(f" Total GPU time so far: {self.total_gpu_time:.2f}s")

            if result.stdout:
                print("Experiment output preview:")
                print(result.stdout[:500] + "..." if len(result.stdout) > 500 else result.stdout)
                # Store the output for potential parsing
                self._last_experiment_output = result.stdout

            model = self.config.get('model')
            algo = self.config.get('algo')
            results_dir = f"storage/{model}/{algo}/llm/{exp_time}"

            os.makedirs(results_dir, exist_ok=True)
            print(f"results_dir:{results_dir}")
            if os.path.exists(results_dir):
                print(f" Extracting results from: {results_dir}")
                if smee or self.config.get('feature_information') is False:
                    results = extract_results_from_directory(results_dir, False)
                else:
                    results = extract_results_from_directory(results_dir, True)
                results["status"] = "success"
                results["script_path"] = str(script_path)
                results["experiment_output"] = result.stdout
                results["experiment_duration"] = experiment_duration
                results["gpu_time"] = gpu_time
                results["exp_time"] = exp_time

                return results
            else:
                print(f" Results directory not found: {results_dir}")
                return {
                    "status": "completed_no_results",
                    "script_path": str(script_path),
                    "experiment_output": result.stdout,
                    "experiment_duration": experiment_duration,
                    "gpu_time": gpu_time,
                    "exp_time": exp_time
                }

        except subprocess.TimeoutExpired:
            experiment_duration = time.time() - experiment_start_time
            gpu_time = experiment_duration * 0.8 if self.gpu_available else 0.0
            self.total_gpu_time += gpu_time

            print(f" Experiment timed out after {experiment_duration / 60:.1f} minutes")
            print(f" GPU time (estimated): {gpu_time:.2f}s")
            print(f" Total GPU time so far: {self.total_gpu_time:.2f}s")
            print(" Consider:")
            print("   - Reducing architecture complexity (lower dimensions/depth)")
            print("   - Increasing timeout with --timeout parameter")
            print("   - Using fewer training steps")

            self._log_gpu_usage(script_path.name, experiment_duration, gpu_time)

            return {
                "status": "timeout",
                "gpu_time": gpu_time,
                "experiment_duration": experiment_duration,
                "timeout_minutes": experiment_duration / 60
            }
        except FileNotFoundError as e:
            print(f"File not found: {e}")
            print("Make sure 'python' is in your PATH and 'main.py' exists in the current directory")
            print(f"Current directory: {os.getcwd()}")
            print(f"Files in current directory: {os.listdir('.')}")
            return {"status": "failed", "error": f"File not found: {str(e)}", "gpu_time": 0.0}
        except Exception as e:
            print(f"Experiment execution failed: {str(e)}")
            gpu_time = time.time() - gpu_start_time if self.gpu_available else 0.0
            self.total_gpu_time += gpu_time
            return {"status": "failed", "error": str(e), "gpu_time": gpu_time}
        finally:
            if gpu_monitor:
                self._cleanup_gpu_monitoring(gpu_monitor)

    def _generate_ttp_experiment_script_cn(self, architecture: Dict,
                                   is_baseline: bool = False,
                                   candidate_idx: int = None,
                                   fi: bool = False) -> Path:
        """Generate experiment script from architecture"""

        exp_time = datetime.now().strftime('%Y%m%d%H%M%S')
        script_name = f"experiment_iter_{self.current_iteration}"

        if candidate_idx is not None:
            script_name += f"_cand{candidate_idx}"

        script_name += f"_{exp_time}.sh"
        if is_baseline:
            script_name = f"baseline_experiment_{exp_time}.sh"

        # script_path = self.exp_dir / script_name
        script_path = self.results_root_dir / script_name

        # Generate script content with proper escaping
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        script_content = f"""#!/bin/bash
# LLM Discovered Architecture - Iteration {self.current_iteration} 
# Generated: {timestamp}
# Architecture Parameters:
# Image Encoder: kernel_size={architecture['kernel_size']}, conv_depth={architecture['conv_depth']}, first_channel={architecture['first_channel']}, pooling_layer={architecture['pooling_layer']}, pooling_type={architecture['pooling_type']}, conv_ac={architecture['conv_ac']}
# Text Encoder: word_embedding_size={architecture['word_embedding_size']}, text_embedding_size={architecture['text_embedding_size']}, text_depth={architecture['text_depth']}, dropout={architecture['dropout']}
# Fusion Encoder: fusion_mode={architecture['fusion_mode']}, embedding_size={architecture['embedding_size']}, fusion_ac={architecture['fusion_ac']}, hidden_size={architecture['hidden_size']}

python main.py \\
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
    --method llm \\
    --exp_time {f"{self.relative_dir}/{exp_time}"} \\
    --seed {self.rd} \\
    --frames {self.config.get('frames', 1000000)} \\
    --episodes {self.config.get('episodes', 100)} \\
    --kernel-size {architecture['kernel_size']} \\
    --conv-depth {architecture['conv_depth']} \\
    --first-channel {architecture['first_channel']} \\
    --pooling-layer {architecture['pooling_layer']} \\
    --pooling-type {architecture['pooling_type']} \\
    --conv-ac {architecture['conv_ac']} \\
    --word-embedding-size {architecture['word_embedding_size']} \\
    --text-embedding-size {architecture['text_embedding_size']} \\
    --text-depth {architecture['text_depth']} \\
    --dropout {architecture['dropout']} \\
    --fusion-mode {architecture['fusion_mode']} \\
    --embedding-size {architecture['embedding_size']} \\
    --fusion-ac {architecture['fusion_ac']} \\
    --hidden-size {architecture['hidden_size']}  \\
"""

        if self.config.get('frames_per_proc') is not None:
            script_content += f"""\n   --frames_per_proc {self.config.get('frames_per_proc')}  \\"""
        if self.config.get('text'):
            script_content += f"""\n   --text  \\"""
        if self.config.get('memory'):
            script_content += f"""\n   --memory  \\"""
        if self.config.get('argmax'):
            script_content += f"""\n   --argmax  \\"""
        if fi:
            script_content += f"""\n   --fi  \\"""

        script_content = script_content.rstrip().rstrip('\\') if script_content else ''

        # Write script file
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)

        # Make script executable
        os.chmod(script_path, 0o755)

        (self.results_root_dir / exp_time).mkdir(parents=True, exist_ok=True)
        print(f" Created results directory: {self.results_root_dir / exp_time}")

        return script_path

    def _extract_exp_time_from_script(self, script_path: Path) -> Optional[str]:
        """Extract exp_time parameter from experiment script"""
        try:
            with open(script_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Look for --exp_time parameter
            # match = re.search(r'--exp_time\s+(\d+)', content)
            match = re.search(r'--exp_time\s+(.+)', content)
            if match:
                return match.group(1)[:-2]
        except Exception as e:
            print(f"Error parsing script: {script_path} - {str(e)}")

        return None