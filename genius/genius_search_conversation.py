import datetime
import time
from typing import Dict, Any, Optional, List

import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

system_prompt = """You are a coding designer to search for best neural network architectures."""
description = """Now for a game control task in minigrid based on reinforcement learning, you need to search for best neural network architectures to encode multi-dimensional raw image data and text instruction into a tensor as the state value in the reinforcement learning framework."""
search_space = """The architecture consists of four encoders with the following searchable parameters:

**Image Encoder (CNN & Pooling):**

- kernel_size: {1, 2} - Image encoder kernel size
- conv_depth: {2, 3, 4, 5} - Convolutional layers depth
- first_channel: {8, 16, 32, 64} - First convolutional channel size
- pooling_layer: {1,...,conv_depth} - Layer to apply pooling (must <= conv_depth)
- pooling_type: {max, avg} - Pooling type, max pooling or average pooling
- conv_ac: {sigmoid, tanh, relu, elu} - Activation for conv layers

**Text Encoder (Embedding & GRU):**

- word_embedding_size: {16, 32, 64, 128} - Size after embedding, before GRU
- text_embedding_size: {64, 128, 256, 512} - Size after GRU
- text_depth: {1, 2, 3, 4} - GRU depth
- dropout: {0.0, 0.1, 0.2, 0.3} - Dropout rate of GRU

**Fusion Encoder (cat|add|gate|bilinear):**

- fusion_mode: {cat, add, gate, bilinear} - Architecture mode of fusion encoder
- embedding_size: {128, 256, 512, 1024} - Embedding size after fusion (meaningful only when fusion_mode is add or gate or bilinear)
- fusion_ac: {sigmoid, tanh, relu, elu} - Activation for fusion (meaningful only when fusion_mode is gate or bilinear)
- hidden_size: {32, 64, 128, 256} - Hidden size for bilinear fusion (meaningful only when fusion_mode is bilinear)"""
init_arch = """The initial architecture with available search parameters is as follows:

**Image Encoder:** kernel_size=2, conv_depth=3, first_channel=16, pooling_layer=1, pooling_type=max, conv_ac=sigmoid

**Text Encoder:** word_embedding_size=32, text_embedding_size=128, text_depth=1, dropout=0.0

**Fusion Encoder:** fusion_mode=cat, embedding_size=128, fusion_ac=sigmoid, hidden_size=64"""
request = """Please recommend one new architecture that outperforms prior architectures based on the above-mentioned experiments. Also, Please provide a rationale explaining why the suggested model surpasses all previous architectures. Please note that the architecture you provide must fit the above-mentioned search space with same format as initial architecture with the subtitle of “New Architecture”."""


class GENIUSConversationHandler:
    """Handle LLM conversation and monitoring for architecture search"""

    def _initialize_conversation(self):
        """Initialize LLM conversation with system prompt"""

        self.conversation_history = []

        # Build initial prompt based on configuration
        # system_prompt = self._build_system_prompt()
        # init_prompt = self._build_initial_user_prompt()
        #
        # self.conversation_history.append({"role": "user", "content": init_prompt})
        # # Log conversation start
        # self._log_conversation("SYSTEM", system_prompt)
        # self._log_conversation("USER", init_prompt)

        print("LLM conversation initialized")

    def _convert_messages_to_string(self, messages: List[Dict[str, Any]]) -> str:
        conversation_parts = []
        for msg in messages:
            role = msg.get("role", "unknown").upper()

            content = msg.get("content", "")
            if isinstance(content, list) and len(content) > 0:
                text_content = content[0].get("text", "") if isinstance(content[0], dict) else str(content[0])
            elif isinstance(content, str):
                text_content = content
            else:
                text_content = str(content)

            conversation_parts.append(f"{role}: {text_content.strip()}")

        return "\n\n".join(conversation_parts)


    def _call_llm(self):
        """Call LLM API with current conversation state"""
        try:
            # Prepare prompts from conversation history
            system_prompt = self._build_system_prompt()
            if self.current_iteration == 0 or self.current_iteration == 1:
                user_prompt = self._build_initial_user_prompt()

            else:
                user_prompt = self._build_current_user_prompt()
                arch_provided_by_last_call = self._build_arch_parts()
                self.conversation_history.append({"role": "assistant", "content": arch_provided_by_last_call})

            self.conversation_history.append({"role": "user", "content": user_prompt})

            # print(f"\n\nCONVERSATION HISTORY:\n\n{self.conversation_history}\n\n")
            # Call LLM API with error handling
            response = self.llm_client.generate_response(
                provider='gpt',
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                messages=self.conversation_history,
                temperature=self.config['temperature_value'],
                save_to_file=False  # We handle saving ourselves
            )

            # Log conversation
            self._log_conversation("USER", user_prompt)
            self._log_conversation("ASSISTANT", response)

            if self.current_iteration == self.config['iteration_number']:
                self.conversation_history.append({"role": "assistant", "content": response})

            # Handle None response
            if response is None:
                print("LLM returned None response. Using fallback.")

            # Ensure response is a string
            if not isinstance(response, str):
                print(f"LLM returned non-string response: {type(response)}. Converting to string.")

            return response

        except Exception as e:
            print(f"LLM API call failed: {str(e)}")


    def _build_system_prompt(self) -> str:
        """Build system prompt based on configuration"""
        return system_prompt

    def _build_initial_user_prompt(self) -> str:
        """Build initial user prompt"""
        # Without initial evaluation
        prompt = f"{description}\n\n{search_space}\n\n{init_arch}\n\n{request}"

        return prompt

    def _build_current_user_prompt(self) -> str:
        """Build current iteration user prompt"""

        if self.current_iteration == 1:
            return self._build_initial_user_prompt()

        # Build iterative prompt with previous results
        if not self.experiment_results:
            print("No former experiment results found!!!!")

        latest_results = self.experiment_results[-1]

        # Build performance parts
        performance_parts = self._build_performance_parts(latest_results['results'])

        # arch_parts = self._build_arch_parts()

        # prompt = f"{description}\n\n{search_space}\n\n{arch_parts}\n\n{performance_parts}\n\n{request}"
        prompt = f"{performance_parts}\n\n{search_space}\n\n{request}"

        return prompt

    def _build_arch_parts(self):

        prompt = f"""New searched architecture with available search parameters is as follows:

            **Image Encoder:** kernel_size={self.last_arch['kernel_size']}, conv_depth={self.last_arch['conv_depth']}, first_channel={self.last_arch['first_channel']}, pooling_layer={self.last_arch['pooling_layer']}, pooling_type={self.last_arch['pooling_type']}, conv_ac={self.last_arch['conv_ac']}

            **Text Encoder:** word_embedding_size={self.last_arch['word_embedding_size']}, text_embedding_size={self.last_arch['text_embedding_size']}, text_depth={self.last_arch['text_depth']}, dropout={self.last_arch['dropout']}

            **Fusion Encoder:** fusion_mode={self.last_arch['fusion_mode']}, embedding_size={self.last_arch['embedding_size']}, fusion_ac={self.last_arch['fusion_ac']}, hidden_size={self.last_arch['hidden_size']}"""

        return prompt

    def _build_performance_parts(self, results: Dict[str, Any]) -> str:
        """Build performance parts of the prompt for TTP mode"""

        # Performance speed (always included)
        avg_R = results.get('R', 0.0)
        performance_R = f"By using this architecture as state encoder to train and evaluate the RL framework, the average return of evaluation is **{avg_R:.4f}**"

        performance_parts = [performance_R]

        # Performance end
        performance_end = "."
        performance_parts.append(performance_end)

        return "".join(performance_parts)

    def _update_conversation(self, results: Dict[str, Any]):
        """Update conversation with latest results for next iteration"""

        # Extract metrics
        R = results.get('R', 0)
        rR = results.get('rR', 0)

        results_summary = f"""
        Latest TTP experiment results:
        - reward: {rR}
        - Avg_speed: {R}
        - Status: {results.get('status', 'unknown')}
        """

        # This will be used in the next LLM call
        print("Conversation updated with latest results")

    def _start_gpu_monitoring(self):
        """Start GPU monitoring process"""
        if not hasattr(self, 'enhanced_monitoring') or not self.enhanced_monitoring:
            return None

        try:
            import pynvml
            pynvml.nvmlInit()

            # Get GPU handle
            gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)

            # Create monitoring data structure
            monitor_data = {
                'handle': gpu_handle,
                'start_time': time.time(),
                'initial_memory': pynvml.nvmlDeviceGetMemoryInfo(gpu_handle).used,
                'samples': []
            }

            return monitor_data

        except Exception as e:
            print(f"  Enhanced GPU monitoring unavailable: {e}")
            print("   Using basic GPU time estimation")
            return None

    def _stop_gpu_monitoring(self, gpu_monitor, experiment_duration):
        """Stop GPU monitoring and calculate GPU utilization time"""
        if not gpu_monitor:
            if self.gpu_available:
                return experiment_duration * 0.8
            else:
                return 0.0

        try:
            import pynvml

            # Get final GPU state
            end_time = time.time()
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(gpu_monitor['handle'])
            final_memory = memory_info.used

            # Calculate memory usage during experiment
            memory_increase = final_memory - gpu_monitor['initial_memory']

            # Estimate GPU utilization time based on memory usage
            if memory_increase > 100 * 1024 * 1024:  # 100MB threshold
                gpu_utilization_ratio = 0.9  # High utilization
                print(f" High GPU memory usage detected: +{memory_increase / 1024 / 1024:.1f}MB")
            elif memory_increase > 10 * 1024 * 1024:  # 10MB threshold
                gpu_utilization_ratio = 0.6  # Medium utilization
                print(f" Medium GPU memory usage detected: +{memory_increase / 1024 / 1024:.1f}MB")
            else:
                gpu_utilization_ratio = 0.3  # Low utilization
                print(f" Low GPU memory usage detected: +{memory_increase / 1024 / 1024:.1f}MB")

            gpu_time = experiment_duration * gpu_utilization_ratio

            return gpu_time

        except Exception as e:
            print(f"  GPU monitoring error: {e}")
            # Fallback to basic estimation
            return experiment_duration * 0.6  # Conservative estimate

    def _cleanup_gpu_monitoring(self, gpu_monitor):
        """Cleanup GPU monitoring resources"""
        if not gpu_monitor:
            return

        try:
            import pynvml
            pynvml.nvmlShutdown()
        except:
            pass

    def _log_gpu_usage(self, experiment_name: str, duration: float, gpu_time: float):
        """Log GPU usage for this experiment"""
        try:
            with open(self.gpu_log_file, 'a', encoding='utf-8') as f:
                timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                f.write(
                    f"[{timestamp}] {experiment_name}: Duration={duration:.2f}s, GPU_Time={gpu_time:.2f}s, GPU_Util={gpu_time / duration * 100:.1f}%\n")

        except Exception as e:
            print(f"Failed to log GPU usage: {e}")