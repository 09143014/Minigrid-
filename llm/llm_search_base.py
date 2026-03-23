import os
import sys
import json
import time
import subprocess
import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import traceback
from collections import deque
import torch

from LLM_api import MultiLLMClient
from result_extractor import extract_results_from_directory

import sys
import io

MULTI_ARCH_DELIMITER = re.compile(
    r"## Architecture \d+|\*\*Architecture \d+\*\*|^Architecture \d+:",
    re.IGNORECASE | re.MULTILINE
)

class LLMArchitectureSearcher:

    def __init__(self):

        self.llm_client = MultiLLMClient()

        self.parse_error_count = 0

        # Initialize search state
        self.conversation_history = []
        self.experiment_results = []
        self.experiment_results_cn = []
        self.current_iteration = 0
        self.search_start_time = time.time()
        self.previous_architecture = None

        # GPU time tracking
        self.total_gpu_time = 0.0
        self.enhanced_monitoring = False
        self.gpu_available = self._check_gpu_availability()

        # Create experiment directory
        # self.exp_dir = Path(f"llm_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        self.exp_dir = self.results_root_dir / Path(f"llm_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        self.exp_dir.mkdir(exist_ok=True)

        # Initialize result storage
        self.results_file = self.exp_dir / "search_results.json"
        self.conversation_file = self.exp_dir / "conversation_log.txt"
        self.gpu_log_file = self.exp_dir / "gpu_usage_log.txt"

        print(f"LLM Architecture Search initialized")
        print(f"Experiment directory: {self.exp_dir}")
        print(f"GPU available: {self.gpu_available}")
        print(f"Configuration: {json.dumps(self.config, indent=2)}")

    def _check_gpu_availability(self) -> bool:
        try:
            gpu_available = torch.cuda.is_available()
            if gpu_available:
                print(f" GPU detected: {torch.cuda.get_device_name(0)}")
                print(f" GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            else:
                print("  No GPU detected - will track CPU execution time")

            try:
                import pynvml
                pynvml.nvmlInit()
                print(" NVIDIA-ML Python bindings available for detailed GPU monitoring")
                self.enhanced_monitoring = True
                return gpu_available
            except ImportError:
                print("  GPU monitoring not available (pynvml not installed)")
                self.enhanced_monitoring = False
                return gpu_available
            except Exception as e:
                print(f"  NVIDIA-ML initialization failed: {e}")
                self.enhanced_monitoring = False
                return gpu_available

        except ImportError:
            print("  PyTorch not available - GPU monitoring disabled")
            self.enhanced_monitoring = False
            return False

    # Default parameter values
    DEFAULTS = {
        'kernel_size': 2, 'conv_depth': 3, 'first_channel': 16, 'conv_ac': 'sigmoid',
        'pooling_layer': 1, 'pooling_type': 'max',
        'word_embedding_size': 32, 'text_embedding_size': 128, 'text_depth': 1, 'dropout': 0.0,
        'fusion_mode': 'cat', 'embedding_size': 128, 'fusion_ac': 'sigmoid', 'hidden_size': 64
    }

    # Supported activation function mapping
    ACTIVATION_MAP = {
        'relu': 'relu', 'RELU': 'relu', 'ReLU': 'relu',
        'sigmoid': 'sigmoid', 'Sigmoid': 'sigmoid', 'SIGMOID': 'sigmoid',
        'elu': 'elu', 'ELU': 'elu', 'Elu': 'elu',
        'tanh': 'tanh', 'Tanh': 'tanh', 'TANH': 'tanh', 'TanH': 'tanh', 'tanH': 'tanh',
    }

    TYPE_MAP = {
        'max': 'max', 'Max': 'max', 'MAX': 'max', 'maximize': 'max', 'Maximize': 'max',
        'avg': 'avg', 'Avg': 'avg', 'AVG': 'avg', 'average': 'avg', 'Average': 'avg',
    }

    MODE_MAP = {
        'cat': 'cat', 'Cat': 'cat', 'CAT': 'cat', 'concatenate': 'cat', 'Concatenate': 'cat',
        'add': 'add', 'Add': 'sigmoid', 'ADD': 'sigmoid', 'addition': 'add', 'Addition': 'sigmoid',
        'gate': 'gate', 'Gate': 'elu', 'GATE': 'elu', 'gate away': 'gate', 'Gate away': 'elu', 'gate-away': 'gate', 'Gate-away': 'elu',
        'bilinear': 'bilinear', 'Bilinear': 'bilinear', 'BILINEAR': 'bilinear', 'bi linear': 'bilinear', 'Bi linear': 'bilinear', 'bi-linear': 'bilinear', 'Bi-linear': 'bilinear',
    }

    def _check_and_correct_parameters(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Check and correct parameters"""
        param_ranges = {
            'kernel_size': [1, 2],
            'conv_depth': [2, 3, 4, 5],
            'first_channel': [8, 16, 32, 64],
            'conv_ac': ["sigmoid", "tanh", "relu", "elu"],
            'pooling_layer': [1, 2, 3, 4, 5],
            'pooling_type': ["max", "avg"],
            'word_embedding_size': [16, 32, 64, 128],
            'text_embedding_size': [64, 128, 256, 512],
            'text_depth': [1, 2, 3, 4],
            'dropout': [0.0, 0.1, 0.2, 0.3],
            'fusion_mode': ["cat", "add", "gate", "bilinear"],
            'embedding_size': [128, 256, 512, 1024],
            'fusion_ac': ["sigmoid", "tanh", "relu", "elu"],
            'hidden_size': [32, 64, 128, 256],
        }

        corrected_params = params.copy()
        has_correction = False

        for param, value in params.items():
            if param not in param_ranges:
                continue

            allowed_values = param_ranges[param]
            if value in allowed_values:
                continue

            value_diffs = [(abs(v - value), v) for v in allowed_values]
            value_diffs.sort(key=lambda x: (x[0], x[1]))
            corrected_value = value_diffs[0][1]

            self.parse_error_count += 1

            if 'depth' in param:
                print(f" Confusing parse result: {param}={value}(reasonable range{allowed_values})")
                print(f"   Already fixed to the nearest value{corrected_value}")
            else:
                print(f" Number {param}={value} is out of range{allowed_values}, already fixed to the nearest value{corrected_value}")

            corrected_params[param] = corrected_value
            has_correction = True

        return corrected_params

    def _parse_architecture(self, llm_response: str) -> Optional[Dict[str, Any]]:
        """Architecture parameter parsing with error handling"""
        try:
            print(f" Starting architecture parsing...")
            print(f" LLM Response length: {len(llm_response)} characters")

            architecture = self._enhanced_auto_parse(llm_response)

            if architecture and self._is_architecture_complete(architecture):
                print(" Architecture parsing successful! Parameters found:")
                for key, value in sorted(architecture.items()):
                    print(f"   {key}: {value}")

                architecture = self._check_and_correct_parameters(architecture)
                self._validate_architecture_params(architecture)
                print(" Architecture parameters validated, continuing automatically...")
                return architecture
            else:
                print(" Automatic parsing incomplete or failed")
                if architecture:
                    print(" Partially parsed parameters:")
                    for key, value in sorted(architecture.items()):
                        print(f"   {key}: {value}")

        except Exception as e:
            print(f" Parsing error: {str(e)}")
            traceback.print_exc()

        return self._offer_manual_options()

    def _enhanced_auto_parse(self, llm_response: str) -> Dict[str, Any]:
        """Automatic parsing with priority-based result merging"""
        architecture = {}
        arch_text = self._extract_architecture_section(llm_response) or llm_response

        parsing_methods = [
            ("Code block format", self._parse_code_block_format),
            ("Bold format", self._parse_bold_format),
            ("Heading format", self._parse_heading_format),
            ("Star format", self._parse_star_format),
            ("Key-value format", self._parse_key_value_format),
            ("Simple format", self._parse_simple_format),
        ]

        parsed_params = set()
        for method_name, method in parsing_methods:
            try:
                result = method(arch_text)
                if result:
                    new_params = {k: v for k, v in result.items() if k not in parsed_params}
                    if new_params:
                        print(f" {method_name} found {len(new_params)} new parameters")
                        architecture.update(new_params)
                        parsed_params.update(new_params.keys())
            except Exception as e:
                print(f" {method_name} failed: {str(e)}")
                continue

        if len(architecture) < 6:
            print(" Trying full response parsing...")
            for method_name, method in parsing_methods:
                try:
                    result = method(llm_response)
                    if result:
                        new_params = {k: v for k, v in result.items() if k not in parsed_params}
                        if new_params:
                            architecture.update(new_params)
                            parsed_params.update(new_params.keys())
                except Exception as e:
                    continue

        if architecture:
            architecture = self._fill_missing_parameters(architecture)

        return architecture

    def _extract_architecture_section(self, text: str) -> Optional[str]:
        """Extract the architecture section from LLM response"""
        # Multiple patterns to match architecture sections
        patterns = [
            r'##\s*New Architecture\s*\n(.*?)(?=\n##\s*Rationale\s*\n|\Z)',

            r'(\*\*Image Encoder\b.*?\*\*Fusion Encoder\b.*?)(?=\n##|\n\n[A-Z]|\Z)'

            r'(\*\*Image Encoder\b.*?\*\*Fusion Encoder\b.*?\*\*)',

            r'##\s*New Architecture\s*\n(.*?)(?=\n##|\Z)',

            r'##\s*New Architecture\s*\n(.*?)(?=\n##|\n\n[A-Z]|\Z)',

            r'New Architecture[:\n](.*?)(?=\n\n[A-Z]|\nRationale|\Z)',

            r'##\s*Architecture\s*\n(.*?)(?=\n##|\Z)',

            r'Architecture[:\n](.*?)(?=\n\n[A-Z]|\nRationale|\Z)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip()

        return None

    def _normalize_parameter_name(self, encoder_type: str, param_key: str) -> str:
        """Normalize parameter names to consistent format"""
        # Normalize encoder type
        encoder_map = {
            'image': 'image',
            'text': 'text',
            'fusion': 'fusion'
        }

        normalized_encoder = encoder_map.get(encoder_type.lower(), encoder_type.lower())
        normalized_param = param_key.lower()

        return f"{normalized_param}"

    def _parse_bold_format(self, text: str) -> Dict[str, Any]:
        """Parse bold markdown format: **Image Encoder:** with bullet points (- Key: Value)"""
        architecture = {}

        pattern = r'\*\*(Image|Text|Fusion)\s+Encoder\*\*:\s*([\s\S]+?)(?=\s*\*\*|$)'

        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            encoder_type = match.group(1).lower()
            params_text = match.group(2).strip()

            print(f" Bold format - {encoder_type} encoder params: '{params_text}'")

            param_matches = re.findall(
                r'[-*]\s*(\w+)\s*[:=]\s*([^,\n]+)|(\w+)\s*=\s*([^,\s]+)',
                params_text
            )

            for match in param_matches:
                if match[0] and match[1]:
                    param_key, param_value = match[0], match[1]
                elif match[2] and match[3]:
                    param_key, param_value = match[2], match[3]
                else:
                    continue

                param_name = self._normalize_parameter_name(encoder_type, param_key)

                print(f"   Found: {param_name} = {param_value}")

                if param_key.lower() == 'ac':
                    normalized = param_value.lower()
                    architecture[param_name] = self._normalize_activation(normalized)
                if param_key.lower() == 'type':
                    normalized = param_value.lower()
                    architecture[param_name] = self._normalize_type(normalized)
                if param_key.lower() == 'mode':
                    normalized = param_value.lower()
                    architecture[param_name] = self._normalize_mode(normalized)
                else:
                    if param_name == 'dropout':
                        try:
                            architecture[param_name] = float(param_value)
                        except ValueError:
                            print(f"    Could not convert '{param_value}' to float for {param_name}")
                            continue
                    else:
                        try:
                            architecture[param_name] = int(param_value)
                        except ValueError:
                            print(f"    Could not convert '{param_value}' to int for {param_name}")
                            continue

        return architecture

    def _parse_heading_format(self, text: str) -> Dict[str, Any]:
        """Parse heading format: Image Encoder: kernel_size=2, first_channel=8"""
        architecture = {}

        # Pattern for encoder definitions
        pattern = r'(?:^|\n)\s*(Image|Text|Fusion)\s+Encoder\s*:\s*([^\n]+)'

        matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
        for match in matches:
            encoder_type = match.group(1).lower()
            params_text = match.group(2).strip()

            print(f" Heading format - {encoder_type} encoder params: '{params_text}'")

            # Extract parameters - more flexible pattern to handle comma-separated values
            param_matches = re.findall(r'(\w+)\s*=\s*([^,\s]+)', params_text)

            for param_key, param_value in param_matches:
                param_name = self._normalize_parameter_name(encoder_type, param_key)

                print(f"   Found: {param_name} = {param_value}")

                if param_key.lower() == 'ac':
                    architecture[param_name] = self._normalize_activation(param_value.lower())
                if param_key.lower() == 'type':
                    architecture[param_name] = self._normalize_type(param_value.lower())
                if param_key.lower() == 'mode':
                    architecture[param_name] = self._normalize_mode(param_value.lower())
                else:
                    if param_name == 'dropout':
                        try:
                            architecture[param_name] = float(param_value)
                        except ValueError:
                            print(f"    Could not convert '{param_value}' to float for {param_name}")
                            continue
                    else:
                        try:
                            architecture[param_name] = int(param_value)
                        except ValueError:
                            print(f"    Could not convert '{param_value}' to int for {param_name}")
                            continue

        return architecture

    def _parse_star_format(self, text: str) -> Dict[str, Any]:
        """Parse star format: * Image Encoder: kernel_size=2"""
        architecture = {}

        pattern = r'^\s*\*+\s*(Image|Text|Fusion)\s+Encoder\s*:?\s*([^\n]+)'

        matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
        for match in matches:
            encoder_type = match.group(1).lower()
            params_text = match.group(2).strip()

            param_matches = re.findall(r'(\w+)\s*=\s*([^,\s]+)', params_text)

            for param_key, param_value in param_matches:
                param_name = self._normalize_parameter_name(encoder_type, param_key)

                if param_key.lower() == 'ac':
                    architecture[param_name] = self._normalize_activation(param_value.lower())
                elif param_key.lower() == 'type':
                    architecture[param_name] = self._normalize_type(param_value.lower())
                elif param_key.lower() == 'mode':
                    architecture[param_name] = self._normalize_mode(param_value.lower())
                else:
                    if param_name == 'dropout':
                        try:
                            architecture[param_name] = float(param_value)
                        except ValueError:
                            continue
                    else:
                        try:
                            architecture[param_name] = int(param_value)
                        except ValueError:
                            continue

        return architecture

    def _parse_key_value_format(self, text: str) -> Dict[str, Any]:
        """Parse various key-value formats"""
        architecture = {}

        # Try different encoder identification patterns
        patterns = [
            r'(Image|Text|Fusion)\s+Encoder[:\s]*([^\n]+)',
            r'(Image|Text|Fusion)[:\s]*([^\n]+)',
        ]

        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                encoder_type = match.group(1).lower()
                params_text = match.group(2).strip()

                # Extract parameters with flexible separators
                param_matches = re.findall(r'(\w+)\s*[=:]\s*([^,\s]+)', params_text)

                for param_key, param_value in param_matches:
                    param_name = self._normalize_parameter_name(encoder_type, param_key)

                    if param_key.lower() == 'ac':
                        architecture[param_name] = self._normalize_activation(param_value.lower())
                    if param_key.lower() == 'type':
                        architecture[param_name] = self._normalize_type(param_value.lower())
                    if param_key.lower() == 'mode':
                        architecture[param_name] = self._normalize_mode(param_value.lower())
                    else:
                        if param_name == 'dropout':
                            try:
                                architecture[param_name] = float(param_value)
                            except ValueError:
                                continue
                        else:
                            try:
                                architecture[param_name] = int(param_value)
                            except ValueError:
                                continue

        return architecture

    def _parse_code_block_format(self, text: str) -> Dict[str, Any]:
        """Parse code block format"""
        architecture = {}

        # Extract code blocks
        code_blocks = re.findall(r'```[\s\S]*?```', text) + re.findall(r'`[^`]+`', text)

        for block in code_blocks:
            # Look for encoder configurations in code
            encoder_matches = re.finditer(
                r'(Image|Text|Fusion)\s*Encoder.*?(?=\n|$)',
                block, re.IGNORECASE
            )

            for match in encoder_matches:
                encoder_line = match.group(0)
                encoder_type = match.group(1).lower()

                # Extract parameters from the line
                param_matches = re.findall(r'(\w+)\s*=\s*(\w+)', encoder_line)

                for param_key, param_value in param_matches:
                    param_name = f"{param_key.lower()}"

                    if param_key.lower() == 'ac':
                        architecture[param_name] = self._normalize_activation(param_value.lower())
                    elif param_key.lower() == 'type':
                        architecture[param_name] = self._normalize_type(param_value.lower())
                    elif param_key.lower() == 'mode':
                        architecture[param_name] = self._normalize_mode(param_value.lower())
                    else:
                        if param_name == 'dropout':
                            try:
                                architecture[param_name] = float(param_value)
                            except ValueError:
                                continue
                        else:
                            try:
                                architecture[param_name] = int(param_value)
                            except ValueError:
                                continue

        return architecture

    def _parse_simple_format(self, text: str) -> Dict[str, Any]:
        """Simple pattern matching with parameter-encoder association"""
        architecture = {}

        param_patterns = {
            'kernel_size': [
                r'Image\s+Encoder\s*[:\n]\s*kernel_size\s*=\s*(\d+)',
                r'kernel_size\s*=\s*(\d+)\s*(?:in|for)\s*Image\s+Encoder',
            ],
            'conv_depth': [
                r'Image\s+Encoder\s*[:\n]\s*conv_depth\s*=\s*(\d+)',
                r'conv_depth\s*=\s*(\d+)\s*(?:in|for)\s*Image\s+Encoder',
            ],
            'first_channel': [
                r'Image\s+Encoder\s*[:\n]\s*first_channel\s*=\s*(\d+)',
                r'first_channel\s*=\s*(\d+)\s*(?:in|for)\s*Image\s+Encoder',
            ],
            'pooling_layer': [
                r'Image\s+Encoder\s*[:\n]\s*pooling_layer\s*=\s*(\d+)',
                r'pooling_layer\s*=\s*(\d+)\s*(?:in|for)\s*Image\s+Encoder',
            ],
            'pooling_type': [
                r'Image\s+Encoder\s*[:\n]\s*pooling_type\s*=\s*(\d+)',
                r'pooling_type\s*=\s*(\d+)\s*(?:in|for)\s*Image\s+Encoder',
                r'pooling_type\s*[=:]\s*(\w+)',
            ],
            'conv_ac': [
                r'Image\s+Encoder\s*[:\n]\s*conv_ac\s*=\s*(\d+)',
                r'conv_ac\s*=\s*(\d+)\s*(?:in|for)\s*Image\s+Encoder',
                r'conv_ac\s*[=:]\s*(\w+)',
            ],
            'word_embedding_size': [
                r'Text\s+Encoder\s*[:\n]\s*word_embedding_size\s*=\s*(\d+)',
                r'word_embedding_size\s*=\s*(\d+)\s*(?:in|for)\s*Text\s+Encoder',
            ],
            'text_embedding_size': [
                r'Text\s+Encoder\s*[:\n]\s*text_embedding_size\s*=\s*(\d+)',
                r'text_embedding_size\s*=\s*(\d+)\s*(?:in|for)\s*Text\s+Encoder',
            ],
            'text_depth': [
                r'Text\s+Encoder\s*[:\n]\s*text_depth\s*=\s*(\d+)',
                r'text_depth\s*=\s*(\d+)\s*(?:in|for)\s*Text\s+Encoder',
            ],
            'dropout': [
                r'dropout\s*=\s*(\d+\.\d+)',
                r'dropout\s*=\s*(\.\d+)',
                r'dropout\s*=\s*(\d+\.)',
                r'Text\s+Encoder\s*[:\n]\s*dropout\s*=\s*(\d+\.\d+)',
                r'Text\s+Encoder\s*[:\n]\s*dropout\s*=\s*(\.\d+)',
                r'dropout\s*=\s*(\d+\.\d+)\s*(?:in|for)\s*Text\s+Encoder',
                r'dropout\s*=\s*(\.\d+)\s*(?:in|for)\s*Text\s+Encoder',
                r'dropout\s*:\s*(\d+\.\d+)',
                r'dropout\s*:\s*(\.\d+)',
                r'dropout\s*=\s*(\d+)',
                r'Text\s+Encoder\s*[:\n]\s*dropout\s*=\s*(\d+)',
                r'dropout\s*=\s*(\d+)\s*(?:in|for)\s*Text\s+Encoder',
                r'dropout\s*:\s*(\d+)'
            ],
            'fusion_mode': [
                r'Fusion\s+Encoder\s*[:\n]\s*fusion_mode\s*=\s*(\d+)',
                r'fusion_mode\s*=\s*(\d+)\s*(?:in|for)\s*Fusion\s+Encoder',
                r'fusion_mode\s*[=:]\s*(\w+)',
            ],
            'embedding_size': [
                r'Fusion\s+Encoder\s*[:\n]\s*embedding_size\s*=\s*(\d+)',
                r'embedding_size\s*=\s*(\d+)\s*(?:in|for)\s*Fusion\s+Encoder',
            ],
            'hidden_size': [
                r'Fusion\s+Encoder\s*[:\n]\s*hidden_size\s*=\s*(\d+)',
                r'hidden_size\s*=\s*(\d+)\s*(?:in|for)\s*Fusion\s+Encoder',
            ],
            'fusion_ac': [
                r'Fusion\s+Encoder\s*[:\n]\s*fusion_ac\s*=\s*(\d+)',
                r'fusion_ac\s*=\s*(\d+)\s*(?:in|for)\s*Fusion\s+Encoder',
                r'fusion_ac\s*[=:]\s*(\w+)',
            ],
        }

        for param_name, patterns in param_patterns.items():
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
                if match:
                    value = match.group(1)
                    if param_name.endswith('_ac'):
                        architecture[param_name] = self._normalize_activation(value.lower())
                    elif param_name.endswith('_type'):
                        architecture[param_name] = self._normalize_type(value.lower())
                    elif param_name.endswith('_mode'):
                        architecture[param_name] = self._normalize_mode(value.lower())
                    else:
                        if param_name == 'dropout':
                            try:
                                architecture[param_name] = float(value)
                            except ValueError:
                                continue
                        else:
                            try:
                                architecture[param_name] = int(value)
                            except ValueError:
                                continue
                    break
        return architecture

    def _parse_multiple_architectures(self, llm_response: str, candidate_count: int) -> List[Dict[str, Any]]:
        """Parse multiple architectures from LLM response"""
        architectures = []

        pattern = r"## Architecture (\d+)[\s\S]*?(?=## Architecture |\Z)"
        matches = re.finditer(pattern, llm_response, re.IGNORECASE)

        for match in matches:
            arch_text = match.group(0)
            architecture = self._enhanced_auto_parse(arch_text)
            if architecture:
                architectures.append(architecture)

        if len(architectures) != candidate_count:
            print(f" Expected {candidate_count} architectures, found {len(architectures)}")
            if len(architectures) > candidate_count:
                architectures = architectures[:candidate_count]
            elif len(architectures) < candidate_count:
                while len(architectures) < candidate_count:
                    architectures.append(self.DEFAULTS.copy())

        return architectures

    def _normalize_activation(self, activation: str) -> str:
        """Normalize activation function names"""
        activation = activation.lower().strip()

        # Direct mapping
        if activation in self.ACTIVATION_MAP:
            return self.ACTIVATION_MAP[activation]

        # Partial matching
        for key, value in self.ACTIVATION_MAP.items():
            if key.lower() in activation or activation in key.lower():
                return value

        # Default fallback
        return 'sigmoid'

    def _normalize_type(self, type: str) -> str:
        """Normalize pooling type names"""
        type = type.lower().strip()

        # Direct mapping
        if type in self.TYPE_MAP:
            return self.TYPE_MAP[type]

        # Partial matching
        for key, value in self.TYPE_MAP.items():
            if key.lower() in type or type in key.lower():
                return value

        # Default fallback
        return 'max'

    def _normalize_mode(self, mode: str) -> str:
        """Normalize fusion mode names"""
        mode = mode.lower().strip()

        # Direct mapping
        if mode in self.MODE_MAP:
            return self.MODE_MAP[mode]

        # Partial matching
        for key, value in self.MODE_MAP.items():
            if key.lower() in mode or mode in key.lower():
                return value

        # Default fallback
        return 'cat'

    def _fill_missing_parameters(self, architecture: Dict[str, Any]) -> Dict[str, Any]:
        """Fill missing parameters with defaults"""
        required_params = set(self.DEFAULTS.keys())
        found_params = set(architecture.keys())
        truly_missing = required_params - found_params

        if truly_missing:
            print(f" WARNING: Truly missing parameters detected: {', '.join(truly_missing)}")
            print(" Debug - Current architecture keys:")
            for key in sorted(architecture.keys()):
                print(f"   {key}: {architecture[key]}")

            print(" Debug - Expected parameters:")
            for key in sorted(required_params):
                print(f"   {key}: {' found' if key in found_params else ' missing'}")

            # Only fill truly missing parameters
            for param_name in truly_missing:
                architecture[param_name] = self.DEFAULTS[param_name]
                print(f"   Filled missing: {param_name} = {architecture[param_name]}")

            self._cleanup_duplicate_parameters(architecture)
        else:
            print(" All required parameters found - no defaults needed")

        return architecture

    def _cleanup_duplicate_parameters(self, architecture: Dict[str, Any]):
        """Remove duplicate parameters"""
        duplicates_to_remove = []

        # for key in list(architecture.keys()):
        #     if key.startswith('sequence_'):
        #         seq_key = key.replace('sequence_', 'seq_')
        #         if seq_key in architecture:
        #             print(f" Found duplicate: {key} and {seq_key}")
        #             print(f"   {key}: {architecture[key]}")
        #             print(f"   {seq_key}: {architecture[seq_key]}")
        #
        #             duplicates_to_remove.append(key)
        #             print(f"   Keeping: {seq_key} = {architecture[seq_key]}")

        for key in duplicates_to_remove:
            del architecture[key]
            print(f"   Removed duplicate: {key}")

        if duplicates_to_remove:
            print(" Cleaned up duplicate parameters")

    def _is_architecture_complete(self, architecture: Dict[str, Any]) -> bool:
        """Check if architecture has all required parameters"""
        required_params = set(self.DEFAULTS.keys())
        found_params = set(architecture.keys())
        missing_params = required_params - found_params

        if missing_params:
            print(f"  Missing parameters: {', '.join(missing_params)}")
            return False

        return True

    def _validate_architecture_params(self, params: Dict[str, Any]):
        """Validate parameter ranges and completeness"""
        # Check all required parameters exist
        required_params = list(self.DEFAULTS.keys())
        missing_params = [p for p in required_params if p not in params]

        if missing_params:
            raise ValueError(f"Missing required parameters: {', '.join(missing_params)}")

        # Validate parameter values
        for key, value in params.items():
            # if key.endswith(('dimension', 'heads', 'ratio', 'depth')):
            #     if not isinstance(value, int) or value < 1:
            #         raise ValueError(f"Invalid parameter value: {key}={value}, should be positive integer")
            if key.endswith('ac'):
                if value not in self.ACTIVATION_MAP.values():
                    raise ValueError(f"Invalid activation function: {key}={value}")
            elif key.endswith('type'):
                if value not in self.TYPE_MAP.values():
                    raise ValueError(f"Invalid pooling type: {key}={value}")
            elif key.endswith('mode'):
                if value not in self.MODE_MAP.values():
                    raise ValueError(f"Invalid fusion mode: {key}={value}")

        print(" Architecture parameters validated")

    def _offer_manual_options(self) -> Optional[Dict[str, Any]]:
        """Offer manual input options only when automatic parsing fails"""
        print("\n" + "=" * 60)
        print(" Automatic architecture parsing failed completely")
        print("Choose an option:")
        print("1. Use default configuration and continue")
        print("2. Manual parameter input")
        print("3. Exit")
        print("=" * 60)

        try:
            choice = input("Enter option (1-3): ").strip()

            if choice == "1":
                print(" Using default configuration")
                return self.DEFAULTS.copy()
            elif choice == "2":
                return self._manual_input_parameters()
            else:
                print(" Exiting...")
                return None

        except KeyboardInterrupt:
            print("\n Interrupted by user")
            return None
        except Exception as e:
            print(f" Input error: {str(e)}")
            print("Using default configuration as fallback")
            return self.DEFAULTS.copy()

    def _manual_input_parameters(self) -> Dict[str, Any]:
        """Interactive manual parameter input"""
        print("\n" + "=" * 50)
        print("Manual Architecture Parameter Input")
        print("=" * 50)

        params = {}
        encoder_configs = [
            ("Image Encoder", "image"),
            ("Text Encoder", "text"),
            ("Fusion Encoder", "fusion")
        ]

        params[f"kernel_size"] = self._input_int(
            f"kernel size",
            self.DEFAULTS[f"kernel_size"]
        )
        params[f"conv_depth"] = self._input_int(
            f"conv depth",
            self.DEFAULTS[f"conv_depth"]
        )
        params[f"first_channel"] = self._input_int(
            f"first channel",
            self.DEFAULTS[f"first_channel"]
        )
        params[f"pooling_layer"] = self._input_int(
            f"pooling layer",
            self.DEFAULTS[f"pooling_layer"]
        )

        params[f"pooling_type"] = self._input_type(
            f"pooling type",
            self.DEFAULTS[f"pooling_type"]
        )
        params[f"conv_ac"] = self._input_activation(
            f"conv ac",
            self.DEFAULTS[f"conv_ac"]
        )
        params[f"word_embedding_size"] = self._input_int(
            f"word embedding size",
            self.DEFAULTS[f"word_embedding_size"]
        )
        params[f"text_embedding_size"] = self._input_int(
            f"text embedding size",
            self.DEFAULTS[f"text_embedding_size"]
        )
        params[f"text_depth"] = self._input_int(
            f"text depth",
            self.DEFAULTS[f"text_depth"]
        )
        params[f"dropout"] = self._input_float(
            f"dropout",
            self.DEFAULTS[f"dropout"]
        )
        params[f"fusion_mode"] = self._input_mode(
            f"fusion mode",
            self.DEFAULTS[f"fusion_mode"]
        )
        params[f"embedding_size"] = self._input_int(
            f"embedding size",
            self.DEFAULTS[f"embedding_size"]
        )
        params[f"fusion_ac"] = self._input_activation(
            f"fusion ac",
            self.DEFAULTS[f"fusion_ac"]
        )
        params[f"hidden_size"] = self._input_int(
            f"hidden size",
            self.DEFAULTS[f"hidden_size"]
        )

        # Validate parameters
        self._validate_architecture_params(params)
        return params

    def _input_int(self, prompt: str, default: int) -> int:
        """Helper for integer input with validation"""
        while True:
            try:
                value = input(f"{prompt} [default: {default}]: ").strip()
                if not value:
                    return default
                result = int(value)
                if result < 1:
                    print("Please enter a positive integer")
                    continue
                return result
            except ValueError:
                print("Please enter a valid integer")
            except KeyboardInterrupt:
                print(f"\nUsing default value: {default}")
                return default

    def _input_float(self, prompt: str, default: float) -> float:
        """Helper for integer input with validation"""
        while True:
            try:
                print("TRY!")
                value = input(f"{prompt} [default: {default}]: ").strip()
                if not value:
                    return default
                print(f"VALUE: {value}")
                result = float(value)
                print(f"RESULT: {result}")
                if result > 1:
                    print("Should < 1")
                    continue
                return result
            except ValueError:
                print("Please enter a valid float")
            except KeyboardInterrupt:
                print(f"\nUsing default value: {default}")
                return default

    def _input_type(self, prompt: str, default: str) -> str:
        """Helper for pooling type input"""
        valid_types = list(set(self.TYPE_MAP.values()))
        print(f"Valid activations: {', '.join(valid_types)}")

        while True:
            try:
                value = input(f"{prompt} [default: {default}]: ").strip().lower()
                if not value:
                    return default

                normalized = self._normalize_type(value)
                if normalized in valid_types:
                    return normalized
                else:
                    print(f"Invalid type. Choose from: {', '.join(valid_types)}")

            except KeyboardInterrupt:
                print(f"\nUsing default value: {default}")
                return default

    def _input_mode(self, prompt: str, default: str) -> str:
        """Helper for fusion mode input"""
        valid_modes = list(set(self.MODE_MAP.values()))
        print(f"Valid activations: {', '.join(valid_modes)}")

        while True:
            try:
                value = input(f"{prompt} [default: {default}]: ").strip().lower()
                if not value:
                    return default

                normalized = self._normalize_mode(value)
                if normalized in valid_modes:
                    return normalized
                else:
                    print(f"Invalid mode. Choose from: {', '.join(valid_modes)}")

            except KeyboardInterrupt:
                print(f"\nUsing default value: {default}")
                return default

    def _input_activation(self, prompt: str, default: str) -> str:
        """Helper for activation function input"""
        valid_activations = list(set(self.ACTIVATION_MAP.values()))
        print(f"Valid activations: {', '.join(valid_activations)}")

        while True:
            try:
                value = input(f"{prompt} [default: {default}]: ").strip().lower()
                if not value:
                    return default

                normalized = self._normalize_activation(value)
                if normalized in valid_activations:
                    return normalized
                else:
                    print(f"Invalid activation. Choose from: {', '.join(valid_activations)}")

            except KeyboardInterrupt:
                print(f"\nUsing default value: {default}")
                return default

    def _log_conversation(self, role: str, content: str):
        """Log conversation to file"""
        try:
            if content is None:
                content = "None response received"
            elif not isinstance(content, str):
                content = str(content)

            with open(self.conversation_file, 'a', encoding='utf-8') as f:
                f.write(f"\n{'=' * 50}\n")
                f.write(f"{role.upper()} [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
                f.write(f"{'=' * 50}\n")
                f.write(content)
                f.write(f"\n{'=' * 50}\n")
        except Exception as e:
            print(f"Failed to log conversation: {str(e)}")

    def _log_error(self, error_type: str, details: str):
        """Log error information"""
        error_log = self.exp_dir / "error_log.txt"
        with open(error_log, 'a') as f:
            f.write(f"\n[{datetime.now().isoformat()}] {error_type}\n")
            f.write(f"{details}\n")
            f.write("-" * 50 + "\n")

    def _handle_error_recovery(self) -> bool:
        """Handle error recovery """
        try:
            response = input(f"Error in iteration {self.current_iteration}. Continue? (y/n): ")
            return response.lower().startswith('y')
        except:
            return False

    def _save_checkpoint(self):
        """Save current state for recovery"""
        checkpoint = {
            "current_iteration": self.current_iteration,
            "conversation_history": self.conversation_history,
            "experiment_results": self.experiment_results,
            "config": self.config,
            "previous_architecture": self.previous_architecture,
            "total_gpu_time": self.total_gpu_time,
            "search_start_time": self.search_start_time,
            "gpu_available": self.gpu_available
        }

        checkpoint_file = self.exp_dir / "checkpoint.json"
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint, f, indent=2)

        print(f"Checkpoint saved to: {checkpoint_file}")


def load_checkpoint(rd, checkpoint_file: str) -> Optional['LLMArchitectureSearcher']:
    """Load searcher from checkpoint file"""
    try:
        with open(checkpoint_file, 'r') as f:
            checkpoint = json.load(f)

        searcher = LLMArchitectureSearcher(rd, checkpoint['config'])
        searcher.current_iteration = checkpoint['current_iteration']
        searcher.conversation_history = checkpoint['conversation_history']
        searcher.experiment_results = checkpoint['experiment_results']
        searcher.previous_architecture = checkpoint.get('previous_architecture')
        searcher.total_gpu_time = checkpoint.get('total_gpu_time', 0.0)

        print(f"Checkpoint loaded successfully. Resuming from iteration {searcher.current_iteration}")
        return searcher

    except Exception as e:
        print(f"Failed to load checkpoint: {str(e)}")
        return None


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='LLM-based Architecture Search')

    # Resume functionality
    parser.add_argument('--resume', type=str, help='Resume from checkpoint file')

    # Pipeline control
    parser.add_argument('--ie', '--init_evaluation', action='store_true', help='Run initial evaluation')
    parser.add_argument('--la', '--llm_agent', type=str, default='claude',
                        choices=['claude', 'deepseek', 'gemini', 'gpt'], help='LLM agent to use')

    parser.add_argument('--sp', '--search_space', type=str,
                        help='Search space constraints (not implemented yet)')
    parser.add_argument('--kr', '--knowledge_repository', action='store_true',
                        help='Use knowledge repository (not implemented yet)')
    parser.add_argument('--er', '--evolution_round', type=int, default=3,
                        help='Number of evolution rounds (requires --kr)')
    parser.add_argument('--ir', '--inspiration_round', type=int, default=2,
                        help='Number of inspiration rounds (requires --kr)')
    parser.add_argument('--cn', '--candidate_number', type=int, default=1,
                        help='Number of candidates per iteration (not implemented yet)')
    parser.add_argument('--smee', '--single_module_enhanced_evaluation', action='store_true',
                        help='Run Single Module Enhanced Evaluation')

    parser.add_argument('--ri', '--reward_information', action='store_true',
                        help='Include reward information in prompts')
    parser.add_argument('--fi', '--feature_information', action='store_true',
                        help='Include feature information in prompts')
    parser.add_argument('--tv', '--temperature_value', type=float, default=0.0,
                        help='LLM temperature value')
    parser.add_argument('--in', '--iteration_number', type=int, default=10,
                        help='Number of search iterations')

    # Main parameters
    parser.add_argument('--frames', type=int, default=10 ** 7, help='number of frames of training')
    parser.add_argument('--episodes', type=int, default=100, help='number of episodes of evaluation')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')

    parser.add_argument("--algo", default="ppo", help="algorithm to use: a2c | ppo (default: ppo)")
    parser.add_argument("--log-interval", type=int, default=1, help="number of updates between two logs (default: 1)")
    parser.add_argument("--save-interval", type=int, default=10,
                        help="number of updates between two saves (default: 10)")
    parser.add_argument("--epochs", type=int, default=4, help="number of epochs for PPO (default: 4)")
    parser.add_argument("--batch-size", type=int, default=256, help="batch size for PPO (default: 256)")
    parser.add_argument("--frames-per-proc", type=int, default=None, help="number of frames per process before update")
    parser.add_argument("--discount", type=float, default=0.99, help="discount factor (default: 0.99)")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate (default: 0.001)")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
                        help="lambda coefficient in GAE formula (default: 0.95)")
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="entropy term coefficient (default: 0.01)")
    parser.add_argument("--value-loss-coef", type=float, default=0.5, help="value loss term coefficient (default: 0.5)")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="maximum norm of gradient (default: 0.5)")
    parser.add_argument("--optim-eps", type=float, default=1e-8,
                        help="Adam and RMSprop optimizer epsilon (default: 1e-8)")
    parser.add_argument("--optim-alpha", type=float, default=0.99, help="RMSprop optimizer alpha (default: 0.99)")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="clipping epsilon for PPO (default: 0.2)")
    parser.add_argument("--recurrence", type=int, default=1, help="number of time-steps gradient is backpropagated")
    parser.add_argument("--argmax", action="store_true", default=False,
                        help="action with highest probability is selected")
    parser.add_argument("--worst-episodes-to-show", type=int, default=10, help="how many worst episodes to show")

    # Basic parameters
    parser.add_argument("--env", required=True, help="name of the environment (REQUIRED)")
    parser.add_argument("--model", required=True, help="Name of the model (REQUIRED)")

    parser.add_argument("--procs", type=int, default=16, help="number of processes (default: 16)")
    parser.add_argument("--memory", action="store_true", default=False, help="add a LSTM to the model")
    parser.add_argument("--text", action="store_true", default=False, help="add a GRU to the model")

    # Timeout parameter
    parser.add_argument('--timeout', type=int, default=3600, help='Experiment timeout in seconds')

    return parser.parse_args()


def validate_arguments(args):
    """Validate argument combinations"""

    # Knowledge repository validation
    if args.kr and (args.er + args.ir) > getattr(args, 'in'):
        print(" Error: Evolution rounds + Inspiration rounds cannot exceed total iterations")
        print(f"   er ({args.er}) + ir ({args.ir}) = {args.er + args.ir} > in ({getattr(args, 'in')})")
        return False

    if args.kr and (args.er <= 0 or args.ir <= 0):
        print(" Error: Knowledge repository requires both --er and --ir to be > 0")
        return False

    # Candidate number validation
    if args.cn <= 0:
        print(" Error: Candidate number must be > 0")
        return False

    # Temperature validation
    if not (0.0 <= args.tv <= 1.0):
        print(" Error: Temperature must be between 0.0 and 1.0")
        return False

    # Iteration validation
    if getattr(args, 'in') <= 0:
        print(" Error: Iteration number must be > 0")
        return False

    return True


# Test the parsing with the example response
def test_parser(rd):
#     """Test the enhanced parser with the example LLM response"""
#
#     # Create a test instance
#     config = {"test": True}
#     searcher = LLMArchitectureSearcher(rd, config)
#
#     # Test response
#     test_response = """Based on the traffic control optimization objective of maximizing average speed, I'll analyze the architectural components and their impact on traffic flow efficiency to recommend an improved architecture.
#
# ## New Architecture
# **Time Encoder:** dimension=16, heads=4, ratio=2, depth=2
# **Traffic Encoder:** dimension=32, activation=GELU, ratio=2, depth=2
# **Sequence Encoder:** dimension=8, heads=2, ratio=1, depth=1
# **Fusion Encoder:** dimension=64, activation=SiLU, ratio=2, depth=2
#
# ## Rationale
# This architecture is designed to maximize average speed through several key improvements:
# 1. **Enhanced Temporal Pattern Recognition**: The Time Encoder dimension is increased to 16 with 4 heads, providing better capacity to capture complex temporal traffic patterns.
# 2. **Improved Traffic State Representation**: The Traffic Encoder is significantly enhanced with dimension=32, GELU activation, ratio=2, and depth=2.
# 3. **Superior Sequence Processing**: The Sequence Encoder uses dimension=8, 2 heads, ratio=1, and depth=1.
# 4. **Powerful Feature Integration**: The Fusion Encoder employs dimension=64, SiLU activation, ratio=2, and depth=2.
# """
#
#     print(" Testing enhanced parser...")
#     print("=" * 60)
#
#     # Test the parsing
#     result = searcher._parse_architecture(test_response)
#
#     if result:
#         print("\n Parsing test SUCCESSFUL!")
#         print(" Extracted parameters:")
#         for key, value in sorted(result.items()):
#             print(f"   {key}: {value}")
#
#         # Verify expected values
#         expected = {
#             'time_dimension': 16, 'time_heads': 4, 'time_ratio': 2, 'time_depth': 2,
#             'traffic_dimension': 32, 'traffic_activation': 'gelu', 'traffic_ratio': 2, 'traffic_depth': 2,
#             'seq_dimension': 8, 'seq_heads': 2, 'seq_ratio': 1, 'seq_depth': 1,
#             'fusion_dimension': 64, 'fusion_activation': 'swish', 'fusion_ratio': 2, 'fusion_depth': 2
#         }
#
#         print("\n Verification:")
#         all_correct = True
#         for key, expected_value in expected.items():
#             actual_value = result.get(key)
#             if actual_value == expected_value:
#                 print(f"    {key}: {actual_value}")
#             else:
#                 print(f"    {key}: expected {expected_value}, got {actual_value}")
#                 all_correct = False
#
#         if all_correct:
#             print("\n All parameters extracted correctly!")
#         else:
#             print("\n Some parameters were not extracted correctly")
#
#     else:
#         print("\n Parsing test FAILED!")
#
#     return result

    return 0


def main(rd):
    """Main execution function"""
    # Parse and validate arguments
    args = parse_arguments()

    if not validate_arguments(args):
        return 1

    # Handle resume functionality
    if args.resume:
        searcher = load_checkpoint(args.seed, args.resume)
        if not searcher:
            print(" Failed to resume from checkpoint")
            return 1
    else:
        # Create new searcher instance
        config = {
            'llm_agent': args.la,
            'temperature': args.tv,
            'iterations': getattr(args, 'in'),
            'reward_information': args.ri,
            'feature_information': args.fi,
            'frames': args.frames,
            'episodes': args.episodes,
            'timeout': args.timeout,
            'search_space': args.sp,
            'knowledge_repository': args.kr,
            'evolution_rounds': args.er,
            'inspiration_rounds': args.ir,
            'candidate_number': args.cn,
            'smee': args.smee
        }

        searcher = LLMArchitectureSearcher(rd, config)

    try:
        # Setup LLM agent
        searcher.setup_llm_agent(args.la)

        # Apply search space constraints if specified
        if args.sp:
            searcher.apply_search_space_constraints(args.sp)

        # Run initial evaluation if requested
        if args.ie:
            searcher.run_initial_evaluation()

        # Run Single Module Enhanced Evaluation if requested
        if args.smee:
            searcher.run_single_module_enhanced_evaluation()

        # Run knowledge repository mode if enabled
        if args.kr:
            searcher.run_knowledge_repository_mode(args.er, args.ir)

        # Main search loop would go here
        print(" Starting LLM-based architecture search...")
        print(f" Configuration:")
        print(f"   LLM Agent: {args.la}")
        print(f"   Temperature: {args.tv}")
        print(f"   Iterations: {getattr(args, 'in')}")
        print(f"   Candidates per iteration: {args.cn}")
        print(f"   Timeout: {args.timeout}s")

        if args.kr:
            print(f"   Knowledge Repository: Enabled")
            print(f"   Evolution rounds: {args.er}")
            print(f"   Inspiration rounds: {args.ir}")

        if args.smee:
            print(f"   Single Module Enhanced Evaluation: Enabled")

        if args.sp:
            print(f"   Search space constraints: {args.sp}")

        print("\n  Main search loop implementation needed")
        print("   This would involve:")
        print("   1. Iterative architecture generation using LLM")
        print("   2. Architecture training and evaluation")
        print("   3. Result collection and analysis")
        print("   4. Conversation history management")
        print("   5. Checkpoint saving and recovery")

        # Save final checkpoint
        searcher._save_checkpoint()

        print(" Search completed successfully!")
        return 0

    except KeyboardInterrupt:
        print("\n Search interrupted by user")
        searcher._save_checkpoint()
        return 1
    except Exception as e:
        print(f" Search failed with error: {str(e)}")
        traceback.print_exc()
        searcher._log_error("Main execution error", str(e))
        searcher._save_checkpoint()
        return 1


if __name__ == "__main__":
    # Run the test first to verify parsing works
    rd = 42
    print(" Testing enhanced parser...")
    test_result = test_parser(rd)

    if test_result:
        print("\n Parser test passed!")

        import sys

        if len(sys.argv) > 1:
            print("\n Running main execution...")
            exit_code = main(rd)
            sys.exit(exit_code)
        else:
            print("\n No command line arguments provided.")
            print("Usage examples:")
            print("  python llm_search_base.py --ie --la claude --in 5")
            print("  python llm_search_base.py --smee --kr --er 2 --ir 1")
            print("  python llm_search_base.py --resume checkpoint.json")

    else:
        print("\n Parser test failed!")
        sys.exit(1)