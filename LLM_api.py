import os
import json
from datetime import datetime

import requests
from openai import OpenAI
import anthropic
import google.generativeai as genai


DEEPSEEK_API_KEY = "deepseek_key"
ANTHROPIC_API_KEY = "anthropic_key"
GOOGLE_API_KEY = "google_key"
OPENAI_API_KEY = "openai_key"
OPENROUTER_KEY = "openrouter_key"

class MultiLLMClient:
    def __init__(self):
        # API Keys - set these as environment variables
        self.anthropic_key = ANTHROPIC_API_KEY
        self.google_key = GOOGLE_API_KEY
        self.deepseek_key = DEEPSEEK_API_KEY
        self.openai_key = OPENAI_API_KEY

        # Initialize clients
        self.deepseek_client = OpenAI(
            api_key=self.deepseek_key,
            base_url="https://api.deepseek.com"
        ) if self.deepseek_key else None
        self.gpt_client = OpenAI(
            api_key=self.openai_key,
        )
        self.anthropic_client = anthropic.Anthropic(api_key=self.anthropic_key) if self.anthropic_key else None

        if self.google_key:
            genai.configure(api_key=self.google_key)

    def call_deepseek(self, system_prompt, messages, model, temperature=-1.0):
        """Call DeepSeek V3 API"""
        if not self.deepseek_client:
            raise ValueError("DeepSeek API key not provided")

        messages.insert(0, {"role": "system", "content": system_prompt})
        response = self.deepseek_client.chat.completions.create(
            model=model,
            max_tokens=4000,
            messages=messages,
            temperature=temperature,
            stream=False
        )
        return response.choices[0].message.content

    def call_gpt(self, system_prompt, messages, model="gpt-4-0613", temperature=-1.0):
        """Call DeepSeek V3 API"""
        if not self.gpt_client:
            raise ValueError("OPENAI API key not provided")
        messages.insert(0, {"role": "system", "content": system_prompt})
        try:
            completion = self.gpt_client.chat.completions.create(
                model=model,
                max_tokens=4000,
                messages=messages,
                temperature=temperature,
            )
            message = completion.choices[0].message.content
            print("Directly from GPT4!")
        except:
            print("GPT4 fail!")
            messages.insert(0, {"role": "system", "content": system_prompt})
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=OPENROUTER_KEY,
            )
            response = client.chat.completions.create(
                model="openai/gpt-4",
                max_tokens=4000,
                temperature=temperature,
                messages=messages
            )
            print(response.choices[0].message.content)
            message = response.choices[0].message.content

            print("From Openrouter!")

        return message

    def call_claude(self, system_prompt, messages, model="claude-sonnet-4-20250514", temperature=-1.0):
        """Call Claude API"""
        if not self.anthropic_client:
            raise ValueError("Anthropic API key not provided")

        # Convert temperature to range 0-1 for Claude
        claude_temp = temperature

        try:
            response = self.anthropic_client.messages.create(
                model=model,
                max_tokens=4000,
                temperature=claude_temp,
                system=system_prompt,
                messages=messages
            )
            message = response.content[0].text
            print("Directly from Claude!")
        except:
            print("Claude fail!")
            messages.insert(0, {"role": "system", "content": system_prompt})
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=OPENROUTER_KEY,
            )
            response = client.chat.completions.create(
                model="anthropic/claude-sonnet-4",
                max_tokens=4000,
                temperature=claude_temp,
                messages=messages
            )
            print(response.choices[0].message.content)
            message = response.choices[0].message.content

            print("From Openrouter!")

        return message

    def call_gemini(self, system_prompt, messages, model="gemini-2.0-flash-exp", temperature=-1.0):
        """Call Google Gemini API"""
        if not self.google_key:
            raise ValueError("Google API key not provided")

        try:
            model_instance = genai.GenerativeModel(
                model_name=model,
                system_instruction=system_prompt
            )
            generation_config = genai.types.GenerationConfig(
                temperature=temperature
            )
            response = model_instance.generate_content(
                messages,
                generation_config=generation_config
            )
            message = response.text
            print("Directly from Gemini!")
        except:
            print("Gemini fail!")
            messages.insert(0, {"role": "system", "content": system_prompt})
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=OPENROUTER_KEY,
            )
            response = client.chat.completions.create(
                model="google/gemini-2.5-flash",
                max_tokens=4000,
                temperature=temperature,
                messages=messages
            )
            print(response.choices[0].message.content)
            message = response.choices[0].message.content

            print("From Openrouter!")
        return message

    def generate_response(self, provider, system_prompt, user_prompt, messages, model=None, temperature=-1, save_to_file=True):

        # Default models for each provider
        default_models = {
            'deepseek': 'deepseek-chat',
            'claude': 'claude-sonnet-4-20250514',
            'gemini': 'gemini-2.5-flash',
            'gpt': 'gpt-4-0613'
        }

        if model is None:
            model = default_models.get(provider)

        messages[-1] = {"role": "user", "content": user_prompt}

        try:
            # Call appropriate API
            if provider == 'deepseek':
                response = self.call_deepseek(system_prompt, messages, model, temperature)
            elif provider == 'claude':
                response = self.call_claude(system_prompt, messages, model, temperature)
            elif provider == 'gemini':
                response = self.call_gemini(system_prompt, messages, model, temperature)
            elif provider == 'gpt':
                response = self.call_gpt(system_prompt, messages, model, temperature)
            else:
                raise ValueError(f"Unsupported provider: {provider}")

            # Print response
            print(f"\n=== Response from {provider.upper()} ({model}) ===")
            print(response)

            # Save to file if requested
            if save_to_file:
                self.save_response_to_file(response, provider, model, temperature)

            return response

        except Exception as e:
            print(f"Error calling {provider}: {str(e)}")
            return None

    def save_response_to_file(self, response, provider, model, temperature):
        """Save response to a timestamped txt file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"code_{provider}_{model}_{timestamp}_temp{temperature}.txt"

        # Create responses directory if it doesn't exist
        os.makedirs("responses", exist_ok=True)
        filepath = os.path.join("responses", filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"Provider: {provider}\n")
            f.write(f"Model: {model}\n")
            f.write(f"Temperature: {temperature}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"{'=' * 50}\n\n")
            f.write(response)

        print(f"Response saved to: {filepath}")

class GeniusLLMClient:
    def __init__(self):
        # API Keys - set these as environment variables
        self.openai_key = OPENAI_API_KEY

        # Initialize clients
        self.gpt_client = OpenAI(
            api_key=self.openai_key,
        ) if self.openai_key else None

    def call_gpt(self, system_prompt, messages, model="gpt-4-0613", temperature=-1.0):
        """Call DeepSeek V3 API"""
        if not self.gpt_client:
            raise ValueError("OPENAI API key not provided")

        try:
            completion = self.gpt_client.chat.completions.create(
                model=model,
                max_tokens=4000,
                messages=messages,
                temperature=temperature,
            )
            message = completion.choices[0].message.content
        except:
            print("GPT4 fail!")
            messages.insert(0, {"role": "system", "content": system_prompt})
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=OPENROUTER_KEY,
            )
            response = client.chat.completions.create(
                model="openai/gpt-4",
                max_tokens=4000,
                temperature=temperature,
                messages=messages
            )
            print(response.choices[0].message.content)
            message = response.choices[0].message.content

            print("From Openrouter!")

        return message

    def generate_response(self, provider, system_prompt, user_prompt, messages, model=None, temperature=-1.0, save_to_file=True):

        # Default models for each provider
        default_models = {
            'gpt': 'gpt-4-0613'
        }

        if model is None:
            model = default_models.get(provider)

        try:
            # Call appropriate API
            if provider == 'gpt':
                response = self.call_gpt(system_prompt, messages, model, temperature)
            else:
                raise ValueError(f"Unsupported provider: {provider}")

            # Print response
            print(f"\n=== Response from {provider.upper()} ({model}) ===")
            print(response)

            # Save to file if requested
            if save_to_file:
                self.save_response_to_file(response, provider, model, temperature)

            return response

        except Exception as e:
            print(f"Error calling {provider}: {str(e)}")
            return None

    def save_response_to_file(self, response, provider, model, temperature):
        """Save response to a timestamped txt file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"code_{provider}_{model}_{timestamp}_temp{temperature}.txt"

        # Create responses directory if it doesn't exist
        os.makedirs("responses", exist_ok=True)
        filepath = os.path.join("responses", filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"Provider: {provider}\n")
            f.write(f"Model: {model}\n")
            f.write(f"Temperature: {temperature}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"{'=' * 50}\n\n")
            f.write(response)


        print(f"Response saved to: {filepath}")

# Example usage
if __name__ == "__main__":
    # Initialize the client
    llm_client = MultiLLMClient()

    # Define prompts
    system_prompt = """You are a coding designer to search for best neural network architectures."""
    init_prompt = """Assume that you are a coding designer. Now for a traffic control task of vehicle-road coordination based on reinforcement learning, you need to design to encode multi-dimensional raw traffic data into a tensor as the state value in the reinforcement learning framework. The existing coding design is as follows:

    class EnhancedTransformer(BaseFeaturesExtractor):
        def __init__(self, observation_space, features_dim=128):
            super().__init__(observation_space, features_dim)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Time Feature：1 layer Transformer
            self.time_input_proj = nn.Linear(5, 8)  # the input dimension of time feature is 5
            self.time_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, batch_first=True),
                num_layers=2
            )
            self.time_proj = nn.Linear(8, 16)

            # Traffic Feature：simple MLP
            self.traffic_encoder = nn.Sequential(
                nn.Linear(12, 32),  # the input dimension of traffic feature is 12
                nn.LayerNorm(32),
                nn.LeakyReLU(),
                nn.Linear(32, 32)
            )

            # Vehicle Sequence Feature：1 layer Transformer + mean pooling
            self.veh_proj = nn.Sequential(
                nn.Linear(3, 16),  # the input dimension of vehicle squence feature is 5
                nn.LayerNorm(16),
                nn.LeakyReLU()
            )
            self.veh_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=16, nhead=4, dim_feedforward=32, batch_first=True),
                num_layers=2
            )

            # Final Merge Layer ：direct join
            self.final_net = nn.Sequential(
                nn.Linear(16 + 32 + 16, 128),  # Time + Traffic + Vehicle Sequence
                nn.LayerNorm(128),
                nn.LeakyReLU(),
                nn.Linear(128, features_dim)
            )

        def forward(self, obs):
            start_time = time.time()
            obs = {k: v.to(self.device) for k, v in obs.items()}

            # Time Feature
            time_context_proj = self.time_input_proj(obs['time_context'])
            time_feat = self.time_encoder(time_context_proj).mean(dim=1)
            time_feat = self.time_proj(time_feat)

            # Traffic Feature
            traffic_feat = self.traffic_encoder(obs['traffic_state'])

            # Vehicle Sequence Feature
            B, T, N, C = obs['sequence_history'].shape

            seq_input = obs['sequence_history'].view(B * T, N, C)
            # Create Mask ：If the feature of a vehicle is all 0，then assume that it is filled data
            padding_mask = (seq_input.sum(dim=2) == 0)  # shape: [B*T, N]

            # Calculate valid data ratio (for debugging)
            valid_data_ratio = 1 - (padding_mask.float().mean().item())
            veh_feat = self.veh_proj(seq_input)

            # Check whether all elements are filled data
            if padding_mask.all():
                # If all data is filled data, then skip Transformer operation and return zero vector
                veh_feat_avg = torch.zeros((B * T, veh_feat.shape[-1]), device=self.device)
                veh_feat_avg = veh_feat_avg.view(B, T, -1)
                seq_feat = veh_feat_avg.mean(dim=1)
            else:
                # Normal Situation：use Transformer to handle
                veh_feat = self.veh_encoder(veh_feat, src_key_padding_mask=padding_mask)

                # Calculate mean value of valid data (ignore filled data)
                valid_mask = (~padding_mask).float().unsqueeze(-1)  # shape: [B*T, N, 1]
                masked_sum = (veh_feat * valid_mask).sum(dim=1)     # shape: [B*T, D]
                valid_count = valid_mask.sum(dim=1)                 # shape: [B*T, 1]
                valid_count = torch.clamp(valid_count, min=1.0)     # Avoid division by zero errors

                veh_feat_avg = masked_sum / valid_count             # shape: [B*T, D]
                veh_feat_avg = veh_feat_avg.view(B, T, -1)          # shape: [B, T, D]
                seq_feat = veh_feat_avg.mean(dim=1)                 # shape: [B, D]

            # directly join features
            combined = torch.cat([time_feat, traffic_feat, seq_feat], dim=-1)
            final_output = self.final_net(combined)

    By using this architecture as state encoder to train and evaluate the RL framework, the average speed of evaluation is **5.1532**.

    Based on the current coding design and the evaluation of information volume and traffic control before and after coding, please provide the optimized coding design to make the control evaluation of traffic control better.
    Please note the following points: 
    1. The coding design you provide must be error-free and runnable Python code.
    2. The input and output of each module (including time encoder, traffic encoder, sequence encoder and fusion encoder) in your coding design need to be consistent with the current coding.
    3. The network structure and the number of layers in the middle can be modified and optimized.
    4. The performance of information quantity assessment before and after coding is not always positively correlated with the assessment performance of traffic control. Please pay attention to the differences between the two and explore the optimization information from them.
    5. Note that the optimization objective is average speed.
    """
    user_prompt_1 = """
class EnhancedTransformer(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Time Feature：1 layer Transformer
        self.time_input_proj = nn.Linear(5, 8)  # the input dimension of time feature is 5
        self.time_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, batch_first=True),
            num_layers=2
        )
        self.time_proj = nn.Linear(8, 16)
        
        # Traffic Feature：simple MLP
        self.traffic_encoder = nn.Sequential(
            nn.Linear(12, 32),  # the input dimension of traffic feature is 12
            nn.LayerNorm(32),
            nn.LeakyReLU(),
            nn.Linear(32, 32)
        )
        
        # Vehicle Sequence Feature：1 layer Transformer + mean pooling
        self.veh_proj = nn.Sequential(
            nn.Linear(3, 16),  # the input dimension of vehicle squence feature is 5
            nn.LayerNorm(16),
            nn.LeakyReLU()
        )
        self.veh_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=16, nhead=4, dim_feedforward=32, batch_first=True),
            num_layers=2
        )
        
        # Final Merge Layer ：direct join
        self.final_net = nn.Sequential(
            nn.Linear(16 + 32 + 16, 128),  # Time + Traffic + Vehicle Sequence
            nn.LayerNorm(128),
            nn.LeakyReLU(),
            nn.Linear(128, features_dim)
        )

    def forward(self, obs):
        start_time = time.time()
        obs = {k: v.to(self.device) for k, v in obs.items()}
            
        # Time Feature
        time_context_proj = self.time_input_proj(obs['time_context'])
        time_feat = self.time_encoder(time_context_proj).mean(dim=1)
        time_feat = self.time_proj(time_feat)
            
        # Traffic Feature
        traffic_feat = self.traffic_encoder(obs['traffic_state'])
            
        # Vehicle Sequence Feature
        B, T, N, C = obs['sequence_history'].shape

        seq_input = obs['sequence_history'].view(B * T, N, C)
        # Create Mask ：If the feature of a vehicle is all 0，then assume that it is filled data
        padding_mask = (seq_input.sum(dim=2) == 0)  # shape: [B*T, N]
            
        # Calculate valid data ratio (for debugging)
        valid_data_ratio = 1 - (padding_mask.float().mean().item())
        veh_feat = self.veh_proj(seq_input)

        # Check whether all elements are filled data
        if padding_mask.all():
            # If all data is filled data, then skip Transformer operation and return zero vector
            veh_feat_avg = torch.zeros((B * T, veh_feat.shape[-1]), device=self.device)
            veh_feat_avg = veh_feat_avg.view(B, T, -1)
            seq_feat = veh_feat_avg.mean(dim=1)
        else:
            # Normal Situation：use Transformer to handle
            veh_feat = self.veh_encoder(veh_feat, src_key_padding_mask=padding_mask)

            # Calculate mean value of valid data (ignore filled data)
            valid_mask = (~padding_mask).float().unsqueeze(-1)  # shape: [B*T, N, 1]
            masked_sum = (veh_feat * valid_mask).sum(dim=1)     # shape: [B*T, D]
            valid_count = valid_mask.sum(dim=1)                 # shape: [B*T, 1]
            valid_count = torch.clamp(valid_count, min=1.0)     # Avoid division by zero errors
                
            veh_feat_avg = masked_sum / valid_count             # shape: [B*T, D]
            veh_feat_avg = veh_feat_avg.view(B, T, -1)          # shape: [B, T, D]
            seq_feat = veh_feat_avg.mean(dim=1)                 # shape: [B, D]
            
        # directly join features
        combined = torch.cat([time_feat, traffic_feat, seq_feat], dim=-1)
        final_output = self.final_net(combined)
"""
    arch_1 = """```python
import torch
import torch.nn as nn
import time

class OptimizedTransformer(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=128):
        super().__init__(observation_space, features_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Enhanced Time Feature Encoder with residual connections
        self.time_input_proj = nn.Sequential(
            nn.Linear(5, 16),
            nn.LayerNorm(16),
            nn.ReLU()
        )
        self.time_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=16, 
                nhead=4, 
                dim_feedforward=64, 
                batch_first=True,
                dropout=0.1
            ),
            num_layers=3
        )
        self.time_proj = nn.Sequential(
            nn.Linear(16, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Linear(32, 16)
        )
        
        # Enhanced Traffic Feature Encoder with attention mechanism
        self.traffic_encoder = nn.Sequential(
            nn.Linear(12, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 48),
            nn.LayerNorm(48),
            nn.ReLU(),
            nn.Linear(48, 32)
        )
        
        # Self-attention for traffic features
        self.traffic_attention = nn.MultiheadAttention(
            embed_dim=32, 
            num_heads=4, 
            batch_first=True
        )
        
        # Enhanced Vehicle Sequence Feature Encoder with positional encoding
        self.veh_proj = nn.Sequential(
            nn.Linear(3, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16)
        )
        
        # Positional encoding for vehicle sequences
        self.pos_encoding = nn.Parameter(torch.randn(1, 100, 16) * 0.1)  # Max 100 vehicles
        
        self.veh_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=16, 
                nhead=4, 
                dim_feedforward=64, 
                batch_first=True,
                dropout=0.1
            ),
            num_layers=3
        )
        
        # Temporal aggregation for vehicle sequences
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=16, 
            num_heads=4, 
            batch_first=True
        )
        
        # Cross-modal attention for feature fusion
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=64, 
            num_heads=8, 
            batch_first=True
        )
        
        # Feature projection layers for fusion
        self.time_fusion_proj = nn.Linear(16, 64)
        self.traffic_fusion_proj = nn.Linear(32, 64)
        self.veh_fusion_proj = nn.Linear(16, 64)
        
        # Enhanced Final Network with residual connections
        self.final_net = nn.Sequential(
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, features_dim)
        )
        
        # Residual connection for final output
        self.residual_proj = nn.Linear(64, features_dim) if 64 != features_dim else nn.Identity()

    def forward(self, obs):
        start_time = time.time()
        obs = {k: v.to(self.device) for k, v in obs.items()}
        
        # Enhanced Time Feature Processing
        time_context_proj = self.time_input_proj(obs['time_context'])
        time_encoded = self.time_encoder(time_context_proj)
        
        # Global average pooling with attention weights
        time_weights = torch.softmax(time_encoded.mean(dim=-1), dim=-1).unsqueeze(-1)
        time_feat = (time_encoded * time_weights).sum(dim=1)
        time_feat = self.time_proj(time_feat)
        
        # Enhanced Traffic Feature Processing
        traffic_feat = self.traffic_encoder(obs['traffic_state'])
        
        # Self-attention for traffic features
        traffic_feat_expanded = traffic_feat.unsqueeze(1)  # Add sequence dimension
        traffic_attended, _ = self.traffic_attention(
            traffic_feat_expanded, 
            traffic_feat_expanded, 
            traffic_feat_expanded
        )
        traffic_feat = traffic_attended.squeeze(1)
        
        # Enhanced Vehicle Sequence Feature Processing
        B, T, N, C = obs['sequence_history'].shape
        seq_input = obs['sequence_history'].view(B * T, N, C)
        
        # Create padding mask
        padding_mask = (seq_input.sum(dim=2) == 0)
        valid_data_ratio = 1 - (padding_mask.float().mean().item())
        
        veh_feat = self.veh_proj(seq_input)
        
        # Add positional encoding
        seq_len = min(N, self.pos_encoding.shape[1])
        if seq_len > 0:
            veh_feat[:, :seq_len, :] += self.pos_encoding[:, :seq_len, :]
        
        if padding_mask.all():
            veh_feat_avg = torch.zeros((B * T, veh_feat.shape[-1]), device=self.device)
            veh_feat_avg = veh_feat_avg.view(B, T, -1)
            seq_feat = veh_feat_avg.mean(dim=1)
        else:
            # Enhanced vehicle sequence processing
            veh_feat = self.veh_encoder(veh_feat, src_key_padding_mask=padding_mask)
            
            # Attention-based aggregation instead of simple mean
            valid_mask = (~padding_mask).float().unsqueeze(-1)
            attention_weights = torch.softmax(
                veh_feat.sum(dim=-1) * valid_mask.squeeze(-1) + 
                padding_mask.float() * (-1e9), 
                dim=-1
            ).unsqueeze(-1)
            
            veh_feat_weighted = (veh_feat * attention_weights * valid_mask).sum(dim=1)
            veh_feat_avg = veh_feat_weighted.view(B, T, -1)
            
            # Temporal attention for sequence aggregation
            if T > 1:
                seq_feat, _ = self.temporal_attention(
                    veh_feat_avg, 
                    veh_feat_avg, 
                    veh_feat_avg
                )
                seq_feat = seq_feat.mean(dim=1)
            else:
                seq_feat = veh_feat_avg.squeeze(1)
        
        # Enhanced Feature Fusion with Cross-Modal Attention
        # Project all features to same dimension
        time_feat_proj = self.time_fusion_proj(time_feat).unsqueeze(1)
        traffic_feat_proj = self.traffic_fusion_proj(traffic_feat).unsqueeze(1)
        veh_feat_proj = self.veh_fusion_proj(seq_feat).unsqueeze(1)
        
        # Concatenate features for cross-attention
        all_features = torch.cat([time_feat_proj, traffic_feat_proj, veh_feat_proj], dim=1)
        
        # Apply cross-modal attention
        fused_features, _ = self.cross_attention(all_features, all_features, all_features)
        
        # Global feature aggregation with learned weights
        feature_weights = torch.softmax(fused_features.mean(dim=-1), dim=-1).unsqueeze(-1)
        combined = (fused_features * feature_weights).sum(dim=1)
        
        # Final processing with residual connection
        final_output = self.final_net(combined)
        residual = self.residual_proj(combined)
        
        return final_output + residual
```
"""
    user_prompt_2 = """By using this architecture as state encoder to train and evaluate the RL framework, the average speed of evaluation is 4.9954.
Assume that you are a coding designer. Now for a traffic control task of vehicle-road coordination based on reinforcement learning, you need to design to encode multi-dimensional raw traffic data into a tensor as the state value in the reinforcement learning framework. The existing coding design is as follows:
Based on the current coding design and the evaluation of information volume and traffic control before and after coding, please provide the optimized coding design to make the control evaluation of traffic control better.
Please note the following points: 
1. The coding design you provide must be error-free and runnable Python code.
2. The input and output of each module (including time encoder, traffic encoder, sequence encoder and fusion encoder) in your coding design need to be consistent with the current coding.
3. The network structure and the number of layers in the middle can be modified and optimized.
4. The performance of information quantity assessment before and after coding is not always positively correlated with the assessment performance of traffic control. Please pay attention to the differences between the two and explore the optimization information from them.
5. Note that the optimization objective is average speed.
6. Your code should follow current code structure with one EnhancedTransformer and init and follow function"""

    messages = []
    messages.append({"role": "user", "context": user_prompt_1})
    messages.append({"role": "assistant", "context": arch_1})
    messages.append({"role": "user", "context": user_prompt_2})
    # print(messages)
    # Claude Sonnet 4
    llm_client.generate_response(
        provider='claude',
        system_prompt=system_prompt,
        user_prompt=user_prompt_2,
        messages=messages,
        model='claude-sonnet-4-20250514',
        temperature=0.7,
        save_to_file=True
    )

