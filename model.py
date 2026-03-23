import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
import torch_ac

import os
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import mutual_info_score
from collections import deque

import warnings


# Function from https://github.com/ikostrikov/pytorch-a2c-ppo-acktr/blob/master/model.py
def init_params(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        m.weight.data.normal_(0, 1)
        m.weight.data *= 1 / torch.sqrt(m.weight.data.pow(2).sum(1, keepdim=True))
        if m.bias is not None:
            m.bias.data.fill_(0)


class FusionEncoder(nn.Module):
    def __init__(self, img_dim, txt_dim, out_dim, ac_type, hidden, mode):
        super().__init__()
        self.mode = mode
        if mode == 'cat':
            self.out_dim = img_dim + txt_dim
        elif mode == 'add':
            self.img_proj = nn.Linear(img_dim, out_dim)
            self.txt_proj = nn.Linear(txt_dim, out_dim)
            self.out_dim = out_dim
        elif mode == 'gate':
            if ac_type == 'sigmoid':
                self.gate = nn.Sequential(
                    nn.Linear(img_dim + txt_dim, out_dim),
                    nn.Sigmoid()
                )
            elif ac_type == 'tanh':
                self.gate = nn.Sequential(
                    nn.Linear(img_dim + txt_dim, out_dim),
                    nn.Tanh()
                )
            elif ac_type == 'relu':
                self.gate = nn.Sequential(
                    nn.Linear(img_dim + txt_dim, out_dim),
                    nn.ReLU()
                )
            elif ac_type == 'elu':
                self.gate = nn.Sequential(
                    nn.Linear(img_dim + txt_dim, out_dim),
                    nn.ELU()
                )
            self.fuse = nn.Linear(img_dim + txt_dim, out_dim)
            self.out_dim = out_dim
        elif mode == 'bilinear':
            self.img_down = nn.Linear(img_dim, hidden)
            self.txt_down = nn.Linear(txt_dim, hidden)
            if ac_type == 'sigmoid':
                self.gate = nn.Sequential(
                    nn.Linear(hidden, img_dim),
                    nn.Sigmoid()
                )
            elif ac_type == 'tanh':
                self.gate = nn.Sequential(
                    nn.Linear(hidden, img_dim),
                    nn.Tanh()
                )
            elif ac_type == 'relu':
                self.gate = nn.Sequential(
                    nn.Linear(hidden, img_dim),
                    nn.ReLU()
                )
            elif ac_type == 'elu':
                self.gate = nn.Sequential(
                    nn.Linear(hidden, img_dim),
                    nn.ELU()
                )
            self.final_proj = nn.Linear(img_dim, out_dim)
            self.out_dim = out_dim
        else:
            raise ValueError('mode must be cat/add/gate/bilinear')

    def forward(self, img, txt):
        if self.mode == 'cat':
            return torch.cat([img, txt], 1)
        elif self.mode == 'add':
            return self.img_proj(img) + self.txt_proj(txt)
        elif self.mode == 'gate':
            cat = torch.cat([img, txt], 1)
            g = self.gate(cat)
            return g * self.fuse(cat)
        elif self.mode == 'bilinear':
            z_img = self.img_down(img)
            z_txt = self.txt_down(txt)
            gate = self.gate(z_img * z_txt)
            weighted = gate * img
            return self.final_proj(weighted)

class ACModel(nn.Module, torch_ac.RecurrentACModel):
    def __init__(self, obs_space, action_space, use_memory=False, use_text=False,
                 record_features=False, log_dir="./logs",
                 kernel_size=2, conv_depth=1, first_channel=16,
                 pooling_layer=1, pooling_type='max', conv_ac='sigmoid',
                 word_embedding_size=32, text_embedding_size=128, text_depth=1, dropout=0.0,
                 fusion_mode='cat', embedding_size=128, fusion_ac='sigmoid', hidden_size=64):
        super().__init__()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        self.record_features = record_features
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.feature_data = deque(maxlen=200)
        self.frn = 0
        self.frf = 500
        self.fn = 1

        """ Searchable Parameters """
        # Image Encoder Parameters
        self.kernel_size = kernel_size  # {1, 2}
        self.conv_depth = conv_depth  # {1, 2, 3, 4}
        self.first_channel = first_channel  # {8, 16, 32, 64}
        self.pooling_layer = pooling_layer  # {0, ..., depth}
        self.pooling_type = pooling_type  # max/avg
        self.conv_ac = conv_ac  # sigmoid/tanh/relu/elu
        # Text Encoder Parameters
        self.word_embedding_size = word_embedding_size  # {16, 32, 64, 128}
        self.text_embedding_size = text_embedding_size  # {64, 128, 256, 512}
        self.text_depth = text_depth  # {1, 2, 3, 4}
        self.dropout = dropout  # {0.0, 0.1, 0.2, 0.3}
        # Fusion Encoder Parameters
        self.fusion_mode = fusion_mode  # cat/add/gate/bilinear
        self.embedding_size = embedding_size  # 128/256/512/1024, when add/gate/bilinear
        self.fusion_ac = fusion_ac  # sigmoid/tanh/relu/elu, when gate/bilinear
        self.hidden_size = hidden_size  # 32/64/128/256, when bilinear

        # Decide which components are enabled
        self.use_text = use_text
        self.use_memory = use_memory

        def outsz(sz, k, p, s):
            return (sz - k + 2 * p) // s + 1

        current_h, current_w = obs_space["image"][0], obs_space["image"][1]
        layer_input_sizes = []
        for i in range(self.conv_depth):
            layer_input_sizes.append((current_h, current_w))
            min_output = 2 if self.conv_depth > 1 else 1
            required_pad_h = max(0, (self.kernel_size - (current_h - (min_output - 1))) // 2)
            pad_h = max(0, required_pad_h)
            required_pad_w = max(0, (self.kernel_size - (current_w - (min_output - 1))) // 2)
            pad_w = max(0, required_pad_w)
            conv_h = outsz(current_h, self.kernel_size, pad_h, 1)
            conv_w = outsz(current_w, self.kernel_size, pad_w, 1)
            if self.pooling_layer == i + 1:
                conv_h = outsz(conv_h, 2, 0, 2)
                conv_w = outsz(conv_w, 2, 0, 2)
            current_h, current_w = conv_h, conv_w

        convs = []
        last_channel = self.first_channel * (2 ** (self.conv_depth - 1))
        in_ch = 3
        for i in range(self.conv_depth):
            h, w = layer_input_sizes[i]
            min_output = 2 if self.conv_depth > 1 else 1
            required_pad_h = max(0, (self.kernel_size - (h - (min_output - 1))) // 2)
            pad_h = max(0, required_pad_h)
            required_pad_w = max(0, (self.kernel_size - (w - (min_output - 1))) // 2)
            pad_w = max(0, required_pad_w)

            out_ch = (self.first_channel * (2 ** i)) if i < self.conv_depth - 1 else last_channel
            convs += [nn.Conv2d(in_ch, out_ch, (self.kernel_size, self.kernel_size),
                                stride=1, padding=(pad_h, pad_w))]

            if self.conv_ac == 'sigmoid':
                convs += [nn.Sigmoid()]
            elif self.conv_ac == 'tanh':
                convs += [nn.Tanh()]
            elif self.conv_ac == 'relu':
                convs += [nn.ReLU()]
            elif self.conv_ac == 'elu':
                convs += [nn.ELU()]

            if self.pooling_layer == i + 1:
                if self.pooling_type == 'max':
                    convs += [nn.MaxPool2d(2, 2)]
                elif self.pooling_type == 'avg':
                    convs += [nn.AvgPool2d(2, 2)]

            in_ch = out_ch
        self.image_conv = nn.Sequential(*convs)

        n, m = obs_space["image"][0], obs_space["image"][1]
        for i in range(self.conv_depth):
            h, w = layer_input_sizes[i]
            min_output = 2 if self.conv_depth > 1 else 1
            required_pad_h = max(0, (self.kernel_size - (h - (min_output - 1))) // 2)
            pad_h = max(0, required_pad_h)
            required_pad_w = max(0, (self.kernel_size - (w - (min_output - 1))) // 2)
            pad_w = max(0, required_pad_w)

            n = outsz(n, self.kernel_size, pad_h, 1)
            m = outsz(m, self.kernel_size, pad_w, 1)
            if self.pooling_layer == i + 1:
                n = outsz(n, 2, 0, 2)
                m = outsz(m, 2, 0, 2)
        self.image_embedding_size = n * m * last_channel

        # Define memory
        if self.use_memory:
            self.memory_rnn = nn.LSTMCell(self.image_embedding_size, self.semi_memory_size)

        # Define text embedding
        if self.use_text:
            self.word_embedding = nn.Embedding(obs_space["text"], self.word_embedding_size)
            # self.text_rnn = nn.GRU(self.word_embedding_size, self.text_embedding_size, batch_first=True)
            self.text_rnn = nn.GRU(self.word_embedding_size, self.text_embedding_size, num_layers=self.text_depth, dropout=self.dropout, batch_first=True)

        # Resize image embedding
        if self.fusion_mode == 'cat':
            self.embedding_size = self.semi_memory_size
            if self.use_text:
                self.embedding_size += self.text_embedding_size

        self.fusion = FusionEncoder(img_dim=self.semi_memory_size,
                                    txt_dim=self.text_embedding_size,
                                    out_dim=self.embedding_size,
                                    ac_type = self.fusion_ac,
                                    hidden=self.hidden_size,
                                    mode=self.fusion_mode)

        # Define actor's model
        self.actor = nn.Sequential(
            nn.Linear(self.embedding_size, 64),
            nn.Tanh(),
            nn.Linear(64, action_space.n)
        )

        # Define critic's model
        self.critic = nn.Sequential(
            nn.Linear(self.embedding_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # Initialize parameters correctly
        self.apply(init_params)

    @property
    def memory_size(self):
        return 2*self.semi_memory_size

    @property
    def semi_memory_size(self):
        return self.image_embedding_size

    def forward(self, obs, memory):
        image_before = obs.image.transpose(1, 3).transpose(2, 3).to(self.device)
        x = self.image_conv(image_before)
        x = x.reshape(x.shape[0], -1)
        image_after = x

        if self.use_memory:
            hidden = (memory[:, :self.semi_memory_size], memory[:, self.semi_memory_size:])
            hidden = self.memory_rnn(x, hidden)
            embedding = hidden[0]
            memory = torch.cat(hidden, dim=1)
        else:
            embedding = x

        if self.use_text:
            text_before = obs.text.to(self.device)
            text_after = self._get_embed_text(text_before)
            # embedding = torch.cat((embedding, embed_text), dim=1)
            embedding = self.fusion(embedding, text_after)
            fusion_after = embedding

        x = self.actor(embedding)
        dist = Categorical(logits=F.log_softmax(x, dim=1))

        x = self.critic(embedding)
        value = x.squeeze(1)

        if self.record_features:
            self.frn += 1
            if self.frn == self.frf:
                self.collect_feature_data(
                    image_before=image_before,
                    image_after=image_after,
                    text_before=text_before,
                    text_after=text_after,
                    fusion_after=fusion_after
                )
                self.frn = 0

        return dist, value, memory

    def _get_embed_text(self, text):
        _, hidden = self.text_rnn(self.word_embedding(text))
        return hidden[-1]

    def collect_feature_data(self, **kwargs):
        data = {}
        for key, value in kwargs.items():

            if isinstance(value, torch.Tensor):
                data[key] = value.detach().cpu().numpy()
            else:
                data[key] = np.array(value)

        self.feature_data.append(data)

        if len(self.feature_data) >= self.fn:
            self.analyze_and_save_features()
            self.feature_data.clear()

    def analyze_and_save_features(self):
        all_metrics = []
        for data in self.feature_data:
            metrics = self.calculate_feature_metrics(data)
            all_metrics.append(metrics)

        self.save_metrics_to_excel(all_metrics)

    def calculate_feature_metrics(self, data):
        metrics = {}
        img_before_flat = self.flatten_image_features(data['image_before'])
        metrics['mi_image_image'] = self.calculate_mutual_info(
            img_before_flat, data['image_after']
        )

        text_before_embed = self._embed_text_indices(data['text_before'])
        metrics['mi_text_text'] = self.calculate_mutual_info(
            text_before_embed, data['text_after']
        )

        metrics['mi_image_fusion'] = self.calculate_mutual_info(
            data['image_after'], data['fusion_after']
        )

        metrics['mi_text_fusion'] = self.calculate_mutual_info(
            data['text_after'], data['fusion_after']
        )

        metrics['red_image_text'] = self.calculate_redundancy(
            data['image_after'], data['text_after']
        )

        # metrics['red_image_fusion'] = self.calculate_redundancy(
        #     data['image_after'], data['fusion_after']
        # )
        #
        # metrics['red_text_fusion'] = self.calculate_redundancy(
        #     data['text_after'], data['fusion_after']
        # )

        metrics['timestamp'] = time.strftime("%Y%m%d_%H%M%S")
        return metrics

    def flatten_image_features(self, img_tensor):
        batch_size = img_tensor.shape[0]
        return img_tensor.reshape(batch_size, -1)

    def _embed_text_indices(self, text_indices):
        if text_indices.size == 0:
            return np.array([])
        with torch.no_grad():
            text_tensor = torch.tensor(text_indices, device=self.word_embedding.weight.device)
            embed = self.word_embedding(text_tensor)  # (batch, seq_len, word_embedding_size)
            batch_size = embed.shape[0]
            return embed.reshape(batch_size, -1).cpu().numpy()

    def calculate_mutual_info(self, feat1, feat2, sample_ratio=0.1, max_bins=5):
        if feat1.size == 0 or feat2.size == 0:
            return 0.0

        if feat1.ndim != 2:
            raise ValueError(f"feat1 must be 2D, got {feat1.ndim}D")
        if feat2.ndim != 2:
            raise ValueError(f"feat2 must be 2D, got {feat2.ndim}D")

        batch_size = feat1.shape[0]
        if batch_size != feat2.shape[0]:
            raise ValueError(f"Batch size mismatch: {batch_size} vs {feat2.shape[0]}")

        feat1_dim = feat1.shape[1]
        feat2_dim = feat2.shape[1]
        sample1_dim = max(1, int(feat1_dim * sample_ratio))
        sample2_dim = max(1, int(feat2_dim * sample_ratio))
        sample1_idx = np.random.choice(feat1_dim, sample1_dim, replace=False)
        sample2_idx = np.random.choice(feat2_dim, sample2_dim, replace=False)
        feat1_sampled = feat1[:, sample1_idx]
        feat2_sampled = feat2[:, sample2_idx]

        mutual_info_list = []

        def create_safe_discretizer(n_bins):
            return KBinsDiscretizer(
                n_bins=n_bins,
                encode='ordinal',
                strategy='quantile',
                quantile_method='averaged_inverted_cdf',
                subsample=None
            )

        for i in range(feat1_sampled.shape[1]):
            for j in range(feat2_sampled.shape[1]):
                arr1 = feat1_sampled[:, i].flatten()
                arr2 = feat2_sampled[:, j].flatten()

                if np.allclose(arr1, arr1[0]) or np.allclose(arr2, arr2[0]):
                    mutual_info_list.append(0.0)
                    continue

                range1 = np.max(arr1) - np.min(arr1)
                range2 = np.max(arr2) - np.min(arr2)
                unique_vals1 = len(np.unique(arr1))
                unique_vals2 = len(np.unique(arr2))

                if range1 < 1e-9 or range2 < 1e-9:
                    adjusted_bins = 2
                else:
                    adjusted_bins = min(max_bins, unique_vals1, unique_vals2)
                    adjusted_bins = max(2, adjusted_bins)

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    warnings.filterwarnings("ignore", category=UserWarning)

                    discretizer = create_safe_discretizer(adjusted_bins)
                    try:
                        arr1_disc = discretizer.fit_transform(arr1.reshape(-1, 1)).flatten()
                        discretizer2 = create_safe_discretizer(adjusted_bins)
                        arr2_disc = discretizer2.fit_transform(arr2.reshape(-1, 1)).flatten()
                    except:
                        discretizer = create_safe_discretizer(2)
                        arr1_disc = discretizer.fit_transform(arr1.reshape(-1, 1)).flatten()
                        arr2_disc = discretizer.fit_transform(arr2.reshape(-1, 1)).flatten()

                mi = mutual_info_score(arr1_disc, arr2_disc)
                mutual_info_list.append(mi)

        return np.mean(mutual_info_list) if mutual_info_list else 0.0

    def calculate_entropy(self, feat, sample_ratio=0.1, max_bins=5):
        if feat.size == 0:
            return 0.0

        if feat.ndim != 2:
            raise ValueError(f"feat must be 2D, got {feat.ndim}D")

        feat_dim = feat.shape[1]
        sample_dim = max(1, int(feat_dim * sample_ratio))
        sample_idx = np.random.choice(feat_dim, sample_dim, replace=False)
        feat_sampled = feat[:, sample_idx]

        entropy_list = []

        def create_safe_discretizer(n_bins):
            return KBinsDiscretizer(
                n_bins=n_bins,
                encode='ordinal',
                strategy='quantile',
                quantile_method='averaged_inverted_cdf',
                subsample=None
            )

        for i in range(feat_sampled.shape[1]):
            arr = feat_sampled[:, i].flatten()

            if np.allclose(arr, arr[0]):
                entropy_list.append(0.0)
                continue

            range_val = np.max(arr) - np.min(arr)
            unique_vals = len(np.unique(arr))
            if range_val < 1e-9:
                adjusted_bins = 2
            else:
                adjusted_bins = min(max_bins, unique_vals)
                adjusted_bins = max(2, adjusted_bins)

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning)
                warnings.filterwarnings("ignore", category=UserWarning)
                discretizer = create_safe_discretizer(adjusted_bins)
                try:
                    arr_disc = discretizer.fit_transform(arr.reshape(-1, 1)).flatten()
                except:
                    discretizer = create_safe_discretizer(2)
                    arr_disc = discretizer.fit_transform(arr.reshape(-1, 1)).flatten()

            counts = np.bincount(arr_disc.astype(int))
            probabilities = counts / len(arr_disc)
            entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
            entropy_list.append(entropy)

        return np.mean(entropy_list) if entropy_list else 0.0

    def calculate_joint_entropy(self, feat1, feat2, sample_ratio=0.1, max_bins=5):
        if feat1.size == 0 or feat2.size == 0:
            return 0.0

        if feat1.ndim != 2 or feat2.ndim != 2:
            raise ValueError("Both features must be 2D")

        batch_size = feat1.shape[0]
        if batch_size != feat2.shape[0]:
            raise ValueError(f"Batch size mismatch: {batch_size} vs {feat2.shape[0]}")

        feat1_dim = feat1.shape[1]
        feat2_dim = feat2.shape[1]
        sample1_dim = max(1, int(feat1_dim * sample_ratio))
        sample2_dim = max(1, int(feat2_dim * sample_ratio))
        sample1_idx = np.random.choice(feat1_dim, sample1_dim, replace=False)
        sample2_idx = np.random.choice(feat2_dim, sample2_dim, replace=False)
        feat1_sampled = feat1[:, sample1_idx]
        feat2_sampled = feat2[:, sample2_idx]

        joint_entropy_list = []

        def create_safe_discretizer(n_bins):
            return KBinsDiscretizer(
                n_bins=n_bins,
                encode='ordinal',
                strategy='quantile',
                quantile_method='averaged_inverted_cdf',
                subsample=None
            )

        for i in range(feat1_sampled.shape[1]):
            for j in range(feat2_sampled.shape[1]):
                arr1 = feat1_sampled[:, i].flatten()
                arr2 = feat2_sampled[:, j].flatten()

                if np.allclose(arr1, arr1[0]) or np.allclose(arr2, arr2[0]):
                    joint_entropy_list.append(0.0)
                    continue

                range1 = np.max(arr1) - np.min(arr1)
                range2 = np.max(arr2) - np.min(arr2)
                unique_vals1 = len(np.unique(arr1))
                unique_vals2 = len(np.unique(arr2))
                if range1 < 1e-9 or range2 < 1e-9:
                    adjusted_bins = 2
                else:
                    adjusted_bins = min(max_bins, unique_vals1, unique_vals2)
                    adjusted_bins = max(2, adjusted_bins)

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    warnings.filterwarnings("ignore", category=UserWarning)
                    discretizer1 = create_safe_discretizer(adjusted_bins)
                    discretizer2 = create_safe_discretizer(adjusted_bins)
                    try:
                        arr1_disc = discretizer1.fit_transform(arr1.reshape(-1, 1)).flatten().astype(int)
                        arr2_disc = discretizer2.fit_transform(arr2.reshape(-1, 1)).flatten().astype(int)
                    except:
                        discretizer = create_safe_discretizer(2)
                        arr1_disc = discretizer.fit_transform(arr1.reshape(-1, 1)).flatten().astype(int)
                        arr2_disc = discretizer.fit_transform(arr2.reshape(-1, 1)).flatten().astype(int)

                joint_counts = np.zeros((adjusted_bins, adjusted_bins), dtype=int)
                for a, b in zip(arr1_disc, arr2_disc):
                    if a < adjusted_bins and b < adjusted_bins:
                        joint_counts[a, b] += 1
                joint_prob = joint_counts / len(arr1_disc)
                joint_entropy = -np.sum(joint_prob * np.log2(joint_prob + 1e-10))
                joint_entropy_list.append(joint_entropy)

        return np.mean(joint_entropy_list) if joint_entropy_list else 0.0

    def calculate_redundancy(self, feat1, feat2, sample_ratio=0.1, max_bins=5):
        h1 = self.calculate_entropy(feat1, sample_ratio, max_bins)
        h2 = self.calculate_entropy(feat2, sample_ratio, max_bins)
        joint_h = self.calculate_joint_entropy(feat1, feat2, sample_ratio, max_bins)
        return h1 + h2 - joint_h

    def save_metrics_to_excel(self, metrics_list):
        df = pd.DataFrame(metrics_list)
        excel_path = os.path.join(self.log_dir, "feature_metrics.xlsx")

        try:
            if os.path.exists(excel_path):
                existing_df = pd.read_excel(excel_path)
                df = pd.concat([existing_df, df], ignore_index=True)
            df.to_excel(excel_path, index=False)
            print(f"Features saved to {excel_path}")
        except Exception as e:
            print(f"Error saving features: {str(e)}")
