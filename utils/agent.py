import torch

import utils
from .other import device
from model import ACModel


class Agent:
    """An agent.

    It is able:
    - to choose an action given an observation,
    - to analyze the feedback (i.e. reward and done state) of its action."""

    def __init__(self, obs_space, action_space, model_dir,
                 argmax=False, num_envs=1, use_memory=False, use_text=False,
                 kernel_size=2, conv_depth=1, first_channel=16,
                 pooling_layer=1, pooling_type='max', conv_ac='sigmoid',
                 word_embedding_size=32, text_embedding_size=128, text_depth=1, dropout=0.0,
                 fusion_mode='cat', embedding_size=128, fusion_ac='sigmoid', hidden_size=64):
        obs_space, self.preprocess_obss = utils.get_obss_preprocessor(obs_space)
        self.acmodel = ACModel(obs_space, action_space, use_memory=use_memory, use_text=use_text,
                            kernel_size = kernel_size, conv_depth = conv_depth, first_channel = first_channel,
                            pooling_layer = pooling_layer, pooling_type = pooling_type, conv_ac = conv_ac,
                            word_embedding_size = word_embedding_size, text_embedding_size = text_embedding_size, text_depth = text_depth, dropout = dropout,
                            fusion_mode = fusion_mode, embedding_size = embedding_size, fusion_ac = fusion_ac, hidden_size = hidden_size
                            )
        self.argmax = argmax
        self.num_envs = num_envs

        if self.acmodel.recurrent:
            self.memories = torch.zeros(self.num_envs, self.acmodel.memory_size, device=device)

        self.acmodel.load_state_dict(utils.get_model_state(model_dir))
        self.acmodel.to(device)
        self.acmodel.eval()
        if hasattr(self.preprocess_obss, "vocab"):
            self.preprocess_obss.vocab.load_vocab(utils.get_vocab(model_dir))

    def get_actions(self, obss):
        preprocessed_obss = self.preprocess_obss(obss, device=device)

        with torch.no_grad():
            if self.acmodel.recurrent:
                dist, _, self.memories = self.acmodel(preprocessed_obss, self.memories)
            else:
                dist, _ = self.acmodel(preprocessed_obss)

        if self.argmax:
            actions = dist.probs.max(1, keepdim=True)[1]
        else:
            actions = dist.sample()

        return actions.cpu().numpy()

    def get_action(self, obs):
        return self.get_actions([obs])[0]

    def analyze_feedbacks(self, rewards, dones):
        if self.acmodel.recurrent:
            masks = 1 - torch.tensor(dones, dtype=torch.float, device=device).unsqueeze(1)
            self.memories *= masks

    def analyze_feedback(self, reward, done):
        return self.analyze_feedbacks([reward], [done])
