"""FedVAR base network, adapted from AnomalyCLIP (Zanella et al., CVIU 2024).

Inputs are pre-extracted CLIP ViT-B/16 frame features. The network re-centres image
and text features on a normality prototype, projects them onto learned anomaly
directions (selector / VTP module) and scores each frame with an axial temporal model.
"""

import pandas as pd
import torch
from dotmap import DotMap
from torch import nn

from fedvar.model.models.components.clip import clip
from fedvar.model.models.components.coop import PromptLearner
from fedvar.model.models.components.selector_model import SelectorModel
from fedvar.model.models.components.temporal_model import TemporalModel
from fedvar.model.models.components.text_encoder import TextEncoder


class FedVARNet(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

        config = DotMap(**kwargs)

        self.arch = config.arch
        self.labels_file = config.labels_file
        self.emb_size = config.emb_size
        self.depth = config.depth
        self.heads = config.heads
        self.dim_heads = config.dim_heads
        self.num_segments = config.num_segments
        self.seg_length = config.seg_length
        self.concat_features = config.concat_features
        self.normal_id = config.normal_id
        self.stride = config.stride
        self.select_idx_dropout_topk = config.select_idx_dropout_topk
        self.select_idx_dropout_bottomk = config.select_idx_dropout_bottomk
        self.ncrops = config.ncrops
        self.num_topk = config.num_topk
        self.num_bottomk = config.num_bottomk

        # The CLIP weights are downloaded to ~/.cache/clip on first use.
        clip_model, _ = clip.load(self.arch, device="cpu")
        clip_model.float()  # CLIP's default precision is fp16

        classes_df = pd.read_csv(self.labels_file)
        classnames = sorted(c for i, c in classes_df.values.tolist())

        self.embedding_dim = clip_model.ln_final.weight.shape[0]
        self.prompt_learner = PromptLearner(config, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.text_encoder = TextEncoder(clip_model)

        self.image_encoder = clip_model.visual
        self.token_embedding = clip_model.token_embedding

        self.selector_model = SelectorModel(
            classnames=classnames,
            normal_id=self.normal_id,
            logit_scale=clip_model.logit_scale,
            num_segments=self.num_segments,
            seg_length=self.seg_length,
            select_idx_dropout_topk=self.select_idx_dropout_topk,
            select_idx_dropout_bottomk=self.select_idx_dropout_bottomk,
            num_topk=self.num_topk,
            num_bottomk=self.num_bottomk,
        )

        additional_concat = len(classnames) - 1
        input_size = self.embedding_dim + additional_concat * self.concat_features
        output_size = 1  # abnormal / normal score per frame

        self.temporal_model = TemporalModel(
            input_size=input_size,
            emb_size=self.emb_size,
            output_size=output_size,
            heads=self.heads,
            dim_heads=self.dim_heads,
            depth=self.depth,
            num_segments=self.num_segments,
            seg_length=self.seg_length,
        )

    def forward(
        self,
        image_features,
        labels,
        ncentroid,
        segment_size=1,
        test_mode=False,
    ):
        ncentroid = ncentroid.to(image_features.device)

        if test_mode:
            b, ncrops, t, d = image_features.shape
            image_features = image_features.view(-1, t, d)

            text_features = self.get_text_features()

            # Scalar projections onto the (re-centred) anomaly directions
            similarity = self.selector_model(image_features, text_features, labels, ncentroid, test_mode)

            # Re-centre the frame features on the normality prototype
            image_features = image_features - ncentroid

            features = self.get_temporal_model_input(image_features, similarity)
            scores = self.temporal_model(features, segment_size, test_mode)

            similarity = similarity.repeat_interleave(self.stride, dim=0)
            scores = scores.repeat_interleave(self.stride, dim=0)
            scores = scores.view(-1)

            return similarity, scores

        b, ncrops, t, d = image_features.shape  # batch, ncrops, num_segments * seg_length, 512
        image_features = torch.squeeze(image_features)
        image_features = image_features.view(-1, d)

        text_features = self.get_text_features()  # num_classes, 512

        (
            logits,
            logits_topk,
            logits_bottomk,
            idx_topk_abn,
            idx_topk_nor,
            idx_bottomk_abn,
        ) = self.selector_model(image_features, text_features, labels, ncentroid, test_mode)

        # Re-centre the frame features on the normality prototype
        image_features = image_features - ncentroid

        features = self.get_temporal_model_input(image_features, logits)
        scores = self.temporal_model(features, segment_size, test_mode)
        scores = scores.view(-1)  # batch * num_segments * seg_length

        return (
            logits,
            logits_topk,
            scores,
            idx_topk_abn,
            idx_topk_nor,
            idx_bottomk_abn,
        )

    def get_text_features(self):
        prompts = self.prompt_learner()
        return self.text_encoder(prompts, self.tokenized_prompts)  # num_classes, 512

    def get_temporal_model_input(self, image_features, similarity):
        image_features = image_features.view(-1, image_features.shape[-1])
        if self.concat_features:
            return torch.cat((similarity, image_features), dim=-1)
        return image_features
