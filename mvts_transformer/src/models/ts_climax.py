"""
Code for the main models we are testing. Includes original MVTS Transformer, along with:
- Patching
- Variable aggregation
- Relative positional embeddings (offset biases)
- Absolute positional embeddings
- SeqPool + positional embeddings there

We use the following letters to annotate shapes:
B: batch (examples)
T_orig: timesteps in original data
T: timesteps after initial patching (i.e. number of patches)
P: patch size (timesteps in a single patch)
V: number of variables ("channels") in original data
D: 'channels' or embedding dimension for each timestep
H: number of heads
L: number of layers

"""


from typing import Optional, Any
import math

from models.ts_climax_rope import AttentionWithRoPE
import torch
import torch.nn as nn
import numpy as np
import copy
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn.modules import MultiheadAttention, Linear, Dropout, BatchNorm1d, TransformerEncoderLayer
from functools import lru_cache
from timm.models.vision_transformer import Block, PatchEmbed, trunc_normal_
import matplotlib.pyplot as plt
import os
import warnings

torch.cuda.empty_cache()

from models.ClimaX.pos_embed import (
    get_1d_sincos_pos_embed_from_grid,
    get_2d_sincos_pos_embed,
)
from utils import visualization_utils, utils

def model_factory(config, data):
    task = config['task']
    feat_dim = data.feature_df.shape[1]  # dimensionality of data features
    # data windowing is used when samples don't have a predefined length or the length is too long
    max_seq_len = config['data_window_len'] if config['data_window_len'] is not None else config['max_seq_len']
    if max_seq_len is None:
        try:
            max_seq_len = data.max_seq_len
        except AttributeError as x:
            print("Data class does not define a maximum sequence length, so it must be defined with the script argument `max_seq_len`")
            raise x

    if (task == "imputation") or (task == "transduction"):
        if config['model'] == 'climax_smooth':
            return TSTEncoder(config['d_model'], config['d_model'], config['num_heads'],
                              d_ff=config['dim_feedforward'], dropout=config['dropout'],
                              activation=config['activation'], n_layers=config['num_layers'])
    if (task == "classification") or (task == "regression"):
        # dimensionality of labels
        num_labels = len(
            data.class_names) if task == "classification" else data.labels_df.shape[1]
        
        # For HL-Gauss regression, output num_bins instead of num_labels
        if task == "regression" and config.get('regression_loss', 'mse') == 'hl_gauss':
            num_labels = config['hl_gauss_num_bins']
        
        if config['model'] == 'climax_smooth':
            return ClimaX(list([feat_dim]), device=config['device'], img_size=list(data.feature_df.shape), max_seq_len=max_seq_len, patch_size=config['patch_length'],
                          stride=config['stride'], embed_dim=config['d_model'], depth=config['num_layers'], decoder_depth=config['num_decoder_layers'],
                          num_heads=config['num_heads'], feedforward_dim=config['dim_feedforward'],
                          drop_rate=config['dropout'],
                          activation=config['activation'],
                          norm=config['normalization_layer'],
                          num_classes=num_labels, freeze=config['freeze'],
                          pos_encoding=config['pos_encoding'],
                          where_to_add_abspos=config['where_to_add_abspos'],
                          relative_pos_encoding=config['relative_pos_encoding'],
                          where_to_add_relpos=config['where_to_add_relpos'],
                          agg_vars=config['agg_vars'],
                          conv_transformer=config['conv_transformer'],
                          conv_projection=config['conv_projection'],
                          local_mask=config['local_mask'],
                          causal_mask=config['causal_mask'],
                          convit_slope=config['convit_slope'],
                          alibi_min_slope=config['alibi_min_slope'],
                          alibi_max_slope=config['alibi_max_slope'],
                          head_kinds=config.get('head_kinds', ''),
                         pool=config['pool'],
                         attention_type=config['attention_type'],
                         learnable_scale=config.get('learnable_scale', False),
                         old_scale=config.get('old_scale', False),
                         krause_sigma_init=config.get('krause_sigma_init', 1.0),
                         krause_top_k=config.get('krause_top_k', -1),
                         lambda_neutreno=config['lambda_neutreno'],
                          attn_scale=config['attn_scale'],
                          feat_scale=config['feat_scale'],
                          centered_attn=config['centered_attn'],
                          pre_norm=config['pre_norm'],
                          qkv_identity_init=config['qkv_identity_init'],
                          tied_qk=config['tied_qk'],
                          key_bias=config['key_bias'],
                          residual_weight=config['residual_weight'],
                          skip_out_proj=config.get('skip_out_proj', False),
                          attn_gate=config.get('attn_gate', False),
                          attn_gate_init=config.get('attn_gate_init', 1e-4),
                          head_gate=config.get('head_gate', False),
                          head_gate_init=config.get('head_gate_init', 0.0))
    else:
        raise ValueError("Model class for task '{}' does not exist".format(task))


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    raise ValueError(
        "activation should be relu/gelu, not {}".format(activation))

class ClimaX(nn.Module):
    """Implements the ClimaX model as described in the paper,
    https://arxiv.org/abs/2301.10343

    Args:
        default_vars (list): list of default variables to be used for training
        img_size (list): image size of the input data. [n_examples*T_orig, V]
        patch_size (int): patch size of the input data
        embed_dim (int): embedding dimension
        depth (int): number of transformer layers
        decoder_depth (int): number of decoder layers
        num_heads (int): number of attention heads
        mlp_ratio (float): ratio of mlp hidden dimension to embedding dimension
        drop_path (float): stochastic depth rate
        drop_rate (float): dropout rate
        norm: BatchNorm or LayerNorm
        activation: gelu or relu
        pos_encoding: ABSOLUTE positional encoding method (fixed, learnable, learnable_sin_init, none)
        relative_pos_encoding: RELATIVE positional encoding method (erpe, alibi, none)
        agg_vars: whether to use cross-variable attention (if False, lumps all variables into one token)
        local_mask: if set to a positive number, only allow attention between tokens that are at most this distance apart. If set to -1, no restriction.
        causal_mask (bool): if True, mask out attention matrix entries that are paying attention to "future" timesteps.
        lambda_neutreno, attn_scale, feat_scale, centered_attn: various attempts to mitigate oversmoothing, see options.py for details.
    """

    def __init__(
        self,
        default_vars,
        device,
        img_size=[32, 64],
        max_seq_len=1024,
        patch_size=2,
        stride=2,
        embed_dim=1024,
        depth=8,
        decoder_depth=2,
        num_heads=16,
        feedforward_dim=256,
        num_classes=0,
        freeze=False,
        mlp_ratio=4.0,
        drop_path=0.1,
        drop_rate=0.1,
        norm='BatchNorm',
        activation='gelu',
        pos_encoding='learnable_uniform_init',
        where_to_add_abspos='start_add',
        relative_pos_encoding='none',
        where_to_add_relpos='before',
        agg_vars=False,
        conv_transformer=False,
        conv_projection=False,
        local_mask=-1,
        causal_mask=False,
        pool="linear",
        convit_slope=1.0,
        alibi_max_slope=4.0,
        alibi_min_slope=0.25,
        head_kinds='',
        attention_type='dot',
        learnable_scale=False,
        old_scale=False,
        krause_sigma_init=1.0,
        krause_top_k=-1,
        lambda_neutreno=0.,
        attn_scale=False,
        feat_scale=False,
        centered_attn=False,
        pre_norm=False,
        qkv_identity_init=False,
        tied_qk=False,
        key_bias=False,
        residual_weight=False,
        skip_out_proj=False,
        attn_gate=False,
        attn_gate_init=1e-4,
        head_gate=False,
        head_gate_init=0.0,
    ):
        super().__init__()

        self.img_size = img_size  # Should be [n_examples*T_orig, V]
        self.patch_size = patch_size
        self.stride = stride
        self.default_vars = default_vars
        self.max_len = max_seq_len
        self.num_layers = depth
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.pos_encoding = pos_encoding
        self.where_to_add_abspos = where_to_add_abspos
        self.relative_pos_encoding = relative_pos_encoding
        self.where_to_add_relpos = where_to_add_relpos
        self.convit_slope = convit_slope
        self.alibi_max_slope = alibi_max_slope
        self.alibi_min_slope = alibi_min_slope
        self.head_kinds = head_kinds
        self.alibi_heads = num_heads
        self.agg_vars = agg_vars
        self.conv_transformer = conv_transformer
        self.device = device
        self.local_mask = local_mask
        self.causal_mask = causal_mask
        self.conv_projection = conv_projection
        self.pool = pool
        self.attention_type = attention_type
        self.learnable_scale = learnable_scale
        self.old_scale = old_scale
        self.krause_sigma_init = krause_sigma_init
        self.krause_top_k = krause_top_k
        self.lambda_neutreno = lambda_neutreno
        self.attn_scale = attn_scale
        self.feat_scale = feat_scale
        self.centered_attn = centered_attn
        self.pre_norm = pre_norm
        self.residual_weight = residual_weight
        self.skip_out_proj = skip_out_proj
        self.attn_gate = attn_gate
        self.attn_gate_init = attn_gate_init
        self.head_gate = head_gate
        self.head_gate_init = head_gate_init

        if self.where_to_add_abspos == "start_concat":
            content_embed_dim = embed_dim // 2
        else:
            content_embed_dim = embed_dim
        self.content_embed_dim = content_embed_dim

        if self.agg_vars:
            # Variable tokenization: create tokens for each variable, of size "patch_size"
            # Here we use the same embedding layer for all variables.
            # TODO: In Climax code, I think they use separate embedding layers for each input?
            # https://github.com/microsoft/ClimaX/blob/main/src/climax/arch.py 
            self.embed_layer = nn.Linear(patch_size, content_embed_dim)

            # Variable embedding to denote which variable each token belongs to
            # helps in aggregating variables
            self.var_embed = self.create_var_embedding(content_embed_dim)  # [V, D]

            # variable aggregation: a learnable query and a single-layer cross attention
            self.var_query = nn.Parameter(torch.zeros(1, 1, content_embed_dim), requires_grad=True)  # [1, 1, D]
            self.var_agg = nn.MultiheadAttention(content_embed_dim, num_heads, batch_first=True)
            seq_len = int((max_seq_len - patch_size) / stride + 1)

        elif self.conv_transformer:
            # Convolutional encoder
            self.embed_layer = ConvEmbed(patch_size, img_size[1], content_embed_dim,
                                         stride, padding=int(np.ceil((patch_size-stride)/2)),  # Ensures that num_patches (T) is num_timesteps/stride
                                         norm_layer=nn.BatchNorm1d)
            seq_len = int(max_seq_len // stride)
        else:
            self.embed_layer = nn.Linear(patch_size*img_size[1], content_embed_dim)  # Each patch has patch_size*num_variables (P*V) elements. Map to embed_dim (D).

            # Number of tokens (patches) in the time dimension (T)
            seq_len = int((max_seq_len - patch_size) / stride + 1)
        self.seq_len = seq_len

        # Set up positional embedding
        # Note: if absolute positional embedding is added inside the pooling attention,
        # the embedding size is equal to the number of heads. Otherwise it's the normal embedding dim.
        if where_to_add_abspos in ["pooling_before_softmax", "pooling_gating"]:
            if self.pool == "seqpool":
                absolute_emb_dim = 1
            else:
                absolute_emb_dim = num_heads
        else:
            absolute_emb_dim = content_embed_dim
        self.setup_absolute_posenc(pos_encoding, seq_len, absolute_emb_dim)
        self.setup_relative_posenc(relative_pos_encoding, seq_len, self.num_layers, num_heads)
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Define single encoder layer
        if self.conv_transformer:
            encoder_layer = ConvTransformerBlock(embed_dim, num_heads, patch_size,
                                                 feedforward_dim, drop_rate * (1.0 - freeze), attention_type=attention_type, learnable_scale=learnable_scale)
        else:
            encoder_layer = TransformerBatchNormEncoderLayer(
                embed_dim, num_heads, feedforward_dim, drop_rate * (1.0 - freeze), where_to_add_relpos=where_to_add_relpos,
                conv_projection=conv_projection, attention_type=attention_type, learnable_scale=learnable_scale, old_scale=old_scale,
                krause_sigma_init=krause_sigma_init, krause_top_k=krause_top_k,
                lambda_neutreno=lambda_neutreno, attn_scale=attn_scale, feat_scale=feat_scale, centered_attn=centered_attn, pre_norm=self.pre_norm,
                qkv_identity_init=qkv_identity_init, tied_qk=tied_qk, key_bias=key_bias, residual_weight=residual_weight, skip_out_proj=skip_out_proj,
                attn_gate=attn_gate, attn_gate_init=attn_gate_init)
        
        # Create TransformerEncoder with multiple layers
        self.transformer_encoder = TransformerEncoder(encoder_layer, depth)

        # Activation/dropout
        self.act = _get_activation_fn(activation)
        self.dropout1 = nn.Dropout(p=drop_rate)

        # TODO: Try not initializing weights and stick with default (Kaiming uniform)?
        self.initialize_weights()

        # Initialize pooling
        self.setup_pooling(embed_dim, num_heads, seq_len, num_classes)

        # MASKS: Create a mask that is 0 at valid entries, -inf at invalid entries. Shape is [T, T].
        # This will be ADDED to the relative position bias mask.
        self.invalid_mask = torch.zeros((seq_len, seq_len), device=self.device)
        if self.local_mask >= 0:
            # Local mask. Restrict which pairs of timesteps can pay attention to each other
            indices = torch.arange(0, seq_len, device=device)  # [T]
            distance_matrix = torch.abs(indices.reshape((1, -1)) - indices.reshape((-1, 1)))  # [T, T]
            self.invalid_mask[distance_matrix > self.local_mask] = float("-inf")

        if self.causal_mask:
            causal_mask = torch.nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)  # 0 for valid, -inf for invalid (future)
            self.invalid_mask += causal_mask

        # Per-head hard causal mask for --relative_pos_encoding erpe_headkinds_init: "ema"/"cummean"
        # heads are masked to the past only (true EMA / cumulative mean), "local"/"window" heads are
        # left bidirectional (unless --causal_mask is ALSO set, which still applies to every head via
        # self.invalid_mask above). This is a hard, non-learnable mask (added to attention logits, like
        # self.invalid_mask), not an initialization -- so it cannot be eroded by training.
        self.per_head_invalid_mask = None
        head_kind_list = getattr(self, "head_kind_list", None)
        if head_kind_list is not None:
            causal_heads = torch.tensor([kind in ("ema", "cummean") for kind in head_kind_list], device=device)
            if causal_heads.any():
                causal_mask_2d = torch.nn.Transformer.generate_square_subsequent_mask(seq_len).to(device)  # [T, T]
                self.per_head_invalid_mask = torch.where(
                    causal_heads.view(-1, 1, 1), causal_mask_2d.unsqueeze(0), torch.zeros_like(causal_mask_2d).unsqueeze(0)
                )  # [H, T, T]: causal_mask_2d for ema/cummean heads, all-zero (bidirectional) for local/window heads

        # Per-head-KIND gate (see --head_gate): one learnable scalar per distinct kind in --head_kinds
        # (e.g. local/ema/window/cummean), SHARED across all layers (head_kind_list is the same
        # partition in every layer). Applied inside Attention_Rel_Scl.forward, multiplying that head's
        # attn@V output before the heads are merged/projected -- see `head_gate_values` plumbing in
        # forward_encoder/TransformerEncoder/TransformerBatchNormEncoderLayer/Attention_Rel_Scl.
        self.kind_gate_param = None
        if self.head_gate:
            assert head_kind_list is not None, "--head_gate requires --relative_pos_encoding erpe_headkinds_init or erpe_headkinds_parametric"
            unique_kinds = sorted(set(head_kind_list))
            kind_to_idx = {kind: i for i, kind in enumerate(unique_kinds)}
            self.head_kind_names = unique_kinds  # for logging/inspection
            self.kind_gate_param = nn.Parameter(torch.full((len(unique_kinds),), float(self.head_gate_init)))
            self.register_buffer("head_to_kind_idx", torch.tensor([kind_to_idx[k] for k in head_kind_list], dtype=torch.long, device=device))


    def setup_relative_posenc(self, relative_pos_encoding, seq_len, num_layers, num_heads):
        """
        Setup relative positional encoding. Typically, for each layer we have
        a matrix of biases, with a value for each of the 2T-1 relative offsets
        between timesteps (and for each layer/head). Shape: [L (layers), 2T-1, H (heads)].

        The entire matrix is usually a learnable parameter (unless relative_pos_encoding
        is 'convit_half' or 'convit', for which we only allow 'linear decays from some peak', 
        with the slope/peak being learnable).
        """
        # Helper function for ALIBI
        def get_slopes(n):
            def get_slopes_power_of_2(n):
                start = (2**(-2**-(math.log2(n)-3)))
                ratio = start
                return [start*ratio**i for i in range(n)]

            if math.log2(n).is_integer():
                return get_slopes_power_of_2(n)                   #In the paper, we only train models that have 2^a heads for some a. This function has
            else:                                                 #some good properties that only occur when the input is a power of 2. To maintain that even
                closest_power_of_2 = 2**math.floor(math.log2(n))  #when the number of heads is not a power of 2, we use this workaround.
                return get_slopes_power_of_2(closest_power_of_2) + get_slopes(2*closest_power_of_2)[0::2][:n-closest_power_of_2]

        # RELATIVE POSITION ENCODING: adjustment to the attention matrix that depends
        # only on the relative offset between two timesteps. This can be added to the
        # attention matrix before softmax or after softmax (see `where_to_add_relpos`)
        self.relpos_temp = 1
        if "erpe" in relative_pos_encoding and relative_pos_encoding != "erpe_headkinds_parametric":
            # Bias table for each relative offset.
            # Relative offsets range from (T-1) to -(T-1), inclusive.
            # Thus, the table has shape [L, 2T-1, H] (since we have a bias for each layer and head).
            # Consider different initializations.
            if relative_pos_encoding == "erpe_zero_init":
                bias_table_init = torch.zeros(num_layers, 2*seq_len-1, num_heads)
            elif relative_pos_encoding == "erpe_uniform_init":
                bias_table_init = torch.zeros(num_layers, 2*seq_len-1, num_heads)
                nn.init.uniform_(bias_table_init, -0.02, 0.02)
            elif relative_pos_encoding == "erpe_alibi_init_fixedslopes":
                # ALIBI with hardcoded sloeps from the original paper
                # Calculate initial bias table using ALIBI linear functions for each head.
                # Note that the linear function is multiplying "slope" with absolute |distance|.
                slopes = torch.tensor(get_slopes(num_heads), device=self.device)*-1  # [H]
                bias_table_init = torch.zeros(2*seq_len-1, num_heads)
                bias_table_init[0:seq_len-1] = torch.arange(start=seq_len-1, end=0, step=-1, device=self.device).unsqueeze(1) * slopes
                bias_table_init[seq_len-1:] = torch.arange(start=0, end=seq_len, device=self.device).unsqueeze(1) * slopes

                # Duplicate for each layer
                bias_table_init = bias_table_init.repeat(num_layers, 1, 1)  # [L, 2T-1, H]
            elif relative_pos_encoding == "erpe_alibi_init":
                # ALIBI with custom slopes
                self.alibi_heads = num_heads
                log_slopes = torch.linspace(np.log2(self.alibi_max_slope), np.log2(self.alibi_min_slope), steps=self.alibi_heads, device=self.device)
                slopes = 2 ** log_slopes
                bias_table_init = torch.zeros(2*seq_len-1, num_heads)
                bias_table_init[0:seq_len-1] = torch.arange(start=seq_len-1, end=0, step=-1, device=self.device).unsqueeze(1) * slopes
                bias_table_init[seq_len-1:] = torch.arange(start=0, end=seq_len, device=self.device).unsqueeze(1) * slopes

                # Duplicate for each layer
                bias_table_init = bias_table_init.repeat(num_layers, 1, 1)  # [L, 2T-1, H]
            elif relative_pos_encoding == "erpe_convit_init":
                # Calculate initial bias with CONVIT linear decays for half of heads (remaining are zero init).
                bias_table_init = torch.zeros(2*seq_len-1, num_heads)
                self.convit_heads = num_heads  # (num_heads // 2) + 1
                self.convit_slopes = torch.tensor([self.convit_slope for i in range(self.convit_heads)], device=self.device)
                self.convit_intercepts = torch.zeros((self.convit_heads), device=self.device)
                self.convit_offsets = torch.tensor([0] + [-1 * (2.0 ** i) for i in range(self.convit_heads//2)] +
                                          [2.0 ** i for i in range(self.convit_heads//2 - 1)], device=self.device)
                convit_biases = -1.0 * self.convit_slopes * torch.abs(torch.arange(0, 2*self.seq_len-1, device=self.device).unsqueeze(1) - (self.seq_len-1+self.convit_offsets)) + self.convit_intercepts  # Distance to "focus pixel", [2T-1, H]
                bias_table_init[:, :self.convit_heads] = convit_biases
                # bias_table_init = torch.clamp(bias_table_init, min=-5)

                # Duplicate for each layer
                bias_table_init = bias_table_init.repeat(num_layers, 1, 1)  # [L, 2T-1, H]
            
            elif relative_pos_encoding == "erpe_convalibi_init":
                # Convit heads
                self.convit_heads = num_heads // 2
                self.convit_slopes = torch.tensor([self.convit_slope for i in range(self.convit_heads)], device=self.device)
                self.convit_intercepts = torch.zeros((self.convit_heads), device=self.device)
                if self.causal_mask:
                    self.convit_offsets = torch.tensor([i+1 for i in range(self.convit_heads)], device=self.device)
                else:
                    self.convit_offsets = torch.tensor([-1 * (2.0 ** i) for i in range(self.convit_heads//2)] +
                                                   [2.0 ** i for i in range(self.convit_heads//2)], device=self.device)
                                                   
                convit_biases = -1.0 * self.convit_slopes * torch.abs(torch.arange(0, 2*self.seq_len-1, device=self.device).unsqueeze(1) - (self.seq_len-1+self.convit_offsets)) + self.convit_intercepts  # Distance to "focus pixel", [2T-1, H]

                # Alibi heads
                self.alibi_heads = num_heads // 2

                # NOTE Modified watch out
                log_slopes = torch.linspace(0, -np.log2(seq_len/4), steps=self.alibi_heads, device=self.device)
                # log_slopes = torch.linspace(np.log2(self.alibi_max_slope), np.log2(self.alibi_min_slope), steps=self.alibi_heads, device=self.device)  # torch.linspace(0, -np.log2(seq_len/4), steps=self.alibi_heads, device=self.device)  # 
                self.alibi_slopes = 2 ** log_slopes
                self.alibi_intercepts = torch.zeros((self.alibi_heads), device=self.device)  # Always 0 for now
                self.alibi_offsets = torch.zeros((self.alibi_heads), device=self.device)
                alibi_biases = -1.0 * self.alibi_slopes * torch.abs(torch.arange(0, 2*self.seq_len-1, device=self.device).unsqueeze(1) - (self.seq_len-1+self.alibi_offsets)) + self.alibi_intercepts  # Distance to "zero", [2T-1, H]

                # Combine
                bias_table_init = torch.cat([convit_biases, alibi_biases], dim=1)  # [2T-1, H]

                # Duplicate for each layer
                bias_table_init = bias_table_init.repeat(num_layers, 1, 1)  # [L, 2T-1, H]

            elif relative_pos_encoding == "erpe_headkinds_init":
                # Per-head "kinds" (see --head_kinds). "ema" and "cummean" only have their intended
                # meaning (exponential moving average / cumulative mean of the PAST) when restricted to
                # non-future positions; "local" and "window" are well-defined either way. Rather than
                # requiring a global --causal_mask (which would also restrict "local"/"window" heads,
                # unnecessarily), each head's causal-ness is baked in per-head as a HARD, non-learnable
                # mask -- see `self.head_kind_list` / `self.per_head_invalid_mask` built below, after
                # this table. A bias of -lambda*|d| restricted to the past is then a true EMA, 0
                # restricted to the past is a true cumulative mean, a peaked bias at offset k copies
                # x_{t-k} (so x_t - x_{t-1} can be formed by the out-projection), and a box is a moving
                # average (centered, unless causally restricted, in which case it's trailing: t-K..t).
                # The table is learnable, so these are only initialisations.
                kinds = [(k.split(":")[0], int(k.split(":")[1])) for k in self.head_kinds.split(",") if k]
                assert sum(n for _, n in kinds) == num_heads, "--head_kinds counts must sum to --num_heads"
                dist = torch.arange(-(seq_len - 1), seq_len, device=self.device).float()  # i - j, [2T-1]
                cols = []
                self.head_kind_list = []  # length-H list of each head's kind, used below for per-head causal masking
                for kind, n in kinds:
                    for h in range(n):
                        self.head_kind_list.append(kind)
                        if kind == "local":    # peaked at offset h (h=0: current step, 1: previous step, ...)
                            # Only well-defined as "past-only" under --causal_mask (which also hard-masks
                            # this head to non-future positions below). Without it, offsets 0..n-1 would put
                            # every "local" head's bias peak at the current step or in the past, never the
                            # future -- an unintended asymmetry, since this head kind has no causal masking
                            # of its own (see per-head mask comment above). Center the offsets around 0 instead,
                            # matching how --convit_slope's own offsets split negative/positive when non-causal
                            # (see erpe_convalibi_init_clamped/_dilated above).
                            offset_h = h if self.causal_mask else (h - (n - 1) // 2)
                            cols.append(-1.0 * self.convit_slope * torch.abs(dist - offset_h))
                        elif kind == "lag":    # ROCKET-style dilations: peaked at offsets 0,1,2,4,8,.. (geometric)
                            # Like "local" (same --convit_slope sharpness, no per-head causal mask of its
                            # own), but the n heads' peaks cover lags up to 2^(n-2) instead of 0..n-1.
                            # Under --causal_mask the lags are into the past; otherwise alternate sides
                            # (0, +1, -1, +2, -2, +4, ...) so the set is symmetric.
                            if self.causal_mask:
                                offset_h = 0 if h == 0 else 2 ** (h - 1)
                            else:
                                offset_h = 0 if h == 0 else (1 if h % 2 else -1) * 2 ** ((h - 1) // 2)
                            cols.append(-1.0 * self.convit_slope * torch.abs(dist - offset_h))
                        elif kind == "ema":    # decay rates spread geometrically from 1 to ~4/T
                            lam = 2 ** (-np.log2(seq_len / 4) * (h / max(n - 1, 1)))
                            cols.append(-1.0 * lam * torch.abs(dist))
                        elif kind == "window":  # ~box of half-width 3*2^h (soft edge)
                            cols.append(-4.0 * F.relu(torch.abs(dist) - 3 * 2 ** h))
                        elif kind == "cummean":  # flat: uniform over the allowed (past) steps
                            cols.append(torch.zeros_like(dist))
                        else:
                            raise ValueError("unknown head kind " + kind)
                bias_table_init = torch.stack(cols, dim=1)  # [2T-1, H]
                bias_table_init = bias_table_init.repeat(num_layers, 1, 1)  # [L, 2T-1, H]

            elif relative_pos_encoding == "erpe_convalibi_init_clamped":
                # Same as above, except we set extremely low values to -5
                # Convit heads
                self.convit_heads = num_heads // 2
                self.convit_slopes = torch.tensor([self.convit_slope for i in range(self.convit_heads)], device=self.device)
                self.convit_intercepts = torch.zeros((self.convit_heads), device=self.device)
                if self.causal_mask:
                    self.convit_offsets = torch.tensor([i+1 for i in range(self.convit_heads)], device=self.device)
                else:
                    self.convit_offsets = torch.tensor([-1 * (2.0 ** i) for i in range(self.convit_heads//2)] +
                                                   [2.0 ** i for i in range(self.convit_heads//2)], device=self.device)
                convit_biases = -1.0 * self.convit_slopes * torch.abs(torch.arange(0, 2*self.seq_len-1, device=self.device).unsqueeze(1) - (self.seq_len-1+self.convit_offsets)) + self.convit_intercepts  # Distance to "focus pixel", [2T-1, H]

                # Alibi heads
                self.alibi_heads = num_heads // 2
                log_slopes = torch.linspace(np.log2(self.alibi_max_slope), np.log2(self.alibi_min_slope), steps=self.alibi_heads, device=self.device)
                self.alibi_slopes = 2 ** log_slopes
                self.alibi_intercepts = torch.zeros((self.alibi_heads), device=self.device)  # Always 0 for now
                self.alibi_offsets = torch.zeros((self.alibi_heads), device=self.device)
                alibi_biases = -1.0 * self.alibi_slopes * torch.abs(torch.arange(0, 2*self.seq_len-1, device=self.device).unsqueeze(1) - (self.seq_len-1+self.alibi_offsets)) + self.alibi_intercepts  # Distance to "zero", [2T-1, H]

                # Combine
                bias_table_init = torch.cat([convit_biases, alibi_biases], dim=1)  # [2T-1, H]
                bias_table_init = torch.clamp(bias_table_init, min=-10)

                # Duplicate for each layer
                bias_table_init = bias_table_init.repeat(num_layers, 1, 1)  # [L, 2T-1, H]

            elif relative_pos_encoding == "erpe_convalibi_init_dilated":
                # Convit heads
                self.convit_heads = num_heads // 2
                DILATIONS = torch.tensor([2**i for i in range(num_layers)], device=self.device)[:, None, None]  # [L, 1 (T), 1 (H)]
                self.convit_slopes = torch.ones((1, 1, self.convit_heads), device=self.device) * self.convit_slope  # [1 (L), 1 (T), H]
                self.convit_intercepts = torch.zeros((1, 1, self.convit_heads), device=self.device)  # [1 (L), 1 (T), H]
                if self.causal_mask:
                    self.convit_offsets = torch.tensor([i+1 for i in range(self.convit_heads)], device=self.device)[None, None, ...]  # [1 (L), 1 (T), H]
                else:
                    self.convit_offsets = torch.tensor([-i-1 for i in range(self.convit_heads//2)] +
                                                       [i+1 for i in range(self.convit_heads//2)], device=self.device)[None, None, ...]
                self.convit_offsets = self.convit_offsets * DILATIONS
                self.convit_slopes = self.convit_slopes / DILATIONS
                convit_biases = -1.0 * self.convit_slopes * torch.abs(torch.arange(-self.seq_len+1, self.seq_len, device=self.device)[None, :, None] - self.convit_offsets) + self.convit_intercepts  # Distance to "focus pixel", [L, 2T-1, H]

                # Alibi heads
                self.alibi_heads = num_heads // 2
                log_slopes = torch.linspace(np.log2(self.alibi_max_slope), np.log2(self.alibi_min_slope), steps=self.alibi_heads, device=self.device)[None, None, :]  # [1 (L), 1(T), H]
                self.alibi_slopes = 2 ** log_slopes
                self.alibi_slopes = self.alibi_slopes / DILATIONS
                self.alibi_intercepts = torch.zeros((self.alibi_heads), device=self.device)[None, None, :]  # [1 (L), 1 (T), H]
                self.alibi_offsets = torch.zeros((self.alibi_heads), device=self.device)[None, None, :]  # [1 (L), 1 (T), H]
                alibi_biases = -1.0 * self.alibi_slopes * torch.abs(torch.arange(-self.seq_len+1, self.seq_len, device=self.device)[None, :, None] - self.alibi_offsets) + self.alibi_intercepts  # Distance to "zero", [1, 2T-1, H]

                # Combine
                bias_table_init = torch.cat([convit_biases, alibi_biases], dim=2)  # [L, 2T-1, H]
                bias_table_init = torch.clamp(bias_table_init, min=-100)

            # Define a parameter table of relative position bias
            self.relative_bias_table = nn.Parameter(bias_table_init, requires_grad=True)  # Relative offsets range from (T-1) to -(T-1), inclusive. Shape: [L, 2T-1, H]
            self.relpos_temp = nn.Parameter(torch.ones((num_layers, 1, num_heads)))  # Temperature for relative positional softmax (divide pre-softmax by this value). [L, 1, H] so relative_bias_table can be divided by this.

            # The attention matrix will have shape [T, T].
            # For entry (i, j), we want to look up the appropriate index in relative_bias_table,
            # which will be (i - j) + seq_len - 1. "relative_coords" does this lookup.
            coords_t = torch.arange(seq_len, device=self.device)
            relative_coords = coords_t[:, None] - coords_t[None, :]  # [T, T]. Each entry (i, j) contains (i - j)
            relative_coords += seq_len - 1  # shift to start from 0. Each entry (i, j) contains (i - j) + T - 1
            self.register_buffer("relative_coords", relative_coords)

        elif relative_pos_encoding == "erpe_headkinds_parametric":
            # Same head-kind closed-form formulas as erpe_headkinds_init (local/ema/window/cummean),
            # but instead of baking them into a static table that becomes a fully free [L,2T-1,H]
            # nn.Parameter, we keep ONLY the formula's shape parameter (slope/decay-rate/half-width)
            # as a learnable scalar PER HEAD PER LAYER, and recompute the bias table fresh from the
            # formula on EVERY forward pass (see forward_encoder) -- mirrors how "convit"/"convit_half"
            # above already do this for their own (different) formula. Benefits vs. the free-table
            # version: (1) ~1 learnable param per head instead of O(T) -- much less capacity to
            # overfit on small datasets; (2) every training example updates the SAME shared parameter
            # that determines the bias at ALL offsets for that head, instead of only the few offsets
            # a given batch happens to exercise; (3) the bias is STRUCTURALLY smooth (cannot develop
            # arbitrary jumps no matter how hard the task loss pushes), rather than smooth-by-penalty
            # with a lambda to tune. "cummean" has no shape parameter: a TRUE cumulative mean needs a
            # flat (zero) bias over the allowed past -- there's nothing to learn (and a constant
            # per-head level would have no effect after softmax anyway).
            kinds = [(k.split(":")[0], int(k.split(":")[1])) for k in self.head_kinds.split(",") if k]
            assert sum(n for _, n in kinds) == num_heads, "--head_kinds counts must sum to --num_heads"
            self.head_kind_list = []  # length-H list of each head's kind (reused by --head_gate / per-head causal masking)
            fixed_offset, init_shape = [], []  # per-head: structural constant (fixed), shape-param init (learnable)
            for kind, n in kinds:
                for h in range(n):
                    self.head_kind_list.append(kind)
                    if kind == "local":       # bias = -slope * |dist - offset|, peaked at `offset`
                        # Same non-causal asymmetry fix as erpe_headkinds_init above: offsets 0..n-1 are
                        # past/present-only, which is only intentional under --causal_mask.
                        fixed_offset.append(float(h) if self.causal_mask else float(h - (n - 1) // 2))
                        init_shape.append(self.convit_slope)
                    elif kind == "ema":       # bias = -lam * |dist|, lam = shape param (decay rate)
                        lam = 2 ** (-np.log2(seq_len / 4) * (h / max(n - 1, 1)))
                        fixed_offset.append(0.0)
                        init_shape.append(lam)
                    elif kind == "window":    # bias = -4 * relu(|dist| - half_width), half_width = shape param
                        fixed_offset.append(0.0)
                        init_shape.append(float(3 * 2 ** h))
                    elif kind == "cummean":   # bias = 0 (flat), no shape param used
                        fixed_offset.append(0.0)
                        init_shape.append(0.0)
                    else:
                        raise ValueError("unknown head kind " + kind)
            self.register_buffer("headkind_is_local", torch.tensor([k == "local" for k in self.head_kind_list], device=self.device))
            self.register_buffer("headkind_is_ema", torch.tensor([k == "ema" for k in self.head_kind_list], device=self.device))
            self.register_buffer("headkind_is_window", torch.tensor([k == "window" for k in self.head_kind_list], device=self.device))
            self.register_buffer("headkind_offset", torch.tensor(fixed_offset, device=self.device, dtype=torch.float32))  # [H], fixed
            self.register_buffer("headkind_dist", torch.arange(-(seq_len - 1), seq_len, device=self.device).float())  # [2T-1]
            self.headkind_shape_param = nn.Parameter(
                torch.tensor(init_shape, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(num_layers, 1), requires_grad=True
            )  # [L, H], learnable
            self.relpos_temp = nn.Parameter(torch.ones((num_layers, 1, num_heads)))

            coords_t = torch.arange(seq_len, device=self.device)
            relative_coords = coords_t[:, None] - coords_t[None, :]
            relative_coords += seq_len - 1
            self.register_buffer("relative_coords", relative_coords)

        elif relative_pos_encoding == "convit":
            # ConViT-style relative position encoding. Because time-series are 1D (instead of 2D images),
            # we can simplify so that we just learn offset, intercept, and slope of linearly decaying functions
            # centered around a "focus point". These are used to construct the relative position bias table.
            assert num_heads % 2 == 0, "Assuming an even number of heads in convit_half relative position encoding"
            self.convit_heads = num_heads

            # Convit heads are initialized to focus attention around `convit_offsets`, with peak
            # intensity `convit_intercepts` and decay `convit_slopes`
            convit_slopes = torch.tensor([self.convit_slope for i in range(self.convit_heads)], device=self.device)
            convit_intercepts = torch.zeros((self.convit_heads), device=self.device)
            convit_offsets = torch.tensor([-1 * ((2.0 ** i) - 0.5) for i in range(self.convit_heads//2)] +
                                          [(2.0 ** i) - 0.5 for i in range(self.convit_heads//2)], device=self.device)

            # Repeat for each layer. These have shape [L, H]
            self.convit_slopes = nn.Parameter(convit_slopes.repeat(num_layers, 1), requires_grad=True)
            self.convit_intercepts = nn.Parameter(convit_intercepts.repeat(num_layers, 1), requires_grad=True)
            self.convit_offsets = nn.Parameter(convit_offsets.repeat(num_layers, 1), requires_grad=True)

            # For each entry in the attention matrix, store the matching index in relative_bias_table
            coords_t = torch.arange(seq_len, device=self.device)
            relative_coords = coords_t[:, None] - coords_t[None, :]  # [T, T]. Each entry (i, j) contains (i - j)
            relative_coords += seq_len - 1  # shift to start from 0
            self.register_buffer("relative_coords", relative_coords)

        elif relative_pos_encoding == "convit_half":
            # Half-ConViT relative position encoding. Some heads will be initialized to behave like ConViT,
            # with attention focused on a specific offset and decaying from there. Here, the offset,
            # slope, and intercept are all learnable. Other heads will be randomly initialized and
            # fully learnable (like ERPE).
            assert num_heads % 2 == 0, "Assuming an even number of heads in convit_half relative position encoding"
            self.convit_heads = (num_heads // 2) + 1
            self.normal_heads = num_heads - self.convit_heads

            # Normal heads have purely learnable relative positional embeddings
            self.normal_biases = nn.Parameter(torch.zeros(num_layers, 2*seq_len-1, self.normal_heads), requires_grad=True)  # Relative offsets range from (T-1) to -(T-1), inclusive

            # Convit heads are initialized to focus attention around `convit_offsets`, with peak
            # intensity `convit_intercepts` and decay `convit_slopes`
            convit_slopes = torch.tensor([self.convit_slope for i in range(self.convit_heads)], device=self.device)
            convit_intercepts = torch.zeros((self.convit_heads), device=self.device)
            convit_offsets = torch.tensor([0] + [-1 * (3.0 ** i) for i in range(self.convit_heads//2)] +
                                          [3.0 ** i for i in range(self.convit_heads//2 - 1)], device=self.device)

            # Repeat for each layer. These have shape [L, H]
            self.convit_slopes = nn.Parameter(convit_slopes.repeat(num_layers, 1), requires_grad=True)
            self.convit_intercepts = nn.Parameter(convit_intercepts.repeat(num_layers, 1), requires_grad=True)
            self.convit_offsets = nn.Parameter(convit_offsets.repeat(num_layers, 1), requires_grad=True)

            # For each entry in the attention matrix, store the matching index in relative_bias_table
            coords_t = torch.arange(seq_len, device=self.device)
            relative_coords = coords_t[:, None] - coords_t[None, :]  # [T, T]. Each entry (i, j) contains (i - j)
            relative_coords += seq_len - 1  # shift to start from 0
            self.register_buffer("relative_coords", relative_coords)

        elif relative_pos_encoding == "alibi":
            # FIXED bias for relative offsets. Each head has a different function.
            # Code from https://github.com/ofirpress/attention_with_linear_biases/issues/5

            # For each entry in the attention matrix, store the matching index in relative_bias_table
            coords_t = torch.arange(seq_len, device=self.device)
            relative_coords = torch.abs(coords_t[:, None] - coords_t[None, :])  # [T, T]. Each entry (i, j) contains ABS|i-j|. Note that this is different from the above eRPE approach.
            self.register_buffer("relative_coords", relative_coords)

            self.slopes = torch.tensor(get_slopes(num_heads), device=self.device)*-1  # [num_heads]
            self.alibi = self.slopes.unsqueeze(1).unsqueeze(1) * self.relative_coords  # Broadcasting: [H, 1, 1] * [T, T] -> [H, T, T]


    def setup_pooling(self, embed_dim, num_heads, seq_len, num_classes):
        """
        Set up pooling
        self should have attributes 'pool' and 'where_to_add_abspos'. Options are explained in options.py.
        """
        # Input dim to pooling: if concatenating positional embedding right before pool, multiply by 2
        pool_input_dim = 2 * embed_dim if self.where_to_add_abspos == "before_pool_concat" else embed_dim
        if self.pool == "seqpool":
            self.attention_pool = nn.Linear(pool_input_dim, 1)
            self.pool_temp = nn.Parameter(torch.ones(1))
            self.fc = nn.Sequential(
                nn.Linear(pool_input_dim, embed_dim),
                # Rearrange('b t d -> b d t'),  # Batch norm requires [B, D, T]
                # nn.BatchNorm1d(embed_dim),
                # Rearrange('b d t -> b t d'),
                nn.ReLU(),
                nn.Linear(embed_dim, num_classes)
            )      
        elif self.pool in ["seqpool_multihead", "seqpool_multihead_smoothed"]:
            self.attention_pool = nn.Sequential(
                nn.Linear(pool_input_dim, embed_dim),
                # Rearrange('b t d -> b d t'),  # Batch norm requires [B, D, T]
                # nn.BatchNorm1d(embed_dim),  # NOTE added this BatchNorm, trying to prevent too extreme values in attention pooling
                # Rearrange('b d t -> b t d'),
                nn.ReLU(),
                nn.Linear(embed_dim, num_heads)
            )
            self.pool_temp = nn.Parameter(torch.ones(num_heads))
            self.fc = nn.Sequential(
                nn.Linear(pool_input_dim*num_heads, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, num_classes)
            )
        elif self.pool == "seqpool_grouped":
            # Like seqpool_multihead, but head h pools only the h-th group of pool_dim/H channels, so the
            # concatenated pooled vector is [pool_dim] instead of [H*pool_dim]: the fc input (the bulk of
            # the parameters in seqpool_multihead) is H times smaller.
            assert pool_input_dim % num_heads == 0, "seqpool_grouped needs pool dim divisible by num_heads"
            self.attention_pool = nn.Sequential(
                nn.Linear(pool_input_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, num_heads)
            )
            self.pool_temp = nn.Parameter(torch.ones(num_heads))
            self.fc = nn.Sequential(
                nn.Linear(pool_input_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, num_classes)
            )
        elif self.pool == "seqpool_multihead_fc1":
            self.attention_pool = nn.Sequential(
                nn.Linear(pool_input_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, num_heads)
            )
            self.pool_temp = nn.Parameter(torch.ones(num_heads))
            self.fc = nn.Linear(pool_input_dim*num_heads, num_classes)
        elif self.pool == "seqpool_cls":
            self.pool_query = nn.Parameter(torch.randn(pool_input_dim), requires_grad=True)
            self.pool_key = nn.Linear(pool_input_dim, pool_input_dim)
            self.pool_value = nn.Linear(pool_input_dim, pool_input_dim)
            self.pool_temp = nn.Parameter(torch.ones(num_heads))
            self.fc = nn.Sequential(
                nn.Linear(pool_input_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, num_classes)
            )        
        elif self.pool == "average":
            self.fc = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(pool_input_dim, num_classes)
            )
        elif self.pool == "average_max":
            self.avg_pool = nn.AdaptiveAvgPool1d(1)
            self.max_pool = nn.AdaptiveMaxPool1d(1)
            self.fc = nn.Sequential(
                nn.Linear(pool_input_dim*2, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, num_classes)
            )
        elif self.pool == "linear":
            self.fc = nn.Sequential(
                nn.Flatten(),  # Default converts to [B, T*D]
                nn.Linear(pool_input_dim * seq_len, num_classes)
            )
        else:
            raise ValueError("invalid pool")

        # Pooling gating if applicable
        if self.where_to_add_abspos == "pooling_gating":
            self.pooling_gating_param = nn.Parameter(torch.ones(num_heads))  # torch.cat([-torch.ones(num_heads//2), torch.ones(num_heads//2)]))


    def initialize_weights(self):
        # NOTE: pos_embed initialization is moved to setup_pos_embed
        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # nn.init.xavier_uniform_(m.weight)  # TODO
            # trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    def create_var_embedding(self, dim):
        # number of variables x embedding dim: [V, D]
        var_embed = nn.Parameter(torch.zeros(self.img_size[1], dim), requires_grad=True)

        # Initialize with sincos, not sure if this is correct
        sincos = get_1d_sincos_pos_embed_from_grid(var_embed.shape[-1], np.arange(self.img_size[1]))
        var_embed.data.copy_(torch.from_numpy(sincos).float())
        return var_embed


    def aggregate_variables(self, x: torch.Tensor):
        """
        Input x: [B, V, T, D]
        Returns: [B, T, D]
        """
        b, _, t, _ = x.shape
        x = rearrange(x, "b v t d -> (b t) v d")  # Permute/reshape to [B*T, V, D]

        # self.var_query: [1, 1, D]
        var_query = self.var_query.repeat_interleave(x.shape[0], dim=0)  # [B*T, 1, D]. The query only has 1 variable.

        # Pass query, key, value through var_agg (MultiheadAttention)
        x, _ = self.var_agg(var_query, x, x)  # [B*T, 1, D]  # Aggregate variables' embeddings, based on how similar each variable in "x" is to the query embedding
        x = rearrange(x, '(b t) 1 d -> b t d', t=t)  
        return x


    def forward_encoder(self, x: torch.Tensor, plot_dir: str = None):
        """
        Initial part of the forward method, including the patching, positional encoding setup, Transformer encoder
        Input: x: [B, T_orig, V]
        Returns x: [B, T, D]. attn_weights: [B, L*H, T, T]
        """

        # Tokenization
        if self.agg_vars:
            # Tokenize each variable separately. Each patch contains one variable, P timesteps.
            x = rearrange(x, "b t_orig v -> b v t_orig")  # [B, V, T_orig]
            x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)  # [B, V, T, P]
            x = self.embed_layer(x)  # [B, V, T, D]

            # add variable embedding
            var_embed = self.var_embed  # [V, D]
            var_embed = var_embed.unsqueeze(0).unsqueeze(2)  # [1, V, 1, D]
            x = x + var_embed  # [B, V, T, D]

            # variable aggregation
            x = self.aggregate_variables(x)  # [B, T, D]

        elif self.conv_transformer:
            x = rearrange(x, "b t_orig v -> b v t_orig")  # [B, V (variables), T_orig (original timesteps)]
            x = self.embed_layer(x)  # [B, D (embed_dim), T (num_patches)]
            x = rearrange(x, "b d t -> b t d")  # [B, T, D]
        else:
            if self.patch_size != 1 or self.stride != 1:
                # Patching
                x = rearrange(x, "b t_orig v -> b v t_orig")
                x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride) # [B, V, T (num_patches), P (patch_size)]
                x = rearrange(x, "b v t p -> b t (v p)")  # [B, T, V*P]
            
            if self.old_scale:
                x = self.embed_layer(x)
            else:
                x = self.embed_layer(x) * math.sqrt(self.content_embed_dim)  # [B, T, D]. TODO Changed to match ts_transformer

        # Add ABSOLUTE pos embedding if using.
        # At this point, X should be [B, T, D], and pos_embed should be [T, D]. (T = number of patches along time dimension)
        if self.pos_embed is not None and self.where_to_add_abspos == "start_add":
            # CURRENT: add the positional embedding
            x = x + self.pos_embed
            x = self.pos_drop(x)
        elif self.pos_embed is not None and self.where_to_add_abspos == "start_concat":
            # Repeat pos embed along batch dimension, then concatenate along embedding dimension
            x = torch.cat((x, self.pos_embed.unsqueeze(0).repeat_interleave(x.shape[0], dim=0)), dim=2)  # [B, T, D]

        # Construct mask for relative positional encoding.
        offset_mask = None
        if "erpe" in self.relative_pos_encoding and self.relative_pos_encoding != "erpe_headkinds_parametric":
            # self.relative_bias_table: [L (layers), 2T-1, H (heads)]
            # self.relative_coords: [T, T] - ID of offset between timesteps
            # To construct relative embedding matrix, flatten the "offset matrix" (relative_coords),
            # and use these as indices into the relative bias table.
            # Then reshape to construct the real bias matrix (same shape as attention matrix)
            num_heads = self.relative_bias_table.shape[2]

            # Divide biases by "temp", and clamp out extreme values
            biases = self.relative_bias_table / self.relpos_temp  # self.relpos_temp has shape [L, 1, H] so broadcasting works
            biases = torch.clamp(biases, min=-1000, max=1000)  # Prevent values from getting too extreme
            flattened_indices = self.relative_coords.flatten()  # [T*T]
            offset_mask = biases.index_select(dim=1, index=flattened_indices) # [L, T*T, H]
            offset_mask = rearrange(offset_mask, 'l (t0 t1) h -> l h t0 t1', t0=self.seq_len)  # [L, H, T, T]
            offset_mask = offset_mask.repeat((1, x.shape[0], 1, 1))  # [L, B*H, T, T]

        elif self.relative_pos_encoding == "erpe_headkinds_parametric":
            # Recompute the bias table fresh from the current (few) learnable shape parameters --
            # see setup_relative_posenc for the formulas/rationale. Mirrors convit's forward-time
            # recomputation just below.
            dist = self.headkind_dist.view(1, -1, 1)              # [1, 2T-1, 1]
            offset = self.headkind_offset.view(1, 1, -1)           # [1, 1, H]
            shape = self.headkind_shape_param.unsqueeze(1)          # [L, 1, H]
            local_vals = -shape * (dist - offset).abs()            # peaked at `offset`
            ema_vals = -shape * dist.abs()                         # exponential-style decay, rate = shape
            window_vals = -4.0 * F.relu(dist.abs() - shape)        # box of learnable half-width = shape
            bias_table = torch.zeros_like(local_vals)              # cummean heads stay flat (0)
            bias_table = torch.where(self.headkind_is_local.view(1, 1, -1), local_vals, bias_table)
            bias_table = torch.where(self.headkind_is_ema.view(1, 1, -1), ema_vals, bias_table)
            bias_table = torch.where(self.headkind_is_window.view(1, 1, -1), window_vals, bias_table)
            self.relative_bias_table = bias_table  # [L, 2T-1, H]

            num_heads = self.relative_bias_table.shape[2]
            biases = self.relative_bias_table / self.relpos_temp
            biases = torch.clamp(biases, min=-1000, max=1000)
            flattened_indices = self.relative_coords.flatten()  # [T*T]
            offset_mask = biases.index_select(dim=1, index=flattened_indices)  # [L, T*T, H]
            offset_mask = rearrange(offset_mask, 'l (t0 t1) h -> l h t0 t1', t0=self.seq_len)  # [L, H, T, T]
            offset_mask = offset_mask.repeat((1, x.shape[0], 1, 1))  # [L, B*H, T, T]

        elif self.relative_pos_encoding == "convit":
            # Set up bias table
            # Construct a tensor of all offsets, ranging from [-T+1, T-1]. Unsqueeze to shape [2T-1, 1, 1]
            rel_offsets = torch.arange(-self.seq_len+1, self.seq_len, device=self.device).unsqueeze(1).unsqueeze(2)

            # convit_slopes, convit_offsets, convit_intercepts have shape [L, H].
            # When we subtract from rel_offsets, the result will have shape [2T-1, L, H]
            bias_table = -1.0 * self.convit_slopes * torch.abs(rel_offsets - self.convit_offsets) + self.convit_intercepts # Distance to "focus pixel", [2T-1, H_convit]
            self.relative_bias_table = rearrange(bias_table, 't l h -> l t h')  # relative_bias_table: [L, 2T-1, H]
            if plot_dir is not None:
                print("CONVIT: Offset", self.convit_offsets, "Intercepts", self.convit_intercepts, "Slope", self.convit_slopes)

            # Compute the actual offset matrix
            num_heads = self.relative_bias_table.shape[1]
            flattened_indices = self.relative_coords.flatten()  # [T*T]
            offset_mask = self.relative_bias_table.index_select(dim=1, index=flattened_indices) # [L, T*T, H]
            offset_mask = rearrange(offset_mask, 'l (t0 t1) h -> l h t0 t1', t0=self.seq_len)  # [L. H, T, T]
            offset_mask = offset_mask.repeat((1, x.shape[0], 1, 1))  # [L, B*H, T, T]

        elif self.relative_pos_encoding == "convit_half":
            # Set up bias table
            convit_biases = -1.0 * self.convit_slopes * torch.abs(torch.arange(0, 2*self.seq_len-1, device=self.device).unsqueeze(0).unsqueeze(2) - (self.seq_len-1+self.convit_offsets)) + self.convit_intercepts # Distance to "focus pixel", [2T-1, H_convit]
            bias_table = torch.cat([self.normal_biases, convit_biases], dim=2)
            self.relative_bias_table = bias_table
            if plot_dir is not None:
                print("CONVIT: Offset", self.convit_offsets, "Intercepts", self.convit_intercepts, "Slope", self.convit_slopes)

            # Compute the actual offset matrix
            num_heads = self.relative_bias_table.shape[2]
            flattened_indices = self.relative_coords.flatten()  # [T*T]
            offset_mask = self.relative_bias_table.index_select(dim=1, index=flattened_indices).reshape(self.num_layers, self.seq_len, self.seq_len, num_heads)  # [L, T, T, H]
            offset_mask = rearrange(offset_mask, 'l t0 t1 h -> l h t0 t1')  # [L, H, T, T]
            offset_mask = offset_mask.repeat((1, x.shape[0], 1, 1))  # [L, B*H, T, T]

        elif self.relative_pos_encoding == "alibi":
            # self.alibi: [H, T, T]
            offset_mask = self.alibi.repeat((self.num_layers, x.shape[0], 1, 1))  # Repeat along the layer and batch dimension: TransformerEncoder expects mask to be [L, B*H, T, T]

        # # If some positions are not allowed to attend, set those mask entries to -inf
        # NOTE Doesn't work with after_gating!!!
        if self.invalid_mask is not None:
            if offset_mask is None:
                offset_mask = torch.zeros((self.num_layers, x.shape[0]*self.num_heads, self.seq_len, self.seq_len), device=self.device)
            offset_mask += self.invalid_mask  # offset_mask is [L, B*H, T, T]. invalid_mask is shape [T, T], which adds -inf if the position is invalid, zero otherwise.

        if self.per_head_invalid_mask is not None:
            if offset_mask is None:
                offset_mask = torch.zeros((self.num_layers, x.shape[0]*self.num_heads, self.seq_len, self.seq_len), device=self.device)
            # self.per_head_invalid_mask is [H, T, T]; repeat along the batch dim to match the [B*H, ...]
            # layout built above (B copies of the H-block, in that order -- see the `.repeat((1, x.shape[0], 1, 1))`
            # calls above), then it broadcasts against offset_mask's leading L dim.
            offset_mask += self.per_head_invalid_mask.repeat((x.shape[0], 1, 1))

        #     # If there is no relative position offset mask, create one from the
        #     # invalid mask with shape [L, B*H, T, T]. At each layer, the mask is True
        #     # at positions that are NOT ALLOWED to attend (too far).
        #     offset_mask = torch.zeros((self.num_layers, x.shape[0]*self.num_heads, self.seq_len, self.seq_len))
        #     offset_mask[:, :, self.invalid_mask] = float("-inf")
        # else:
        #     # Note: invalid_mask has shape [T, T], but offset_mask computed from
        #     # relative dimension is of shape [L, B*H, T, T]
        #     offset_mask[:, :, self.invalid_mask] = float("-inf")

        # Per-head-kind gate (see --head_gate): gather each head's shared kind-gate value into [H],
        # differentiable so gradients flow back into self.kind_gate_param.
        head_gate_values = None
        if self.head_gate and self.kind_gate_param is not None:
            head_gate_values = self.kind_gate_param[self.head_to_kind_idx]  # [H]

        # Pass through encoder
        x, attn_weights, embeddings_layers = self.transformer_encoder(x, masks=offset_mask, plot_dir=plot_dir, head_gate_values=head_gate_values)  # x: [B, T, D]. attn_weights: [L, B, H, T, T], embeddings_layers: [L, B, T, D]
        return x, attn_weights, embeddings_layers


    def forward(self, x, plot_dir=None, return_embeddings=False):
        """Forward pass through the model.

        Args:
            x: `[B, T_orig, V]` shape.
            plot_dir: if provided, plot attention matrices and distances between timestep feature vectors at each layer.
            return_embeddings: if True, also return embeddings_layers for oversmoothing analysis.
        Returns:
            preds (torch.Tensor): `[B]` shape. Predicted output.
            attn_weights_enc: [L, B, H, T, T] attention weights.
            pooling_attn: pooling attention weights.
            embeddings_layers (optional): [L+1, B, T, D] embeddings at start and after each layer.
        """

        # ENCODER forward pass
        preds, attn_weights_enc, embeddings_layers = self.forward_encoder(x, plot_dir=plot_dir)  # preds: [B, T, D], attn_weights_enc: [L, B, H, T, T], embeddings_layers: [L+1, B, T, D]

        # Pooling
        preds, pooling_attn = self.forward_pooling(preds)

        # Save attention in case we use it for regularization later
        self.attn_matrices = attn_matrices = rearrange(attn_weights_enc, "l b h t0 t1 -> b (l h) t0 t1")  # Reshape to [B, L*H (num matrices), T, T]
        self.pooling_attn = pooling_attn
        self.embeddings_layers = embeddings_layers  # Save for potential external access

        if plot_dir is not None:
            # ALL VISUALIZATIONS of timestep distances/similarities, positional encodings, and
            # attention matrices. Exception: attention breakdown is in Attention_Rel_Scl.forward()
            # torch_rng = torch.Generator(device=self.device).manual_seed(0)  # Don't make random state depend on plotting
            # numpy_rng = np.random.default_rng(seed=0)  # Don't make random state depend on plotting

            # Plot an example input and distances between timesteps (just for comparison with later)
            orig_input = x.detach().cpu()  # [B, T_orig, V]
            visualization_utils.plot_time_series(orig_input[0, :, :].numpy(), os.path.join(plot_dir, 'example_x0.png'))

            # Compute similarities/distances between timestep feature vectors at each layer.
            # Start from the input variables
            feature_distances_layers = [torch.linalg.norm(orig_input.unsqueeze(1) - orig_input.unsqueeze(2), dim=3)]  # [B, T_orig, T_orig]
            similarity_matrix_layers = [F.cosine_similarity(orig_input.unsqueeze(1), orig_input.unsqueeze(2), dim=3)]  # [B, T_orig, T_orig]

            # Continue to latent embeddings (before encoder, and after each layer)
            for layer_idx in range(self.num_layers + 1):
                embed = embeddings_layers[layer_idx, :, :, :].detach().cpu()  # [B, T, D]

                # The unsqueeze operations convert embed into [B, 1, T, D] and [B, T, 1, D].
                # Subtracting them produces [B, T, T, D] (due to broadcasting), then take norm/similarity over the D dimension
                # Result is [B, T, T]
                feature_distances_layers.append(torch.linalg.norm(embed.unsqueeze(1) - embed.unsqueeze(2), dim=3))  # Append [B, T, T]
                similarity_matrix_layers.append(F.cosine_similarity(embed.unsqueeze(1), embed.unsqueeze(2), dim=3))  # Append [B, T, T]

            # Create a plot, where each row is an exmaple, and each column is a layer.
            # Plot distances between timestep feature vectors at each layer
            n_cols = len(feature_distances_layers)
            batch_size = feature_distances_layers[0].shape[0]
            n_rows = min(5, batch_size) 
            # feature_distances_layers = torch.stack(feature_distances_layers, dim=1)  # List of [B, T, T] -> [B, L, T, T]
            min_value, max_value = utils.approx_min_max(feature_distances_layers) #, torch_rng)
            fig, axeslist = plt.subplots(n_rows, n_cols, figsize=(2*n_cols, 2*n_rows), layout='constrained', squeeze=False)
            for r in range(n_rows):
                for c in range(n_cols):
                    im = axeslist[r, c].imshow(feature_distances_layers[c][r, :, :].detach().cpu().numpy(), vmin=min_value, vmax=max_value)
                    if r == 0:
                        if c == 0:
                            axeslist[r, c].set_title("Initial input")
                        if c < n_cols-1:
                            axeslist[r, c].set_title(f"Before layer {c+1}")
                        else:
                            axeslist[r, c].set_title(f"Final")
                    if c == 0:
                        axeslist[r, c].set_ylabel(f"Example {r+1}", rotation=0, size='large', labelpad=30)
            fig.colorbar(im, ax=axeslist, shrink=0.4)  #[r,c])
            fig.suptitle("Distance between timestep feature vectors")
            plt.savefig(os.path.join(plot_dir, 'timestep_distances.png'))
            plt.close()

            # Plot cosine similarity between timestep feature vectors (at each layer)
            n_cols = len(similarity_matrix_layers)
            # similarity_matrix_layers = torch.stack(similarity_matrix_layers, dim=1)  # List of [B, T, T] -> [B, L, T, T]
            min_value, max_value = utils.approx_min_max(similarity_matrix_layers) #, torch_rng)
            fig, axeslist = plt.subplots(n_rows, n_cols, figsize=(2*n_cols, 2*n_rows), layout='constrained', squeeze=False)
            for r in range(n_rows):
                for c in range(n_cols):
                    im = axeslist[r, c].imshow(similarity_matrix_layers[c][r, :, :].detach().cpu().numpy(), vmin=min_value, vmax=max_value)
                    if r == 0:
                        if c == 0:
                            axeslist[r, c].set_title("Initial input")
                        if c < n_cols-1:
                            axeslist[r, c].set_title(f"Before layer {c+1}")
                        else:
                            axeslist[r, c].set_title(f"Final")
                    if c == 0:
                        axeslist[r, c].set_ylabel(f"Example {r+1}", rotation=0, size='large', labelpad=30)
            fig.colorbar(im, ax=axeslist, shrink=0.4)  # [r,c])
            fig.suptitle("Cos similarity between timestep feature vectors")
            plt.savefig(os.path.join(plot_dir, 'timestep_similarities.png'))
            plt.close()

            # Plot attention matrices: for each example, plot random subset of layers/heads. attn_matrices: [B, n_matrices, T, T]
            min_value, max_value = utils.approx_min_max(attn_matrices) #, torch_rng)

            # Random subset of heads/layers
            n_matrices = attn_matrices.shape[1]  # Total number of attention maps per example (L*H)
            n_cols = self.num_layers * 2
            matrix_indices = np.sort(np.random.choice(np.arange(n_matrices), n_cols, replace=False))
            # matrix_indices = np.sort(numpy_rng.choice(np.arange(n_matrices), n_cols, replace=False))  # Randomly choose which attention maps to plot, but keep the same ones across examples. Sorted for better visualization.
            fig, axeslist = plt.subplots(n_rows, n_cols, figsize=(2*n_cols, 2*n_rows), layout="constrained", squeeze=False)
            for r in range(n_rows):
                for c in range(n_cols):
                    m = matrix_indices[c]
                    im = axeslist[r, c].imshow(attn_matrices[r, m, :, :].detach().cpu().numpy(), vmin=min_value, vmax=max_value)  #, vmin=0, vmax=3/attn_weights_layers.shape[2])  #0/attn_weights_layers.shape[1])
                    if r == 0:
                        layer_idx = m // self.num_heads
                        head_idx = m % self.num_heads
                        axeslist[r, c].set_title(f"Layer {layer_idx}, Head {head_idx}")
                    if c == 0:
                        axeslist[r, c].set_ylabel(f"Example {r+1}", rotation=0, size='large', labelpad=30)
            fig.colorbar(im, ax=axeslist, shrink=0.4)  # [r, c])
            fig.suptitle("Example attention matrices")
            plt.savefig(os.path.join(plot_dir, 'attention_matrices.png'))
            plt.close()

            # Visualize absolute positional encoding
            if "learnable" in self.pos_encoding:
                visualization_utils.visualize_absolute_posenc(self.pos_embed, plot_dir)

            # Plot relative positional encoding for each layer
            if "erpe" in self.relative_pos_encoding or "convit" in self.relative_pos_encoding:
                # self.relative_bias_table is [L (layers), 2T-1 (time offsets), H (heads)]
                # self.relpos_temp is [L, 1, H]
                if "erpe" in self.relative_pos_encoding:
                    bias_table = self.relative_bias_table / self.relpos_temp
                else:
                    bias_table = self.relative_bias_table

                # Line plots
                n_rows = 2  # Pre-softmax and post-softmax
                n_cols = self.num_layers
                fig, axeslist = plt.subplots(n_rows, n_cols, figsize=(7*n_cols, 7*n_rows), layout="constrained", squeeze=False)
                timesteps = np.arange(bias_table.shape[1]) - (self.seq_len - 1)
                for layer_idx in range(self.num_layers):
                    # Pre-softmax
                    for head_idx in range(bias_table.shape[2]):
                        axeslist[0, layer_idx].plot(timesteps, bias_table[layer_idx, :, head_idx].cpu().detach().numpy(),
                                                    label=f"Head {head_idx}")  # marker="o", linestyle="-"
                    axeslist[0, layer_idx].set_xlabel("Offset from current timestep")
                    axeslist[0, layer_idx].set_ylabel("Bias (pre-softmax)")
                    axeslist[0, layer_idx].set_title(f"Layer {layer_idx}: Pre-softmax biases")
                    axeslist[0, layer_idx].legend()

                    # Post-softmax
                    for head_idx in range(bias_table.shape[2]):
                        axeslist[1, layer_idx].plot(timesteps, F.softmax(bias_table[layer_idx, :, head_idx], dim=0).cpu().detach().numpy(),
                                                    label=f"Head {head_idx}")
                    axeslist[1, layer_idx].set_xlabel("Offset from current timestep")
                    axeslist[1, layer_idx].set_ylabel("Bias (post-softmax)")
                    axeslist[1, layer_idx].set_title(f"Layer {layer_idx}: Post-softmax biases")
                    axeslist[1, layer_idx].legend()
                fig.suptitle("Relative attention biases")
                plt.savefig(os.path.join(plot_dir, 'relative_pos_biases.png'))
                plt.close()

                # Shaded plot
                min_value, max_value = utils.approx_min_max(bias_table) #, torch_rng)
                n_rows = 1
                n_cols = self.num_layers
                fig, axeslist = plt.subplots(n_rows, n_cols, figsize=(0.15*n_cols*bias_table.shape[2]+3, 0.03*n_rows*bias_table.shape[1]), layout="constrained", squeeze=False)
                for c in range(n_cols):  # Loop through each layer
                    im = axeslist[0, c].imshow(bias_table[c, :, :].detach().cpu().numpy(), vmin=min_value, vmax=max_value, aspect=0.2, interpolation='none')  # stretch each column horizontally 5x
                    axeslist[0, c].set_xlabel("Head number")
                    axeslist[0, c].set_ylabel("Relative offset (middle is 0)")
                    axeslist[0, c].set_title(f"Layer {c}")
                fig.colorbar(im, ax=axeslist, shrink=0.4)
                fig.suptitle("Relative attention biases")
                plt.savefig(os.path.join(plot_dir, 'relative_pos_offsets_colorbar.png'))
                plt.close()

            # Visualize SeqPool attention weights
            if self.pool in ["seqpool", "seqpool_multihead", "seqpool_multihead_fc1", "seqpool_multihead_smoothed", "seqpool_grouped"]:
                visualization_utils.visualize_pooling_attn(pooling_attn, plot_dir)

        if return_embeddings:
            return preds, attn_weights_enc, pooling_attn, embeddings_layers

        return preds, attn_weights_enc, pooling_attn

    def forward_pooling(self, preds):
        """
        Input: preds should have shape [B, T, D]

        Returns:
        1) preds: [B, num_classes]
        2) pooling_attn: [B, H (heads), T]
        """
        # If specified - inject absolute positional embedding before pooling
        if self.where_to_add_abspos == "before_pool_concat":
            # self.pos_embed: [L, D]
            pos_embed_repeated = self.pos_embed.unsqueeze(0).repeat(preds.shape[0], 1, 1)  # [B, T, D]
            preds = torch.cat((preds, pos_embed_repeated), dim=2)  # [B, T, 2D]
        elif self.where_to_add_abspos == "before_pool_add":
            preds = preds + self.pos_embed  # [B, T, D]

        # POOLING. Note that "preds" shape is [B, T, D]
        pooling_attn = None
        if "seqpool" in self.pool:
            # Compute pooling attention scores BEFORE SOFTMAX, which should be [B, T, H]
            if self.pool == "seqpool_cls":
                q = rearrange(self.pool_query, '(h d_h) -> 1 h 1 d_h', h=self.num_heads)  # [1, H, 1, D]
                k = rearrange(self.pool_key(preds), 'b t (h d_h) -> b h d_h t', h=self.num_heads)  # [B, H, D, T]    
                qk = torch.matmul(q, k)  # [1, H, 1, D] x [B, H, D, T] -> [B, H, 1, T]
                qk = rearrange(qk, 'b h 1 t -> b t h') 
                pooling_attn_before_softmax = qk / self.pool_temp # Divide by pool_temp which is [H]
            else:
                pooling_attn_before_softmax = self.attention_pool(preds) / self.pool_temp
            
            # Add absolute position to before-softmax pooling attn if desired
            if self.where_to_add_abspos == "pooling_before_softmax":
                pooling_attn = F.softmax(pooling_attn_before_softmax + self.pos_embed, dim=1)  # [B, T, H]
            elif self.where_to_add_abspos == "pooling_gating":
                # Content and positional attention
                pooling_content_attn = F.softmax(pooling_attn_before_softmax, dim=1)  # [B, T, H]
                pooling_pos_attn = F.softmax(self.pos_embed, dim=0).unsqueeze(0)  # [1, T, H]

                # Combine them with gating
                pooling_gating = self.pooling_gating_param.view(1,1,-1)  # [1, 1, H]
                pooling_attn = (1.-torch.sigmoid(pooling_gating)) * pooling_content_attn + torch.sigmoid(pooling_gating) * pooling_pos_attn
                pooling_attn /= pooling_attn.sum(dim=1, keepdims=True)  # [B, T, H]
            else:
                pooling_attn = F.softmax(pooling_attn_before_softmax, dim=1)  # [B, T, H]

            # Do the pooling
            if self.pool == "seqpool":
                # Code from https://github.com/SHI-Labs/Compact-Transformers/blob/main/src/utils/transformers.py#L208
                # pooling_attn outputs [B, T, 1].
                # Softmax normalizes it so that sum across the time dimension (for each example) is 1.
                # Transpose it to [B, 1, T], and then multiply with [B, T, D] -> [batch, 1, D.
                # Squeeze out the 1 to get [B, D].
                # NOTE: not yet compatible with absolute positional embeddings inside the pooling.
                pooling_attn = rearrange(pooling_attn, 'b t 1 -> b 1 t')

                # [B, 1, T] x [B, T, D] -> [B, 1, D] -> [B, D]
                preds = torch.matmul(pooling_attn, preds).squeeze(-2)
                preds = self.fc(preds)

            elif self.pool in ["seqpool_multihead", "seqpool_multihead_fc1"]:  #  or self.pool == "seqpool_multihead_posenc":
                # Seqpool with multiple heads. Intuitively, different heads can
                # focus on different parts of the sequence.
                pooling_attn = rearrange(pooling_attn, 'b t h -> b h t')  # [B, H, T]
                aggregated_x = torch.matmul(pooling_attn, preds)  # [B, H, T] x [B, T, D] -> [B, H, D]
                aggregated_x = rearrange(aggregated_x, 'b h d -> b (h d)')  # Combine head embeddings: [B, H*D]
                preds = self.fc(aggregated_x)  # [B, num_classes]
            elif self.pool == "seqpool_grouped":
                # Head h pools only channel group h: [B, H, T] x [B, H, T, D/H] -> [B, H, D/H] -> [B, D]
                pooling_attn = rearrange(pooling_attn, 'b t h -> b h t')  # [B, H, T]
                grouped_values = rearrange(preds, 'b t (h g) -> b h t g', h=self.num_heads)
                aggregated_x = torch.einsum('bht,bhtg->bhg', pooling_attn, grouped_values)
                aggregated_x = rearrange(aggregated_x, 'b h g -> b (h g)')
                preds = self.fc(aggregated_x)  # [B, num_classes]
            elif self.pool == "seqpool_multihead_smoothed":
                # Same as seqpool_multihead above, but do a temporal smoothing
                # on the attention weights for each head.
                pooling_attn = rearrange(pooling_attn, 'b t h -> b h t')  # [B, H, T]
                pooling_attn = F.avg_pool1d(pooling_attn, kernel_size=5, stride=1, padding=2)
                pooling_attn = F.softmax(pooling_attn, dim=2)  # [B, H, T]
                aggregated_x = torch.matmul(pooling_attn, preds)  # [B, H, T] x [B, T, D] -> [B, H, D]
                aggregated_x = rearrange(aggregated_x, 'b h d -> b (h d)')  # Combine head embeddings: [B, H*D]
                preds = self.fc(aggregated_x)  # [B, num_classes]
            elif self.pool == "seqpool_cls":
                pooling_attn = rearrange(pooling_attn, 'b t h -> b h 1 t')
                preds = rearrange(self.pool_value(preds), 'b t (h d_h) -> b h t d_h', h=self.num_heads)
                aggregated_x = torch.matmul(pooling_attn, preds)  # [B, H, 1, T] x [B, H, T, d_h] -> [B, H, 1, d_h]
                aggregated_x = rearrange(aggregated_x, 'b h 1 d_h -> b (h d_h)')  # Combine head embeddings: [B, H*d_h]
                preds = self.fc(aggregated_x)  # [B, num_classes]

        elif self.pool == "linear":
            preds = self.act(preds)
            preds = self.dropout1(preds)
            preds = self.fc(preds)  # fc already contains a Flatten
        elif self.pool == "average":
            preds = preds.permute((0, 2, 1))  # Reshape to [B, D, T] to be compatible with AvgPool1d
            preds = self.fc(preds)
        elif self.pool == "average_max":
            preds = rearrange(preds, "b t d -> b d t")
            max_pooled = self.max_pool(preds)  # [B, D, 1]
            avg_pooled = self.avg_pool(preds)
            preds = torch.cat([max_pooled.squeeze(2), avg_pooled.squeeze(2)], dim=1)  # [B, 2D]
            preds = self.fc(preds)
        else:
            raise ValueError("Invalid pool")
        return preds, pooling_attn


    def setup_absolute_posenc(self, pos_encoding, seq_len, absolute_emb_dim):
        """
        Setup absolute positional encoding. Typically this is a vector for each timestep,
        or matrix [T, D].
        """

        if "learnable" in pos_encoding:
            # Learnable vector for each position (timestep)
            self.pos_embed = nn.Parameter(torch.zeros(seq_len, absolute_emb_dim), requires_grad=True)  # [T, D]

            if pos_encoding == "learnable_uniform_init" or pos_encoding == "learnable":
                # Uniform random initialization
                nn.init.uniform_(self.pos_embed, -0.02, 0.02)
            elif pos_encoding == "learnable_sin_init":
                # Initialize with sinusoidal features
                pos_embed = get_1d_sincos_pos_embed_from_grid(
                    self.pos_embed.shape[-1],
                    np.arange(seq_len)
                )
                self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())
            elif pos_encoding == "learnable_tape_init":
                # Initialize with sinusoidal features (using TAPE trick to determine frequencies)
                pos_embed = get_1d_sincos_pos_embed_from_grid(
                    self.pos_embed.shape[-1],
                    np.arange(seq_len),
                    max_len=seq_len
                )
                self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float())
            else:
                assert pos_encoding == "learnable_zero_init"

        elif pos_encoding == "fixed":
            # FIXED sinusoidal vector for each position
            # Code from Zerveas TST repo, https://github.com/gzerveas/mvts_transformer/blob/master/src/models/ts_transformer.py#L65
            scale_factor = 1.0  # Hardcode default value
            pe = torch.zeros(seq_len, absolute_emb_dim)  # positional encoding
            position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, absolute_emb_dim, 2).float() * (-math.log(10000.0) / absolute_emb_dim))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pos_embed = scale_factor * pe  #.unsqueeze(0).transpose(0, 1) do not need to create extra dimension
            self.register_buffer('pos_embed', pos_embed)  # this stores the variable in the state_dict (used for non-trainable variables)
        elif pos_encoding == "none":
            self.pos_embed = None
        else:
            raise ValueError("Invalid value of absolute_pos_embed (must be: learnable, learnable_sin_init, fixed, none)")


    def locality_loss_erpe(self):
        """
        Regularizes the relative biases - offsets further from the zero
        have a higher penalty if their probability is high.
        This can be seen as an Earth-Mover distance from the one-hot distribution
        (1 for my own timestep, 0 otherwise)
        """
        assert "erpe" in self.relative_pos_encoding, "locality_loss_erpe only applies for ERPE relative positional encoding"
        penalties = (torch.arange(-self.seq_len+1, self.seq_len, device=self.device).abs() / self.seq_len) ** 2

        ## Relative bias table should have shape  [L, 2T-1, H]
        biases_post_softmax = F.softmax(self.relative_bias_table, dim=1)
        x = (biases_post_softmax * penalties.unsqueeze(1)).sum(dim=1).mean()
        return x


    def locality_loss_attention(self):
        """
        Regularizes attention matrices to be close to diagonal
        """
        device = self.attn_matrices.device

        # Entry (i, j) contains (|i-j|/seq_len)^2
        penalty_matrix = ((torch.arange(self.seq_len, device=self.device).unsqueeze(0) - torch.arange(self.seq_len, device=self.device).unsqueeze(1)).abs() / self.seq_len) ** 2  # [T, T]

        # self.attn_matrices is [B, n_matrices, T, T]
        return (self.attn_matrices * penalty_matrix).sum(dim=-1).mean()


    def focus_loss(self):
        """
        For ERPE-based methods, try to make each head focus on a narrow timerange, as defined by the 'standard deviation' of the distribution
        """
        assert "erpe" in self.relative_pos_encoding, "focus_loss only applies for ERPE relative positional encoding"
        timesteps = torch.arange(-self.seq_len+1, self.seq_len, device=self.device)[None, :, None] / self.seq_len  # [1, 2T-1, 1]
        probs = F.softmax(self.relative_bias_table, dim=1)  # [L, 2T-1, H]
        # self.relative_bias_table is [L, 2T-1, H]
        head_means = (probs * timesteps).sum(dim=1, keepdims=True)  # [L, 1, H]. Sum is fine since probs already sums to 1, so probs*timesteps is a weighted average (over time dimension).
        head_stds = (probs * ((timesteps - head_means) ** 2)).sum(dim=1).sqrt()  # [L, H]
        return head_stds.mean()


    def attn_smoothness_loss(self):
        """
        Smoothness on attention matrices (excluding pooling attention)
        """
        # self.attn_matrices is [B, L*H, T, T]
        if self.where_to_add_relpos == "only_relpos":
            attn_weights_layers = self.attn_matrices[0]  # If only_relpos, all examples have same attn
        else:
            attn_weights_layers = rearrange(self.attn_matrices, "b n t0 t1 -> (b n) t0 t1")  # Convert to [..., T, T] - list of attention matrices
        attn_smoothness_loss = ((attn_weights_layers[:, :, 1:] - attn_weights_layers[:, :, :-1]).abs()).sum(dim=2).mean()
        return attn_smoothness_loss


    def pool_smoothness_loss(self):
        """
        Smoothness loss on pooling attn weights
        """
        attn_weights_pool = self.pooling_attn  # [B, H, T]
        pool_smoothness_loss = ((attn_weights_pool[:, :, 1:] - attn_weights_pool[:, :, :-1]).abs()).sum(dim=2).mean()
        return pool_smoothness_loss


    def get_attn_gate_values(self):
        """
        Returns the learned attention gate (gamma) values, one per transformer layer, as a list of floats.
        Only meaningful if the model was constructed with --attn_gate; returns None otherwise.

        Each gamma is the learnable scalar in h = h + gamma * SelfAttn(h) (LayerScale/ReZero-style gated
        residual). Since gamma is initialized near 0, its learned value is a diagnostic for how much
        cross-timestep attention (as opposed to purely per-timestep processing) the layer/dataset rewards.
        """
        if not self.attn_gate:
            return None
        return [layer.gamma_attn.item() for layer in self.transformer_encoder.layers]


    def get_head_gate_values(self):
        """
        Returns the learned per-head-kind gate values as a dict {kind: value}. Only meaningful if the
        model was constructed with --head_gate; returns None otherwise. See --head_gate in options.py.
        """
        if not self.head_gate or self.kind_gate_param is None:
            return None
        return {kind: self.kind_gate_param[i].item() for i, kind in enumerate(self.head_kind_names)}


    def erpe_linear_loss(self):
        """
        Loss that encourages (pre-softmax) ERPE relative positional encodings to be near-linear.
        """
        if "erpe" in self.relative_pos_encoding:
            # self.relative_bias_table has shape [L, 2*T-1, H]
            # |(x2 - x1) - (x1 - x0)| = |x2 - 2*x1 + x0|
            second_diffs = (self.relative_bias_table[:, 2:, :] - 2 * self.relative_bias_table[:, 1:-1, :] + self.relative_bias_table[:, :-2, :]).abs()

            # Attempt to mask out the top k timesteps (dim=1) per layer/head
            top_k = torch.topk(second_diffs, k=3, dim=1)
            mask = torch.zeros_like(second_diffs)
            mask.scatter_(dim=1, index=top_k.indices, value=1)  # Place 1 at top-k indices
            second_diffs[mask.bool()] = 0.0  # Set top-k indices to 0
            return second_diffs.mean()  # sum(dim=1).mean()
        else:
            raise ValueError("posenc linear loss only works for erpe relative pos encodings")


    def posenc_smoothness_loss(self, logger):
        """
        Computes smoothness of both absolute and relative positional embedding tables.
        TODO: Currently these are computed slightly differently, maybe make this consistent?
        """
        # Smoothness of absolute position encoding
        smoothness_loss = 0.
        if "learnable" in self.pos_encoding:
            # self.pos_embed has shape [T, D]
            # smoothness_loss += (torch.norm(self.pos_embed[1:, :] - self.pos_embed[:-1, :], dim=1)).mean()
            smoothness_loss += (self.pos_embed[1:, :] - self.pos_embed[:-1, :]).abs().mean()

        # Smoothness of relative position encodings
        if "erpe" in self.relative_pos_encoding or "convit" in self.relative_pos_encoding:
            # self.relative_bias_table has shape [L, 2*T-1, H]
            # rel_smoothness = ((self.relative_bias_table[:, 1:, :] - self.relative_bias_table[:, :-1, :]) ** 2).mean()
            rel_smoothness = (self.relative_bias_table[:, 1:, :] - self.relative_bias_table[:, :-1, :]).abs().mean()
            smoothness_loss += rel_smoothness

        return smoothness_loss


    def predict_summed(self, func, input):
        return func(input)[0].sum()

    def jacobian_loss(self, input):
        """
        input should be [B, T, V]

        Computes gradient of the model output w.r.t. inputs. Penalizes the L2 norm per example.
        """
        was_training = self.training
        self.eval()  # use running BatchNorm stats / disable dropout, so the per-example "sum trick" below is a clean per-example gradient (not contaminated by cross-example batch statistics)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning) 
            jacobian = torch.func.jacrev(self.predict_summed, argnums=1)(self.forward, input)  # [B, T, V]
        jacobian = rearrange(jacobian, "b t v -> b (t v)")
        jacobian_loss = torch.linalg.norm(jacobian, dim=1).mean()
        self.train(was_training)
        return jacobian_loss

    def curvature_loss(self, X1, X2, lambd):
        """
        X1, X2: [B, T, V] endpoints (e.g. a C-Mixup pair). lambd: scalar interpolation coefficient used
        to form the mixed input lambd*X1 + (1-lambd)*X2 (same convention as utils.generate_mixup_data).

        Penalizes how much the model's prediction on the mixed INPUT deviates from the linearly
        interpolated OUTPUT -- i.e. a cheap finite-difference estimate of local curvature/nonlinearity
        along the segment between X1 and X2 (no second-derivative/Hessian machinery needed). Computed in
        eval() mode (frozen BatchNorm stats, no dropout) for a clean, deterministic measurement --
        unlike jacobian_loss, no gradient-of-gradient is taken here. The two endpoint predictions are
        computed under no_grad() and used as a fixed target (standard for this kind of consistency
        regularizer, and keeps memory to ~1 extra forward pass with a retained graph instead of 3 --
        important for long sequences, where attention memory is O(T^2)).
        """
        was_training = self.training
        self.eval()
        X_mix = lambd * X1 + (1 - lambd) * X2
        with torch.no_grad():
            pred1 = self.forward(X1)[0]
            pred2 = self.forward(X2)[0]
        pred_mix = self.forward(X_mix)[0]
        linear_pred = lambd * pred1 + (1 - lambd) * pred2
        curvature_loss = F.mse_loss(pred_mix, linear_pred)
        self.train(was_training)
        return curvature_loss

    def temporal_grad_smooth_loss(self, input):
        """
        input: [B, T, V]

        Direct temporal-smoothness penalty on the input-gradient (saliency) field: dy/dx_t should vary
        smoothly across nearby timesteps t for slowly-varying processes, rather than the model relying
        on one noisy timestep while ignoring its neighbors (which carry near-identical information).
        This is a different prior from jacobian_loss (penalizes the MAGNITUDE of dy/dx at a point, no
        relation between timesteps) and curvature_loss (relates predictions at DIFFERENT EXAMPLES via
        interpolation, not across time within one example).

        Uses the same "sum trick" as jacobian_loss (valid in eval() mode, no cross-example BatchNorm
        contamination) to get the full per-example Jacobian [B, T, V] in a single reverse-mode pass --
        no extra forward passes needed (unlike jacobian_loss/curvature_loss, which evaluate at a
        separate C-Mixup-interpolated point; this is computed directly on the actual training batch).

        Each feature's gradient is normalized by its own (detached) std across the batch before
        differencing, so a feature with naturally larger-magnitude gradients doesn't dominate the
        penalty. Uses the L1 (not squared L2) difference between adjacent timesteps, averaged over
        features: L1/TV-style penalties tolerate a few genuine sharp transitions (e.g. an appliance
        turning on) while still pulling the rest of the sensitivity field flat, unlike L2 which
        penalizes any single jump quadratically and would over-smooth real events.
        """
        was_training = self.training
        self.eval()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            jacobian = torch.func.jacrev(self.predict_summed, argnums=1)(self.forward, input)  # [B, T, V]
        feat_std = jacobian.detach().reshape(-1, jacobian.shape[-1]).std(dim=0).clamp_min(1e-8)  # [V]
        jacobian = jacobian / feat_std
        diffs = (jacobian[:, 1:, :] - jacobian[:, :-1, :]).abs().mean(dim=-1)  # [B, T-1]
        temporal_grad_smooth_loss = diffs.mean()
        self.train(was_training)
        return temporal_grad_smooth_loss


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

class TransformerEncoder(nn.modules.Module):
    r"""TransformerEncoder is a stack of N encoder layers. Users can build the
    BERT(https://arxiv.org/abs/1810.04805) model with corresponding parameters.

    Args:
        encoder_layer: an instance of the TransformerEncoderLayer() class (required).
        num_layers: the number of sub-encoder-layers in the encoder (required).
        norm: the layer normalization component (optional).
        enable_nested_tensor: if True, input will automatically convert to nested tensor
            (and convert back on output). This will improve the overall performance of
            TransformerEncoder when padding rate is high. Default: ``True`` (enabled).

    Examples::
        >>> encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8)
        >>> transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)
        >>> src = torch.rand(10, 32, 512)
        >>> out = transformer_encoder(src)
    """
    __constants__ = ['norm']

    def __init__(self, encoder_layer, num_layers, norm=None, enable_nested_tensor=True, mask_check=True):
        super(TransformerEncoder, self).__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.enable_nested_tensor = enable_nested_tensor
        self.mask_check = mask_check

    def forward(self, src: Tensor, masks: Optional[Tensor] = None, src_key_padding_mask: Optional[Tensor] = None, plot_dir: str = None, head_gate_values: Optional[Tensor] = None) -> Tensor:
        r"""Pass the input through the encoder layers in turn.

        Args:
            src: the sequence to the encoder (required). Must be of shape [B, T, D]
            masks: for each layer, the mask for the src sequence (optional). Shape: [L, B*H, T, T]
            src_key_padding_mask: the mask for the src keys per batch (optional).
            plot_dir: if provided, plot attention matrices and distances between timestep feature vectors
            head_gate_values: per-head gate (see --head_gate), shape [H], shared across all layers (optional)

        Shape:
            see the docs in Transformer class.
        
        Returns:
            output: [B, T, D]
            attn_weights_layers: [L, B, H, T, T], attention matrix for each layer, example, head
            embeddings_layers: [L+1, B, T, D], embeddings at start and after each layer
        """
        if src_key_padding_mask is not None:
            _skpm_dtype = src_key_padding_mask.dtype
            if _skpm_dtype != torch.bool and not torch.is_floating_point(src_key_padding_mask):
                raise AssertionError(
                    "only bool and floating types of key_padding_mask are supported")
        output = src
        convert_to_nested = False
        first_layer = self.layers[0]
        src_key_padding_mask_for_layers = src_key_padding_mask
        why_not_sparsity_fast_path = ''
        str_first_layer = "self.layers[0]"
        if not isinstance(first_layer, torch.nn.TransformerEncoderLayer):
            why_not_sparsity_fast_path = f"{str_first_layer} was not TransformerEncoderLayer"
        elif first_layer.norm_first :
            why_not_sparsity_fast_path = f"{str_first_layer}.norm_first was True"
        elif first_layer.training:
            why_not_sparsity_fast_path = f"{str_first_layer} was in training mode"
        elif not first_layer.self_attn.batch_first:
            why_not_sparsity_fast_path = f" {str_first_layer}.self_attn.batch_first was not True"
        elif not first_layer.self_attn._qkv_same_embed_dim:
            why_not_sparsity_fast_path = f"{str_first_layer}.self_attn._qkv_same_embed_dim was not True"
        elif not first_layer.activation_relu_or_gelu:
            why_not_sparsity_fast_path = f" {str_first_layer}.activation_relu_or_gelu was not True"
        elif not (first_layer.norm1.eps == first_layer.norm2.eps) :
            why_not_sparsity_fast_path = f"{str_first_layer}.norm1.eps was not equal to {str_first_layer}.norm2.eps"
        elif not src.dim() == 3:
            why_not_sparsity_fast_path = f"input not batched; expected src.dim() of 3 but got {src.dim()}"
        elif not self.enable_nested_tensor:
            why_not_sparsity_fast_path = "enable_nested_tensor was not True"
        elif src_key_padding_mask is None:
            why_not_sparsity_fast_path = "src_key_padding_mask was None"
        elif (((not hasattr(self, "mask_check")) or self.mask_check)
                and not torch._nested_tensor_from_mask_left_aligned(src, src_key_padding_mask.logical_not())):
            why_not_sparsity_fast_path = "mask_check enabled, and src and src_key_padding_mask was not left aligned"
        elif output.is_nested:
            why_not_sparsity_fast_path = "NestedTensor input is not supported"
        elif masks is not None:
            why_not_sparsity_fast_path = "src_key_padding_mask and masks were both supplied"
        elif first_layer.self_attn.num_heads % 2 == 1:
            why_not_sparsity_fast_path = "num_head is odd"
        elif torch.is_autocast_enabled():
            why_not_sparsity_fast_path = "autocast is enabled"

        if not why_not_sparsity_fast_path:
            tensor_args = (
                src,
                first_layer.self_attn.in_proj_weight,
                first_layer.self_attn.in_proj_bias,
                first_layer.self_attn.out_proj.weight,
                first_layer.self_attn.out_proj.bias,
                first_layer.norm1.weight,
                first_layer.norm1.bias,
                first_layer.norm2.weight,
                first_layer.norm2.bias,
                first_layer.linear1.weight,
                first_layer.linear1.bias,
                first_layer.linear2.weight,
                first_layer.linear2.bias,
            )

            if torch.overrides.has_torch_function(tensor_args):
                why_not_sparsity_fast_path = "some Tensor argument has_torch_function"
            elif not (src.is_cuda or 'cpu' in str(src.device)):
                why_not_sparsity_fast_path = "src is neither CUDA nor CPU"
            elif torch.is_grad_enabled() and any(x.requires_grad for x in tensor_args):
                why_not_sparsity_fast_path = ("grad is enabled and at least one of query or the "
                                              "input/output projection weights or biases requires_grad")

            if (not why_not_sparsity_fast_path) and (src_key_padding_mask is not None):
                convert_to_nested = True
                output = torch._nested_tensor_from_mask(output, src_key_padding_mask.logical_not(), mask_check=False)
                src_key_padding_mask_for_layers = None

        attn_weights_layers = []
        embeddings_layers = [output]  # Also store the pre-encoder embedding

        # Compute forward pass
        output0 = None
        for layer_idx, mod in enumerate(self.layers):
            mask = masks[layer_idx] if masks is not None else None
            assert output0 is not None or layer_idx == 0, "output0 should be set in the first layer"
            output, attn_weights = mod(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask_for_layers, plot_dir=plot_dir, output0=output0, head_gate_values=head_gate_values)  # output: [B, T, D], attn_weights: [B, H, T, T]
            attn_weights_layers.append(attn_weights)
            embeddings_layers.append(output)
            if layer_idx == 0:
                output0 = output.detach()

        attn_weights_layers = torch.stack(attn_weights_layers, dim=0)  # [L, B, H, T, T]
        embeddings_layers = torch.stack(embeddings_layers, dim=0)  # [L+1, B, T, D]
        if convert_to_nested:
            output = output.to_padded_tensor(0.)

        if self.norm is not None:
            output = self.norm(output)

        return output, attn_weights_layers, embeddings_layers

class TransformerBatchNormEncoderLayer(nn.modules.Module):
    r"""This transformer encoder layer block is made up of self-attn and feedforward network.
    It differs from TransformerEncoderLayer in torch/nn/modules/transformer.py in that it replaces LayerNorm
    with BatchNorm.

    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or gelu (default=relu).
    """

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, relative_pos_encoding='none',
                 where_to_add_relpos='before', conv_projection=False, attention_type='dot', learnable_scale=False, old_scale=False,
                 krause_sigma_init=1.0, krause_top_k=-1,
                 lambda_neutreno=0.0, attn_scale=False, feat_scale=False, centered_attn=False, pre_norm=False,
                 qkv_identity_init=False, tied_qk=False, key_bias=False, residual_weight=False, skip_out_proj=False,
                 attn_gate=False, attn_gate_init=1e-4):
        super(TransformerBatchNormEncoderLayer, self).__init__()
        # if where_to_add_relpos == "before":
        #     # PyTorch's implementation of MultiheadAttention only allows mask to be applied before softmax.
        #     # Currently commenting this out so we can use the customized Attention_Rel_Scl below - TODO Check they behave similarly.
        #     self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        #     assert conv_projection == False, "conv_projection is only supported for custom attention (Attention_Rel_Scl)"
        # else:
        if relative_pos_encoding == "rope":
            self.self_attn = AttentionWithRoPE(d_model, nhead, attn_drop=dropout, proj_drop=dropout)
        else:
            # Custom attention if we want relative position offset to be applied after softmax
            self.self_attn = Attention_Rel_Scl(d_model, nhead, dropout=dropout, conv_projection=conv_projection,
                                            where_to_add_relpos=where_to_add_relpos,
                                            attention_type=attention_type, learnable_scale=learnable_scale, old_scale=old_scale,
                                            krause_sigma_init=krause_sigma_init, krause_top_k=krause_top_k,
                                            attn_scale=attn_scale, feat_scale=feat_scale, centered_attn=centered_attn,
                                            qkv_identity_init=qkv_identity_init, tied_qk=tied_qk, key_bias=key_bias, skip_out_proj=skip_out_proj)

        # Implementation of Feedforward model
        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)

        # normalizes each feature across batch samples and time steps
        self.norm1 = BatchNorm1d(d_model, eps=1e-5)
        self.norm2 = BatchNorm1d(d_model, eps=1e-5)
        self.norm1_wrapped = self.norm_wrapper(self.norm1)
        self.norm2_wrapped = self.norm_wrapper(self.norm2)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

        self.activation = F.gelu
        self.lambda_neutreno = lambda_neutreno
        self.pre_norm = pre_norm

        # Residual weights
        self.residual_weight = residual_weight
        self.residual_weight_sa = torch.nn.Parameter(torch.tensor(1.0)) if residual_weight else 1
        self.residual_weight_ff = torch.nn.Parameter(torch.tensor(1.0)) if residual_weight else 1

        # Attention output gate (LayerScale/ReZero-style): gamma_attn scales the self-attention branch
        # (not the feedforward branch), so that at init (gamma near 0) the layer degenerates to a
        # per-timestep MLP, and cross-timestep attention is only used where the gradient signal justifies it.
        self.attn_gate = attn_gate
        self.gamma_attn = torch.nn.Parameter(torch.tensor(float(attn_gate_init))) if attn_gate else 1


    def norm_wrapper(self, norm_layer):
        """
        BatchNorm1d expects input of shape [B, D, T], but our input is [B, T, D].
        This creates a wrapper that makes it compatible with [B, T, D].
        """
        return torch.nn.Sequential(
            Rearrange('b t d -> b d t'),
            norm_layer,
            Rearrange('b d t -> b t d')
        )


    def _sa_block(self, x, attn_mask=None, key_padding_mask=None, plot_dir=None, output0=None, head_gate_values=None):
        """
        Self-attention + dropout block. Source: https://github.com/pytorch/pytorch/blob/v2.10.0/torch/nn/modules/transformer.py#L961
        """
        if type(self.self_attn) == Attention_Rel_Scl:
            x, attn_output_weights = self.self_attn(x, x, x, attn_mask=attn_mask,
                                                    key_padding_mask=key_padding_mask,
                                                    average_attn_weights=False, plot_dir=plot_dir,
                                                    head_gate_values=head_gate_values)  # x: [B, T, D], attn_output_weights: [B, H, T, T]
        else:
            x, attn_output_weights = self.self_attn(x, x, x, attn_mask=attn_mask,
                                                    key_padding_mask=key_padding_mask,
                                                    average_attn_weights=False)
        if output0 is not None and self.lambda_neutreno > 0:
            x = x + self.lambda_neutreno * (output0 - x)
        return self.dropout1(x), attn_output_weights

        # src2, attn_output_weights = self.self_attn(x, x, x, attn_mask=attn_mask,
        #                     key_padding_mask=key_padding_mask, average_attn_weights=False)  # src2: [B, T, D], attn_output_weights: [B, H, T, T]
        # src = src + self.dropout1(src2)  # [B, T, D]
        # src = self.norm_wrapper(src, self.norm1)
        # return src, attn_output_weights


    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


    def forward(self, src: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None, plot_dir = None, output0 = None,
                head_gate_values: Optional[Tensor] = None) -> Tensor:
        r"""Pass the input through the encoder layer.

        Args:
            src: the sequence to the encoder layer (required). Shape: [B, T, D]
            src_mask: the mask for the src sequence (optional). Shape: [B*H, T, T]
            src_key_padding_mask: the mask for the src keys per batch (optional).
            output0: if passed, adjust outputs by adding (output - output0)
            head_gate_values: per-head gate (see --head_gate), shape [H] (optional)

        Output:
            src: [B, T, D]
            attn_output_weights: [B, H, T, T]
        """

        # Code inspired from https://github.com/pytorch/pytorch/blob/v2.10.0/torch/nn/modules/transformer.py#L946
        # See Fig 1 of https://arxiv.org/pdf/2002.04745v1
        x = src
        if self.pre_norm:
            sa_output, attn_output_weights = self._sa_block(
                self.norm1_wrapped(x), src_mask, src_key_padding_mask, plot_dir=plot_dir, output0=output0, head_gate_values=head_gate_values)
            x = self.residual_weight_sa * x + self.gamma_attn * sa_output
            x = self.residual_weight_ff * x + self._ff_block(self.norm2_wrapped(x))
        else:
            sa_output, attn_output_weights = self._sa_block(
                x, src_mask, src_key_padding_mask, plot_dir=plot_dir, output0=output0, head_gate_values=head_gate_values)
            x = self.norm1_wrapped(self.residual_weight_sa * x + self.gamma_attn * sa_output)
            x = self.norm2_wrapped(self.residual_weight_ff * x + self._ff_block(x))
        return x, attn_output_weights


        if type(self.self_attn) == Attention_Rel_Scl:
            # Attention_Rel_Scl allows plot_dir
            src2, attn_output_weights = self.self_attn(src, src, src, attn_mask=src_mask,
                                key_padding_mask=src_key_padding_mask, average_attn_weights=False, plot_dir=plot_dir)  # src2: [B, T, D], attn_output_weights: [B, H, T, T]
        else:
            src2, attn_output_weights = self.self_attn(src, src, src, attn_mask=src_mask,
                                key_padding_mask=src_key_padding_mask, average_attn_weights=False)  # src2: [B, T, D], attn_output_weights: [B, H, T, T]
        if output0 is not None and self.lambda_neutreno > 0:
            src2 = src2 + self.lambda_neutreno * (output0 - src2)

        src = src + self.dropout1(src2)  # [B, T, D]
        src = rearrange(src, 'b t d -> b d t')  # Convert to [B, D, T] only for normalization (which expects channel dim first)
        src = self.norm1(src)
        src = rearrange(src, 'b d t -> b t d')  # Restore [B, T, D]
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)  # [B, T, D]
        src = rearrange(src, 'b t d -> b d t')
        src = self.norm2(src)
        src = rearrange(src, 'b d t -> b t d')  # Restore [B, T, D]
        return src, attn_output_weights




# ========================================================================================
# Code from ConvTran: https://github.com/Navidfoumani/ConvTran/blob/main/Models/Attention.py
# except that the relative bias table isn't stored here, we pass it as a mask instead.
# We try various approaches to combine positional and content attention.
# ========================================================================================
class Attention_Rel_Scl(nn.Module):
    def __init__(self, emb_size, num_heads, dropout, conv_projection, where_to_add_relpos,
                 attention_type='dot', learnable_scale=False, old_scale=False,
                 krause_sigma_init=1.0, krause_top_k=-1,
                 attn_scale=False, feat_scale=False, centered_attn=False, 
                 qkv_identity_init=False, tied_qk=False, key_bias=False, skip_out_proj=False, **kwargs):
        super().__init__()
        self.num_heads = num_heads
        self.conv_projection = conv_projection
        self.where_to_add_relpos = where_to_add_relpos
        self.attention_type = attention_type
        self.learnable_scale = learnable_scale
        self.old_scale = old_scale
        self.krause_top_k = krause_top_k
        self.skip_out_proj = skip_out_proj
        
        if learnable_scale:
            self.scale = nn.Parameter(torch.tensor((emb_size / num_heads) ** -0.5), requires_grad=True)
        elif old_scale:
            self.scale = emb_size ** -0.5 # Old version
        else:
            self.scale = (emb_size / num_heads) ** -0.5
        
        # Krause attention: learnable sigma per head for RBF kernel
        if attention_type == 'krause':
            self.krause_sigma = nn.Parameter(
                torch.full((num_heads,), krause_sigma_init), requires_grad=True
            )  # [H]

        # Attention/feature scaling: for mitigating oversmoothness
        self.attn_scale = attn_scale
        if self.attn_scale:
            self.attn_scale_lamb = nn.Parameter(torch.zeros(num_heads), requires_grad=True)
        self.feat_scale = feat_scale
        if self.feat_scale:
            self.feat_scale_lamb1 = nn.Parameter(torch.zeros(emb_size), requires_grad=True)
            self.feat_scale_lamb2 = nn.Parameter(torch.zeros(emb_size), requires_grad=True)
        self.centered_attn = centered_attn
        self.qkv_identity_init = qkv_identity_init
        self.tied_qk = tied_qk
        self.key_bias = key_bias

        if conv_projection:
            # If conv_projection, the query/key/value are convolutions
            self.key = nn.Sequential(OrderedDict([
                ('rearrange_to_conv', Rearrange('b t c -> b c t')),
                ('conv', nn.Conv1d(emb_size, emb_size, kernel_size=5, padding=2,stride=1, bias=False, groups=emb_size)),
                ('rearrange_from_conv', Rearrange('b c t -> b t c')),
                ('relu', nn.ReLU()),
                ('linear', nn.Linear(emb_size, emb_size, bias=False))
            ]))
            self.value = nn.Sequential(OrderedDict([
                ('rearrange_to_conv', Rearrange('b t c -> b c t')),
                ('conv', nn.Conv1d(emb_size, emb_size, kernel_size=5, padding=2,stride=1, bias=False, groups=emb_size)),
                ('rearrange_from_conv', Rearrange('b c t -> b t c')),
                ('relu', nn.ReLU()),
                ('linear', nn.Linear(emb_size, emb_size, bias=False))
            ]))
            self.query = nn.Sequential(OrderedDict([
                ('rearrange_to_conv', Rearrange('b t c -> b c t')),
                ('conv', nn.Conv1d(emb_size, emb_size, kernel_size=5, padding=2,stride=1, bias=False, groups=emb_size)),
                ('rearrange_from_conv', Rearrange('b c t -> b t c')),
                ('relu', nn.ReLU()),
                ('linear', nn.Linear(emb_size, emb_size, bias=False))
            ]))
        else:
            if qkv_identity_init:
                self.key = nn.Linear(emb_size, emb_size, bias=False)
                self.value = nn.Linear(emb_size, emb_size, bias=False)
                self.query = nn.Linear(emb_size, emb_size, bias=False)

                # TODO Not sure why this got added?
                self.key.weight.data.copy_(torch.eye(emb_size))
                self.value.weight.data.copy_(torch.eye(emb_size))
                self.query.weight.data.copy_(torch.eye(emb_size))
            else:
                # Default: query/key/value are per-timestep linear projections
                self.key = nn.Linear(emb_size, emb_size)
                self.value = nn.Linear(emb_size, emb_size)
                self.query = nn.Linear(emb_size, emb_size)

        # If tied qk, reset key = query
        if tied_qk:
            self.key = self.query

        # Key bias: Table 4 of https://arxiv.org/pdf/2410.10781, 4th row
        if self.key_bias:
            raise NotImplementedError("Key_bias not implemented")
            self.key_bias_table = nn.Parameter(torch.zeros(num_heads), requires_grad=True)  # [H]

        # Output projection

        if not self.skip_out_proj:
            self.out_proj = nn.Linear(emb_size, emb_size)
        # if qkv_identity_init:
        #     self.out_proj.weight.data.copy_(torch.eye(emb_size))
        self.dropout = nn.Dropout(dropout)

        # Gating parameter (if using gating to combine content/position attention)
        self.gating_param = nn.Parameter(torch.ones(num_heads))  # nn.Parameter(torch.cat([-1*torch.ones(num_heads//2), torch.ones(num_heads//2)]))
        


    def freq_decompose(self, x):
        """
        Helper function to decompose features into two components: low-frequency
        (mean across all timesteps) and high-frequency (local differences from mean)

        Source: https://github.com/VITA-Group/ViT-Anti-Oversmoothing/blob/main/featscale.py

        x should have shape [B, T, D]
        """
        x_d = torch.mean(x, -2, keepdim=True) # [B, 1, D]
        x_h = x - x_d # high freq [B, T, D]
        return x_d, x_h


    def forward(self, query, key, value, attn_mask, plot_dir=None, head_gate_values=None, **kwargs):
        """
        Input (query/key/value) should be [B, T, D]. They can be identical
        as the linear projections happen inside the method.
        Mask should be [B*H, T, T]
        head_gate_values: per-head gate (see --head_gate), shape [H] (optional). Multiplies each head's
            attn@V output before heads are merged and passed through the output projection.

        Output is [B, T, D], and attn matrix [B, H, T, T], and values [B, T, D] (only used for NeuTRENO)
        """
        assert query.shape == key.shape
        assert query.shape == value.shape
        B, T, D = query.shape

        if self.where_to_add_relpos == "only_relpos":
            # If only_relpos, we don't need to calcualte content attention - just
            # set it to 0
            content_attn = torch.zeros((query.shape[0], self.num_heads, query.shape[1], query.shape[1]), device=query.device)  # [B, H, T, T]
        else:
            # Calculate content attention
            # self.key, self.value, self.query output [B, T, D]. Reshape/permute to extract the head dimension.
            k = self.key(key)  # [B, T, D]
            k0 = k
            k = rearrange(k, 'b t (h d_h) -> b h d_h t', h=self.num_heads)  # Split embedding dimensions into heads, permute to [B, H, d_head, T]
            q = self.query(query)  # [B, T, D]
            q0 = q
            q = rearrange(q, 'b t (h d_h) -> b h t d_h', h=self.num_heads)  # Split embedding dimensions into heads, permute to [B, H, T, d_head]
            # # k shape = [B, H, d_head, T]
            # # v,q shape = [B, H, T, d_head]

            if self.attention_type == 'L2':
                # ||q_i - k_j||^2 = ||q_i||^2 + ||k_j||^2 - 2*q_i^T*k_j
                q_norm_sq = torch.sum(q**2, dim=-1, keepdim=True)  # [B, H, T, 1]
                k_norm_sq = torch.sum(k**2, dim=-2, keepdim=True)  # [B, H, 1, T]
                dot_product = torch.matmul(q, k)  # [B, H, T, T]
                
                # Negative squared L2 distance (higher similarity = smaller distance)
                content_attn = -0.5 * (q_norm_sq + k_norm_sq - 2 * dot_product) * self.scale
            elif self.attention_type == 'krause':
                # ||q_i - k_j||^2 = ||q_i||^2 + ||k_j||^2 - 2*q_i^T*k_j
                q_norm_sq = torch.sum(q**2, dim=-1, keepdim=True)  # [B, H, T, 1]
                k_norm_sq = torch.sum(k**2, dim=-2, keepdim=True)  # [B, H, 1, T]
                dot_product = torch.matmul(q, k)  # [B, H, T, T]
                
                dist_sq = q_norm_sq + k_norm_sq - 2 * dot_product  # [B, H, T, T]
                
                # RBF kernel: s_i,j = exp(-dist_sq / (2 * sigma^2))
                sigma_sq = (self.krause_sigma ** 2).view(1, -1, 1, 1)  # [1, H, 1, 1]

                # NOTE: Removed exp, as the exp will be added back in the softmax
                content_attn = -dist_sq / (2 * sigma_sq + 1e-8)  # [B, H, T, T]
            else:
                # Standard dot-product attention
                # content_attn = torch.einsum('bhlk,bhkt->bhlt', [q, k]) * self.scale  # [B, H, T, T]
                content_attn = torch.matmul(q, k) * self.scale  # attn shape [B, H, T, T]
            # Visualize distances
            if plot_dir is not None and "debuggg" in plot_dir:
                dist_before_projection = torch.cdist(key, query) ** 2 / math.sqrt(D) # [B, T, T]
                dist_after_projection = torch.cdist(k0, q0) ** 2 / math.sqrt(D) # [B, T, T]
                torch_rng = torch.Generator(device=self.device).manual_seed(0)  # Don't make random state depend on plotting

                # Create a plot, where each row is an example
                n_rows = 5  # Examples to plot
                n_cols = 6
                min_value, max_value = utils.approx_min_max(dist_before_projection / dist_before_projection.mean(), torch_rng)
                fig, axeslist = plt.subplots(n_rows, n_cols, figsize=(2*n_cols, 2*n_rows), layout='constrained', squeeze=False)
                for r in range(n_rows):
                    im = axeslist[r, 0].imshow((dist_before_projection[r, :, :] / dist_before_projection[r, :, :].mean()).detach().cpu().numpy(), vmin=min_value, vmax=max_value)
                    axeslist[r, 1].imshow((dist_after_projection[r, :, :] / dist_after_projection[r, :, :].mean()).detach().cpu().numpy(), vmin=min_value, vmax=max_value)
                    for h in range(n_cols - 2):
                        head_dist = - content_attn[r, h, :, :]
                        axeslist[r, 2+h].imshow((head_dist / head_dist.mean()).detach().cpu().numpy(), vmin=min_value, vmax=max_value)
                    if r == 0:
                        axeslist[r, 0].set_title("Dist^2 before QKV")
                        axeslist[r, 1].set_title("Dist^2 after QKV")
                        for h in range(n_cols - 2):
                            axeslist[r, 2+h].set_title(f"Dist^2, Head {h}")
                fig.colorbar(im, ax=axeslist, shrink=0.4)  #[r,c])
                fig.suptitle("Distance between timestep features (each matrix divided by average)")
                plt.savefig(os.path.join(plot_dir, 'timestep_distances_debugl2.png'))
                plt.close()
                exit(1)

        # Calculate value in all cases
        v = self.value(value)  # [B, T, D]
        v = rearrange(v, 'b t (h d_h) -> b h t d_h', h=self.num_heads)  # Split embedding dimensions into heads, permute to [B, H, T, d_head]

        if attn_mask is not None:
            # Reshape attn_mask from [B*H, T, T] to [B, H, T, T]
            attn_mask = rearrange(attn_mask, '(b h) t0 t1 -> b h t0 t1', h=self.num_heads)

            # If certain entries were masked out in attn_mask, also mask them out in content_attn. This is necessary if where_to_add_relpos is after_gating.
            mask_neginf = torch.isneginf(attn_mask)
            content_attn = torch.where(mask_neginf, torch.full_like(content_attn, float('-inf')), content_attn)

        # Perform normalization
        if (self.where_to_add_relpos in ['before', 'only_relpos']) and attn_mask is not None:
            # Add mask (relative position encoding) before softmax if specified
            attn = F.softmax(content_attn + attn_mask, dim=-1)
        else:
            # Take softmax of content attention first (relative position encoding added later)
            attn = F.softmax(content_attn, dim=-1) # [B, H, T, T]
            content_attn = attn

        # If adding relative position biases after softmax, add it here
        if attn_mask is not None:
            if self.where_to_add_relpos == 'after':
                # In this case, content_attn has been passed through softmax already
                attn = content_attn + attn_mask
            elif self.where_to_add_relpos == "after_gating":
                # In this case, content_attn has been passed through softmax already
                gating = self.gating_param.view(1,-1,1,1)  # [1, H, 1, 1]
                # print("CONTENT_ATTN", content_attn.shape, content_attn[0, 0, 0:8, 0:8])
                # print("POS ATTN", attn_mask.shape, F.softmax(attn_mask, dim=-1)[0, 0, 0:8, 0:8])

                # both content_attn and attn_mask should be [B, H, T, T]
                attn = (1.-torch.sigmoid(gating))*content_attn + torch.sigmoid(gating)*F.softmax(attn_mask, dim=-1)  # First term is original content attention, second term is position attention
                attn /= attn.sum(dim=-1).unsqueeze(-1)
                # print("COMBINED", attn.shape, attn[0, 0, 0:8, 0:8])
                # exit(1)

        # Krause attention hard-top-k. NOTE: We are doing this after softmax, so we set the
        # non-topk values to 0 instead of -inf, and then renormalize so rows sum to 1. 
        attn_before_topk = attn
        if self.attention_type == 'krause' and self.krause_top_k > 0:
            B, H, T, _ = attn.shape
            k = min(self.krause_top_k, T)                

            topk_values, topk_indices = torch.topk(attn, k, dim=-1)  # [B, H, T, k]
            sparse_attn = torch.zeros_like(attn)
            sparse_attn.scatter_(-1, topk_indices, topk_values)
            attn = sparse_attn / sparse_attn.sum(dim=-1, keepdim=True) # Renormalize so that rows sum to 1 after zeroing out some entries

        if attn_mask is not None:
            if plot_dir is not None:
                if self.where_to_add_relpos == "after_gating":
                    print("Gating (Pr position)", torch.sigmoid(self.gating_param))
                    # print("attn mask without softmax", attn_mask[0, 4, 25:35, 25:35])
                    # print("attn mask without softmax", attn_mask[0, 8, 25:35, 25:35])
                    # print("attn mask without softmax", attn_mask[0, 10, 25:35, 25:35])
                    # print("attn mask without softmax", attn_mask[0, 12, 25:35, 25:35])
                    # print("Nonzero before topk", torch.count_nonzero(attn_before_topk[0, 8, :, :], dim=-1))
                    # print("Nonzero", torch.count_nonzero(attn[0, 8, :, :], dim=-1))
                    # print("Content attn", content_attn[0, 8, 0:10, 0:10])
                    # exit(1)

                # PLOTTING ONLY
                # Plot attention breakdown (content/position) for a single example, 'n_rows' heads
                n_rows = 8
                n_cols = 4 if self.attention_type == 'krause' else 3
                fig, axeslist = plt.subplots(n_rows, n_cols, figsize=(2.5*n_cols, 2*n_rows), layout="constrained", squeeze=False)

                for r in range(n_rows):
                    head_num = r * (attn.shape[1] // n_rows)
                    max_value = 0.1  #/attn.shape[2]
                    content_attn_head = content_attn[0, head_num, :, :]
                    if self.where_to_add_relpos in ["after_gating"]:
                        pos_attn_head = F.softmax(attn_mask[0, head_num, :, :], dim=-1)
                    else:
                        pos_attn_head = attn_mask[0, head_num, :, :]

                    total_attn_head = attn_before_topk[0, head_num, :, :]
                    axeslist[r, 0].imshow(content_attn_head.detach().cpu().numpy(), vmin=0, vmax=max_value)
                    axeslist[r, 1].imshow(pos_attn_head.detach().cpu().numpy(), vmin=0, vmax=max_value)
                    im = axeslist[r, 2].imshow(total_attn_head.detach().cpu().numpy(), vmin=0, vmax=max_value)
                    if self.attention_type == 'krause':
                        im = axeslist[r, 3].imshow(attn[0, head_num, :, :].detach().cpu().numpy(), vmin=0, vmax=max_value)
                    if r == 0:
                        if self.where_to_add_relpos == "after_gating":
                            axeslist[r, 0].set_title("Content attn\n(post-softmax)")
                            axeslist[r, 1].set_title("Position attn\n(post-softmax)")
                            axeslist[r, 2].set_title("Combined:\n(1-w)*Content + w*Position")
                        elif self.where_to_add_relpos in ["before", "only_relpos"]:
                            axeslist[r, 0].set_title("Content attn\n(unnormalized)")
                            axeslist[r, 1].set_title("Position attn\n(unnormalized)")
                            axeslist[r, 2].set_title("Combined:\nsoftmax(Content + Position)")
                        else:
                            assert self.where_to_add_relpos == "after"
                            axeslist[r, 0].set_title("Content attn\n(post-softmax)")
                            axeslist[r, 1].set_title("Position attn\n(unnormalized)")
                            axeslist[r, 2].set_title("Combined:\nsoftmax(Content) + Position")
                        if self.attention_type == 'krause':
                            axeslist[r, 3].set_title(f"After top-{self.krause_top_k}")

                fig.colorbar(im, ax=axeslist[r])
                fig.suptitle("Attn breakdown, single example (each row is one head)")
                plt.savefig(os.path.join(plot_dir, 'attention_breakdown.png'))
                plt.close()

        # AttnScale
        if self.attn_scale:
            # Low-pass: uniform attention matrix
            attn_d = torch.ones(attn.shape[-2:], device=attn.device) / T    # [T, T]
            attn_d = attn_d[None, None, ...]                                # [1, 1, T, T]

            # High-pass component: local differences from uniform average
            attn_h = attn - attn_d                                          # [B, H, T, T]
            attn_h = attn_h * (1. + self.attn_scale_lamb[None, :, None, None])         # [B, H, T, T]
            attn = attn_d + attn_h                                          # [B, H, T, T]
            # attn = self.attn_drop(attn)
        if self.centered_attn:
            # Centered attention: Section 3.2 from https://arxiv.org/pdf/2306.01610
            attn_offset = -1 * torch.ones(attn.shape[-2:], device=attn.device) / T    # [T, T]
            attn = attn + attn_offset

        # Attention dropout: Zerveas includes this, but PyTorch's MultiheadAttention doesn't by default.
        # With local mask = 0, attention dropout has a change of zeroing out all attention weights for
        # some timesteps, which seems suboptimal, so we don't use attention dropout for now.
        # Note: I think dropout is applied after softmax in Pytorch's implentation (https://github.com/pytorch/pytorch/blob/main/torch/nn/functional.py#L6644)
        # This does mean attn scores may not add to 1 during training (https://github.com/huggingface/transformers/issues/31468).
        # attn = self.dropout(attn)

        # Aggregate values using attention
        out = torch.matmul(attn, v)  # [B, H, T, T] * [B, H, T, d_head] -> [B, H, T, d_head]
        if head_gate_values is not None:
            out = out * head_gate_values.view(1, -1, 1, 1)  # Per-head-kind gate, applied before heads are merged
        out = rearrange(out, 'b h t d_h -> b t (h d_h)')  # Reunify the heads, output is [B, T, D]

        # Output projection
        if not self.skip_out_proj:
            out = self.out_proj(out) # [B, T, D]
        # out = self.dropout(out)  # TODO No dropout for now

        # FeatScale
        if self.feat_scale:
            x_d, x_h = self.freq_decompose(out)
            x_d = x_d * self.feat_scale_lamb1
            x_h = x_h * self.feat_scale_lamb2
            out = out + x_d + x_h
        return out, attn  # Also return attn for visualization purposes


# ========================================================================
# Below code is from CvT: https://github.com/leoxiaobin/CvT/blob/main/lib/models/cls_cvt.py
# ========================================================================
from functools import partial
from itertools import repeat
# from torch._six import container_abcs

import logging
import os
from collections import OrderedDict

import numpy as np
import scipy
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange

from timm.models.layers import DropPath, trunc_normal_


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class Mlp(nn.Module):
    def __init__(self,
                 in_features,
                 hidden_features=None,
                 out_features=None,
                 act_layer=nn.GELU,
                 drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self,
                 dim_in,
                 dim_out,
                 num_heads,
                 qkv_bias=False,
                 attn_drop=0.,
                 proj_drop=0.,
                 method='linear',  # 'dw_bn', TODO @joshuafan changed to make this similar to original to full transformer
                 kernel_size=3,
                 stride=1,
                 padding="same",
                 attention_type='dot',
                 learnable_scale=False
                 ):
        super().__init__()
        self.stride = stride
        self.dim = dim_out
        self.num_heads = num_heads
        self.attention_type = attention_type
        self.learnable_scale = learnable_scale
        # head_dim = self.qkv_dim // num_heads
        if learnable_scale:
            self.scale = nn.Parameter(torch.tensor(dim_out ** -0.5), requires_grad=True)
        else:
            self.scale = dim_out ** -0.5

        # Decide how much to use positional vs content attention
        # init_gating = torch.ones(self.num_heads)*2 # Second half of heads prefer position attention
        # init_gating[0:self.num_heads//2] = -2  # First half of heads prefer content attention
        init_gating = torch.ones(self.num_heads)
        self.gating_param = nn.Parameter(init_gating, requires_grad=True)

        self.conv_proj_q = self._build_projection(
            dim_in, dim_out, kernel_size, padding,
            stride, 'linear' if method == 'avg' else method
        )
        self.conv_proj_k = self._build_projection(
            dim_in, dim_out, kernel_size, padding,
            stride, method
        )
        self.conv_proj_v = self._build_projection(
            dim_in, dim_out, kernel_size, padding,
            stride, method
        )

        self.proj_q = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.proj_k = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.proj_v = nn.Linear(dim_in, dim_out, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim_out, dim_out)
        self.proj_drop = nn.Dropout(proj_drop)

    def _build_projection(self,
                          dim_in,
                          dim_out,
                          kernel_size,
                          padding,
                          stride,
                          method):
        if method == 'dw_bn':
            proj = nn.Sequential(OrderedDict([
                ('conv', nn.Conv1d(
                    dim_in,
                    dim_out,
                    kernel_size=kernel_size,
                    padding=padding,
                    stride=stride,
                    bias=False,
                    groups=dim_in
                )),
                ('bn', nn.BatchNorm1d(dim_in)),
                ('rearrage', Rearrange('b c t -> b t c')),
            ]))
        elif method == 'avg':
            proj = nn.Sequential(OrderedDict([
                ('avg', nn.AvgPool1d(
                    kernel_size=kernel_size,
                    padding=padding,
                    stride=stride,
                    ceil_mode=True
                )),
                ('rearrage', Rearrange('b c t -> b t c')),
            ]))
        elif method == 'linear':
            proj = None
        else:
            raise ValueError('Unknown method ({})'.format(method))

        return proj

    def forward_conv(self, x):
        """
        Input/output are assumed to be [batch, seq_len, embed_dim] or [b, t, c]
        """
        x = rearrange(x, 'b t c -> b c t')

        if self.conv_proj_q is not None:
            q = self.conv_proj_q(x)
        else:
            q = rearrange(x, 'b c t -> b t c')

        if self.conv_proj_k is not None:
            k = self.conv_proj_k(x)
        else:
            k = rearrange(x, 'b c t -> b t c')

        if self.conv_proj_v is not None:
            v = self.conv_proj_v(x)
        else:
            v = rearrange(x, 'b c t -> b t c')

        return q, k, v

    def forward(self, x, src_mask=None):
        """Input/output assumed to be [batch, seq_len, embed_dim]
        mask should be [batch*num_heads, seq_len, seq_len]"""
        if (
            self.conv_proj_q is not None
            or self.conv_proj_k is not None
            or self.conv_proj_v is not None
        ):
            q, k, v = self.forward_conv(x)  # [batch, seq_len, embed_dim]
        else:
            q, k, v = x, x, x

        q = rearrange(self.proj_q(q), 'b t (h d) -> b h t d', h=self.num_heads)
        k = rearrange(self.proj_k(k), 'b t (h d) -> b h t d', h=self.num_heads)
        v = rearrange(self.proj_v(v), 'b t (h d) -> b h t d', h=self.num_heads)

        if self.attention_type == 'L2':
            # L2 self-attention: compute negative squared L2 distance
            # ||q_i - k_j||^2 = ||q_i||^2 + ||k_j||^2 - 2*q_i^T*k_j
            k = rearrange(k, 'b h t d -> b h d t') # [B, H, D, T]
            q_norm_sq = torch.sum(q**2, dim=-1, keepdim=True)  # [B, H, T, 1]
            k_norm_sq = torch.sum(k**2, dim=-2, keepdim=True)  # [B, H, 1, T]
            dot_product = torch.matmul(q, k)  # [B, H, T, T]
            
            # Negative squared L2 distance (higher similarity = smaller distance)
            attn_score = -0.5 * (q_norm_sq + k_norm_sq - 2 * dot_product) * self.scale
        else:
            # Standard dot-product attention
            attn_score = torch.einsum('bhlk,bhkt->bhlt', [q, k]) * self.scale  # [B, H, T, T]

        # if src_mask is not None:
        #     attn_score = attn_score + rearrange(src_mask, '(b h) l t -> b h l t', h=self.num_heads)

        # Add mask (relative position encoding)
        attn = F.softmax(attn_score, dim=-1)

        if src_mask is not None:
            gating = self.gating_param.view(1,-1,1,1)
            src_mask = rearrange(src_mask, '(b h) l t -> b h l t', h=self.num_heads)
            attn = (1.-torch.sigmoid(gating))*attn + torch.sigmoid(gating)*F.softmax(src_mask, dim=-1)  # First term is original content attention, second term is position attention
            attn /= attn.sum(dim=-1).unsqueeze(-1)
        attn = self.attn_drop(attn)

        x = torch.einsum('bhlt,bhtv->bhlv', [attn, v])
        x = rearrange(x, 'b h t d -> b t (h d)')  # [batch, seq_len, embed_dim]

        x = self.proj(x)
        x = self.proj_drop(x)  # [batch, seq_len, embed_dim]
        return x, attn


class ConvTransformerBlock(nn.Module):
    """
    Should be exact replacement for TransformerEncoderBatchNormLayer.
    """
    def __init__(self,
                 d_model,
                 n_head,
                 kernel_size,
                 dim_feedforward=2048,
                 dropout=0.1,
                 attention_type='dot',
                 learnable_scale=False):
        super().__init__()

        self.norm1 = BatchNorm1d(d_model, eps=1e-5)
        self.attn = Attention(
            d_model, d_model, n_head, attn_drop=dropout, proj_drop=dropout,
            kernel_size=kernel_size, attention_type=attention_type, learnable_scale=learnable_scale
        )

        self.drop_path = DropPath(dropout) \
            if dropout > 0. else nn.Identity()
        self.norm2 = BatchNorm1d(d_model, eps=1e-5)

        self.mlp = Mlp(
            in_features=d_model,
            hidden_features=dim_feedforward,
            drop=dropout
        )

    def forward(self, x, src_mask=None, src_key_padding_mask=None):
        """
        Input/output: [batch, seq_len (TIME), embed_dim] or [B, T, D]
        """
        res = x

        # Change shapes just for BatchNorm1d, then back
        x = x.permute((0, 2, 1))  # [batch, embed_dim, seq_len]
        x = self.norm1(x)
        x = x.permute((0, 2, 1))  # [batch, seq_len, embed_dim]

        x, attn = self.attn(x, src_mask=src_mask)  # [batch, seq_len, embed_dim]
        x = res + self.drop_path(x)

        # Change shapes just for BatchNorm1d, then back
        x = x.permute((0, 2, 1))  # [batch, embed_dim, seq_len]
        x = self.norm2(x)
        x = x.permute((0, 2, 1))  # [batch, seq_len, embed_dim]

        x = x + self.drop_path(self.mlp(x))
        return x, attn


class ConvEmbed(nn.Module):
    """ Image to Conv Embedding

    Source: https://github.com/microsoft/CvT/blob/main/lib/models/cls_cvt.py
    """

    def __init__(self,
                 patch_size=7,
                 in_chans=3,
                 embed_dim=64,
                 stride=4,
                 padding=2,
                 norm_layer=None):
        super().__init__()
        self.patch_size = patch_size

        self.proj = nn.Conv1d(
            in_chans, embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=padding
        )
        self.norm = norm_layer(embed_dim) if norm_layer else None

    def forward(self, x):
        """
        Input [batch, in_chans, time] or [B, V, T]
        Output [batch, embed_dim, time] or [B, D, T]
        """
        x = self.proj(x)

        if self.norm:
            x = self.norm(x)
        return x