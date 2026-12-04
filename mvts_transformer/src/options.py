import argparse


class Options(object):
    def __init__(self):
        # Handle command line arguments
        self.parser = argparse.ArgumentParser(description="Run a complete training pipeline. Optionally, a JSON configuration file can be used, to overwrite command-line arguments.")

        # Run from config file
        self.parser.add_argument('--config', dest='config_filepath',
                                 help='Configuration .json file (optional). Overwrites existing command-line args!')

        # Run from command-line arguments
        # I/O
        self.parser.add_argument("--output_dir", default="./output", help="Root output directory. Must exist. Time-stamped directories will be created inside.",)
        self.parser.add_argument("--data_dir", default="./data", help="Data directory")
        self.parser.add_argument("--load_model", help="Path to pre-trained model.")
        self.parser.add_argument('--resume', action='store_true',
                                 help='If set, will load `starting_epoch` and state of optimizer, besides model weights.')
        self.parser.add_argument('--change_output', action='store_true',
                                 help='Whether the loaded model will be fine-tuned on a different task (necessitating a different output layer)')
        self.parser.add_argument('--save_all', action='store_true',
                                 help='If set, will save model weights (and optimizer state) for every epoch; otherwise just latest')
        self.parser.add_argument('--name', dest='experiment_name', default='',
                                 help='A string identifier/name for the experiment to be run - it will be appended to the output directory name, before the timestamp')
        self.parser.add_argument(
            '--comment', type=str, default='', help='A comment/description of the experiment')
        self.parser.add_argument('--no_timestamp', action='store_true',
                                 help='If set, a timestamp will not be appended to the output directory name')
        self.parser.add_argument('--records_file', default='./records.xls',
                                 help='Excel file keeping all records of experiments')
        # System
        self.parser.add_argument('--console', action='store_true',
                                 help="Optimize printout for console output; otherwise for file")
        self.parser.add_argument('--print_interval', type=int, default=1,
                                 help='Print batch info every this many batches')
        self.parser.add_argument('--gpu', type=str, default='0',
                                 help='GPU index, -1 for CPU')
        self.parser.add_argument('--n_proc', type=int, default=-1,
                                 help='Number of processes for data loading/preprocessing. By default, equals num. of available cores.')
        self.parser.add_argument('--num_workers', type=int, default=0,
                                 help='dataloader threads. 0 for single-thread.')
        self.parser.add_argument('--seed', type=int,
                                 help='Seed used for splitting sets. None by default, set to an integer for reproducibility')

        # Dataset
        self.parser.add_argument('--limit_size', type=float, default=None,
                                 help="Limit  dataset to specified smaller random sample, e.g. for rapid debugging purposes. "
                                      "If in [0,1], it will be interpreted as a proportion of the dataset, "
                                      "otherwise as an integer absolute number of samples")
        self.parser.add_argument('--test_only', choices={'testset', 'fold_transduction'},
                                 help='If set, no training will take place; instead, trained model will be loaded and evaluated on test set')
        self.parser.add_argument('--data_class', type=str, default='weld',
                                 help="Which type of data should be processed.")
        self.parser.add_argument('--labels', type=str,
                                 help="In case a dataset contains several labels (multi-task), "
                                      "which type of labels should be used in regression or classification, i.e. name of column(s).")
        self.parser.add_argument('--shuffle_timesteps', action='store_true',
                                 help="""Whether timesteps should be shuffled.""")
        self.parser.add_argument('--test_from',
                                 help='If given, will read test IDs from specified text file containing sample IDs one in each row')
        self.parser.add_argument('--test_ratio', type=float, default=0,
                                 help="Set aside this proportion of the dataset as a test set")
        self.parser.add_argument('--val_ratio', type=float, default=0.2,
                                 help="Proportion of the dataset to be used as a validation set")
        self.parser.add_argument('--val_temporal_split', action='store_true', help="If set, split train/val set temporally.")
        self.parser.add_argument('--val_sequential_split', action='store_true', help="If set, split train/val set sequentially.")
        self.parser.add_argument('--cv_num_folds', type=int, default=0,
                                 help="If > 1, use K-fold train/val splits (overrides --val_ratio's split): hold out fold "
                                      "--cv_fold as val and train on the rest. Folds are contiguous blocks with "
                                      "--val_temporal_split / --val_sequential_split, else shuffled. Used by "
                                      "split_ensemble.py to train one ensemble member per fold.")
        self.parser.add_argument('--cv_fold', type=int, default=0, help="Which fold to hold out as val (with --cv_num_folds).")
        self.parser.add_argument('--pattern', type=str,
                                 help='Regex pattern used to select files contained in `data_dir`. If None, all data will be used.')
        self.parser.add_argument('--val_pattern', type=str, default=None,
                                 help="""Regex pattern used to select files contained in `data_dir` exclusively for the validation set.
                            If None, a positive `val_ratio` will be used to reserve part of the common data set.""")
        self.parser.add_argument('--test_pattern', type=str, default='TEST',
                                 help="""Regex pattern used to select files contained in `data_dir` exclusively for the test set.
                            If None, `test_ratio`, if specified, will be used to reserve part of the common data set.""")
        self.parser.add_argument('--normalization',
                                 choices={'standardization', 'minmax',
                                          'per_sample_std', 'per_sample_minmax'},
                                 default='standardization',
                                 help='If specified, will apply normalization on the input features of a dataset.')
        self.parser.add_argument('--normalize_label', action='store_true', 
                                 help="""If set, normalize the label (so the model predictions can have mean 0, std 1).""")
        self.parser.add_argument('--norm_from',
                                 help="""If given, will read normalization values (e.g. mean, std, min, max) from specified pickle file.
                            The columns correspond to features, rows correspond to mean, std or min, max.""")
        self.parser.add_argument('--subsample_factor', type=int,
                                 help='Sub-sampling factor used for long sequences: keep every kth sample')
        self.parser.add_argument('--baseline', type=int,
                                 help='Test a specific baseline for early prediction')
        self.parser.add_argument('--proportion', type=float,
                                 help='Proportion of dataset used for early prediction or autoregressive pretraining')

        # Training process
        self.parser.add_argument('--task', choices={"imputation", "transduction", "classification", "regression"},
                                 default="imputation",
                                 help=("Training objective/task: imputation of masked values,\n"
                                       "                          transduction of features to other features,\n"
                                       "                          classification of entire time series,\n"
                                       "                          regression of scalar(s) for entire time series"))
        self.parser.add_argument('--regression_loss', choices=['mse', 'hl_gauss'], default='mse',
                                 help="Loss function for regression task")
        self.parser.add_argument('--hl_gauss_num_bins', type=int, default=101,
                                 help="Number of bins for HL-Gauss loss")
        self.parser.add_argument('--hl_gauss_sigma_ratio', type=float, default=0.75,
                                 help="Ratio of sigma to bin width for HL-Gauss smoothing")
        self.parser.add_argument('--hl_gauss_min', type=float, default=None,
                                 help="Min value for HL-Gauss bins. If None, uses -5 when --normalize_label, else computed from training data")
        self.parser.add_argument('--hl_gauss_max', type=float, default=None,
                                 help="Max value for HL-Gauss bins. If None, uses 5 when --normalize_label, else computed from training data")
        self.parser.add_argument('--masking_ratio', type=float, default=0.15,
                                 help='Imputation: mask this proportion of each variable')
        self.parser.add_argument('--mean_mask_length', type=float, default=3,
                                 help="Imputation: the desired mean length of masked segments. Used only when `mask_distribution` is 'geometric'.")
        self.parser.add_argument('--mask_mode', choices={'separate', 'concurrent'}, default='separate',
                                 help=("Imputation: whether each variable should be masked separately "
                                       "or all variables at a certain positions should be masked concurrently"))
        self.parser.add_argument('--mask_distribution', choices={'geometric', 'bernoulli', 'autoregressive', 'early'}, default='geometric',
                                 help=("Imputation: whether each mask sequence element is sampled independently at random"
                                       "or whether sampling follows a markov chain (stateful), resulting in "
                                       "geometric distributions of masked squences of a desired mean_mask_length"))
        self.parser.add_argument('--exclude_feats', type=str, default=None,
                                 help='Imputation: Comma separated string of indices corresponding to features to be excluded from masking')
        self.parser.add_argument('--mask_feats', type=str, default='0, 1',
                                 help='Transduction: Comma separated string of indices corresponding to features to be masked')
        self.parser.add_argument('--start_hint', type=float, default=0.0,
                                 help='Transduction: proportion at the beginning of time series which will not be masked')
        self.parser.add_argument('--end_hint', type=float, default=0.0,
                                 help='Transduction: proportion at the end of time series which will not be masked')
        self.parser.add_argument('--harden', action='store_true',
                                 help='Makes training objective progressively harder, by masking more of the input')


        self.parser.add_argument('--epochs', type=int, default=400,
                                 help='Number of training epochs')
        self.parser.add_argument('--patience', type=int, default=1000,
                                 help='Early stopping patience (stop if val loss does not reach a new best after this many epochs)')
        self.parser.add_argument('--val_interval', type=int, default=2,
                                 help='Evaluate on validation set every this many epochs. Must be >= 1.')
        self.parser.add_argument(
            '--optimizer', choices={"Adam", "RAdam"}, default="Adam", help="Optimizer")
        self.parser.add_argument('--lr', type=float, default=1e-3,
                                 help='learning rate (default holds for batch size 64)')
        self.parser.add_argument('--lr_step', type=str, default='1000000',
                                 help='Comma separated string of epochs when to reduce learning rate by a factor of 10.'
                                      ' The default is a large value, meaning that the learning rate will not change.' \
                                      ' joshuafan: added option to set this to `plateauX` where X is the number of epochs to wait' \
                                      ' after a new best validation loss, before decreasing learning rate')
        self.parser.add_argument('--lr_factor', type=str, default='0.1',
                                 help=("Comma separated string of multiplicative factors to be applied to lr "
                                       "at corresponding steps specified in `lr_step`. If a single value is provided, "
                                       "it will be replicated to match the number of steps in `lr_step`."))
        self.parser.add_argument('--batch_size', type=int, default=64,
                                 help='Training batch size')
        self.parser.add_argument('--l2_reg', type=float, default=0,
                                 help='L2 weight regularization parameter')
        self.parser.add_argument('--l1_reg', type=float, default=0,
                                 help='L1 weight regularization parameter')
        self.parser.add_argument('--global_reg', action='store_true',
                                 help='If set, L2 regularization will be applied to all weights instead of only the output layer')
        self.parser.add_argument('--key_metric', choices={'loss', 'accuracy', 'precision'}, default='loss',
                                 help='Metric used for defining best epoch')
        self.parser.add_argument('--freeze', action='store_true',
                                 help='If set, freezes all layer parameters except for the output layer. Also removes dropout except before the output layer')
        self.parser.add_argument('--plot_accuracy', action='store_true',
                                 help='If set, plots a scatterplot of predicted and expected values of regression')
        self.parser.add_argument('--plot_loss', action='store_true',
                                 help='If set, plots a scatterplot of loss and loss with attention smoothness during supervised training')
        self.parser.add_argument('--topk_ensemble_sizes', type=int, nargs='*', default=[],
                                 help="""If non-empty, also evaluate on the test set at every validation checkpoint
                                 (every `val_interval` epochs) and cache predictions in memory. After training, for
                                 each K in this list, average together the test (and val) predictions from the K
                                 epochs with the best validation loss, and log the resulting metrics to
                                 '<pred_dir>/topk_ensemble_results.json'. This is a cheap alternative to stochastic
                                 weight averaging (averaging in prediction space instead of weight space), meant to
                                 reduce variance from picking a single best checkpoint. Adds extra test-set forward
                                 passes during training, so leave empty (default, disabled) unless this diagnostic
                                 is needed. Not supported with --regression_loss hl_gauss.""")
        self.parser.add_argument('--topk_window_sizes', type=int, nargs='*', default=[],
                                 help="""If non-empty, also compute a windowed prediction-averaging ensemble for
                                 each half-width W in this list: average together the val/test predictions of all
                                 cached eval epochs within W epochs of the single best (lowest val loss) epoch, i.e.
                                 a CONTIGUOUS window around the best epoch, instead of a global top-K by val loss
                                 (see --topk_ensemble_sizes). This mirrors how SWA averages a contiguous run of
                                 near-converged weights rather than cherry-picking the best checkpoints from
                                 anywhere in training, and adapts automatically to how quickly the model converges.
                                 Results are logged to '<pred_dir>/window_ensemble_results.json'. Reuses the same
                                 cached predictions as --topk_ensemble_sizes (triggers the same per-epoch test-set
                                 caching if that flag is empty), so setting only this flag costs the same as setting
                                 only --topk_ensemble_sizes. Not supported with --regression_loss hl_gauss.""")

        # Model
        self.parser.add_argument('--model', choices={"swin", "transformer", "LINEAR", "swin_pool", "smooth", "patch", "climax_smooth", "climax", "climax_smooth_pool", "convit", "convit_smooth", "convit_2", "climax_smooth_plot", "climax_max_pool", "climax_seqpool",
                                                     "ridge", "lasso", "random_forest", "xgboost", "mlp", "local_cnn"}, default="transformer",  # "local_cnn2"
                                 help="Model class")
        self.parser.add_argument('--smooth_attention', action='store_true',
                                 help="""If set, will smooth adjacent attention weights.""")
        self.parser.add_argument('--agg_vars', action='store_true',
                                 help="""Only applicable for ClimaX. If set, creates separate tokens for individual variables, and uses cross-variable attention to aggregate. Otherwise, lumps all variables together into a single token.""")
        self.parser.add_argument('--conv_transformer', action='store_true',
                                 help="""Only applicable for ClimaX. If set, uses depthwise separable convolution as encoder.""")
        self.parser.add_argument('--local_mask', type=int, default=-1,
                                 help="""Only applicable for ClimaX. If set to a non-negative integer, restrict attention to tokens within this distance""")
        self.parser.add_argument('--head_kinds', type=str, default='',
                                 help="""With --relative_pos_encoding erpe_headkinds_init or erpe_headkinds_parametric:
                                 comma-separated 'kind:count' initialisation of the attention heads (counts must sum
                                 to --num_heads), e.g. 'local:4,ema:6,window:4,cummean:2'.
                                 kinds: local (peak at offset 0,1,..), ema (exponential decay, multi-scale), window (moving average), cummean (uniform).
                                 With erpe_headkinds_init, each head gets a full free [2T-1] bias table (initialized
                                 to this formula, then unconstrained). With erpe_headkinds_parametric, only the
                                 formula's shape parameter (slope/decay-rate/half-width) is learnable per head, and
                                 the bias is recomputed from the formula every forward pass -- far fewer parameters,
                                 structurally smooth. See --relative_pos_encoding in this file and
                                 models/ts_climax.py:setup_relative_posenc.""")
        self.parser.add_argument('--causal_mask', action='store_true',
                                 help="""Only applicable for ClimaX. If set, uses causal mask in self-attention.""")
        self.parser.add_argument('--reg_lambda', type=float, default=0,
                                 help="""Regularizing weight for loss from attention smoothing.""")
        self.parser.add_argument('--reg_lambda_pool', type=float, default=0,
                                 help="""Regularizing weight for loss from POOLING attention smoothing.""")
        self.parser.add_argument('--pool_reg_type', choices=['l2smooth', 'l1smooth', 'entropy', 'variance'], default='l2smooth',
                                 help="""Regularizer applied to the pooling attention [B,H,T] with weight --reg_lambda_pool
                                 (requires --smooth_attention). l2smooth: squared temporal differences (original behavior);
                                 l1smooth: absolute differences; entropy: mean attention entropy (favors peaked maps);
                                 variance: temporal variance of the attention mass / (T-1)^2 (favors one compact interval).""")
        self.parser.add_argument('--lambda_posenc_smoothness', type=float, default=0,
                                 help="""Regularizing weight for loss for POS ENC smoothing.""")
        self.parser.add_argument('--lambda_locality', type=float, default=0, help="Weight for locality loss.")
        self.parser.add_argument('--lambda_erpe_linear', type=float, default=0, help="Weight for ERPE linear loss.")
        self.parser.add_argument('--lambda_focus', type=float, default=0, help="Weight for focus loss.")
        self.parser.add_argument('--lambda_jacobian', type=float, default=0, help="Weight for Jacobian reg loss.")
        self.parser.add_argument('--lambda_curvature', type=float, default=0,
                                 help="""Weight for curvature regularization: penalizes excess nonlinearity by
                                 comparing the model's prediction on an interpolated input (lambd*X1 + (1-lambd)*X2,
                                 same C-Mixup pairing/coefficient as --lambda_jacobian/--mixtype) against the
                                 LINEARLY interpolated prediction (lambd*f(X1) + (1-lambd)*f(X2)); the squared
                                 deviation is a cheap finite-difference curvature estimate (no second-derivative/
                                 Hessian machinery needed, just 3 forward passes in eval() mode).""")
        self.parser.add_argument('--lambda_temporal_grad_smooth', type=float, default=0,
                                 help="""Weight for temporal gradient-smoothness regularization: penalizes
                                 ||dy/dx_t - dy/dx_{t+1}|| (per-feature-normalized, L1, averaged over features)
                                 so the model's sensitivity to each timestep varies smoothly over time, instead
                                 of relying on one noisy timestep while ignoring its near-identical neighbors.
                                 Different from --lambda_jacobian (penalizes the MAGNITUDE of dy/dx at a point,
                                 no relation between timesteps) and --lambda_curvature (relates predictions at
                                 DIFFERENT EXAMPLES via interpolation, not across time within one example).
                                 Computed directly on the training batch (no extra forward passes needed), via
                                 a single reverse-mode Jacobian pass in eval() mode -- see
                                 models/ts_climax.py:temporal_grad_smooth_loss.""")
        self.parser.add_argument('--attention_type', choices=['dot', 'L2', 'krause'], default='dot',
                                 help="""Type of self-attention mechanism.""")
        self.parser.add_argument('--learnable_scale', action='store_true',
                                 help="""If set, the attention scale factor becomes a learnable parameter.""")
        self.parser.add_argument('--old_scale', action='store_true',
                                 help="""Backward compatibility: if set, Attention_Rel_Pos scale = emb_size^(-0.5), not (emb_size/num_heads)^(-0.5). output of embed_layer is not multiplied by sqrt(content_emb_dim).""")
        self.parser.add_argument('--krause_sigma_init', type=float, default=1.0,
                                 help="""Initial value for learnable sigma in Krause attention RBF kernel.""")
        self.parser.add_argument('--krause_top_k', type=int, default=-1,
                                 help="""Top-k sparsity for Krause attention. -1 means no sparsity (use all tokens in window). Combine with --local_mask for bounded-confidence behavior.""")

        # Oversmoothing tracking
        self.parser.add_argument('--track_oversmoothing', action='store_true',
                                 help="Track oversmoothing metrics (effective rank, cosine similarity, attention entropy, high-freq ratio)")
        self.parser.add_argument('--oversmoothing_log_interval', type=int, default=10,
                                 help="Compute oversmoothing metrics every N batches (default: 10)")
        self.parser.add_argument('--oversmoothing_epoch_interval', type=int, default=1,
                                 help="Compute oversmoothing metrics every N epochs (default: 1)")
        self.parser.add_argument('--pre_norm', action='store_true',
                                 help="""If set, normalize before attention.""")
        self.parser.add_argument('--residual_weight', action='store_true',
                                 help="""Only applicable for ClimaX. If set, allows the model to learn how much of the residual connection to use, by multiplying the residual by a learnable parameter.""")
        self.parser.add_argument('--qkv_identity_init', action='store_true',
                                 help="""If set, initialize W_Q, W_K, and W_V matrices to identity, so that at the beginning of training, attention is simply dot product similarity between input tokens. Only applicable if not using conv_projection.""")
        self.parser.add_argument('--tied_qk', action='store_true',
                                 help="""If set, use same matrix for W_Q and W_K.""")
        self.parser.add_argument('--key_bias', action='store_true',
                                 help="""If set, add bias (attention sink) as a column in key matrix.""")
        self.parser.add_argument('--skip_out_proj', action='store_true',
                                 help="""If set, skip the output projection in attention layer.""")
        self.parser.add_argument('--attn_gate', action='store_true',
                                 help="""Only applicable for ClimaX. If set, apply a learnable gated residual
                                 (LayerScale/ReZero-style) on the self-attention branch: h = h + gamma * SelfAttn(h),
                                 where gamma is a learnable scalar per layer, initialized to --attn_gate_init (near 0).
                                 This makes each transformer layer behave like an identity map (i.e. the model reduces
                                 to a per-timestep MLP, since the feedforward block is untouched) at initialization,
                                 and the model only learns to use cross-timestep attention where the gradient signal
                                 justifies it. The learned gamma per layer is also a diagnostic for how much
                                 cross-timestep interaction the dataset rewards.""")
        self.parser.add_argument('--attn_gate_init', type=float, default=1e-4,
                                 help="""Initial value of the learnable attention gate gamma (only used if
                                 --attn_gate is set). Set to exactly 0 for ReZero-style init (layer is exactly the
                                 identity/per-timestep-MLP at the start of training), or a small value like
                                 1e-4/1e-6 for LayerScale-style init.""")
        self.parser.add_argument('--head_gate', action='store_true',
                                 help="""Only applicable with --relative_pos_encoding erpe_headkinds_init. Unlike
                                 --attn_gate (one scalar gating the WHOLE attention branch per layer), this adds
                                 one learnable scalar gate PER HEAD-KIND (e.g. one for "local", one for "ema", one
                                 for "window", one for "cummean"), SHARED across all layers (since --head_kinds
                                 assigns the same kind to a given head index in every layer). The gate multiplies
                                 that head-kind's attention output (post attn@V, pre output-projection) in every
                                 layer, initialized to --head_gate_init. This lets the model learn which TYPES of
                                 cross-timestep dependency are worth their cost on a given dataset (e.g. keep
                                 "local"/"ema" open, shut off "cummean"/"window") instead of an all-or-nothing
                                 switch on attention as a whole. Can be combined with --attn_gate (multiplicative).""")
        self.parser.add_argument('--head_gate_init', type=float, default=0.0,
                                 help="""Initial value of the learnable per-head-kind gates (only used if
                                 --head_gate is set). 0 means every head-kind contributes nothing at init (model
                                 starts equivalent to --head_kinds having no effect, i.e. plain per-timestep MLP
                                 for this branch); 1 means full strength at init.""")

        self.parser.add_argument('--max_seq_len', type=int,
                                 help="""Maximum input sequence length. Determines size of transformer layers.
                                 If not provided, then the value defined inside the data class will be used.""")
        self.parser.add_argument('--data_window_len', type=int,
                                 help="""Used instead of the `max_seq_len`, when the data samples must be
                                 segmented into windows. Determines maximum input sequence length
                                 (size of transformer layers).""")
        self.parser.add_argument('--d_model', type=int, default=64,
                                 help='Internal dimension of transformer embeddings')
        self.parser.add_argument('--dim_feedforward', type=int, default=256,
                                 help='Dimension of dense feedforward part of transformer layer')
        self.parser.add_argument('--num_heads', type=int, default=8,
                                 help='Number of multi-headed attention heads')
        self.parser.add_argument('--num_layers', type=int, default=3,
                                 help='Number of transformer encoder layers (blocks)')
        self.parser.add_argument('--num_gpsa_layers', type=int, default=0,
                                 help='Number of GPSA layers')
        self.parser.add_argument('--dropout', type=float, default=0.1,
                                 help='Dropout applied to most transformer encoder layers')
        self.parser.add_argument('--pos_encoding', choices={'fixed_sin', 'learnable', 'learnable_zero_init', 'learnable_uniform_init',
                                                            'learnable_sin_init', 'learnable_tape_init', 'none'}, default='learnable_uniform_init',
                                 help='Method for ABSOLUTE positional encoding. learnable defaults to learnable_uniform_init')
        self.parser.add_argument('--where_to_add_abspos', type=str, choices=["start_add", "start_concat", "before_pool_add", "before_pool_concat",
                                                                             "pooling_before_softmax", "pooling_gating"], default="start_add",
                                 help='Where to inject the absolute positional embedding: at start (add), before seqpool (add/concat), or as learnable offset in the pooling softmax.')
        self.parser.add_argument('--relative_pos_encoding', choices={'alibi', 'erpe_zero_init', 'erpe_uniform_init',
                                                                     'erpe_alibi_init', 'erpe_alibi_init_fixedslopes',
                                                                     'erpe_convit_init', 'erpe_headkinds_init', 'erpe_headkinds_parametric', 'erpe_convalibi_init', 'erpe_convalibi_init_dilated',
                                                                     'erpe_convalibi_init_quadratic', 
                                                                     'erpe_convalibi_init_quadratic_clamped', 'erpe_convalibi_init_clamped',
                                                                     'convit', 'convit_half', 'rope', 'none'}, default='none',
                                 help='Method for RELATIVE positional encoding')
        self.parser.add_argument('--where_to_add_relpos', type=str, choices=["before", "after", "after_gating", "only_relpos"], default="before",
                                 help="""Where to add relative position offset (before or after softmax). If `after_gating` is set, do a learnable gating (convit style) where the model can decide how much to weight position & content attention""")
        self.parser.add_argument('--convit_slope', type=float, default=1.0, help="Slope for Convit relative positional encoding. Higher means more focused (narrower receptive field).")
        self.parser.add_argument('--alibi_max_slope', type=float, default=4.0, help="Steepest slope for Alibi (FIRST LAYER). Higher means more focused (narrower receptive field).")
        self.parser.add_argument('--alibi_min_slope', type=float, default=0.25, help="Shallowest slope for Alibi (FIRST LAYER). Higher means more focused (narrower receptive field). TODO: Not sure if this should depend on the data.")

        self.parser.add_argument('--conv_projection', action='store_true',
                                 help="""If true, use conv instead of linear for Q/K/V""")
        self.parser.add_argument('--activation', choices={'relu', 'gelu'}, default='gelu',
                                 help='Activation to be used in transformer encoder')
        self.parser.add_argument('--normalization_layer', choices={'BatchNorm', 'LayerNorm'}, default='BatchNorm',
                                 help='Normalization layer to be used internally in transformer encoder')
        self.parser.add_argument('--class_token', action='store_true',
                                 help='If set, will append class token to help predict global class')
        self.parser.add_argument('--stride', type=int, default=1,
                                 help='Stride between patches or convolutions')
        self.parser.add_argument('--patch_length', type=int, default=1,
                                 help='Number of time steps in each patch')
        self.parser.add_argument('--num_decoder_layers', type=int, default=2,
                                 help='Number of decoder layers')


        # Input pooling
        self.parser.add_argument('--input_pooling_patch', type=int, default=1,
                                 help="Number of time steps in each input pooling patch. Only used with sklearn models at this time.")
        self.parser.add_argument('--input_pooling_stride', type=int, default=1,
                                 help="Stride for input pooling. Only used with sklearn models at this time.")

        # Pooling
        self.parser.add_argument('--pool', type=str, choices=['seqpool', 'average', 'linear', 'seqpool_multihead', 'seqpool_multihead_fc1', 'seqpool_multihead_smoothed', 'seqpool_grouped', 'seqpool_cls', 'maxpool', 'max_seq_hybrid', 'average_max'], default='linear',
                                 help='Type of final pooling')

        # Oversmoothing related
        self.parser.add_argument('--lambda_neutreno', type=float, default=0,
                                 help="Weight for NeuTRENO regularization. See https://arxiv.org/pdf/2312.00751")
        self.parser.add_argument('--attn_scale', action='store_true',
                                help="""If set, learn scaling factors (per layer/head) for the high-frequency component of attn matrix. See https://arxiv.org/pdf/2203.05962""")
        self.parser.add_argument('--feat_scale', action='store_true',
                                help="""If set, learn scaling factors (per layer/channel) for the high-frequency component of embeddings (post-attention). See https://arxiv.org/pdf/2203.05962""")
        self.parser.add_argument('--centered_attn', action='store_true',
                                help="""If set, subtract 1/T from attention matrix so that it sums to 0 instead of 1. See https://arxiv.org/pdf/2306.01610""")

        # Local-CNN specific
        self.parser.add_argument('--dcn_rank', type=int, default=0,
                                 help="With --conv_type dcn: rank of the low-rank cross-layer weights (0 = full-rank DCN-V2).")
        self.parser.add_argument('--dcn_parallel', action='store_true',
                                 help="With --conv_type dcn: add a parallel deep MLP branch (DCN parallel structure).")
        self.parser.add_argument('--input_feature_bank', action='store_true',
                                 help="local_cnn only: append fixed causal multi-scale temporal features (difference, EMAs, cumulative mean) to each timestep's input. Needs --patch_length 1.")
        self.parser.add_argument('--conv_type', type=str, choices=['hierarchical', 'local', 'per_timestep', 'lstm', 'dcn'], default='hierarchical',
                                 help='Type of CNN')
        # self.parser.add_argument('--local_cnn2_batch_norm', action='store_true', help='Set to use batchnorm in LocalCNN2.')
        # self.parser.add_argument('--local_cnn2_spectral_norm', action='store_true', help='Set to use spectral norm in LocalCNN2.')

        # Augmentation
        self.parser.add_argument('--input_noise_std', type=float, default=0.0)

        # C-Mixup specific
        self.parser.add_argument('--mixtype', type=str, default='none', choices=['none', 'kde', 'random', 'dtw'],
                                 help="If set to kde, random, or dtw, use C-Mixup with given sampling probabilities. kde is recommended (interpolate beteen points with nearby labels)")
        self.parser.add_argument('--kde_bandwidth', type=float, default=1.0,
                                 help="bandwidth")
        self.parser.add_argument('--mix_alpha', type=float, default=2)
        self.parser.add_argument('--kde_type', type=str, default='gaussian', help = 'gaussian or tophat')
        self.parser.add_argument('--batch_type', default=0, type=int, help='1 for y batch and 2 for x batch and 3 for representation')
        self.parser.add_argument('--show_process', type=int, default = 0,
                                 help = 'show rmse and r^2 in the process')


    def parse(self):
        args = self.parser.parse_args()

        args.lr_step = [int(i) for i in args.lr_step.split(",")] if not args.lr_step.startswith("plateau") else args.lr_step
        args.lr_factor = [float(i) for i in args.lr_factor.split(",")]
        if (len(args.lr_step) > 1) and (len(args.lr_factor) == 1):
            args.lr_factor = len(args.lr_step) * args.lr_factor  # replicate
        assert len(args.lr_step) == len(
            args.lr_factor
        ), "You must specify as many values in `lr_step` as in `lr_factors`"

        if args.exclude_feats is not None:
            args.exclude_feats = [int(i) for i in args.exclude_feats.split(",")]
        args.mask_feats = [int(i) for i in args.mask_feats.split(",")]

        if args.val_pattern is not None:
            args.val_ratio = 0
            args.test_ratio = 0

        return args
