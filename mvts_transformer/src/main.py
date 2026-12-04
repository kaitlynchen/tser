"""
Written by George Zerveas

If you use any part of the code in this repository, please consider citing the following paper:
George Zerveas et al. A Transformer-based Framework for Multivariate Time Series Representation Learning, in
Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '21), August 14--18, 2021
"""

import random
from optimizers import get_optimizer
from models.loss import get_loss_module
from datasets.datasplit import split_dataset
from datasets.data import data_factory, Normalizer
from datasets.utils import process_data
from utils import utils, visualization_utils
from utils.hl_gauss import compute_hl_gauss_range
from running import setup, pipeline_factory, validate, check_progress, NEG_METRICS
from options import Options
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import torch
# from tqdm import tqdm
from tqdm.auto import tqdm  # https://stackoverflow.com/questions/63908917/progress-bar-using-tqdm-prints-in-a-new-line-everytime-the-update-is-called-on
import json
import pickle
import time
import sys
import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

logging.basicConfig(
    format="%(asctime)s | %(levelname)s : %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

logger.info("Loading packages ...")

# 3rd party packages

# Project modules


def main(config):
    total_epoch_time = 0
    total_eval_time = 0

    total_start_time = time.time()

    # Add file logging besides stdout
    file_handler = logging.FileHandler(os.path.join(config["output_dir"], "output.log"))
    logger.addHandler(file_handler)

    logger.info("Running:\n{}\n".format(" ".join(sys.argv)))  # command used to run

    if config["seed"] is not None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # Required due to CUBLAS https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)  # a few operations such as AdaptiveMaxPool2d do not have deterministic implementations
        random.seed(config["seed"])
        np.random.seed(config["seed"])

    device = torch.device(
        "cuda" if (torch.cuda.is_available() and config["gpu"] != "-1") else "cpu"
    )
    config['device'] = device
    logger.info("Using device: {}".format(device))
    if device == "cuda":
        logger.info("Device index: {}".format(torch.cuda.current_device()))

    # Build data
    if config["model"] is not None and config["model"] == "climax_smooth":
        from models.ts_climax import model_factory
    elif config["model"] is not None and config["model"] == "local_cnn":
        from models.local_cnn import model_factory
    else:
        from models.ts_transformer import model_factory

    logger.info("Loading and preprocessing data ...")
    data_class = data_factory[config["data_class"]]
    my_data = data_class(
        config["data_dir"],
        pattern=config["pattern"],
        n_proc=config["n_proc"],
        limit_size=config["limit_size"],
        config=config,
    )

    # Trim data for early prediction
    proportion = config["proportion"]
    length = 144
    if config["baseline"] == 1 and config["proportion"]:
        trimmed_train_data = my_data.feature_df.iloc[: int(proportion * length)]
        # every group of 365
        for i in range(1, int(my_data.feature_df.shape[0] / length)):
            trimmed_train_data = pd.concat(
                [
                    trimmed_train_data,
                    my_data.feature_df.iloc[
                        i * length : int((i + proportion) * length)
                    ],
                ]
            )

        my_data.all_df = trimmed_train_data
        my_data.feature_df = trimmed_train_data

    if config["task"] == "classification":
        validation_method = "StratifiedShuffleSplit"
        labels = my_data.labels_df.values.flatten()
    else:
        validation_method = "ShuffleSplit"
        labels = None

    # Split dataset
    if config['test_pattern'] is None:  # Use the pre-split fixed TEST set
        config['test_pattern'] = 'TEST'
    test_indices = None

    val_data = my_data
    val_indices = []
    test_data = None
    if config["test_pattern"]:  # used if test data come from different files / file patterns
        test_data = data_class(config["data_dir"], pattern=config["test_pattern"], n_proc=-1, config=config)
        test_indices = test_data.all_IDs
    if config["test_from"]:  # load test IDs directly from file, if available, otherwise use `test_set_ratio`. Can work together with `test_pattern`
        test_indices = list(set([line.rstrip() for line in open(config["test_from"]).readlines()]))
        try:
            test_indices = [int(ind) for ind in test_indices]  # integer indices
        except ValueError:
            pass  # in case indices are non-integers
        logger.info(
            "Loaded {} test IDs from file: '{}'".format(
                len(test_indices), config["test_from"]
            )
        )

    if config["val_pattern"]:  # used if val data come from different files / file patterns
        val_data = data_class(config["data_dir"], pattern=config["val_pattern"], n_proc=-1, config=config)
        if config["baseline"] == 2 and config["proportion"]:
            trimmed_val_data = None

            # every group of 365
            for i in range(int(val_data.feature_df.shape[0] / length)):
                mean_per_loc = val_data.feature_df.iloc[
                    i * length : (i + 1) * length
                ].mean(axis=0)
                nrows = int((i + proportion) * length) - i * length
                mean_replicated = pd.DataFrame(
                    np.repeat(
                        np.reshape(mean_per_loc.values, (1, 24)), length - nrows, axis=0
                    )
                )
                mean_replicated.columns = val_data.feature_df.columns
                trimmed_val_data = pd.concat(
                    [
                        trimmed_val_data,
                        val_data.feature_df.iloc[
                            i * length : int((i + proportion) * length)
                        ],
                        mean_replicated,
                    ]
                )

            val_data.all_df = trimmed_val_data
            val_data.feature_df = trimmed_val_data

        val_indices = val_data.all_IDs

    # Note: currently a validation set must exist, either with `val_pattern` or `val_ratio`
    # Using a `val_pattern` means that `val_ratio` == 0 and `test_ratio` == 0
    if config["val_ratio"] > 0:
        if config["cv_num_folds"] > 1:
            # K-fold split (for split-diversity ensembling, see split_ensemble.py): this run holds out
            # fold `cv_fold` of `cv_num_folds` as val. Folds are contiguous blocks when
            # --val_temporal_split / --val_sequential_split is set (so each val block is a
            # "future"/held-out slice like the single-split variants), else shuffled with a fixed
            # seed shared by all folds (so folds are disjoint and cover the data).
            assert 0 <= config["cv_fold"] < config["cv_num_folds"], "--cv_fold must be in [0, --cv_num_folds)"
            if config["val_temporal_split"]:
                my_data.time_df["example_idx"] = my_data.time_df.index
                start_times = my_data.time_df.groupby('example_idx').first()
                ordered_ids = np.array(start_times.sort_values("time_int").index)
            else:
                ordered_ids = np.array(my_data.all_IDs)
                if not config["val_sequential_split"]:
                    ordered_ids = np.random.RandomState(1337).permutation(ordered_ids)
            fold_ids = np.array_split(ordered_ids, config["cv_num_folds"])
            val_indices = fold_ids[config["cv_fold"]]
            train_indices = np.concatenate([f for i, f in enumerate(fold_ids) if i != config["cv_fold"]])
            print("CV split: fold {}/{}, {} train / {} val".format(
                config["cv_fold"], config["cv_num_folds"], len(train_indices), len(val_indices)))
        elif config["val_temporal_split"]:
            my_data.time_df["example_idx"] = my_data.time_df.index
            start_times = my_data.time_df.groupby('example_idx').first()  # Start time of each example
            print("VAL TEMPORAL SPLIT START TIMES", start_times)
            threshold = np.quantile(start_times["time_int"], 1 - config['val_ratio'])
            train_indices = start_times[start_times["time_int"] < threshold].index  # example_idx became index after groupby
            val_indices = start_times[start_times["time_int"] >= threshold].index
            print("Train indices", train_indices)
            print("Val indices", val_indices)
        elif config["val_sequential_split"]:
            cutoff = int(len(my_data.all_IDs) * (1 - config["val_ratio"]))
            print("Sequential split, Train indices", my_data.all_IDs)
            train_indices = my_data.all_IDs[0:cutoff]
            val_indices = my_data.all_IDs[cutoff:]
        else:
            print("Random split")
            train_indices, val_indices = split_dataset(
                data_indices=my_data.all_IDs,
                validation_method=validation_method,
                n_splits=1,
                validation_ratio=config["val_ratio"],
                random_seed=1337,
                labels=labels,
            )
            # `split_dataset` returns a list of indices *per fold/split*
            train_indices = train_indices[0]
            # `split_dataset` returns a list of indices *per fold/split*
            val_indices = val_indices[0]
    else:
        train_indices = my_data.all_IDs
        if test_indices is None:
            test_indices = []

    logger.info("{} samples may be used for training".format(len(train_indices)))
    logger.info("{} samples will be used for validation".format(len(val_indices)))
    logger.info("{} samples will be used for testing".format(len(test_indices)))

    if config["val_pattern"] != "TEST":
      assert len(set(train_indices) & set(val_indices)) == 0

    with open(os.path.join(config["output_dir"], "data_indices.json"), "w") as f:
        try:
            json.dump(
                {
                    "train_indices": list(map(int, train_indices)),
                    "val_indices": list(map(int, val_indices)),
                    "test_indices": list(map(int, test_indices)),
                },
                f,
                indent=4,
            )
        except ValueError:  # in case indices are non-integers
            json.dump(
                {
                    "train_indices": list(train_indices),
                    "val_indices": list(val_indices),
                    "test_indices": list(test_indices),
                },
                f,
                indent=4,
            )

    # Pre-process features
    normalizer = None
    if config["norm_from"]:
        with open(config["norm_from"], "rb") as f:
            norm_dict = pickle.load(f)
        normalizer = Normalizer(**norm_dict)
    elif config["normalization"] is not None:
        normalizer = Normalizer(config["normalization"])
        my_data.feature_df.loc[train_indices] = normalizer.normalize(
            my_data.feature_df.loc[train_indices]
        )
        if not config["normalization"].startswith("per_sample"):
            # get normalizing values from training set and store for future use
            norm_dict = normalizer.__dict__
            with open(
                os.path.join(config["output_dir"], "normalization.pickle"), "wb"
            ) as f:
                pickle.dump(norm_dict, f, pickle.HIGHEST_PROTOCOL)
    if normalizer is not None:
        if len(val_indices):
            val_data.feature_df.loc[val_indices] = normalizer.normalize(
                val_data.feature_df.loc[val_indices]
            )
        if len(test_indices):
            test_data.feature_df.loc[test_indices] = normalizer.normalize(
                test_data.feature_df.loc[test_indices]
            )

    if config["task"] == "regression" and config.get("regression_loss", "mse") == "hl_gauss":    
        train_labels = my_data.labels_df.loc[train_indices].values
        
        if config["hl_gauss_min"] is None or config["hl_gauss_max"] is None:
            if config.get("normalize_label", False):
                config["hl_gauss_min"] = -5.0
                config["hl_gauss_max"] = 5.0
            else:
                hl_min, hl_max = compute_hl_gauss_range(torch.tensor(train_labels), margin_factor=1.2)
                config["hl_gauss_min"] = hl_min
                config["hl_gauss_max"] = hl_max

    # Create model
    logger.info("Creating model ...")
    model = model_factory(config, my_data)

    if config["freeze"]:
        for name, param in model.named_parameters():
            if name.startswith("output_layer"):
                param.requires_grad = True
            else:
                param.requires_grad = False

    logger.info("Model:\n{}".format(model))
    logger.info("Total number of parameters: {}".format(utils.count_parameters(model)))
    logger.info(
        "Trainable parameters: {}".format(utils.count_parameters(model, trainable=True))
    )

    # Initialize optimizer
    if config["global_reg"]:
        weight_decay = config["l2_reg"]
        output_reg = None
    else:
        weight_decay = 0
        output_reg = config["l2_reg"]

    optim_class = get_optimizer(config["optimizer"])
    optimizer = optim_class(
        model.parameters(), lr=config["lr"], weight_decay=weight_decay
    )

    start_epoch = 0
    lr_step = 0  # current step index of `lr_step`
    lr = config["lr"]  # current learning step

    # Load model and optimizer state
    if args.load_model:
        model, optimizer, start_epoch = utils.load_model(
            model,
            config["load_model"],
            optimizer,
            config["resume"],
            config["change_output"],
            config["lr"],
            config["lr_step"],
            config["lr_factor"],
        )
    model.to(device)

    loss_module = get_loss_module(config)

    require_padding = (
        config["model"] is None
        or config["model"] == "transformer"
        or (
            config["model"] == "swin"
            and (config["task"] is None or config["task"] == "imputation")
        )
        or config["model"] == "smooth"
    )

    plot_losses = config["plot_loss"] and config["task"] == "regression"
    need_attn_weights=((config["model"] in ["smooth", "climax_smooth", "convit_smooth", "climax_smooth_plot", "climax_smooth_pool", "climax_max_pool", "climax_seqpool", "local_cnn", "local_cnn2", "transformer"]) and config["smooth_attention"]) or config["model"] == "transformer"
    use_smoothing = need_attn_weights and config["task"] == "regression"

    # Top-K / windowed prediction-averaging ensemble (cheap alternative to SWA,
    # see --topk_ensemble_sizes / --topk_window_sizes). Both reuse the same cached
    # per-epoch val/test predictions, so enabling either (or both) costs the same.
    topk_sizes = sorted(set(config.get("topk_ensemble_sizes") or []))
    topk_window_sizes = sorted(set(config.get("topk_window_sizes") or []))
    do_topk_ensemble = (len(topk_sizes) > 0 or len(topk_window_sizes) > 0) and test_data is not None
    if do_topk_ensemble and config.get("regression_loss", "mse") == "hl_gauss":
        logger.warning("--topk_ensemble_sizes/--topk_window_sizes are not supported with --regression_loss hl_gauss; disabling.")
        do_topk_ensemble = False

    if config["test_only"] == "testset":  # Only evaluate and skip training
        dataset_class, collate_fn, runner_class = pipeline_factory(config)
        test_dataset = dataset_class(test_data, test_indices)

        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=True,
            collate_fn=lambda x: collate_fn(x, max_len=model.max_len),
        )
        test_evaluator = runner_class(
            model,
            test_loader,
            device,
            loss_module,
            print_interval=config["print_interval"],
            console=config["console"],
        )
        aggr_metrics_test, per_batch_test = test_evaluator.evaluate(keep_all=True, config=config, require_padding=require_padding, need_attn_weights=need_attn_weights)
        print_str = "Test Summary: "
        for k, v in aggr_metrics_test.items():
            if k is not None and v is not None:
                print_str += "{}: {:8f} | ".format(k, v)
            else:
                # TODO: pretty print the loss here
                print(aggr_metrics_test)
        logger.info(print_str)
        return

    # If shuffling timesteps
    if config['shuffle_timesteps']:
        rng = np.random.default_rng(seed=config['seed'])
        timestep_indices = np.arange(my_data.max_seq_len)
        rng.shuffle(timestep_indices)
    else:
        timestep_indices = None

    # Initialize data generators
    dataset_class, collate_fn, runner_class = pipeline_factory(config)
    val_dataset = dataset_class(val_data, val_indices, timestep_indices=timestep_indices)

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=lambda x: collate_fn(x, max_len=model.max_len),
    )

    train_dataset = dataset_class(my_data, train_indices, timestep_indices=timestep_indices)

    if train_dataset.time_df is not None:
        print("Check timestamps. TRAIN", train_dataset.time_df.shape, train_dataset.time_df["timestamp"].min(), train_dataset.time_df["timestamp"].max())
        print("Check timestamps. VAL", val_dataset.time_df.shape, val_dataset.time_df["timestamp"].min(), val_dataset.time_df["timestamp"].max())

    # Store mean/std label
    config["label_mean"] = train_dataset.label_mean
    config["label_std"] = train_dataset.label_std

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=lambda x: collate_fn(x, max_len=model.max_len),
    )

    trainer = runner_class(
        model,
        train_loader,
        device,
        loss_module,
        optimizer,
        l1_reg=config["l1_reg"],
        l2_reg=output_reg,
        print_interval=config["print_interval"],
        console=config["console"],
    )
    val_evaluator = runner_class(
        model,
        val_loader,
        device,
        loss_module,
        print_interval=config["print_interval"],
        console=config["console"],
    )

    # For top-K prediction-averaging ensemble: built early (before training) so it can be
    # re-run at every validation checkpoint using the model's live (in-training) weights.
    topk_test_evaluator = None
    if do_topk_ensemble:
        topk_test_dataset = dataset_class(test_data, test_indices, timestep_indices=timestep_indices)
        topk_test_loader = DataLoader(
            dataset=topk_test_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=True,
            collate_fn=lambda x: collate_fn(x, max_len=model.max_len),
        )
        topk_test_evaluator = runner_class(
            model,
            topk_test_loader,
            device,
            loss_module,
            print_interval=config["print_interval"],
            console=config["console"],
        )

    tensorboard_writer = SummaryWriter(config["tensorboard_dir"])

    # initialize with +inf or -inf depending on key metric
    best_value = 1e16 if config["key_metric"] in NEG_METRICS else -1e16
    # (for validation) list of lists: for each epoch, stores metrics like loss, ...
    metrics = []
    best_metrics = {}

    # Evaluate on validation before training
    aggr_metrics_val, best_metrics, best_value = validate(
        val_evaluator,
        tensorboard_writer,
        config,
        best_metrics,
        best_value,
        epoch=0,
        require_padding=require_padding,
        need_attn_weights=need_attn_weights
    )
    metrics_names, metrics_values = zip(*aggr_metrics_val.items())
    metrics.append(list(metrics_values))

    logger.info("Starting training...")
    train_epochs = []
    train_losses_sup = []
    train_losses_smoothness = []
    train_losses_pool_smoothness = []
    train_losses_posenc = []
    train_losses_locality = []
    train_losses_erpe_linear = []
    train_losses_focus = []
    train_losses_jacobian = []
    train_losses_curvature = []
    train_losses_temporal_grad_smooth = []
    val_epochs = []
    val_losses = []
    all_val_preds = []

    # Top-K prediction-averaging ensemble bookkeeping (see --topk_ensemble_sizes)
    topk_epochs = []
    topk_val_losses = []
    topk_val_preds = []
    topk_test_preds = []
    topk_val_targets = None
    topk_test_targets = None

    # Oversmoothing metrics tracking
    oversmoothing_epochs = []
    oversmoothing_effective_ranks = []
    oversmoothing_cosine_sims = []  
    oversmoothing_attn_entropies = []  
    oversmoothing_attn_entropies_per_head = [] 
    oversmoothing_high_freq_ratios = []
    oversmoothing_effective_ranks_per_example = []
    oversmoothing_same_diff_ratios = []
    oversmoothing_attention_effective_ranks = []
    oversmoothing_depth_snapshots = []
    depth_snapshot_interval = config.get('oversmoothing_log_interval', 10)

    # Number of epochs since the previous "best" (for early stopping)
    num_epochs_no_improvement = 0
    num_epochs_no_improvement_no_lrdecay = 0

    # Store prediction/target of best model
    best_val_predictions = None
    best_val_targets = None


    print("MODEL", model)
    for epoch in tqdm(range(start_epoch + 1, config["epochs"] + 1), desc="Training Epoch", position=0, leave=True):
        mark = epoch if config["save_all"] else "last"
        epoch_start_time = time.time()
        # dictionary of aggregate epoch metrics
        aggr_metrics_train, _, _, supervised_loss, supervised_smoothness_loss, pool_smoothness_loss, posenc_loss, locality_loss, erpe_linear_loss, focus_loss, jacobian_loss, curvature_loss, temporal_grad_smooth_loss, oversmoothing_summary = trainer.train_epoch(config, epoch, keep_predictions=True, require_padding=require_padding, use_smoothing=use_smoothing, need_attn_weights=need_attn_weights)
        train_epochs.append(epoch)
        train_losses_sup.append(supervised_loss)
        train_losses_smoothness.append(supervised_smoothness_loss)
        train_losses_pool_smoothness.append(pool_smoothness_loss)
        train_losses_posenc.append(posenc_loss)
        train_losses_locality.append(locality_loss)
        train_losses_erpe_linear.append(erpe_linear_loss)
        train_losses_focus.append(focus_loss)
        train_losses_jacobian.append(jacobian_loss)
        train_losses_curvature.append(curvature_loss)
        train_losses_temporal_grad_smooth.append(temporal_grad_smooth_loss)
        
        # Store oversmoothing metrics if tracking is enabled
        if oversmoothing_summary is not None and len(oversmoothing_summary['effective_rank']) > 0:
            oversmoothing_epochs.append(epoch)
            oversmoothing_effective_ranks.append(oversmoothing_summary['effective_rank'])
            oversmoothing_cosine_sims.append(oversmoothing_summary['cosine_similarity'])
            oversmoothing_attn_entropies.append(oversmoothing_summary['attention_entropy'])
            oversmoothing_attn_entropies_per_head.append(oversmoothing_summary['attention_entropy_per_head'])
            oversmoothing_high_freq_ratios.append(oversmoothing_summary['high_freq_ratio'])
            oversmoothing_effective_ranks_per_example.append(oversmoothing_summary['effective_rank_per_example'])
            oversmoothing_same_diff_ratios.append(oversmoothing_summary['same_diff_ratio'])
            oversmoothing_attention_effective_ranks.append(oversmoothing_summary['attention_effective_rank'])
            
            if epoch == 1 or epoch % depth_snapshot_interval == 0 or epoch == config['epochs']:
                oversmoothing_depth_snapshots.append((epoch, oversmoothing_summary.copy()))
            
            # Log to tensorboard
            if config.get('track_oversmoothing', False):
                for layer_idx, val in enumerate(oversmoothing_summary['effective_rank']):
                    tensorboard_writer.add_scalar(f'oversmoothing/effective_rank_layer_{layer_idx}', val, epoch)
                for layer_idx, val in enumerate(oversmoothing_summary['cosine_similarity']):
                    tensorboard_writer.add_scalar(f'oversmoothing/cosine_similarity_layer_{layer_idx}', val, epoch)
                for layer_idx, val in enumerate(oversmoothing_summary['attention_entropy']):
                    tensorboard_writer.add_scalar(f'oversmoothing/attention_entropy_layer_{layer_idx}', val, epoch)
                for layer_idx, val in enumerate(oversmoothing_summary['high_freq_ratio']):
                    tensorboard_writer.add_scalar(f'oversmoothing/high_freq_ratio_layer_{layer_idx}', val, epoch)
                for layer_idx, val in enumerate(oversmoothing_summary['effective_rank_per_example']):
                    tensorboard_writer.add_scalar(f'oversmoothing/effective_rank_per_example_layer_{layer_idx}', val, epoch)
                for layer_idx, val in enumerate(oversmoothing_summary['same_diff_ratio']):
                    tensorboard_writer.add_scalar(f'oversmoothing/same_diff_ratio_layer_{layer_idx}', val, epoch)
                for layer_idx, val in enumerate(oversmoothing_summary['attention_effective_rank']):
                    tensorboard_writer.add_scalar(f'oversmoothing/attention_effective_rank_layer_{layer_idx}', val, epoch)

        # Log learned attention-gate values (LayerScale/ReZero-style gamma per layer), if enabled.
        # Diagnostic for how much cross-timestep attention the model/dataset ends up using.
        if config.get('attn_gate', False) and hasattr(model, 'get_attn_gate_values'):
            for layer_idx, gamma in enumerate(model.get_attn_gate_values()):
                tensorboard_writer.add_scalar(f'attn_gate/gamma_layer_{layer_idx}', gamma, epoch)

        # Log learned per-head-kind gate values, if enabled. Diagnostic for which TYPES of
        # cross-timestep dependency (local/ema/window/cummean) the model/dataset ends up using.
        if config.get('head_gate', False) and hasattr(model, 'get_head_gate_values'):
            head_gate_values = model.get_head_gate_values()
            if head_gate_values is not None:
                for kind, val in head_gate_values.items():
                    tensorboard_writer.add_scalar(f'head_gate/{kind}', val, epoch)

        if config["baseline"] is not None:
            # early prediction
            if epoch == config["epochs"]:
                aggr_metrics_train, predictions = trainer.train_epoch(config, epoch, keep_predictions=True, need_attn_weights=need_attn_weights)
                aggr_metrics_train, predictions, targets = trainer.train_epoch(config, epoch, keep_predictions=True, need_attn_weights=need_attn_weights)

                example = 1
                dimension = 1
                time_to_forecast = 50
                predictions = predictions[0].cpu().detach().numpy()
                targets = targets[0].cpu().detach().numpy()
                predictions = predictions[example, :, dimension]
                targets = targets[example, :, dimension]

                plt.plot(predictions, label="Predictions", marker="o")
                plt.plot(targets, label="Targets", marker="o")
                plt.legend(["Predictions", "Targets"])
                plt.ylabel("Feature values")
                plt.xlabel("Time step")
                plt.title("Forecast accuracy of autoregressive transformers")
                plt.savefig(os.path.join(config["plot_dir"], "forecast_accuracy.png"))
                plt.close()

        epoch_runtime = time.time() - epoch_start_time
        # print()
        # print_str = "Epoch {} Training Summary: ".format(epoch)
        # for k, v in aggr_metrics_train.items():
        #     tensorboard_writer.add_scalar("{}/train".format(k), v, epoch)
        #     print_str += "{}: {:8f} | ".format(k, v)
        # logger.info(print_str)
        # logger.info(
        #     "Epoch runtime: {} hours, {} minutes, {} seconds\n".format(
        #         *utils.readable_time(epoch_runtime)
        #     )
        # )
        total_epoch_time += epoch_runtime
        avg_epoch_time = total_epoch_time / (epoch - start_epoch)
        avg_batch_time = avg_epoch_time / len(train_loader)
        avg_sample_time = avg_epoch_time / len(train_dataset)
        # logger.info(
        #     "Avg epoch train. time: {} hours, {} minutes, {} seconds".format(
        #         *utils.readable_time(avg_epoch_time)
        #     )
        # )
        # logger.info("Avg batch train. time: {} seconds".format(avg_batch_time))
        # logger.info("Avg sample train. time: {} seconds".format(avg_sample_time))

        # evaluate if first or last epoch or at specified interval
        if ((epoch == config["epochs"]) or (epoch == start_epoch + 1) or (epoch % config["val_interval"] == 0)):
            old_best_value = best_value
            aggr_metrics_val, best_metrics, best_value, predictions, targets = validate(
                val_evaluator,
                tensorboard_writer,
                config,
                best_metrics,
                best_value,
                epoch,
                require_padding=require_padding,
                keep_predictions=True,
                need_attn_weights=need_attn_weights
            )
            metrics_names, metrics_values = zip(*aggr_metrics_val.items())
            metrics.append(list(metrics_values))
            val_epochs.append(epoch)
            val_losses.append(aggr_metrics_val['loss'])
            all_val_preds.append(predictions)

            # Top-K prediction-averaging ensemble: cache this epoch's val + test predictions,
            # keyed by this epoch's val loss (used later to pick the top-K epochs).
            if do_topk_ensemble:
                with torch.no_grad():
                    _, _, test_preds_epoch, test_targets_epoch = topk_test_evaluator.evaluate(
                        epoch,
                        config,
                        keep_predictions=True,
                        require_padding=require_padding,
                        keep_all=True,
                        need_attn_weights=need_attn_weights,
                    )
                topk_epochs.append(epoch)
                topk_val_losses.append(aggr_metrics_val["loss"])
                topk_val_preds.append(predictions)
                topk_test_preds.append(test_preds_epoch)
                if topk_val_targets is None:
                    topk_val_targets = targets
                if topk_test_targets is None:
                    topk_test_targets = test_targets_epoch

            # If this was a new best model, save validation predictions/targets, and reset
            # the "num_epochs_no_improvement" counter
            if best_value != old_best_value:
                best_val_predictions = predictions
                best_val_targets = targets
                num_epochs_no_improvement = 0
                num_epochs_no_improvement_no_lrdecay = 0
            else:
                num_epochs_no_improvement += config["val_interval"]
                num_epochs_no_improvement_no_lrdecay += config["val_interval"]

        if num_epochs_no_improvement > config["patience"]:
            print(f"Early stopping: no improvement for {config['patience']} epochs")
            break

        # utils.save_model(
        #     os.path.join(config["save_dir"], "model_{}.pth".format(mark)),
        #     epoch,
        #     model,
        #     optimizer,
        # )

        # Decay LR on plateau: Does not really work well currently!
        if isinstance(config["lr_step"], str) and config["lr_step"].startswith("plateau"):
            if num_epochs_no_improvement_no_lrdecay > int(config["lr_step"].split("plateau")[1]):
                utils.save_model(
                    os.path.join(config["save_dir"], "model_{}.pth".format(epoch)),
                    epoch,
                    model,
                    optimizer,
                )
                lr = lr * config["lr_factor"][lr_step]
                logger.info(f"Learning rate updated to: {lr}")
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
                num_epochs_no_improvement_no_lrdecay = 0

        elif epoch == config["lr_step"][lr_step]:  # Learning rate scheduling
            utils.save_model(
                os.path.join(config["save_dir"], "model_{}.pth".format(epoch)),
                epoch,
                model,
                optimizer,
            )
            lr = lr * config["lr_factor"][lr_step]

            # so that this index does not get out of bounds
            if lr_step < len(config["lr_step"]) - 1:
                lr_step += 1
            logger.info(f"Learning rate updated to: {lr}")
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

        # Difficulty scheduling
        if config["harden"] and check_progress(epoch):
            train_loader.dataset.update()
            val_loader.dataset.update()
        tqdm._instances.clear()  # https://stackoverflow.com/questions/41707229/why-is-tqdm-printing-to-a-newline-instead-of-updating-the-same-line/57072638#57072638

    # Top-K prediction-averaging ensemble: for each K, average together the test (and val)
    # predictions of the K epochs with the lowest validation loss, and log the resulting metrics.
    # Cheap alternative to SWA (averages in prediction space instead of weight space), meant
    # to reduce variance from relying on a single best-checkpoint epoch.
    if do_topk_ensemble and len(topk_epochs) > 0 and len(topk_sizes) > 0:
        topk_ensemble_results = {}
        order = np.argsort(topk_val_losses)  # ascending: lowest (best) val loss first
        for k in topk_sizes:
            k_eff = min(k, len(order))
            top_idx = order[:k_eff]
            avg_val_pred = np.mean(np.stack([topk_val_preds[i] for i in top_idx], axis=0), axis=0)
            avg_test_pred = np.mean(np.stack([topk_test_preds[i] for i in top_idx], axis=0), axis=0)
            val_loss_topk = float(np.mean((avg_val_pred - topk_val_targets) ** 2))
            test_loss_topk = float(np.mean((avg_test_pred - topk_test_targets) ** 2))
            topk_ensemble_results[str(k)] = {
                "k_requested": k,
                "k_effective": int(k_eff),
                "epochs_used": [int(topk_epochs[i]) for i in top_idx],
                "val_loss": val_loss_topk,
                "test_loss": test_loss_topk,
            }
            logger.info(
                "Top-K ensemble (K={}, {} epochs used {}): val loss={:.4f}, test loss={:.4f}".format(
                    k, k_eff, topk_ensemble_results[str(k)]["epochs_used"], val_loss_topk, test_loss_topk
                )
            )

        topk_results_path = os.path.join(config["pred_dir"], "topk_ensemble_results.json")
        with open(topk_results_path, "w") as f:
            json.dump(topk_ensemble_results, f, indent=4)
        logger.info("Saved top-K ensemble results to '{}'".format(topk_results_path))

    # Windowed prediction-averaging ensemble: instead of a global top-K by val loss (which
    # can span very different points in training -- e.g. epoch 18 alongside epoch 225 -- see
    # VAL_TEST_CORRELATION_NOTES.md), average over a CONTIGUOUS window of epochs around the
    # single best (lowest val loss) epoch. This mirrors how SWA averages a contiguous run of
    # near-converged weights rather than cherry-picking the best checkpoints from anywhere in
    # training, and adapts automatically to how quickly the model converges (a fast-converging
    # run naturally has fewer eval points within a given epoch-distance of the best epoch, so
    # there is no need to hand-tune K down for it).
    if do_topk_ensemble and len(topk_epochs) > 0 and len(topk_window_sizes) > 0:
        window_ensemble_results = {}
        best_idx = int(np.argmin(topk_val_losses))
        best_epoch = topk_epochs[best_idx]
        topk_epochs_arr = np.array(topk_epochs)
        for w in topk_window_sizes:
            window_idx = np.where(np.abs(topk_epochs_arr - best_epoch) <= w)[0]
            avg_val_pred = np.mean(np.stack([topk_val_preds[i] for i in window_idx], axis=0), axis=0)
            avg_test_pred = np.mean(np.stack([topk_test_preds[i] for i in window_idx], axis=0), axis=0)
            val_loss_w = float(np.mean((avg_val_pred - topk_val_targets) ** 2))
            test_loss_w = float(np.mean((avg_test_pred - topk_test_targets) ** 2))
            window_ensemble_results[str(w)] = {
                "window_halfwidth": w,
                "best_epoch": int(best_epoch),
                "n_epochs_used": int(len(window_idx)),
                "epochs_used": [int(topk_epochs[i]) for i in window_idx],
                "val_loss": val_loss_w,
                "test_loss": test_loss_w,
            }
            logger.info(
                "Windowed ensemble (W={}, {} epochs used, range [{},{}], best_epoch={}): val loss={:.4f}, test loss={:.4f}".format(
                    w, len(window_idx), int(topk_epochs_arr[window_idx].min()), int(topk_epochs_arr[window_idx].max()),
                    best_epoch, val_loss_w, test_loss_w
                )
            )

        window_results_path = os.path.join(config["pred_dir"], "window_ensemble_results.json")
        with open(window_results_path, "w") as f:
            json.dump(window_ensemble_results, f, indent=4)
        logger.info("Saved windowed ensemble results to '{}'".format(window_results_path))

    # Scatterplot on validation set
    if best_val_predictions is None:
        print("best_val_predictions is None")
    else:
        visualization_utils.plot_single_scatter_file(best_val_predictions, best_val_targets, "predicted", "true", config['plot_dir'],
                                                 title_description=f"{config['experiment_name']}",
                                                 filename_description="val", should_align=True)

    # Finally compute test prediction using best model (best on validation set)
    aggr_metrics_test = None
    if test_data is not None:
        # Load best model
        model = utils.load_model(
            model,
            os.path.join(config["save_dir"], "model_best.pth")
        )

        # Set up test dataset
        dataset_class, collate_fn, runner_class = pipeline_factory(config)
        test_dataset = dataset_class(test_data, test_indices, timestep_indices=timestep_indices)
        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=True,
            collate_fn=lambda x: collate_fn(x, max_len=model.max_len),
        )
        test_evaluator = runner_class(
            model,
            test_loader,
            device,
            loss_module,
            print_interval=config["print_interval"],
            console=config["console"],
        )

        # Evaluate on test dataset, plot scatterplot
        with torch.no_grad():
            aggr_metrics_test, per_batch_test, predictions_test, targets_test = test_evaluator.evaluate(best_metrics["epoch"], config=config, keep_predictions=True, require_padding=require_padding, need_attn_weights=need_attn_weights)
            # Saved so predictions can be ensembled across runs (see split_ensemble.py)
            np.savez(os.path.join(config["pred_dir"], "test_predictions.npz"),
                     predictions=predictions_test, targets=targets_test, epoch=best_metrics["epoch"])
            if config["plot_accuracy"]:
                visualization_utils.plot_single_scatter_file(predictions_test, targets_test, "predicted", "true", config['plot_dir'],
                                                             title_description=f"{config['experiment_name']}",
                                                             filename_description="test", should_align=True)

    # Plot loss curves
    if plot_losses:
        plt.plot(train_epochs[1:], train_losses_sup[1:], label="Train loss (MSE, supervised)")
        if config["smooth_attention"] and config["reg_lambda"] > 0:
            plt.plot(train_epochs[1:], train_losses_smoothness[1:], label="Attn smoothness loss")
        if config["smooth_attention"] and config["reg_lambda_pool"] > 0:
            plt.plot(train_epochs[1:], train_losses_pool_smoothness[1:], label="Pool attn smoothness loss")
        if config["lambda_posenc_smoothness"] > 0:
            plt.plot(train_epochs[1:], train_losses_posenc[1:], label="Pos enc smoothness loss")
        if config["lambda_locality"] > 0:
            plt.plot(train_epochs[1:], train_losses_locality[1:], label="Locality loss")
        if config["lambda_erpe_linear"] > 0:
            plt.plot(train_epochs[1:], train_losses_erpe_linear[1:], label="ERPE linear loss")
        if config["lambda_focus"] > 0:
            plt.plot(train_epochs[1:], train_losses_focus[1:], label="Focus loss")
        if config["lambda_jacobian"] > 0:
            plt.plot(train_epochs[1:], train_losses_jacobian[1:], label="Jacobian loss")
        if config["lambda_curvature"] > 0:
            plt.plot(train_epochs[1:], train_losses_curvature[1:], label="Curvature loss")
        if config["lambda_temporal_grad_smooth"] > 0:
            plt.plot(train_epochs[1:], train_losses_temporal_grad_smooth[1:], label="Temporal grad smoothness loss")
        plt.plot(val_epochs[1:], val_losses[1:], label="Val loss (MSE)")
        plt.ylabel("Loss")
        plt.xlabel("Epoch")
        plt.title("Losses per epoch")
        plt.legend()
        plt.savefig(os.path.join(config["plot_dir"], "losses.png"))
        plt.close()

    # # Evaluate each epoch's predictions, and the average prediction
    all_val_preds = torch.from_numpy(np.stack(all_val_preds, axis=0))  # [epoch, val_examples]
    # all_val_preds = all_val_preds[all_val_preds.shape[0]//2:, :]  # get only the later part of trained models
    # targets = torch.from_numpy(targets.flatten())  # [val_examples]
    # ensemble_preds = torch.mean(all_val_preds, dim=0)
    # epoch_losses = []
    # for i in range(all_val_preds.shape[0]):
    #     epoch_losses.append(loss_module(all_val_preds[i], targets).mean().item())
    # print("===============  Ensemble test =================")
    # print("Epoch losses", epoch_losses)
    # print("Best epoch loss", min(epoch_losses))
    # print("Ensembled pred loss", loss_module(ensemble_preds, targets).mean().item())
    # print("=============================================")

    # Export evolution of metrics over epochs
    header = metrics_names
    metrics_filepath = os.path.join(
        config["output_dir"], "metrics_" + config["experiment_name"] + ".xls"
    )
    book = utils.export_performance_metrics(
        metrics_filepath, metrics, header, sheet_name="metrics"
    )

    if config.get('track_oversmoothing', False) and len(oversmoothing_effective_ranks) > 0:
        oversmoothing_data = {'epoch': oversmoothing_epochs}
        
        # Add per-layer metrics
        num_embed_layers = len(oversmoothing_effective_ranks[0]) if oversmoothing_effective_ranks else 0
        num_attn_layers = len(oversmoothing_attn_entropies[0]) if oversmoothing_attn_entropies else 0
        
        for layer_idx in range(num_embed_layers):
            oversmoothing_data[f'effective_rank_layer_{layer_idx}'] = [x[layer_idx] for x in oversmoothing_effective_ranks]
            oversmoothing_data[f'cosine_similarity_layer_{layer_idx}'] = [x[layer_idx] for x in oversmoothing_cosine_sims]
            oversmoothing_data[f'high_freq_ratio_layer_{layer_idx}'] = [x[layer_idx] for x in oversmoothing_high_freq_ratios]
            oversmoothing_data[f'effective_rank_per_example_layer_{layer_idx}'] = [x[layer_idx] for x in oversmoothing_effective_ranks_per_example]
            oversmoothing_data[f'same_diff_ratio_layer_{layer_idx}'] = [x[layer_idx] for x in oversmoothing_same_diff_ratios]
        for layer_idx in range(num_attn_layers):
            oversmoothing_data[f'attention_entropy_layer_{layer_idx}'] = [x[layer_idx] for x in oversmoothing_attn_entropies]
            oversmoothing_data[f'attention_effective_rank_layer_{layer_idx}'] = [x[layer_idx] for x in oversmoothing_attention_effective_ranks]

        oversmoothing_df = pd.DataFrame(oversmoothing_data)
        oversmoothing_filepath = os.path.join(
            config["output_dir"], "oversmoothing_metrics_" + config["experiment_name"] + ".csv"
        )
        oversmoothing_df.to_csv(oversmoothing_filepath, index=False)
        logger.info("Exported oversmoothing metrics to '{}'".format(oversmoothing_filepath))

        def plot_metrics_per_layer(config, train_epochs, metrics_by_layer, metric_name, metric_name_filename):
            """
            Plots evolution of metrics over training epochs. Each layer is a line.

            metrics_by_layer should be a list of lists: outer list is over epochs, inner list is over layers.
            So metrics_by_layer[epoch][layer] gives the metric value for that layer at that epoch.
            """
            plt.figure(figsize=(10, 6))
            for layer_idx in range(len(metrics_by_layer[0])):
                plt.plot(train_epochs, [x[layer_idx] for x in metrics_by_layer],
                         label=f'Layer {layer_idx}', marker='o', markersize=2)
            plt.xlabel('Epoch')
            plt.ylabel(metric_name)
            plt.title(f'{metric_name} per Layer over Training')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(config["plot_dir"], f"oversmoothing_{metric_name_filename}.png"), dpi=150)
            plt.close()

        # Plot oversmoothing metrics
        # 1. Effective Rank per layer
        plot_metrics_per_layer(config, oversmoothing_epochs, oversmoothing_effective_ranks, "Effective Rank", "effective_rank")
        
        # 2. Cosine Similarity per layer
        plot_metrics_per_layer(config, oversmoothing_epochs, oversmoothing_cosine_sims, "Average Cosine Similarity", "cosine_similarity")

        # 3. Attention Entropy per layer
        plot_metrics_per_layer(config, oversmoothing_epochs, oversmoothing_attn_entropies, "Attention Entropy", "attention_entropy")

        # 4. High-Frequency Energy Ratio per layer
        plot_metrics_per_layer(config, oversmoothing_epochs, oversmoothing_high_freq_ratios, "High-Frequency Energy Ratio", "high_freq_ratio")

        # 5. Effective Rank (per example) per layer
        plot_metrics_per_layer(config, oversmoothing_epochs, oversmoothing_effective_ranks_per_example, "Effective Rank (per example)", "effective_rank_per_example")

        # 6. Same/Different class ratio per layer
        plot_metrics_per_layer(config, oversmoothing_epochs, oversmoothing_same_diff_ratios, "Ratio of same example/diff example token distances", "same_diff_ratio")

        # 7. Attention Effective Rank per layer
        plot_metrics_per_layer(config, oversmoothing_epochs, oversmoothing_attention_effective_ranks, "Attention Effective Rank", "attention_effective_rank")

        
        logger.info("Saved oversmoothing plots to '{}'".format(config["plot_dir"]))
        
        # ===== DEPTH-WISE PLOTS (metrics across layers at different epochs) =====
        if len(oversmoothing_depth_snapshots) > 0:
            # Get layer labels for x-axis
            embed_layer_labels = ['Input'] + [f'Layer {i+1}' for i in range(num_embed_layers - 1)]
            attn_layer_labels = [f'Layer {i+1}' for i in range(num_attn_layers)]
            
            # 1. Depth-wise Effective Rank
            plt.figure(figsize=(12, 6))
            for epoch_num, snapshot in oversmoothing_depth_snapshots:
                plt.plot(range(num_embed_layers), snapshot['effective_rank'], 
                         label=f'Epoch {epoch_num}', marker='o')
            plt.xticks(range(num_embed_layers), embed_layer_labels, rotation=45)
            plt.xlabel('Layer')
            plt.ylabel('Effective Rank')
            plt.title('Effective Rank Across Network Depth')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(config["plot_dir"], "oversmoothing_depth_effective_rank.png"), dpi=150)
            plt.close()
            
            # 2. Depth-wise Cosine Similarity
            plt.figure(figsize=(12, 6))
            for epoch_num, snapshot in oversmoothing_depth_snapshots:
                plt.plot(range(num_embed_layers), snapshot['cosine_similarity'], 
                         label=f'Epoch {epoch_num}', marker='o')
            plt.xticks(range(num_embed_layers), embed_layer_labels, rotation=45)
            plt.xlabel('Layer')
            plt.ylabel('Average Cosine Similarity')
            plt.title('Cosine Similarity Across Network Depth')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(config["plot_dir"], "oversmoothing_depth_cosine_similarity.png"), dpi=150)
            plt.close()
            
            # 3. Depth-wise High-Frequency Ratio
            plt.figure(figsize=(12, 6))
            for epoch_num, snapshot in oversmoothing_depth_snapshots:
                plt.plot(range(num_embed_layers), snapshot['high_freq_ratio'], 
                         label=f'Epoch {epoch_num}', marker='o')
            plt.xticks(range(num_embed_layers), embed_layer_labels, rotation=45)
            plt.xlabel('Layer')
            plt.ylabel('High-Freq Energy Ratio')
            plt.title('High-Frequency Energy Ratio Across Network Depth')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(config["plot_dir"], "oversmoothing_depth_high_freq_ratio.png"), dpi=150)
            plt.close()
            
            # 4. Depth-wise Attention Entropy (averaged across heads)
            plt.figure(figsize=(12, 6))
            for epoch_num, snapshot in oversmoothing_depth_snapshots:
                plt.plot(range(num_attn_layers), snapshot['attention_entropy'], 
                         label=f'Epoch {epoch_num}', marker='o')
            plt.xticks(range(num_attn_layers), attn_layer_labels, rotation=45)
            plt.xlabel('Layer')
            plt.ylabel('Attention Entropy')
            plt.title('Attention Entropy Across Network Depth')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(config["plot_dir"], "oversmoothing_depth_attention_entropy.png"), dpi=150)
            plt.close()
            
            # 5. Depth-wise Attention Entropy per Head (final epoch only for clarity)
            final_epoch, final_snapshot = oversmoothing_depth_snapshots[-1]
            if final_snapshot['attention_entropy_per_head'].size > 0:
                attn_per_head = final_snapshot['attention_entropy_per_head']  # [L, H]
                num_heads = attn_per_head.shape[1] if attn_per_head.ndim > 1 else 1
                
                plt.figure(figsize=(12, 6))
                if attn_per_head.ndim > 1:
                    for head_idx in range(num_heads):
                        plt.plot(range(num_attn_layers), attn_per_head[:, head_idx], 
                                 label=f'Head {head_idx}', marker='o')
                else:
                    plt.plot(range(num_attn_layers), attn_per_head, label='Head 0', marker='o')
                plt.xticks(range(num_attn_layers), attn_layer_labels, rotation=45)
                plt.xlabel('Layer')
                plt.ylabel('Attention Entropy')
                plt.title(f'Attention Entropy per Head Across Network Depth (Epoch {final_epoch})')
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(os.path.join(config["plot_dir"], "oversmoothing_depth_attention_entropy_per_head.png"), dpi=150)
                plt.close()
            
            logger.info("Saved depth-wise oversmoothing plots to '{}'".format(config["plot_dir"]))

    # Export record metrics to a file accumulating records from all experiments
    utils.register_record(
        config["records_file"],
        config["initial_timestamp"],
        config["experiment_name"],
        best_metrics,
        aggr_metrics_val,
        aggr_metrics_test,
        comment=" ".join(sys.argv),
    )

    logger.info(
        "Best {} was {}. Other metrics: {}".format(
            config["key_metric"], best_value, best_metrics
        )
    )
    logger.info(
        "TEST SET: Best {} was {}. Other metrics: {}".format(
            config["key_metric"], aggr_metrics_test[config["key_metric"]], aggr_metrics_test
        )
    )
    if config.get('attn_gate', False) and hasattr(model, 'get_attn_gate_values'):
        logger.info("Final attention gate (gamma) values per layer: {}".format(model.get_attn_gate_values()))
    if config.get('head_gate', False) and hasattr(model, 'get_head_gate_values'):
        logger.info("Final per-head-kind gate values: {}".format(model.get_head_gate_values()))
    logger.info("All Done!")

    total_runtime = time.time() - total_start_time
    logger.info(
        "Total runtime: {} hours, {} minutes, {} seconds\n".format(
            *utils.readable_time(total_runtime)
        )
    )

    return best_value


if __name__ == "__main__":
    args = Options().parse()  # `argsparse` object
    config = setup(args)  # configuration dictionary
    main(config)
