"""WGAN-GP checkpoint restoration and publication.

Entry-point adapters retain public signatures and resolve live dependencies at
call time. This module does not import the entry point or own its state.
"""

from utils.oom_artifact import record_validated_recovery
from utils.wgangp_training_identity import source_revision


def _require_selected_pair(validated):
    """Reject changed checkpoint paths even though restore uses only validated payloads."""
    for path, (revision, _) in validated.items():
        if source_revision(path) != revision:
            raise RuntimeError(f"Checkpoint changed after selection: {path}")


def load_and_restore_generator_state(g_checkpoint_path, device, G, opt_G, scaler, *, _runtime, validated=None):
    """
    Load generator checkpoint and restore model weights, optimizer, and scaler state.

    :param g_checkpoint_path: Path to the generator checkpoint file.
    :param validated: Selected pair with checked CPU checkpoint payloads when resuming.
    :param device: Torch device for checkpoint loading via map_location.
    :param G: Generator model to restore weights into.
    :param opt_G: Generator optimizer to restore state into.
    :param scaler: AMP gradient scaler to restore state into (may be None).
    :return: Tuple of (g_checkpoint_dict, start_epoch).
    """

    print(
        f"{_runtime.BackgroundColors.GREEN}Loading generator checkpoint:"
        f" {g_checkpoint_path.name}{_runtime.Style.RESET_ALL}"
    )  # Print loading message
    g_checkpoint = (
        validated[g_checkpoint_path][1]
        if validated is not None
        else _runtime.torch.load(g_checkpoint_path, map_location=device, weights_only=False)
    )
    _runtime.unwrap_flow_model(G).load_state_dict(
        g_checkpoint["state_dict"]
    )  # Restore portable weights into plain, compiled, or parallel generators.
    start_epoch = g_checkpoint["epoch"]  # Set starting epoch
    if "opt_G_state" in g_checkpoint:  # If optimizer state saved
        opt_G.load_state_dict(g_checkpoint["opt_G_state"])  # Restore generator optimizer
        print(
            f"{_runtime.BackgroundColors.GREEN}✓ Restored generator optimizer state{_runtime.Style.RESET_ALL}"
        )  # Confirm optimizer restoration
    if scaler is not None and "scaler_state" in g_checkpoint:  # If using AMP and scaler state saved
        scaler.load_state_dict(g_checkpoint["scaler_state"])  # Restore scaler state
        if (
            not _runtime.math.isfinite(scaler.get_scale()) or scaler.get_scale() <= 0.0
        ):  # Verify restored AMP scale is finite and positive
            raise ValueError(
                f"Invalid AMP scaler state in {g_checkpoint_path}"
            )  # Stop before using an invalid restored scale
        print(
            f"{_runtime.BackgroundColors.GREEN}✓ Restored AMP scaler state{_runtime.Style.RESET_ALL}"
        )  # Confirm scaler restoration
    elif "scaler_state" in g_checkpoint:  # Preserve model and optimizer restore when migrating from scaled FP16
        print(
            f"{_runtime.BackgroundColors.GREEN}Legacy FP16 loss scale not restored: current training uses unscaled BF16"
            f" or FP32{_runtime.Style.RESET_ALL}"
        )  # Report precision migration without reviving scale growth
    return g_checkpoint, start_epoch  # Return loaded checkpoint dict and starting epoch


def restore_metrics_from_checkpoint_or_json(
    g_checkpoint, checkpoint_dir, checkpoint_prefix, metrics_history, step, *, _runtime
):
    """
    Restore metrics history from checkpoint dict or fallback JSON file.

    :param g_checkpoint: Loaded generator checkpoint dictionary potentially containing metrics_history.
    :param checkpoint_dir: Directory containing checkpoint and metrics files.
    :param checkpoint_prefix: Filename prefix used for the metrics JSON file.
    :param metrics_history: Current metrics_history dict to potentially replace.
    :param step: Current global step counter to potentially update.
    :return: Tuple of (metrics_history, step, metrics_loaded).
    """

    metrics_loaded = False  # Flag to track if metrics were loaded
    if "metrics_history" in g_checkpoint:  # If metrics history saved in checkpoint
        metrics_history = g_checkpoint["metrics_history"]  # Restore metrics from checkpoint
        step = metrics_history["steps"][-1] if metrics_history["steps"] else 0  # Restore step counter
        metrics_loaded = True  # Mark as loaded
        print(
            f"{_runtime.BackgroundColors.GREEN}✓ Restored metrics history from checkpoint"
            f" ({len(metrics_history['steps'])} steps){_runtime.Style.RESET_ALL}"
        )  # Confirm metrics restoration
    else:  # Try loading from separate JSON file
        metrics_json_path = checkpoint_dir / f"{checkpoint_prefix}_metrics_history.json"  # Path to metrics JSON
        if metrics_json_path.exists():  # If JSON file exists
            try:  # Try to load metrics
                with open(metrics_json_path, "r") as f:  # Open file for reading
                    metrics_history = _runtime.json.load(f)  # Load metrics from JSON
                step = metrics_history["steps"][-1] if metrics_history["steps"] else 0  # Restore step counter
                metrics_loaded = True  # Mark as loaded
                print(
                    f"{_runtime.BackgroundColors.GREEN}✓ Restored metrics history from JSON file"
                    f" ({len(metrics_history['steps'])} steps){_runtime.Style.RESET_ALL}"
                )  # Confirm JSON metrics restoration
            except Exception as e:  # If loading fails
                print(
                    f"{_runtime.BackgroundColors.YELLOW}⚠ Warning: Failed to load metrics from JSON:"
                    f" {e}{_runtime.Style.RESET_ALL}"
                )  # Warn about JSON load failure
    return metrics_history, step, metrics_loaded  # Return updated metrics history, step counter, and loaded flag


def load_and_restore_discriminator_state(d_checkpoint_path, device, D, opt_D, *, _runtime, validated=None):
    """
    Load discriminator checkpoint and restore model weights and optimizer state.

    :param d_checkpoint_path: Path to the discriminator checkpoint file.
    :param validated: Selected pair with checked CPU checkpoint payloads when resuming.
    :param device: Torch device for checkpoint loading via map_location.
    :param D: Discriminator model to restore weights into.
    :param opt_D: Discriminator optimizer to restore state into.
    :return: None
    """

    if d_checkpoint_path.exists():  # If discriminator checkpoint exists
        print(
            f"{_runtime.BackgroundColors.GREEN}Loading discriminator checkpoint:"
            f" {d_checkpoint_path.name}{_runtime.Style.RESET_ALL}"
        )  # Print loading message
        d_checkpoint = (
            validated[d_checkpoint_path][1]
            if validated is not None
            else _runtime.torch.load(d_checkpoint_path, map_location=device, weights_only=False)
        )
        _runtime.unwrap_flow_model(D).load_state_dict(
            d_checkpoint["state_dict"]
        )  # Restore portable weights into plain, compiled, or parallel critics.
        if "opt_D_state" in d_checkpoint:  # If optimizer state saved
            opt_D.load_state_dict(d_checkpoint["opt_D_state"])  # Restore discriminator optimizer
            print(
                f"{_runtime.BackgroundColors.GREEN}✓ Restored discriminator optimizer state{_runtime.Style.RESET_ALL}"
            )  # Confirm optimizer restoration
    else:  # Discriminator checkpoint not found
        raise FileNotFoundError(
            f"Discriminator checkpoint not found: {d_checkpoint_path}"
        )  # Prevent resume with an unpaired discriminator state


def regenerate_missing_training_plot(csv_path_obj, metrics_loaded, metrics_history, config, *, _runtime):
    """
    Regenerate training metrics plot from metrics history when the plot file is missing.

    :param csv_path_obj: Path object for the input CSV file used to derive plot filename.
    :param metrics_loaded: Whether metrics history was successfully loaded from checkpoint.
    :param metrics_history: Dictionary of tracked training metrics for plot generation.
    :param config: Configuration dictionary used to resolve the plot directory.
    :return: None
    """

    config_paths = config.get("paths", {})  # Read paths
    data_aug_subdir = config_paths.get("data_augmentation_dir", "Data_Augmentation")  # Read data augmentation directory
    plot_dir = csv_path_obj.parent / data_aug_subdir  # Build plot base directory
    plot_filename = csv_path_obj.stem + "_training_metrics.png"  # Plot filename
    plot_path = _runtime.resolve_plot_save_directory(str(plot_dir), config) / plot_filename  # Build metrics plot path
    if not plot_path.exists():  # If plot doesn't exist
        if metrics_loaded and len(metrics_history.get("steps", [])) > 0:  # If metrics available
            print(
                f"{_runtime.BackgroundColors.YELLOW}Training metrics plot not found, generating from metrics"
                f" history...{_runtime.Style.RESET_ALL}"
            )  # Notify plot generation
            _runtime.os.makedirs(plot_dir, exist_ok=True)  # Ensure directory exists
            _runtime.plot_training_metrics(metrics_history, str(plot_dir), plot_filename, config)  # Generate plot
            print(
                f"{_runtime.BackgroundColors.GREEN}✓ Generated training metrics plot:"
                f" {plot_filename}{_runtime.Style.RESET_ALL}"
            )  # Confirm plot generation
        else:  # No metrics available
            print(
                f"{_runtime.BackgroundColors.YELLOW}⚠ Warning: Training metrics plot not found and no metrics history"
                f" available to generate it{_runtime.Style.RESET_ALL}"
            )  # Warn about missing plot and metrics
    else:  # Plot already exists
        print(
            f"{_runtime.BackgroundColors.GREEN}✓ Training metrics plot already exists{_runtime.Style.RESET_ALL}"
        )  # Confirm existing plot


def resume_from_checkpoint(
    args, config, device, G, D, opt_G, opt_D, scaler, metrics_history, start_epoch, step, *, _runtime
):
    """
    Attempt to resume training from the latest checkpoint if available.

    :param args: parsed arguments namespace with csv_path and from_scratch flag
    :param config: configuration dictionary
    :param device: torch device for checkpoint loading
    :param G: generator model to restore weights into
    :param D: discriminator model to restore weights into
    :param opt_G: generator optimizer to restore state into
    :param opt_D: discriminator optimizer to restore state into
    :param scaler: AMP gradient scaler to restore state into (may be None)
    :param metrics_history: metrics dictionary to potentially replace from checkpoint
    :param start_epoch: current starting epoch to potentially update
    :param step: current global step counter to potentially update
    :return: Tuple of (metrics_history, start_epoch, step)
    """

    if not args.from_scratch and args.csv_path:  # If not forcing from scratch and CSV path provided
        csv_path_obj = _runtime.Path(args.csv_path)  # Create Path object from csv_path
        checkpoint_dir = _runtime.resolve_flow_checkpoint_directory(
            csv_path_obj.parent / "Data_Augmentation" / "Checkpoints",
            csv_path_obj.stem,
            config=config,
        )  # Resume only compatible class-conditional preprocessing checkpoints.
        checkpoint_prefix = csv_path_obj.stem  # Expected filename prefix

        if checkpoint_dir.exists():  # If checkpoint directory exists
            checkpoint_files = list(
                checkpoint_dir.glob(f"{checkpoint_prefix}_generator_epoch*.pt")
            )  # Find matching checkpoints

            if checkpoint_files:  # If checkpoints found for this file
                print(
                    f"{_runtime.BackgroundColors.CYAN}Found existing checkpoints for"
                    f" {csv_path_obj.name}{_runtime.Style.RESET_ALL}"
                )  # Notify checkpoint discovery
                validated: dict = {}
                g_checkpoint_path, d_checkpoint_path = _runtime.select_finite_saved_pair(
                    checkpoint_files, checkpoint_dir, checkpoint_prefix, csv_path_obj, args, scaler, validated
                )  # Select newest usable saved pair
                try:  # Restore the prevalidated pair into live training state
                    _require_selected_pair(validated)
                    g_checkpoint, start_epoch = _runtime.load_and_restore_generator_state(
                        g_checkpoint_path, device, G, opt_G, scaler, validated
                    )  # Load and restore generator state from saved pair
                    history = g_checkpoint.get("training_population_has_legacy_history")
                    args._training_population_has_legacy_history = (
                        True
                        if "protocol" not in (g_checkpoint.get("training_input_population") or {})
                        else history if isinstance(history, bool) else None
                    )
                    old_duration = _runtime.checkpoint_training_duration(g_checkpoint, g_checkpoint_path)
                    args._last_saved_generator_path = str(g_checkpoint_path)
                    args._last_completed_epoch = start_epoch
                    if (g_checkpoint.get("args") or {}).get("_last_epoch_time") not in (None, ""):
                        args._last_epoch_time = g_checkpoint["args"]["_last_epoch_time"]
                    args._training_elapsed_before_session = _runtime.normalize_recorded_training_duration(old_duration)
                    metrics_history, step, metrics_loaded = _runtime.restore_metrics_from_checkpoint_or_json(
                        g_checkpoint, checkpoint_dir, checkpoint_prefix, metrics_history, step
                    )  # Restore metrics from saved state or JSON fallback
                    _runtime.load_and_restore_discriminator_state(
                        d_checkpoint_path, device, D, opt_D, validated
                    )  # Load and restore discriminator state from saved pair
                    _runtime.regenerate_missing_training_plot(  # Regenerate plot
                        csv_path_obj,  # Pass source path
                        metrics_loaded,  # Pass metrics state
                        metrics_history,  # Pass metrics data
                        config,  # Pass configuration
                    )  # Finish regeneration
                    step = int(
                        g_checkpoint.get("training_step", step)
                    )  # Restore the actual completed step count rather than the last logging interval.
                    rng_state = g_checkpoint[
                        "rng_state"
                    ]  # Require the versioned stochastic training state for reproducible continuation.
                    _runtime.random.setstate(rng_state["python"])  # Resume Python sampling at the saved epoch boundary.
                    _runtime.np.random.set_state(
                        rng_state["numpy"]
                    )  # Resume NumPy sampling at the saved epoch boundary.
                    _runtime.torch.set_rng_state(
                        rng_state["torch"].cpu()
                    )  # Restore CPU draws after constructing and loading models.
                    if (
                        device.type == "cuda" and rng_state["cuda"]
                    ):  # Restore accelerator randomness on compatible device layouts.
                        if (
                            len(rng_state["cuda"]) != _runtime.torch.cuda.device_count()
                        ):  # Require matching CUDA topology for exact continuation.
                            raise ValueError(
                                "Saved CUDA RNG device count differs from the active hardware"
                            )  # Avoid claiming reproducibility across incompatible layouts.
                        _runtime.torch.cuda.set_rng_state_all(
                            [state.cpu() for state in rng_state["cuda"]]
                        )  # Restore each participating device's random stream.
                    _require_selected_pair(validated)
                    record_validated_recovery(
                        str(g_checkpoint_path),
                        f"Paired training checkpoint epoch {start_epoch}, step {step}; optimizer and RNG restored",
                    )
                    print(
                        f"{_runtime.BackgroundColors.GREEN}✓ Resuming training from epoch {start_epoch} (step"
                        f" {step}){_runtime.Style.RESET_ALL}"
                    )  # Confirm resume point
                except Exception as e:  # If restoration fails after validation
                    print(
                        f"{_runtime.BackgroundColors.YELLOW}⚠ Failed to load checkpoint: {e}{_runtime.Style.RESET_ALL}"
                    )  # Warn about load failure
                    raise RuntimeError(
                        f"Checkpoint resume failed for {csv_path_obj.name}"
                    ) from e  # Stop instead of training from partially restored state
            else:  # No checkpoints found for this file
                print(
                    f"{_runtime.BackgroundColors.CYAN}No existing checkpoints found for"
                    f" {csv_path_obj.name}{_runtime.Style.RESET_ALL}"
                )  # Notify no checkpoints
                print(
                    f"{_runtime.BackgroundColors.CYAN}Starting training from scratch{_runtime.Style.RESET_ALL}"
                )  # Notify scratch start
        else:  # Checkpoint directory doesn't exist
            print(
                f"{_runtime.BackgroundColors.CYAN}No checkpoint directory found{_runtime.Style.RESET_ALL}"
            )  # Notify no directory
            print(
                f"{_runtime.BackgroundColors.CYAN}Starting training from scratch{_runtime.Style.RESET_ALL}"
            )  # Notify scratch start
    elif args.from_scratch:  # If user explicitly requested from scratch
        print(
            f"{_runtime.BackgroundColors.CYAN}--from_scratch flag set, ignoring existing"
            f" checkpoints{_runtime.Style.RESET_ALL}"
        )  # Notify from_scratch flag
        print(
            f"{_runtime.BackgroundColors.CYAN}Starting training from scratch{_runtime.Style.RESET_ALL}"
        )  # Notify scratch start

    return metrics_history, start_epoch, step  # Return potentially updated training state


def resolve_checkpoint_dir_and_prefix(args, config, epoch, *, _runtime):
    """
    Resolve checkpoint directory path, filename prefix, and verify disk space availability.

    :param args: Parsed arguments namespace with csv_path, out_dir, and save_every.
    :param config: Configuration dictionary with dataset directories for disk space verification.
    :param epoch: Current epoch index (zero-based) for periodic save verification.
    :return: Tuple of (checkpoint_dir, checkpoint_prefix, skip_checkpoint).
    """

    namespace_options = {
        "fresh": bool(getattr(args, "from_scratch", False)),
        "config": config,
    }
    checkpoint_dir = _runtime.resolve_flow_checkpoint_directory(
        _runtime.Path(args.out_dir) / "Checkpoints", "model", **namespace_options
    )  # Default versioned checkpoint directory
    checkpoint_prefix = "model"  # Default prefix for checkpoint files
    skip_checkpoint = False  # Initialize skip flag to False
    if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:  # Save checkpoints periodically
        dataset_dir_entries = (
            config.get("dataset", {}).get("datasets", {}) if isinstance(config, dict) else {}
        )  # Get dataset section from config
        dataset_dirs_list = []  # Accumulate all dataset directory paths for disk space verification
        for ck_v in dataset_dir_entries.values():  # Iterate dataset group values from config
            if isinstance(ck_v, list):  # If value is a list of directory paths
                dataset_dirs_list.extend(ck_v)  # Add all paths from this group to accumulator
        if not dataset_dirs_list and getattr(
            args, "csv_path", None
        ):  # If no dirs from config, fallback to csv_path parent
            dataset_dirs_list.append(
                str(_runtime.Path(args.csv_path).parent)
            )  # Use CSV file's parent directory as fallback
        skip_checkpoint = not _runtime.is_checkpoint_space_available(
            dataset_dirs_list, config
        )  # Verify sufficient disk space before creating checkpoint directories
        if not skip_checkpoint:  # Only proceed when disk space is sufficient for checkpoint saving
            if args.csv_path:  # If CSV path is provided
                csv_path_obj = _runtime.Path(args.csv_path)  # Create Path object from csv_path
                checkpoint_dir = _runtime.resolve_flow_checkpoint_directory(
                    csv_path_obj.parent / "Data_Augmentation" / "Checkpoints",
                    csv_path_obj.stem,
                    **namespace_options,
                )  # Persist weights separately from historical preprocessing checkpoints.
                try:  # Guard directory creation against disk-full and other I/O errors
                    _runtime.os.makedirs(checkpoint_dir, exist_ok=True)  # Ensure directory exists
                except OSError as _ose_dir:  # Catch filesystem errors including disk full during makedirs
                    if _ose_dir.errno == 28:  # If error is errno 28 (ENOSPC - no space left on device)
                        print(
                            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Checkpoint could not be saved due to disk"
                            f" space exhaustion.{_runtime.Style.RESET_ALL}"
                        )  # Warn about disk exhaustion
                    else:  # If error is unrelated to disk space
                        print(
                            f"{_runtime.BackgroundColors.YELLOW}Warning: Failed to create checkpoint directory:"
                            f" {_ose_dir}{_runtime.Style.RESET_ALL}"
                        )  # Warn about directory creation failure
                    skip_checkpoint = True  # Mark checkpoint as skipped due to directory creation failure
                checkpoint_prefix = csv_path_obj.stem  # Use input filename as prefix
            else:  # No CSV path, use default out_dir
                checkpoint_dir = _runtime.resolve_flow_checkpoint_directory(
                    _runtime.Path(args.out_dir) / "Checkpoints",
                    "model",
                    **namespace_options,
                )  # Create a versioned checkpoint directory in out_dir
                try:  # Guard directory creation against disk-full and other I/O errors
                    _runtime.os.makedirs(checkpoint_dir, exist_ok=True)  # Ensure directory exists
                except OSError as _ose_dir:  # Catch filesystem errors including disk full during makedirs
                    if _ose_dir.errno == 28:  # If error is errno 28 (ENOSPC - no space left on device)
                        print(
                            f"{_runtime.BackgroundColors.YELLOW}[WARNING] Checkpoint could not be saved due to disk"
                            f" space exhaustion.{_runtime.Style.RESET_ALL}"
                        )  # Warn about disk exhaustion
                    else:  # If error is unrelated to disk space
                        print(
                            f"{_runtime.BackgroundColors.YELLOW}Warning: Failed to create checkpoint directory:"
                            f" {_ose_dir}{_runtime.Style.RESET_ALL}"
                        )  # Warn about directory creation failure
                    skip_checkpoint = True  # Mark checkpoint as skipped due to directory creation failure
                checkpoint_prefix = "model"  # Default prefix
    else:  # Not a checkpoint epoch
        skip_checkpoint = True  # Mark as skipped because this is not a save epoch
    return checkpoint_dir, checkpoint_prefix, skip_checkpoint  # Return resolved directory, prefix, and skip flag


def build_generator_checkpoint_payload(G, opt_G, scaler, dataset, epoch, metrics_history, args, *, _runtime):
    """
    Build the generator checkpoint dictionary with all training state for serialization.

    :param G: Generator model to extract state_dict from.
    :param opt_G: Generator optimizer to extract state_dict from.
    :param scaler: AMP gradient scaler (may be None).
    :param dataset: Loaded CSVFlowDataset instance for scaler, label_encoder, and feature_cols.
    :param epoch: Current epoch index (zero-based).
    :param metrics_history: Dictionary of tracked training metrics.
    :param args: Parsed arguments namespace to serialize with checkpoint.
    :return: Dictionary containing all generator checkpoint data.
    """

    unique_labels, label_counts = _runtime.np.unique(dataset.labels, return_counts=True)  # Get class distribution
    class_distribution = dict(zip(unique_labels.tolist(), label_counts.tolist()))  # Create label:count mapping
    g_checkpoint = {
        "epoch": epoch + 1,  # Save current epoch number
        "state_dict": (
            _runtime.unwrap_flow_model(G).state_dict()
        ),  # Save generator state dict (unwrap DataParallel.module if present)
        "opt_G_state": _runtime.cast(_runtime.Any, opt_G).state_dict(),  # Save generator optimizer state
        "scaler": dataset.scaler,  # Save scaler for inverse transform
        "model_feature_dim": dataset.scaler.model_feature_dim,  # Verify mixed feature width at generation.
        "categorical_groups": list(dataset.scaler.categorical_groups),  # Preserve categorical output layout.
        "categorical_class_masks": (
            dataset.scaler.categorical_class_masks
        ),  # Preserve exact class-conditional categorical domains.
        "label_encoder": dataset.label_encoder,  # Save label encoder for mapping
        "feature_cols": dataset.feature_cols,  # Save feature column names for generation
        "source_label_col": (
            dataset.label_col
        ),  # Record the detected original label separately from configured provenance.
        "class_distribution": class_distribution,  # Save class distribution for percentage-based generation
        "metrics_history": metrics_history,  # Save metrics history for resume
        "args": vars(args),  # Save training arguments
        "provenance": _runtime.build_wgangp_provenance(
            args
        ),  # Bind saved weights to source identity and training configuration.
        "training_step": int(
            getattr(args, "_training_step", 0)
        ),  # Store every completed batch independently of metric logging frequency.
        "rng_state": {
            "python": _runtime.random.getstate(),
            "numpy": _runtime.np.random.get_state(),
            "torch": _runtime.torch.get_rng_state(),
            "cuda": _runtime.torch.cuda.get_rng_state_all() if _runtime.torch.cuda.is_initialized() else [],
        },  # Preserve stochastic streams at the saved epoch boundary.
    }  # End generator checkpoint dictionary
    population = getattr(args, "_training_input_population", None)
    if population is not None:
        g_checkpoint["training_input_population"] = population
        g_checkpoint["training_population_has_legacy_history"] = args._training_population_has_legacy_history
    if scaler is not None:  # If using AMP
        g_checkpoint["scaler_state"] = scaler.state_dict()  # Save scaler state
    return g_checkpoint  # Return assembled generator checkpoint payload


def save_model_checkpoints_to_disk(
    g_checkpoint, G, D, opt_D, checkpoint_dir, checkpoint_prefix, epoch, args, *, _runtime
):
    """
    Save generator and discriminator checkpoint files and latest generator weights to disk.

    :param g_checkpoint: Assembled generator checkpoint dictionary to save.
    :param G: Generator model for extracting latest state_dict.
    :param D: Discriminator model to checkpoint.
    :param opt_D: Discriminator optimizer to checkpoint.
    :param checkpoint_dir: Directory path for saving checkpoint files.
    :param checkpoint_prefix: Filename prefix for checkpoint files.
    :param epoch: Current epoch index (zero-based).
    :param args: Parsed arguments namespace to serialize with discriminator checkpoint.
    :return: None
    """

    g_path = checkpoint_dir / f"{checkpoint_prefix}_generator_epoch{epoch+1}.pt"  # Path for generator checkpoint
    d_path = (
        checkpoint_dir / f"{checkpoint_prefix}_discriminator_epoch{epoch+1}.pt"
    )  # Path for discriminator checkpoint
    try:  # Time model saving to measure save phase duration
        model_save_start_time = _runtime.time.time()  # Record model save start timestamp
        _runtime.torch.save(g_checkpoint, str(g_path))  # Save generator checkpoint to disk
        args._last_saved_generator_path = str(g_path)
        d_checkpoint = {
            "epoch": epoch + 1,  # Save current epoch number
            "state_dict": (
                _runtime.unwrap_flow_model(D).state_dict()
            ),  # Save discriminator state dict (unwrap DataParallel.module if present)
            "opt_D_state": _runtime.cast(_runtime.Any, opt_D).state_dict(),  # Save discriminator optimizer state
            "provenance": g_checkpoint[
                "provenance"
            ],  # Bind both saved models to identical source and objective semantics.
            "args": vars(args),  # Save training arguments
        }  # End discriminator checkpoint dictionary
        if "training_input_population" in g_checkpoint:
            d_checkpoint["training_input_population"] = g_checkpoint["training_input_population"]
        _runtime.torch.save(d_checkpoint, str(d_path))  # Save discriminator checkpoint to disk
        latest_path = checkpoint_dir / f"{checkpoint_prefix}_generator_latest.pt"  # Path for latest generator
        _runtime.torch.save(
            _runtime.unwrap_flow_model(G).state_dict(), str(latest_path)
        )  # Save latest generator weights safely handling DataParallel
        model_save_elapsed = _runtime.time.time() - model_save_start_time  # Compute model save elapsed seconds
        args._last_model_save_time = _runtime.safe_float(
            model_save_elapsed, 0.0
        )  # Store last model save elapsed on args safely
        print(
            f"{_runtime.BackgroundColors.GREEN}Model save elapsed:"
            f" {_runtime.BackgroundColors.CYAN}{model_save_elapsed:.2f}s{_runtime.Style.RESET_ALL}"
        )  # Print model save elapsed
    except OSError as _ose_ms:  # Catch filesystem errors during model checkpoint save
        if _ose_ms.errno == 28:  # If error is errno 28 (ENOSPC - no space left on device)
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Checkpoint could not be saved due to disk space"
                f" exhaustion.{_runtime.Style.RESET_ALL}"
            )  # Warn about disk exhaustion
        else:  # If error is unrelated to disk space
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: model save failed: {_ose_ms}{_runtime.Style.RESET_ALL}"
            )  # Warn about save failure
        args._last_model_save_time = ""  # Ensure attribute exists even on failure
    except Exception as _ms:  # If saving failed for any other reason, warn but continue
        print(
            f"{_runtime.BackgroundColors.YELLOW}Warning: model save failed: {_ms}{_runtime.Style.RESET_ALL}"
        )  # Warn about save failure
        args._last_model_save_time = ""  # Ensure attribute exists even on failure
    print(
        f"{_runtime.BackgroundColors.GREEN}Saved generator to"
        f" {_runtime.BackgroundColors.CYAN}{g_path}{_runtime.Style.RESET_ALL}"
    )  # Print checkpoint save message


def save_metrics_history_to_json(checkpoint_dir, checkpoint_prefix, metrics_history, *, _runtime):
    """
    Save training metrics history to a JSON file in the checkpoint directory.

    :param checkpoint_dir: Directory path for saving the metrics JSON file.
    :param checkpoint_prefix: Filename prefix for the metrics JSON file.
    :param metrics_history: Dictionary of tracked training metrics to serialize.
    :return: None
    """

    try:  # Guard metrics JSON write against disk-full and other I/O errors
        metrics_path = checkpoint_dir / f"{checkpoint_prefix}_metrics_history.json"  # Path for metrics JSON
        with open(metrics_path, "w") as f:  # Open file for writing
            _runtime.json.dump(metrics_history, f, indent=2)  # Save metrics as JSON
        print(
            f"{_runtime.BackgroundColors.GREEN}Saved metrics history to"
            f" {_runtime.BackgroundColors.CYAN}{metrics_path}{_runtime.Style.RESET_ALL}"
        )  # Print metrics save message
    except OSError as _ose_mj:  # Catch filesystem errors during metrics JSON write
        if _ose_mj.errno == 28:  # If error is errno 28 (ENOSPC - no space left on device)
            print(
                f"{_runtime.BackgroundColors.YELLOW}[WARNING] Checkpoint could not be saved due to disk space"
                f" exhaustion.{_runtime.Style.RESET_ALL}"
            )  # Warn about disk exhaustion
        else:  # If error is unrelated to disk space
            print(
                f"{_runtime.BackgroundColors.YELLOW}Warning: failed to write metrics history:"
                f" {_ose_mj}{_runtime.Style.RESET_ALL}"
            )  # Warn about metrics write failure
    except Exception as _mj:  # If metrics write failed for any other reason
        print(
            f"{_runtime.BackgroundColors.YELLOW}Warning: failed to write metrics history:"
            f" {_mj}{_runtime.Style.RESET_ALL}"
        )  # Warn about failure


def save_training_checkpoint(
    args, config, device, G, D, opt_G, opt_D, scaler, dataset, epoch, metrics_history, *, _runtime
):
    """
    Save generator and discriminator checkpoints with metrics at periodic intervals.

    :param args: parsed arguments namespace with save_every, csv_path, out_dir
    :param config: configuration dictionary with dataset directories for disk space verification
    :param device: torch device used for training
    :param G: generator model to checkpoint
    :param D: discriminator model to checkpoint
    :param opt_G: generator optimizer to checkpoint
    :param opt_D: discriminator optimizer to checkpoint
    :param scaler: AMP gradient scaler to checkpoint (may be None)
    :param dataset: loaded CSVFlowDataset instance for scaler and label encoder
    :param epoch: current epoch index (zero-based)
    :param metrics_history: dictionary of tracked training metrics
    :return: None
    """
    _runtime.require_production_path()  # Production artifacts remain inaccessible to unverified candidates.

    checkpoint_dir, checkpoint_prefix, skip_checkpoint = _runtime.resolve_checkpoint_dir_and_prefix(
        args, config, epoch
    )  # Resolve checkpoint directory, prefix, and disk space availability
    if not skip_checkpoint:  # Only save files when directory creation succeeded and space is available
        g_checkpoint = _runtime.build_generator_checkpoint_payload(
            G, opt_G, scaler, dataset, epoch, metrics_history, args
        )  # Build generator checkpoint dictionary with all training state
        _runtime.save_model_checkpoints_to_disk(
            g_checkpoint, G, D, opt_D, checkpoint_dir, checkpoint_prefix, epoch, args
        )  # Save generator and discriminator checkpoint files to disk
        _runtime.save_metrics_history_to_json(
            checkpoint_dir, checkpoint_prefix, metrics_history
        )  # Save metrics history JSON to checkpoint directory
