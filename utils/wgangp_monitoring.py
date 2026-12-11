"""WGAN-GP training milestones and notifications.

Entry-point adapters retain public signatures and resolve live dependencies at
call time. This module does not import the entry point or own its state.
"""


def compute_epoch_milestones(total_epochs, *, _runtime):
    """
    Compute milestone epoch indices for progress-based CSV writes.

    Always includes epoch 1 and epoch `total_epochs`.  Additionally includes
    the 25%, 50% and 75% epochs computed with ceiling rounding and deduped.

    :param total_epochs: Total number of training epochs
    :return: Sorted list of unique integer epoch indices (1-based)
    """

    try:  # Preserve repository try/except pattern for robustness
        total = int(total_epochs)  # Cast provided total to integer type
        if total < 1:  # If no positive epochs requested
            return []  # Return empty list when there are no valid epochs

        milestones = set()  # Create a set to deduplicate milestone indices efficiently
        milestones.add(1)  # Ensure the first epoch is always present
        milestones.add(total)  # Ensure the final epoch is always present
        m25 = (total + 3) // 4  # Compute ceil(total * 1/4) using integer arithmetic
        m50 = (total + 1) // 2  # Compute ceil(total * 1/2) using integer arithmetic
        m75 = (3 * total + 3) // 4  # Compute ceil(total * 3/4) using integer arithmetic

        for m in (m25, m50, m75):  # Iterate candidate fractional milestones
            if 1 <= m <= total:  # Only add candidates within valid epoch bounds
                milestones.add(int(m))  # Add integer milestone to set to dedupe

        return sorted(milestones)  # Return a sorted list for predictable ordering
    except Exception as e:  # Follow repo convention: report then re-raise
        print(str(e))  # Print exception for visibility

        try:  # Attempt to notify via Telegram when available
            _runtime.send_exception_via_telegram(type(e), e, e.__traceback__)  # Send exception via Telegram
        except Exception:
            pass  # Ignore notification errors to avoid cascading failures
        raise  # Re-raise exception to be handled by outer logic


def init_telegram_progress(args, config, start_epoch, *, _runtime):
    """
    Initialize telegram notification progress tracking for epoch-based notifications.

    :param args: parsed arguments namespace with epochs count
    :param config: configuration dictionary with telegram settings
    :param start_epoch: starting epoch for progress calculation when resuming
    :return: Tuple of (telegram_enabled, next_notify, progress_pct)
    """

    telegram_cfg = (
        config.get("telegram", {}) if isinstance(config, dict) else {}
    )  # Retrieve telegram config dict from merged config
    telegram_enabled = bool(telegram_cfg.get("enabled", True))  # Whether telegram notifications are enabled
    try:  # Parse progress_pct from config, ensuring valid integer percentage between 1 and 100
        progress_pct = int(telegram_cfg.get("progress_pct", 10))  # Percentage step for notifications (default 10)
    except Exception:  # Catch any exception during parsing
        progress_pct = 10  # Fallback to 10% on parse error
    if progress_pct == 0:
        return telegram_enabled, 101, 0  # Zero disables periodic progress, preserving separate lifecycle notices.
    if progress_pct < 0 or progress_pct > 100:  # If percentage is invalid
        progress_pct = 10  # Sanitize invalid percentage values

    next_notify = progress_pct  # Initialize next notification threshold
    try:  # Calculate percent complete at resume point
        percent_done = start_epoch * 100 // max(1, int(args.epochs))  # Percent complete at resume point
    except Exception:  # If calculation fails
        percent_done = 0  # Assume 0% done on failure
    while percent_done >= next_notify and next_notify <= 100:  # Advance next_notify past already-completed thresholds
        next_notify += progress_pct  # Skip thresholds already passed when resuming

    next_notify = 101 if start_epoch >= args.epochs else min(100, next_notify)
    return telegram_enabled, next_notify, progress_pct  # Return telegram progress state


def create_epoch_progress_bar(dataloader, args, epoch, *, _runtime):
    """
    Create a tqdm progress bar for the current training epoch.

    :param dataloader: training data loader to iterate over
    :param args: parsed arguments namespace with epochs count
    :param epoch: current epoch index (zero-based)
    :return: Tuple of (pbar, total_steps)
    """

    # Detached Makefile logs should not receive a progress-bar write per batch.
    interactive = bool(getattr(_runtime.sys.stdout, "isatty", lambda: False)())
    pbar = _runtime.tqdm(
        dataloader,
        desc=f"{_runtime.BackgroundColors.CYAN}Epoch {epoch+1}/{args.epochs}{_runtime.Style.RESET_ALL}",
        unit="batch",
        file=_runtime.sys.stdout,  # Use stdout before Logger redirection
        mininterval=0.2 if interactive else 2.0,  # Keep terminal responsive and detached logging bounded.
        ncols=None,  # Auto-detect terminal width
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",  # Custom format
    )  # Create tqdm progress bar for epoch batches
    total_steps = len(dataloader)  # Number of batches per epoch (explicit total for logging)

    return pbar, total_steps  # Return progress bar and batch count


def send_epoch_telegram_notifications(
    args, telegram_enabled, epoch, next_notify, progress_pct, training_start_time, file_progress_prefix, *, _runtime
):
    """
    Send telegram progress notifications when epoch completion crosses percentage thresholds.

    :param args: parsed arguments namespace with epochs count and csv_path.
    :param telegram_enabled: whether telegram notifications are active.
    :param epoch: current epoch index (zero-based).
    :param next_notify: next percentage threshold to trigger notification.
    :param progress_pct: percentage increment between notifications.
    :param training_start_time: monotonic timestamp marking start of training loop.
    :param file_progress_prefix: Optional colored prefix string like "[3/11]" to prepend to messages.
    :return: Updated next_notify threshold.
    """

    try:  # Guard notification logic to avoid interrupting training
        if telegram_enabled and args.epochs > 0:  # Only notify when enabled and epochs is positive
            completed_epochs = epoch + 1
            percent = completed_epochs * 100 // int(args.epochs)
            if next_notify <= 100 and percent >= next_notify:
                elapsed_seconds = max(0.0, _runtime.training_elapsed_clock() - training_start_time)
                prefix = (
                    file_progress_prefix
                    if file_progress_prefix is not None
                    else getattr(
                        args, "file_progress_prefix", f"{_runtime.BackgroundColors.CYAN}[1/1]{_runtime.Style.RESET_ALL}"
                    )
                )
                msg = (
                    f"{prefix} WGAN-GP training progress: {percent}% ({completed_epochs}/{args.epochs} epochs) on"
                    f" {_runtime.Path(args.csv_path).name if args.csv_path else 'unknown file'}"
                    + _runtime.format_training_progress_timing(args, completed_epochs, 1, elapsed_seconds)
                )
                if _runtime.accept_telegram_message(_runtime.TELEGRAM_BOT, msg) is not True:
                    return next_notify  # Retry the milestone when durable local acceptance failed.
                if percent == 100:
                    next_notify = 101  # Mark the final notification as sent.
                else:
                    while next_notify <= percent:
                        next_notify += progress_pct
                    next_notify = min(100, next_notify)  # Always notify at completion.
    except Exception:  # Catch any notification errors and continue training
        pass  # Intentionally ignore notification failures to not interrupt training

    return next_notify  # Return updated notification threshold


def compute_and_store_final_timing(args, training_start_time, file_start_time, *, _runtime):
    """
    Compute total training and file processing elapsed times and store on args.

    :param args: Parsed arguments namespace to store timing attributes on.
    :param training_start_time: Timestamp when training session started.
    :param file_start_time: Timestamp when file processing started.
    :return: None
    """

    try:  # Safely compute total training and file elapsed times
        now = _runtime.training_elapsed_clock()
        training_elapsed = max(0.0, now - training_start_time)
        if int(getattr(args, "_training_session_start_epoch", 0)) >= int(args.epochs):
            training_elapsed = 0.0  # A fully recovered checkpoint performed no additional training.
        cumulative = _runtime.recorded_training_elapsed(args, training_elapsed)
        args._last_training_time = _runtime.ceil_seconds(cumulative)
        if cumulative is None:
            print("[TIMING] Previous checkpoint has no historical duration; total training time is unknown")
        file_elapsed = max(0.0, now - file_start_time)  # Calculate file processing elapsed seconds
        args._last_file_time = _runtime.ceil_seconds(
            file_elapsed
        )  # Store file elapsed as upward-rounded integer seconds for console reporting
        total_label = "unknown" if cumulative is None else f"{cumulative:.2f}s"
        print(
            f"{_runtime.BackgroundColors.GREEN}Training finished! Session training elapsed:"
            f" {_runtime.BackgroundColors.CYAN}{training_elapsed:.2f}s{_runtime.Style.RESET_ALL} | Recorded total"
            f" training elapsed: {total_label}"
        )
        print(
            f"{_runtime.BackgroundColors.GREEN}File processing elapsed:"
            f" {_runtime.BackgroundColors.CYAN}{file_elapsed:.2f}s{_runtime.Style.RESET_ALL}"
        )  # Print per-file elapsed message
    except Exception as _tt:  # If timing calculation fails, warn but do not interrupt
        print(
            f"{_runtime.BackgroundColors.YELLOW}Warning: failed to compute final training/file elapsed times:"
            f" {_tt}{_runtime.Style.RESET_ALL}"
        )  # Warn on failure
        args._last_training_time = ""  # Ensure attribute exists even on failure
        args._last_file_time = ""  # Ensure attribute exists even on failure


def generate_training_plots(args, config, metrics_history, file_progress_prefix, *, _runtime):
    """
    Generate and save training metrics plots when metrics data is available.

    :param args: parsed arguments namespace with csv_path and out_dir
    :param config: configuration dictionary passed to plot_training_metrics
    :param metrics_history: dictionary of tracked training metrics with steps list
    :param file_progress_prefix: colored prefix string for console messages
    :return: None
    """

    if len(metrics_history["steps"]) > 0:  # If metrics were collected
        print(
            f"{file_progress_prefix} {_runtime.BackgroundColors.GREEN}Generating training metrics"
            f" plots...{_runtime.Style.RESET_ALL}"
        )  # Print plotting message with prefix
        if args.csv_path:  # If CSV path is provided
            csv_path_obj = _runtime.Path(args.csv_path)  # Create Path object from csv_path
            config_paths = config.get("paths", {})  # Read paths
            data_aug_subdir = config_paths.get("data_augmentation_dir", "Data_Augmentation")  # Read directory
            plot_dir = csv_path_obj.parent / data_aug_subdir  # Create data augmentation directory
            _runtime.os.makedirs(plot_dir, exist_ok=True)  # Ensure directory exists
            plot_filename = csv_path_obj.stem + "_training_metrics.png"  # Use input filename for plot
            original_out_dir = args.out_dir  # Save original out_dir
            args.out_dir = str(plot_dir)  # Set out_dir to Data_Augmentation
            temp_metrics = metrics_history.copy()  # Copy metrics
            _runtime.plot_training_metrics(
                temp_metrics, str(plot_dir), plot_filename, config
            )  # Create and save plots with config
            args.out_dir = original_out_dir  # Restore original out_dir
        else:  # No CSV path, use default out_dir
            _runtime.plot_training_metrics(
                metrics_history, args.out_dir, "training_metrics.png", config
            )  # Create and save plots with config
