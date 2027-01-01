"""Declare the WGAN-GP parser independently of dataset, model and supervisor initialization."""

import argparse

from utils.oom_policy import add_oom_recovery_arguments

OPTIONAL_GENERATOR_OBJECTIVES = ("mmd", "diversity", "classification")


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build a fresh WGAN-GP parser using the invoked program name unless supplied for offline rendering."""
    p = argparse.ArgumentParser(
        prog=prog, description="DRCGAN-like WGAN-GP for CICDDoS2019 features"
    )  # Create argument parser
    add_oom_recovery_arguments(p)

    p.add_argument(
        "--config", type=str, default=None, help="Path to configuration YAML file (default: config.yaml)"
    )  # Add config file argument
    p.add_argument(
        "--process-name", type=str, default=None, help="Process title displayed by htop and similar tools"
    )  # Allow concurrent runs to have distinct operating-system identities.

    p.add_argument("--verbose", action="store_true", help="Enable verbose output messages")  # Add verbose argument
    p.add_argument("--no_sound", action="store_true", help="Disable sound notification")  # Add no sound argument

    p.add_argument(
        "--mode", choices=["train", "gen", "both"], default=None, help="Mode: train, gen, or both"
    )  # Add mode argument
    p.add_argument("--csv_path", type=str, default=None, help="Path to CSV training data")  # Add CSV path argument
    p.add_argument(
        "--label_col", type=str, default=None, help="Column name for class label"
    )  # Add label column argument
    p.add_argument(
        "--feature_cols", nargs="+", default=None, help="List of feature column names"
    )  # Add feature columns argument

    p.add_argument(
        "--out_dir", type=str, default=None, help="Output directory for models/logs"
    )  # Add output directory argument
    p.add_argument("--logs_dir", type=str, default=None, help="Directory for log files")  # Add logs directory argument

    p.add_argument("--epochs", type=int, default=None, help="Number of training epochs")  # Add epochs argument
    p.add_argument("--batch_size", type=int, default=None, help="Training batch size")  # Add batch size argument
    p.add_argument(
        "--fidelity-batch-size",
        type=int,
        help="Dedicated synthetic rows per class per objective (32 recommended, 0 uses historical minibatches)",
    )
    for objective in OPTIONAL_GENERATOR_OBJECTIVES:
        p.add_argument(f"--{objective}-fidelity-weight", type=float, help=f"Optional {objective} loss weight")
    p.add_argument(
        "--critic_steps", type=int, default=None, help="Discriminator updates per generator update"
    )  # Add critic steps argument
    p.add_argument("--lr", type=float, default=None, help="Learning rate")  # Add learning rate argument
    p.add_argument("--beta1", type=float, default=None, help="Adam optimizer beta1")  # Add beta1 argument
    p.add_argument("--beta2", type=float, default=None, help="Adam optimizer beta2")  # Add beta2 argument
    p.add_argument(
        "--lambda_gp", type=float, default=None, dest="lambda_gp", help="Gradient penalty coefficient"
    )  # Add lambda_gp argument
    p.add_argument("--seed", type=int, default=None, help="Random seed")  # Add seed argument
    p.add_argument(
        "--save_every", type=int, default=None, help="Save checkpoint every N epochs"
    )  # Add save_every argument
    p.add_argument(
        "--log_interval", type=int, default=None, help="Log metrics every N steps"
    )  # Add log_interval argument
    p.add_argument(
        "--sample_batch", type=int, default=None, help="Number of samples for fixed noise"
    )  # Add sample_batch argument
    p.add_argument("--force_cpu", action="store_true", help="Force CPU usage")  # Add force_cpu argument
    p.add_argument(
        "--gpu",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Pin this process to visible CUDA GPU N (zero-based); unavailable N falls back to GPU 0, or CPU if no CUDA"
        ),
    )
    p.add_argument("--use_amp", action="store_true", help="Use automatic mixed precision")  # Add use_amp argument
    p.add_argument("--compile", action="store_true", help="Use torch.compile()")  # Add compile argument
    p.add_argument(
        "--critic-execution",
        choices=["legacy", "primary"],
        default=None,
        help="Experimental: keep generator DataParallel but run critic on primary GPU; default legacy",
    )
    p.add_argument(
        "--coalesce-critic-forwards",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Experimental paired critic forwards; benchmark before use",
    )
    p.add_argument("--from_scratch", action="store_true", help="Train from scratch")  # Add from_scratch argument

    p.add_argument(
        "--latent_dim", type=int, default=None, help="Noise vector dimensionality"
    )  # Add latent_dim argument
    p.add_argument(
        "--g_hidden", nargs="+", type=int, default=None, help="Generator hidden layer sizes"
    )  # Add g_hidden argument
    p.add_argument(
        "--g_embed_dim", type=int, default=None, help="Generator label embedding dim"
    )  # Add g_embed_dim argument
    p.add_argument(
        "--n_resblocks", type=int, default=None, help="Number of residual blocks"
    )  # Add n_resblocks argument
    p.add_argument(
        "--g_leaky_relu_alpha", type=float, default=None, help="Generator LeakyReLU alpha"
    )  # Add g_leaky_relu_alpha argument

    p.add_argument(
        "--d_hidden", nargs="+", type=int, default=None, help="Discriminator hidden layer sizes"
    )  # Add d_hidden argument
    p.add_argument(
        "--d_embed_dim", type=int, default=None, help="Discriminator label embedding dim"
    )  # Add d_embed_dim argument
    p.add_argument(
        "--d_leaky_relu_alpha", type=float, default=None, help="Discriminator LeakyReLU alpha"
    )  # Add d_leaky_relu_alpha argument

    p.add_argument("--checkpoint", type=str, default=None, help="Generator checkpoint path")  # Add checkpoint argument
    p.add_argument(
        "--n_samples", type=float, default=None, help="Number/percentage of samples to generate"
    )  # Add n_samples argument
    p.add_argument(
        "--force-regenerate-samples",
        "--force_regenerate_samples",
        "--force_new_samples",
        dest="force_regenerate_samples",
        action="store_true",
        default=None,
        help="Force regeneration even if generated samples already exist",
    )  # Add explicit forced-regeneration override
    p.add_argument(
        "--only-missing-augmented",
        "--only_missing_augmented",
        action="store_true",
        default=None,
        help=(
            "Only process source CSV files without an existing augmented output CSV; takes precedence over force"
            " regeneration"
        ),
    )  # Add an opt-in existence-only output filter.
    p.add_argument(
        "--no-only-missing-augmented",
        "--no_only_missing_augmented",
        dest="only_missing_augmented",
        action="store_false",
        help="Disable missing-only selection even when enabled in the YAML configuration",
    )  # Permit an explicit CLI opt-out of configured missing-only selection.
    p.add_argument(
        "--no-force-regenerate-samples",
        "--no_force_regenerate_samples",
        dest="force_regenerate_samples",
        action="store_false",
        help="Disable forced regeneration and use existing generated samples",
    )  # Add explicit forced-regeneration disable override
    p.add_argument(
        "--gen_label", type=int, default=None, help="Specific class ID to generate"
    )  # Add gen_label argument
    p.add_argument("--out_file", type=str, default=None, help="Output CSV filename")  # Add out_file argument
    p.add_argument(
        "--gen_batch_size", type=int, default=None, help="Generation batch size"
    )  # Add gen_batch_size argument
    p.add_argument(
        "--distribution-diagnostic-rows",
        type=int,
        default=None,
        help="Rows per class for final pairwise distribution diagnostics (2–2048, 0 disables)",
    )
    p.add_argument(
        "--preserve-source-precision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use Float64 raw features for fitting and decoded generation (encoded training remains Float32)",
    )
    for key, kind, description in (
        (
            "max_duplicate_refill_rounds",
            int,
            "Minimum adaptive refill-round allowance (draw multiplier remains the hard bound)",
        ),
        ("max_duplicate_draw_multiplier", float, "Hard candidate-draw budget as a multiple of requested rows"),
        ("duplicate_refill_batch_rows", int, "Maximum rows per duplicate-refill block"),
        (
            "quality_recovery_max_draw_rows_per_class",
            int,
            "Absolute per-class draw cap; scalable when dynamic budget is enabled",
        ),
        ("quality_recovery_max_draw_multiplier", float, "Hard per-class quality-recovery draw multiplier"),
        (
            "historical_training_time_s",
            float,
            "Verified historical training duration for a generation-only checkpoint",
        ),
    ):
        p.add_argument("--" + key.replace("_", "-"), "--" + key, dest=key, type=kind, default=None, help=description)
    for key, description in (
        ("resume_unique_generation", "Persist first-unique generation blocks and RNG state"),
        (
            "quality_recovery_dynamic_draw_budget",
            "Scale the absolute quality-recovery cap to the requested class quota",
        ),
    ):
        option = "--" + key.replace("_", "-")
        p.add_argument(option, dest=key, action=argparse.BooleanOptionalAction, default=None, help=description)
    p.add_argument("--feature_dim", type=int, default=None, help="Feature dimensionality")  # Add feature_dim argument

    p.add_argument(
        "--num_workers", type=int, default=None, help="Number of DataLoader workers"
    )  # Add num_workers argument

    p.add_argument(
        "--remove_zero_variance", action="store_true", help="Remove zero-variance features"
    )  # Add remove_zero_variance argument
    p.add_argument(
        "--no_remove_zero_variance", action="store_true", help="Don't remove zero-variance features"
    )  # Add no_remove_zero_variance argument

    return p
