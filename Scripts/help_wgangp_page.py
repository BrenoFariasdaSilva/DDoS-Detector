"""Describe Make's WGAN-GP launch branches without inspecting datasets or loading the training runtime."""

from dataclasses import replace

from Scripts.help_evaluation import experiment
from Scripts.help_pages import Operation
from Scripts.help_wgangp import options


def wgangp() -> Operation:
    """Map the seven optional Make inputs to the ordered WGAN-GP prefix and the worker's actual dispatch."""
    page = experiment(
        "wgangp",
        purpose="Train a conditional WGAN-GP, generate synthetic flow records from a checkpoint, or do both.",
        presets=(
            "With all seven Make inputs empty, RUN_AND_LOG passes only ARGS to ./wgangp.py, even when the"
            " message says no arguments. Otherwise the recipe adds each nonempty input in the order below,"
            " then appends ARGS. Without CSV_PATH it announces batch mode and omits --csv_path. With CSV_PATH"
            " it announces a directory or single file and passes the same path option in either case."
        ),
        yaml=(
            "Linux service preparation reads repository config.yaml independently of --config. The worker"
            " merges the selected YAML over built-in defaults. wgangp selects inputs and mode. training sets"
            " optimizer and epoch controls. generator and discriminator configure network layers."
            " gradient_penalty.epsilon stabilizes the norm while training.lambda_gp sets its weight."
            " generation controls sampling, quality configures audits and dataloader controls training batches."
            " Neither Make nor the worker requires a separate batch switch."
        ),
        inputs=(
            "Use labeled CSVs with numeric predictors and keep evaluation holdouts separate. Only a null"
            " effective wgangp.csv_path selects batch processing over dataset.datasets. Missing batch directories"
            " are skipped. Existing directories select a nonrecursive CSV scan. Other paths select a single"
            " file. For gen supply a trusted matching generator checkpoint via --checkpoint or generation.checkpoint."
        ),
        outputs=(
            "Look beside each input under Data_Augmentation for Checkpoints, synthetic CSVs in Samples,"
            " quality and provenance receipts and data_augmentation_results.csv (variant suffixes can apply)."
            " Only single-file generation honors an explicit --out_file. Verified existing outputs can skip work."
        ),
        effects=(
            "Creates log directories, clears the terminal and can prepare Linux services, send Telegram messages,"
            " play a sound and retry after OOM. Allow for CPU, GPU, memory and disk use. Training may resume"
            " and write checkpoints. Generation can persist recovery blocks and replace outputs."
            " FROM_SCRATCH=1 bypasses training resume, can overwrite same-epoch files and does not force"
            " regeneration. Use a fresh location. Detached launch does not confirm completion."
        ),
        errors=(
            "Check CSV paths, label headers, available memory, disk space and checkpoint provenance."
            " For unexpected skips check filters, resume state and output reuse. Inspect detached logs for"
            " later failures. Never remove locks or journals from active runs."
        ),
        examples=(
            "make wgangp",
            "make wgangp MODE=train EPOCHS=60 USE_AMP=1 COMPILE=1",
            "make wgangp CSV_PATH=data/train.csv MODE=both N_SAMPLES=0.5",
            """make wgangp MODE=gen N_SAMPLES=1000 ARGS='--csv_path "data set/train.csv" """
            """--checkpoint "saved models/generator_epoch60.pt"'""",
            """make wgangp CSV_PATH=data/train.csv MODE=train EPOCHS=20 ARGS='--epochs 30 --g_hidden 256 512'""",
            "make wgangp DETACH=1 LOG_FILE=generator-launch.log ARGS=--config=training.yaml",
        ),
        arguments=options(),
    )
    return replace(
        page,
        windows=(
            "The recipe uses POSIX shell conditionals and cannot run under plain cmd.exe. With a compatible"
            " shell and cls available, the Windows branch invokes venv/Scripts/python.exe -m utils.service_setup"
            " run-experiment ./wgangp.py in the foreground only. DETACH and LOG_FILE have no effect there."
        ),
        make=(
            "All seven inputs default to empty. CSV_PATH adds --csv_path (file or directory), MODE adds --mode"
            " (train, gen or both), EPOCHS adds --epochs (integer total), N_SAMPLES adds --n_samples"
            " (0 through 1 for a per-class ratio, above 1 for a total row count). USE_AMP adds --use_amp,"
            " COMPILE adds --compile and FROM_SCRATCH adds --from_scratch. Any nonempty toggle value,"
            " including 0 or false, enables its switch. Leave empty to preserve YAML. "
            + page.make
        ),
        precedence=(
            "Command-line Make assignments override inherited inputs. Use utils.wgangp_cli.build_cli_parser"
            " options in ARGS. No subcommands or positional inputs. Later scalar options override injected values,"
            " then YAML and defaults apply. No inverse CLI switches for the three Make toggles. In gen mode"
            " saved training settings can replace YAML or reject conflicting CLI values. See each option below."
        ),
        logs=(
            "With logging.enabled, worker output goes to paths.logs_dir/wgangp.log (default ./Logs/wgangp.log)."
            " logging.clean clears it on an initial unsupervised attempt by default. Unix detached output appends"
            " to LOG_DIR/LOG_FILE (defaults ./Logs and wgangp.log). Choose a distinct LOG_FILE to separate"
            " streams. Make log variables do not relocate worker logs."
        ),
        quoting=(
            page.quoting
            + " CSV_PATH is forwarded unquoted. For spaces leave it empty and quote the path"
            " inside ARGS. Separate list values with spaces. Use --option=-1 for negative numeric syntax only"
            " where the option permits it. Negative sample counts are invalid."
        ),
    )
