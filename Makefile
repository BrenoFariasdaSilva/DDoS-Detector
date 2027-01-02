ABLATION_TARGETS := ablation-compare ablation-benchmark ablation-resources ablation-resource-history ablation-cross-dataset ablation-cleanup ablation-cleanup-dry-run ablation-pin ablation-unpin ablation-snapshots ablation-storage ablation-verify ablation ablation-help ablation-dry-run ablation-coverage ablation-missing ablation-force
# Select a graph before expanding any operational setting. Treat command-line
# values as literal text, including dollar signs in forwarded arguments.
ifneq ($(filter-out default undefined,$(origin MAKECMDGOALS)),)
$(error MAKECMDGOALS is reserved for GNU Make)
endif
# Contract: Recognize standalone help switches with or without one pair of shell quotes.
override HELP_FLAGS := --help -h '--help' '-h' "--help" "-h"
# The bot only takes switches. Its parser accepts every long help prefix.
ifneq ($(filter telegram_bot,$(MAKECMDGOALS)),)
# Contract: Route the bot parser's unique long help prefixes before any prerequisite runs.
override HELP_FLAGS += --h --he --hel '--h' '--he' '--hel' "--h" "--he" "--hel"
ifneq ($(filter -h% --h%,$(subst ",,$(subst ',,$(filter-out $(HELP_FLAGS),$(value ARGS))))),)
$(error Use make telegram_bot help without additional arguments)
endif
endif
ifneq ($(filter wgangp,$(MAKECMDGOALS)),)
# Contract: Only unambiguous long prefixes of --help are accepted for WGAN-GP.
override HELP_FLAGS += --he --hel '--he' '--hel' "--he" "--hel"
endif
ifneq ($(filter wgangp reproduction-package reproduction-verify benchmark-pipeline,$(MAKECMDGOALS)),)
# Contract: Route ambiguous --h and malformed help to validation. Preserve --historical-training-time-s.
override help_candidate = $(filter -h% --h --he --hel --help --h=% --he=% --hel=% --help=%,$(subst ",,$(subst ',,$(1))))
else ifneq ($(filter clean comments_standardizer configuration_sections_standardizer function_order_validator function_size_reporter functions_committer imports_placement imports_scanner readme_committer standalone_comments_cleaner unused_functions_finder,$(MAKECMDGOALS)),)
# Contract: Reject maintenance help prefixes and malformed assignments before dependencies.
override help_candidate = $(filter -h -h=% --h --he --hel --help --h=% --he=% --hel=% --help=%,$(subst ",,$(subst ',,$(1))))
else
# Contract: Other parsers retain their literal help spellings.
override help_candidate = $(filter $(HELP_FLAGS),$(1))
endif
override HELP_REQUEST := $(filter help ablation-help,$(MAKECMDGOALS))
ifneq ($(call help_candidate,$(value ARGS)),)
# Inspect only potential argument help. Mark candidate words and preserve
# quote boundaries so a path like "saved --help results" remains data.
# Escaping differs across launchers. Do not guess at quote boundaries when
# a backslash touches a delimiter alongside a possible help token.
ifneq ($(or $(findstring \",$(value ARGS)),$(findstring \',$(value ARGS))),)
$(error Request help separately from escaped quotes)
endif
override help_quotes = $(filter " ',$(subst ", " ,$(subst ', ' ,$(1))))
# Walk the remaining tokens with the open quote as argument two. A matching
# quote closes it. Treat incomplete quoting around a possible flag as ambiguous.
override define scan_help
$(if $(1),$(call scan_token,$(firstword $(1)),$(2),$(wordlist 2,$(words $(1)),$(1))),$(2))
endef
override define scan_token
$(if $(2),$(call scan_help,$(3),$(filter-out $(1),$(2))),$(if $(filter $(HELP_FLAGS),$(1)),yes,$(call scan_help,$(3),$(1))))
endef
# Contract: A word opening a quoted path contributes its quotes, not a standalone help flag.
# Keep malformed option assignments visible even if a quoted value continues in another word.
override help_word = $(if $(call help_candidate,$(1)),$(if $(call scan_help,$(2)),$(filter --h% -h%,$(1)),yes))
override HELP_TOKENS := $(foreach w,$(value ARGS),$(if $(call help_word,$(w),$(call help_quotes,$(w))),--help) $(call help_quotes,$(w)))
override HELP_REQUEST += $(call scan_help,$(HELP_TOKENS))
endif
# Register new public goals here and place their normal rules below the help
# branch. Keep the help graph free of includes, shell probes and prerequisites.
override PUBLIC_COMMANDS := reproduction-package reproduction-verify benchmark-pipeline demo demo-dashboard-test demo-recovery demo-analysis demo-bootstrap demo-smoke demo-assets demo-container-build demo-container-run demo-verify demo-lock demo-lock-check provenance-verify $(value ABLATION_TARGETS) ablation-test all help experiment-dependencies dataset-descriptor stop-experiments stop-all-experiments check-build check-docstrings check-help check-syntax check-lint check-format check-types check-dependencies dev-dependencies clean comments_standardizer configuration_sections_standardizer dataset_converter dataset_descriptor dependencies download_datasets extratrees fix-style function_order_validator function_size_reporter functions_committer generate_requirements genetic_algorithm hyperparameters_optimization imports_placement imports_scanner main pca rfe stacking stacking-full telegram_bot readme_committer standalone_comments_cleaner unused_functions_finder wgangp dashboard dashboards dashboard-dependencies dashboards-test telegram-registry telegram-registry-prepare telegram-registry-join telegram-queue-status telegram-queue-logs telegram-queue-retry telegram-queue-legacy-audit telegram-queue-test telegram-queue-service telegram-relay-service boot-recovery-install boot-recovery-enable boot-recovery-disable boot-recovery-uninstall boot-recovery-status boot-recovery-logs boot-recovery-resume boot-recovery-cancel boot-recovery-test services-setup zenodo-bundle-dataset zenodo-bundle-all zenodo-publish

ifneq ($(strip $(HELP_REQUEST)),)
# No include, shell, prerequisites, implicit recipes or recursive Make here.
ifneq ($(origin ABLATION_TARGETS),file)
$(error ABLATION_TARGETS is reserved for Makefile rules)
endif
.SUFFIXES:
Makefile: ;
override HELP_ARGS := $(strip $(value ARGS))
override HELP_GOALS := $(filter-out help,$(MAKECMDGOALS))
ifneq ($(filter-out $(PUBLIC_COMMANDS),$(MAKECMDGOALS)),)
$(error Unknown help goal. Run make help)
endif
ifeq ($(words $(MAKECMDGOALS)),0)
$(error Choose a goal before requesting argument help)
endif
ifneq ($(word 3,$(MAKECMDGOALS))$(word 2,$(HELP_GOALS)),)
$(error Request help for one target at a time)
endif
ifneq ($(HELP_ARGS),)
ifneq ($(words $(MAKECMDGOALS) $(HELP_ARGS)),2)
$(error Do not combine argument help with other goals or options)
endif
ifeq ($(filter $(HELP_FLAGS),$(HELP_ARGS)),)
$(error Do not pass operational arguments to help)
endif
endif
ifeq ($(MAKECMDGOALS),zenodo-publish)
ifneq ($(origin ARGS),command line)
$(error Specify --dry-run for verification or request help with make help zenodo-publish)
endif
endif
ifneq ($(origin TARGET),undefined)
ifneq ($(strip $(MAKECMDGOALS) $(HELP_ARGS)),help)
$(error Use TARGET only with make help)
endif
ifneq ($(words $(value TARGET)),1)
$(error TARGET must name exactly one command)
endif
ifneq ($(filter-out $(PUBLIC_COMMANDS),$(value TARGET)),)
$(error Unknown help target. Run make help)
endif
override HELP_GOALS := $(strip $(value TARGET))
endif
override HELP_PAGE := $(or $(HELP_GOALS),help)
$(info make $(HELP_PAGE))
$(info Use make help TARGET=$(HELP_PAGE) or make $(HELP_PAGE) ARGS="--help" without operational options.)
ifeq ($(HELP_PAGE),help)
$(info Ask about one command with make stacking-full help or make help clean.)
$(info GNU Make handles bare -h and --help. Pass either flag alone in ARGS for target help.)
$(info Keep Make assignments outside ARGS. Do not combine operational options with help.)
$(info Public commands: $(sort $(PUBLIC_COMMANDS)))
$(info make all   Run the default baseline evaluation through main)
$(info Environment and services)
$(info make clean  Delete the selected environment and Python caches)
$(info make dependencies  Install experiment requirements and then configure services)
$(info make experiment-dependencies  Install runtime packages and prepare table images)
$(info make services-setup  Configure eligible Linux user services)
$(info make dev-dependencies  Install constrained development tools)
$(info Data and evaluation)
$(info make dataset_converter  Convert local datasets to other formats)
$(info make dataset-descriptor  Alias for dataset_descriptor)
$(info make dataset_descriptor  Summarize CSV datasets and assess class separability)
$(info make download_datasets  Download and extract three dataset archives)
$(info make main  Train and evaluate baseline classifiers)
$(info Quality checks and maintenance)
$(info make check-build  Run syntax, lint, formatting, typing and dependency checks)
$(info make check-syntax  Compile tracked Python sources in memory)
$(info make check-lint  Run Ruff then flake8 on tracked Python files)
$(info make check-format  Check tracked Python formatting with Black)
$(info make check-types  Check tracked Python types with mypy)
$(info make check-dependencies  Check installed package compatibility)
$(info make fix-style  Rewrite tracked Python files with Black and selected Ruff fixes)
$(info make generate_requirements  Overwrite requirements.txt with pip freeze)
$(info make check-help  Check public help and command arguments against local history)
$(info make check-docstrings  Check for new documentation gaps against local origin/main)
$(info Source maintenance)
$(info make comments_standardizer  Rewrite comments in Python files)
$(info make configuration_sections_standardizer  Rewrite config.yaml and its example)
$(info make function_order_validator  Report duplicate definitions and call order)
$(info make function_size_reporter  Report function sizes)
$(info make functions_committer  Rewrite source, create commits and push)
$(info make imports_placement  Report nested imports)
$(info make imports_scanner  List imported module names)
$(info make readme_committer  Rewrite README sections and push commits when configured)
$(info make standalone_comments_cleaner  Rewrite files to remove standalone comments)
$(info make unused_functions_finder  Report potentially unused functions)
$(info Provenance and analysis)
$(info make provenance-verify ARGS="--config config.yaml"  Verify local manifests without training)
$(info make ablation ARGS="--config config.yaml"  Analyze saved results across datasets)
$(info make ablation-cleanup-dry-run / ablation-cleanup / ablation-pin / ablation-unpin  Manage generations)
$(info make ablation-cross-dataset  Analyze shared designs independently of combined publication)
$(info make ablation-snapshots / ablation-storage / ablation-verify  Inspect existing reports)
$(info make ablation-resources  Display the latest resource summary)
$(info make ablation-resource-history  Display retained execution measurements)
$(info make reproduction-package  Create and read back a private reviewer ZIP)
$(info make reproduction-verify  Check a private reviewer ZIP and optionally extract it)
$(info make benchmark-pipeline   Verify CPU timings, cache reuse, resume, exports and worker scaling)
$(info make demo-dashboard-test  Verify demo results and real browser downloads)
$(info make demo-recovery        Compare a managed CPU restart and intentional cancellation)
$(info make demo-analysis        Verify and replay declared results without training)
$(info make demo                 Run or replay a CPU profile (--demo-profile tiny, small or wine))
$(info make demo-container-build Build the online Linux CPU image from a public allowlist)
$(info make demo-container-run   Use the local image with network access disabled)
$(info make demo-verify          Verify the active locked interpreter and its Chromium runtime)
$(info make demo-assets          Prepare pinned local wheels and Chromium for offline installation)
$(info make demo-bootstrap / demo-smoke  Keep or discard a verified CPU demo environment)
$(info make demo-lock / demo-lock-check  Regenerate or check pinned demo dependencies)
$(info make ablation-help  Show selectors and output options)
$(info make ablation-dry-run / ablation-coverage / ablation-missing  Inspect available evidence)
$(info make ablation-force  Rebuild reports from existing results)
$(info make ablation-compare  Compare two supplied results-only bundle manifests offline)
$(info make ablation-benchmark  Time verified results-only runs in isolated temporary reports)
$(info make ablation-test  Run the results-only regression suite)
$(info make telegram_bot  Inspect usage or explicitly queue a real Telegram test)
$(info make telegram-registry  Prepare once and serve the private Telegram registry)
$(info make telegram-registry TARGET=user@private-ip  Move an unused registry over SSH)
$(info make telegram-registry-join TARGET=user@private-ip  Join the verified successor after relay enrollment)
$(info make telegram-registry-prepare  Optional offline preparation for a fresh group)
$(info make zenodo-bundle-all  Bundle all eligible datasets offline)
$(info make zenodo-bundle-dataset  Bundle one dataset by name offline)
$(info make zenodo-publish  Open the Zenodo publisher (ARGS="--help" for CLI options))
$(info make hyperparameters_optimization  Tune classifiers with resumable trials)
$(info make genetic_algorithm  Select features with a resumable genetic search)
$(info make extratrees  Rank numeric features with Extra Trees)
$(info make pca  Compare PCA component counts using training folds)
$(info make rfe  Select predictors by recursive feature elimination)
$(info make wgangp  Train a conditional generator or generate samples from a checkpoint)
$(info make stacking  Evaluate classifiers with configured methods)
$(info make stacking-full  Compare individual classifiers with stacking and AutoML disabled by preset)
$(info make stop-experiments ARGS="stacking.py main.py"  Stop managed runs by script (required))
$(info make stop-all-experiments  Stop all managed runs in this checkout (no arguments))
else
$(info Ordinary invocation: make $(HELP_PAGE))
# Begin generated operation help

# Contract: Store literal help for all. Read only through the Make value function.
override define HELP_PAGE_all
Target: all
Purpose: Default goal for bare make. Delegate to main without additional flags. Train and evaluate baseline classifiers on the datasets selected in main.py.
Invocation: make all
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./main.py. Detached runs use -m utils.detached launch with a log path and ./main.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./main.py in the foreground only.
Prerequisites: The all goal requires main and has no recipe of its own. Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected script options, subcommands, positional inputs or flag abbreviations.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. Linux provider selection also checks telegram.enabled there. In the selected evaluation file, telegram.enabled controls notifications and telegram.verify_env controls environment verification (both boolean, default true). Service setup failure can suppress delivery. The models section does not select baseline classifiers.
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: DATASETS in main.py selects Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv and Feature_Analysis/Genetic_Algorithm_Results.txt under that dataset directory. Strict provenance rejects this legacy feature list even when present because the training population is unknown. Compatibility mode warns and continues without feature selection if the list is missing.
Outputs: Dataset Results directories hold classification reports, extended metrics and summaries.
Side effects: Creates the log directory, clears the terminal and may provision Linux services, send Telegram notifications, record provenance and restart after OOM. Training can consume substantial CPU and memory. Successful evaluation can play a local completion sound on exit. Detached launch success does not establish training success.
Logs: The application opens ./Logs/main.log, clearing it on the initial attempt. Unix detached output also opens LOG_DIR/LOG_FILE for append (defaults ./Logs and main.log). Use a distinct LOG_FILE name to separate these streams. These variables do not relocate the application log.
Common errors: Check interpreter paths, terminal settings, service preparation, input files and label selection. Make reports failed recipes. Inspect detached logs for later errors.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before operational startup.
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from the script and its arguments
  Usage: Last value wins. Surrounding whitespace is stripped. Quote spaces.
  YAML: None for the baseline worker title
  Precedence: CLI then generated name.
  Parser default: null
--config CONFIG  YAML configuration for classification, provenance, OOM and Telegram
  Optional / store value / values per occurrence 1
  Values: Existing YAML mapping file, use .yaml or .yml for recovery settings
  Default: config.yaml in the working directory if present, otherwise built-in defaults
  Usage: Last path wins. Quote spaces. Other extensions bypass primary-process supervision.
  YAML: Selects the configuration file
  Precedence: Explicit CLI path then local discovery.
  Parser default: null
--target-column TARGET_COLUMN  Override dataset.target_column
  Optional / store value / values per occurrence 1
  Values: Exact nonblank column name in the input
  Default: Last column, rejecting ambiguous label candidates
  Usage: Last value wins. An explicit name scopes results to that target.
  YAML: dataset.target_column, null for detection. dataset.label_candidates guides detection.
  Precedence: CLI then YAML then detection.
  Parser default: null
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: main.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides main, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: main.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: main.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: main.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: main.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: main.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: main.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make all
Example: make all ARGS='--config "profiles/local run.yaml" --target-column Label'
Example: make all DETACH=1 LOG_FILE=baseline-launch.log ARGS=--oom-max-restart-attempts=2
endef

# Contract: Store literal help for benchmark-pipeline. Read only through the Make value function.
override define HELP_PAGE_benchmark-pipeline
Target: benchmark-pipeline
Purpose: Verify CPU timings, cache reuse, resume, exports and worker scaling on isolated fixtures.
Invocation: make benchmark-pipeline
Unix: python3 -B -W error -m Scripts.benchmark_pipeline
Windows: Unsupported
Prerequisites: No Make prerequisites. Run from the repository root with POSIX directory descriptors, the Unix resource module and project dependencies including psutil, PyYAML and scikit-learn. Installation and complete require CPython 3.12 on Linux x86_64 or macOS arm64.
Presets: No injected action or profile. The default local profile includes both pipeline and scaling.
Make variables: PYTHON_CMD selects one executable, default python3 on Unix. The unsupported Windows recipe tries python. Set it outside ARGS. Neither VENV nor PYTHON selects this interpreter. Runs in the foreground with bytecode writes disabled and warnings treated as errors. DETACH has no effect. Make freezes and exports literal ARGS without inserting them into the recipe.
Environment: PATH locates a bare executable. HOME affects ~ expansion. Command-line ARGS replaces inherited ARGS, default empty. Python appends the POSIX shlex.split words after the recipe arguments. Measured children use isolated HOME and TMPDIR, hide CUDA devices, disable notifications and limit common numerical thread pools to one thread.
YAML: Repository config.yaml or --config. Use a mapping. Unknown benchmark, demo_setup or provenance fields and duplicate keys fail. Reproduction settings do not apply.
Precedence: CLI options in ARGS override the selected YAML file, then built-in defaults apply. Use full names. Ask for -h or --help alone in command-line ARGS for offline Make help. Setup validates demo_setup even with overrides. Installation forces offline mode and a temporary parent regardless of demo_setup.offline and demo_setup.parent.
Inputs: All profiles validate the grids and limits. Installation and complete need prepared local assets matching requirements-demo.lock and the browser pin. Preparing them separately requires downloads.
Outputs: Find the private run directory on stderr and success JSON on stdout. Keep environment.json, round profiles, timings, artifacts and summary.json private. Failures may leave partial evidence.
Side effects: Runs foreground workers and samples CPU, memory and storage. Installation and complete install packages from local wheels and launch a browser smoke test in each round. The temporary environment is removed after the round.
Logs: Each measured case captures .stdout and .stderr files under its round directory.
Common errors: Check CPU budget, remaining disk, case logs, sample quality and stage time limits. Non-comparable results block aggregation. Use comma-separated grids without spaces or negative values.
Quoting: In a POSIX shell, single-quote the ARGS assignment value and double-quote paths with spaces inside. Separate options with spaces. Omit a standalone -- separator. Unbalanced quotes fail.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone or with options.
  YAML: None
  Precedence: Exit before plan validation.
--config CONFIG  YAML file instead of config.yaml
  Optional / append / values per occurrence 1
  Values: Readable UTF-8 YAML file path
  Default: Repository config.yaml if present, otherwise built-in defaults
  Usage: Quote spaces. Explicit files must exist. Relative paths use the working directory. A literal ~ stays unexpanded. Repeated paths must agree.
  YAML: No selector key. Use benchmark, demo_setup and provenance mappings.
  Precedence: The explicit file replaces the default file. CLI values override its settings.
  Parser default: null
  Converter: pathlib.Path
--demo-assets DEMO_ASSETS  Prepared offline installation assets
  Optional / append / values per occurrence 1
  Values: Printable nonblank directory path, ~ expands
  Default: ~/.local/share/ddos-detector/assets-{sys.platform}-{platform.machine()}
  Usage: Only installation and complete accept this flag. Prepare local wheels and pinned chromium.zip separately with make demo-assets on the same platform. Quote spaces. Use separate, non-nested directories outside the checkout for output, assets and enabled provenance. Avoid filesystem roots, links and .. components.
  YAML: demo_setup.assets
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing. Other profiles ignore the configured asset path.
  Parser default: null
--benchmark-profile {local,pipeline,scaling,installation,complete}  Stages (local by default)
  Optional / append / values per occurrence 1
  Values: String, local, pipeline, scaling, installation or complete
  Default: local
  Usage: Pipeline checks fresh, cached and interrupted/resumed demo runs, export and synthetic analysis. Scaling compares synthetic forest runs against one worker. Local runs both. Installation measures offline bootstrap and checks the interpreter. Complete bootstraps first and uses the new environment for both workloads.
  YAML: benchmark.profile
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing.
  Choices: "local", "pipeline", "scaling", "installation", "complete"
  Parser default: null
--benchmark-output OUTPUT  Private parent outside checkout
  Optional / append / values per occurrence 1
  Values: Printable nonblank parent directory path, ~ expands
  Default: ~/.local/state/ddos-detector/benchmarks
  Usage: Create parents and a private benchmark-* directory. Failures can leave partial evidence. Quote spaces. Use separate, non-nested directories outside the checkout for output, assets and enabled provenance. Avoid filesystem roots, links and .. components.
  YAML: benchmark.output
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing.
  Parser default: null
--benchmark-sizes SIZES  Rows per scaling run (128–50000, default 512,2048)
  Optional / append / values per occurrence 1
  Values: CLI comma-separated digits without spaces or signs, YAML integer list. Use 1–6 distinct values from 128 to 50000
  Default: 512,2048
  Usage: Synthetic rows per scaling case before a stratified 25% test split. Preserve list order.
  YAML: benchmark.sizes
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing.
  Parser default: null
  Converter: utils.benchmark_options.integers
--benchmark-workers WORKERS  CPU workers per run (1–8, include 1, default 1)
  Optional / append / values per occurrence 1
  Values: CLI comma-separated digits without spaces or signs, YAML integer list. Use 1–6 distinct values from 1 to 8 including 1
  Default: 1
  Usage: Establish a serial reference before rotating order. Respect the CPU budget including affinity and cgroup limits where available.
  YAML: benchmark.workers
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing.
  Parser default: null
  Converter: utils.benchmark_options.integers
--benchmark-warmups WARMUPS  discarded rounds (0–3, default 0)
  Optional / append / values per occurrence 1
  Values: Integer 0–3 inclusive
  Default: 0
  Usage: Check and save preliminary rounds but exclude them from summary statistics.
  YAML: benchmark.warmups
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing.
  Parser default: null
  Converter: builtins.int
--benchmark-repetitions REPETITIONS  measured rounds (1–10, default 3)
  Optional / append / values per occurrence 1
  Values: Integer 1–10 inclusive
  Default: 3
  Usage: Aggregate measured rounds only after verifying comparable results.
  YAML: benchmark.repetitions
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing.
  Parser default: null
  Converter: builtins.int
--benchmark-seconds SECONDS  wall seconds, checked at stage boundaries (1–7200, default 900)
  Optional / append / values per occurrence 1
  Values: Integer 1–7200 inclusive
  Default: 900
  Usage: Share wall seconds across warmups and measured rounds. Check at stage boundaries. A running stage may overrun.
  YAML: benchmark.seconds
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing.
  Parser default: null
  Converter: builtins.int
--benchmark-sample-ms SAMPLE_MS  RSS sample interval in milliseconds (10–1000, default 50)
  Optional / append / values per occurrence 1
  Values: Integer 10–1000 inclusive
  Default: 50
  Usage: Wait this many milliseconds between process tree RSS samples. Missing samples can fail a case. Sparse or partial sampling can suppress peak summaries.
  YAML: benchmark.sample_ms
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing.
  Parser default: null
  Converter: builtins.int
--benchmark-trees TREES  forest estimator budget (1–128, default 16)
  Optional / append / values per occurrence 1
  Values: Integer 1–128 inclusive
  Default: 16
  Usage: Set the random forest estimator count for scaling only.
  YAML: benchmark.trees
  Precedence: CLI overrides YAML, then the default. Repeated CLI values must agree after parsing.
  Parser default: null
  Converter: builtins.int
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record coordinator and per-round worker provenance. Conflicts with --disable-provenance.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Retain mandatory timings, artifacts and comparisons. Conflicts with --enable-provenance.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled. Quote spaces. Use separate, non-nested directories outside the checkout for output, assets and enabled provenance. Avoid filesystem roots, links and .. components.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins even with recording disabled. Only scaling and installation allow strict. Synthetic analysis lacks the original manifests needed for strict replay.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make benchmark-pipeline help
Example: make benchmark-pipeline ARGS='--benchmark-profile pipeline --benchmark-repetitions 1'
Example: make benchmark-pipeline ARGS='--benchmark-profile scaling --benchmark-output "~/bench runs"'
endef

# Contract: Store literal help for check-build. Read only through the Make value function.
override define HELP_PAGE_check-build
Target: check-build
Purpose: Run syntax, lint, formatting, type and installed dependency checks.
Invocation: make check-build
Unix: venv/bin/python3 is the default interpreter for the prerequisite recipes. No separate build recipe.
Windows: venv/Scripts/python.exe is the default interpreter for the prerequisite recipes. No separate build recipe.
Prerequisites: Use GNU Make at the repository root. A missing VENV path triggers PYTHON_CMD -m venv followed by PYTHON -m pip install --no-user --upgrade pip, which may use the network. Existing paths skip both steps, even if incomplete. No project or developer packages are installed automatically.
Presets: Serial order is check-syntax, check-lint, check-format, check-types, check-dependencies. Parallel Make may overlap these checks. Includes no tests, check-docstrings, check-help or fixes.
Make variables: VENV defaults to venv. PYTHON_CMD creates it using python3 on Unix or python on Windows. PYTHON defaults to VENV/bin/python3 or VENV/Scripts/python.exe respectively. No positional arguments, subcommands or ARGS forwarding.
Environment: OS selects platform defaults. PATH must resolve the bootstrap command and any required Git.
YAML: No YAML settings or configuration overrides through ARGS.
Precedence: Command-line assignments override Makefile defaults. Explicit executable paths override paths derived from VENV. Use a trusted environment and one executable path per variable.
Inputs: TRACKED_PYTHON uses git ls-files -z -- '*.py' and splits NUL-delimited UTF-8 names. Tools receive indexed paths as separate arguments and read working files, including unstaged edits. Add new files to the index for coverage. Untracked files are absent from the list. Install project requirements and dev-dependencies first. CHECK_PYTHON runs PYTHON -W error -c to launch each module with -W error and the tracked paths.
Outputs: Compilation count followed in serial mode by Ruff, Flake8, Black, mypy and pip check results. See each prerequisite page for its exact flags and settings.
Side effects: No requested source rewrites. Python and tools may write caches.
Common errors: Make reports failures as nonzero. Check the selected environment and permissions. A failed prerequisite fails the aggregate. Rerun that target alone for diagnostics.
Quoting: Quote assignments containing spaces. Pass Make variables outside ARGS.
Arguments
No script arguments are accepted.
Example: make check-build
Example: make check-build VENV="quality tools"
endef

# Contract: Store literal help for check-dependencies. Read only through the Make value function.
override define HELP_PAGE_check-dependencies
Target: check-dependencies
Purpose: Verify dependency compatibility in the selected Python environment.
Invocation: make check-dependencies
Unix: venv/bin/python3 -m pip check.
Windows: venv/Scripts/python.exe -m pip check.
Prerequisites: Use GNU Make at the repository root. A missing VENV path triggers PYTHON_CMD -m venv followed by PYTHON -m pip install --no-user --upgrade pip, which may use the network. Existing paths skip both steps, even if incomplete. No project or developer packages are installed automatically.
Presets: Check installed package metadata for missing or incompatible dependencies. No requirements file comparison. Uses PYTHON independently of PIP.
Make variables: VENV defaults to venv. PYTHON_CMD creates it using python3 on Unix or python on Windows. PYTHON defaults to VENV/bin/python3 or VENV/Scripts/python.exe respectively. No positional arguments, subcommands or ARGS forwarding.
Environment: OS selects platform defaults. PATH must resolve the bootstrap command and any required Git.
YAML: No YAML settings or configuration overrides through ARGS.
Precedence: Command-line assignments override Makefile defaults. Explicit executable paths override paths derived from VENV. Use a trusted environment and one executable path per variable.
Inputs: Requires pip. No Git inventory or development tools required.
Outputs: Reports conflicts or success. A fresh environment can pass without project packages.
Side effects: No requested source rewrites. Python and tools may write caches.
Common errors: Make reports failures as nonzero. Check the selected environment and permissions. Inspect the reported distribution names and version ranges. No repair is attempted.
Quoting: Quote assignments containing spaces. Pass Make variables outside ARGS.
Arguments
No script arguments are accepted.
Example: make check-dependencies
Example: make check-dependencies VENV="quality tools"
endef

# Contract: Store literal help for check-docstrings. Read only through the Make value function.
override define HELP_PAGE_check-docstrings
Target: check-docstrings
Purpose: Compare documentation against the merge base and report regressions on stdout.
Invocation: make check-docstrings
Unix: venv/bin/python3 -B -W error -m Scripts.check_docstrings
Windows: venv/Scripts/python.exe -B -W error -m Scripts.check_docstrings
Prerequisites: No prerequisites in Make. Run at the repository root with GNU Make, Git history, Python 3.12, PyYAML and development tree-sitter packages.
Presets: No injected flags, positional arguments or subcommands. No option abbreviations.
Make variables: Set PYTHON (interpreter path) or VENV (directory, default venv) outside ARGS.
Environment: ARGS defaults to empty. Command-line ARGS overrides inherited ARGS. OS selects the launcher.
YAML: Only --config selects a file. Use the documentation mapping. YAML keys: format, details, limit, revision, mappings, base, base_mappings.
Precedence: Explicit PYTHON overrides VENV selection. CLI overrides YAML, then defaults, including false and 0.
Inputs: Compare tracked working files including local edits or --revision against the merge base. Use --base and HEAD or --revision for ancestry. Index new files. Mappings are optional. Relative paths start at the repository root. Use YAML strings for paths.
Outputs: Report on stdout. Diagnostic limits and visibility do not change the result.
Side effects: Reads local sources and history. No setup, fetch, training, logs or background jobs.
Common errors: Python exits 0 for no regressions, 1 for removals, new or ambiguous gaps or new structural findings, 2 for invalid input such as duplicate YAML keys. Existing gaps alone pass. Make reports failures as nonzero. Missing or shallow history fails without automatic repair.
Quoting: Use shell-style words in ARGS. Quote paths with spaces. Examples use POSIX shell quoting.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Make intercepts help before execution.
--config CONFIG  Read the documentation section of this YAML file only if given.
  Optional / store value / values per occurrence 1
  Values: YAML file path
  Default: None
  Usage: Last path wins.
  YAML: None
  Precedence: CLI selects the file.
  Converter: pathlib.Path
--format {text,json}  Output encoding (default text).
  Optional / store value / values per occurrence 1
  Values: String
  Default: text
  Usage: Any order, last value wins.
  YAML: documentation.format
  Precedence: CLI overrides YAML, then default.
  Choices: "text", "json"
--details, --no-details  Include site diagnostics (boolean, default true).
  Optional / enable or disable / values per occurrence 0
  Values: Boolean switch, --no-details disables output of site diagnostics
  Default: true
  Usage: Any order, last value wins.
  YAML: documentation.details
  Precedence: CLI overrides YAML, then default.
--limit LIMIT  Maximum displayed diagnostics, integer 0 or higher (default 0 for all).
  Optional / store value / values per occurrence 1
  Values: Nonnegative integer, 0 shows all diagnostics unless --no-details. One site can have several.
  Default: 0
  Usage: Any order, last value wins.
  YAML: documentation.limit
  Precedence: CLI overrides YAML, then default.
  Converter: builtins.int
--revision REVISION  Analyze a local commit by full hexadecimal SHA instead of the checkout.
  Optional / store value / values per occurrence 1
  Values: 40 hexadecimal digits, quote in YAML
  Default: Tracked checkout including local edits
  Usage: Any order, last value wins.
  YAML: documentation.revision
  Precedence: CLI overrides YAML, then default.
--mappings MAPPINGS  Read reviewed JSON lines for this snapshot (default no mappings).
  Optional / store value / values per occurrence 1
  Values: Nonempty path to a reviewed JSON Lines file
  Default: No mappings
  Usage: Any order, last value wins.
  YAML: documentation.mappings
  Precedence: CLI overrides YAML, then default.
--base BASE  Compare with the unique merge base of this full local commit SHA and HEAD or --revision. Requires complete history. Default: local origin/main.
  Optional / store value / values per occurrence 1
  Values: 40 hexadecimal digits, quote in YAML
  Default: Local origin/main
  Usage: Any order, last value wins.
  YAML: documentation.base
  Precedence: CLI overrides YAML, then default.
--base-mappings BASE_MAPPINGS  Path to reviewed JSON lines for the merge base only (default none).
  Optional / store value / values per occurrence 1
  Values: Nonempty path to a reviewed JSON Lines file
  Default: No merge-base mappings
  Usage: Any order, last value wins.
  YAML: documentation.base_mappings
  Precedence: CLI overrides YAML, then default.
Example: make check-docstrings
Example: make check-docstrings ARGS='--format json --limit 10'
Example: make check-docstrings ARGS='--config "profiles/quality checks.yaml" --no-details'
Example: make check-docstrings ARGS='--base be2e731b8102adf3392cad6aee7a68db819eec66'
endef

# Contract: Store literal help for check-format. Read only through the Make value function.
override define HELP_PAGE_check-format
Target: check-format
Purpose: Find Python files that Black would reformat.
Invocation: make check-format
Unix: venv/bin/python3 -W error -m black --check
Windows: venv/Scripts/python.exe -W error -m black --check
Prerequisites: Use GNU Make at the repository root. A missing VENV path triggers PYTHON_CMD -m venv followed by PYTHON -m pip install --no-user --upgrade pip, which may use the network. Existing paths skip both steps, even if incomplete. No project or developer packages are installed automatically.
Presets: CHECK_PYTHON runs PYTHON -W error -c to launch each module with -W error and the tracked paths. Black uses pyproject.toml with Python 3.12, 120 columns, preview, string processing and skipped normalization.
Make variables: VENV defaults to venv. PYTHON_CMD creates it using python3 on Unix or python on Windows. PYTHON defaults to VENV/bin/python3 or VENV/Scripts/python.exe respectively. No positional arguments, subcommands or ARGS forwarding.
Environment: OS selects platform defaults. PATH must resolve the bootstrap command and any required Git.
YAML: No YAML settings or configuration overrides through ARGS.
Precedence: Command-line assignments override Makefile defaults. Explicit executable paths override paths derived from VENV. Use a trusted environment and one executable path per variable.
Inputs: TRACKED_PYTHON uses git ls-files -z -- '*.py' and splits NUL-delimited UTF-8 names. Tools receive indexed paths as separate arguments and read working files, including unstaged edits. Add new files to the index for coverage. Untracked files are absent from the list. Install dev-dependencies first.
Outputs: Reports formatting differences without applying them.
Side effects: No requested source rewrites. Python and tools may write caches.
Common errors: Make reports failures as nonzero. Check the selected environment and permissions. Check the Black version and parse errors. Review local edits before considering fix-style.
Quoting: Quote assignments containing spaces. Pass Make variables outside ARGS.
Arguments
No script arguments are accepted.
Example: make check-format
Example: make check-format VENV="quality tools"
endef

# Contract: Store literal help for check-help. Read only through the Make value function.
override define HELP_PAGE_check-help
Target: check-help
Purpose: Check public Make help and exposed argument documentation against local history.
Invocation: make check-help
Unix: venv/bin/python3 -B -W error -m Scripts.make_check_help
Windows: venv/Scripts/python.exe -B -W error -m Scripts.make_check_help. POSIX probes unavailable on native Windows.
Prerequisites: No prerequisites in Make. Use a trusted repository root, Python 3.12 development environment, PyYAML, tree-sitter, tree-sitter-bash, tree-sitter-javascript, complete local Git history and GNU Make on POSIX for probes.
Presets: Rollout mode by default. No positional arguments, subcommands or option abbreviations.
Make variables: PYTHON is an interpreter path. VENV is a directory, default venv. Set both outside ARGS.
Environment: OS selects the launcher. ARGS defaults to empty. Command-line ARGS overrides inherited ARGS.
YAML: No YAML file or keys apply.
Precedence: Explicit PYTHON overrides VENV selection. CLI switches override defaults. Request help alone.
Inputs: Compare indexed paths with working content at HEAD against the unique local merge base. Index new files first. Keep files and index stable. No option reads a remote.
Outputs: JSON on stdout for this host, including revision, checkout digest, routes, pending pages, entry counts and exclusions. Unresolved command totals are null. Redirect outside the checkout.
Side effects: Reads tracked files and Git history. Probes reviewed Make help with shell guards in a temporary directory. No dependency setup, fetch, training, notifications or background jobs.
Common errors: Python exits 0 on policy success, 1 on coverage failure and 2 for invalid options, history or evidence. Rollout rejects regressions. Final mode also rejects pending coverage. Make returns nonzero on failure. Missing origin/main requires an explicit base. Shallow history is unsupported.
Quoting: Use POSIX shell-style words in ARGS. Pass --help or -h alone for offline Make help.
Arguments
top level / options
-h, --help  Show this page without probing or reading history.
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Help takes priority over checks.
  Parser default: false
  Constant: true
--base SHA  Compare against the unique merge base with this local commit.
  Optional / store value / values per occurrence 1
  Values: 40 hexadecimal digits
  Default: Local origin/main
  Usage: Last value wins.
  YAML: None
  Precedence: CLI then default.
  Parser default: null
--final  Require complete route and argument evidence.
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off, rollout checks only
  Usage: Repeatable.
  YAML: None
  Precedence: CLI then default.
  Parser default: false
  Constant: true
Example: make check-help
Example: make check-help ARGS='--base 5571a611b6963e2c67962d59d154f91333a0fccd'
Example: make check-help ARGS=--final
endef

# Contract: Store literal help for check-lint. Read only through the Make value function.
override define HELP_PAGE_check-lint
Target: check-lint
Purpose: Check Python style and static lint rules.
Invocation: make check-lint
Unix: venv/bin/python3 -W error -m ruff check then PYTHON -W error -m flake8
Windows: venv/Scripts/python.exe -W error -m ruff check then PYTHON -W error -m flake8
Prerequisites: Use GNU Make at the repository root. A missing VENV path triggers PYTHON_CMD -m venv followed by PYTHON -m pip install --no-user --upgrade pip, which may use the network. Existing paths skip both steps, even if incomplete. No project or developer packages are installed automatically.
Presets: CHECK_PYTHON runs PYTHON -W error -c to launch each module with -W error and the tracked paths. pyproject.toml selects Ruff E4, E7, E9, F and W. .flake8 sets 120 columns and extends ignores with E203.
Make variables: VENV defaults to venv. PYTHON_CMD creates it using python3 on Unix or python on Windows. PYTHON defaults to VENV/bin/python3 or VENV/Scripts/python.exe respectively. No positional arguments, subcommands or ARGS forwarding.
Environment: OS selects platform defaults. PATH must resolve the bootstrap command and any required Git.
YAML: No YAML settings or configuration overrides through ARGS.
Precedence: Command-line assignments override Makefile defaults. Explicit executable paths override paths derived from VENV. Use a trusted environment and one executable path per variable.
Inputs: TRACKED_PYTHON uses git ls-files -z -- '*.py' and splits NUL-delimited UTF-8 names. Tools receive indexed paths as separate arguments and read working files, including unstaged edits. Add new files to the index for coverage. Untracked files are absent from the list. Install dev-dependencies first.
Outputs: Reports lint findings without requesting automatic fixes.
Side effects: No requested source rewrites. Python and tools may write caches.
Common errors: Make reports failures as nonzero. Check the selected environment and permissions. A Ruff failure normally stops the recipe before Flake8. Resolve diagnostics and rerun both.
Quoting: Quote assignments containing spaces. Pass Make variables outside ARGS.
Arguments
No script arguments are accepted.
Example: make check-lint
Example: make check-lint VENV="quality tools"
endef

# Contract: Store literal help for check-syntax. Read only through the Make value function.
override define HELP_PAGE_check-syntax
Target: check-syntax
Purpose: Compile tracked Python sources without executing them.
Invocation: make check-syntax
Unix: venv/bin/python3 -W error -c with an inline compile loop.
Windows: venv/Scripts/python.exe -W error -c with an inline compile loop.
Prerequisites: Use GNU Make at the repository root. A missing VENV path triggers PYTHON_CMD -m venv followed by PYTHON -m pip install --no-user --upgrade pip, which may use the network. Existing paths skip both steps, even if incomplete. No project or developer packages are installed automatically.
Presets: Read each path as bytes and compile in exec mode under the selected Python. Warnings become errors.
Make variables: VENV defaults to venv. PYTHON_CMD creates it using python3 on Unix or python on Windows. PYTHON defaults to VENV/bin/python3 or VENV/Scripts/python.exe respectively. No positional arguments, subcommands or ARGS forwarding.
Environment: OS selects platform defaults. PATH must resolve the bootstrap command and any required Git.
YAML: No YAML settings or configuration overrides through ARGS.
Precedence: Command-line assignments override Makefile defaults. Explicit executable paths override paths derived from VENV. Use a trusted environment and one executable path per variable.
Inputs: TRACKED_PYTHON uses git ls-files -z -- '*.py' and splits NUL-delimited UTF-8 names. Tools receive indexed paths as separate arguments and read working files, including unstaged edits. Add new files to the index for coverage. Untracked files are absent from the list.
Outputs: Print the compiled file count on success. The loop writes no compiled files.
Side effects: No requested source rewrites. Python and tools may write caches.
Common errors: Make reports failures as nonzero. Check the selected environment and permissions. Check missing paths, syntax and warnings. An empty list fails the assertion unless assertions are disabled.
Quoting: Quote assignments containing spaces. Pass Make variables outside ARGS.
Arguments
No script arguments are accepted.
Example: make check-syntax
Example: make check-syntax VENV="quality tools"
endef

# Contract: Store literal help for check-types. Read only through the Make value function.
override define HELP_PAGE_check-types
Target: check-types
Purpose: Run mypy with explicit package bases.
Invocation: make check-types
Unix: venv/bin/python3 -W error -m mypy --explicit-package-bases
Windows: venv/Scripts/python.exe -W error -m mypy --explicit-package-bases
Prerequisites: Use GNU Make at the repository root. A missing VENV path triggers PYTHON_CMD -m venv followed by PYTHON -m pip install --no-user --upgrade pip, which may use the network. Existing paths skip both steps, even if incomplete. No project or developer packages are installed automatically.
Presets: CHECK_PYTHON runs PYTHON -W error -c to launch each module with -W error and the tracked paths. pyproject.toml targets Python 3.12, checks untyped function bodies and exempts selected missing imports.
Make variables: VENV defaults to venv. PYTHON_CMD creates it using python3 on Unix or python on Windows. PYTHON defaults to VENV/bin/python3 or VENV/Scripts/python.exe respectively. No positional arguments, subcommands or ARGS forwarding.
Environment: OS selects platform defaults. PATH must resolve the bootstrap command and any required Git.
YAML: No YAML settings or configuration overrides through ARGS.
Precedence: Command-line assignments override Makefile defaults. Explicit executable paths override paths derived from VENV. Use a trusted environment and one executable path per variable.
Inputs: TRACKED_PYTHON uses git ls-files -z -- '*.py' and splits NUL-delimited UTF-8 names. Tools receive indexed paths as separate arguments and read working files, including unstaged edits. Add new files to the index for coverage. Untracked files are absent from the list. Install project packages and development stubs. mypy can also follow imports.
Outputs: Reports type and import diagnostics.
Side effects: No requested source rewrites. Python and tools may write caches.
Common errors: Make reports failures as nonzero. Check the selected environment and permissions. Check package roots, MYPYPATH, installed stubs and duplicate module names.
Quoting: Quote assignments containing spaces. Pass Make variables outside ARGS.
Arguments
No script arguments are accepted.
Example: make check-types
Example: make check-types VENV="quality tools"
endef

# Contract: Store literal help for clean. Read only through the Make value function.
override define HELP_PAGE_clean
Target: clean
Purpose: Warning! Delete the selected environment and Python caches without confirmation or rollback.
Invocation: make clean
Unix: Run rm -rf -- on the quoted VENV path, then find . -type f -name '*.pyc' -delete and find . -type d -name '__pycache__' -delete. The last step can remove only empty directories.
Windows: The same commands run first. On all systems each failure tries its fallback via || in the same shell. In order these are rmdir /S /Q on the quoted VENV path, del /S /Q *.pyc and rmdir /S /Q __pycache__. These require compatible command processing. Native Windows find searches text. The final fallback recursively removes only the top-level __pycache__ tree, including other contents.
Prerequisites: GNU Make at the repository root. No prerequisites or Python setup. The target is .PHONY even if a file named clean exists. Check that no experiment or service depends on the affected paths.
Presets: Fixed deletion sequence. No positional inputs, subcommands, exclusion list or script parser.
Make variables: VENV is a single path, default venv. A relative path starts at the working directory. Changing VENV does not restrict either cache scan. ARGS is not forwarded.
Environment: OS does not select a cleanup branch. The recipe shell and PATH determine which tools run. The primary commands need rm and find with -delete support.
YAML: No YAML settings. No configuration file selects or protects paths.
Precedence: Command-line VENV overrides the Makefile default, which normally replaces inherited VENV.
Inputs: Verify the working directory and resolved VENV first. There is no virtual environment or checkout boundary check. Absolute paths and parent references can delete files outside the checkout.
Outputs: No report. Inspect remaining files after any failure. A successful fallback can mask an earlier error.
Side effects: Deletes the VENV path and its contents, even unrelated files. Recursive cache searches start at . and include ignored, untracked and tracked files. Back up anything valuable before execution. The examples below inspect help only and do not validate the selected path.
Logs: Foreground console only. No task log or detached execution. DETACH has no effect.
Common errors: Check permissions, locked files and nonempty caches. Fallbacks redirect stderr with 2>nul, which can create or truncate a file named nul on POSIX. POSIX rmdir treats /S and /Q as paths. A failed fallback normally stops Make after any earlier deletions.
Quoting: Quote trusted assignments with spaces outside ARGS. Avoid shell metacharacters and Make expressions.
Arguments
No script arguments are accepted.
Example: make clean help
Example: make clean VENV="local tools" ARGS="--help"
endef

# Contract: Store literal help for comments_standardizer. Read only through the Make value function.
override define HELP_PAGE_comments_standardizer
Target: comments_standardizer
Purpose: Rewrite Python comments in place. Recursively walk ROOT_DIR, the repository root, including untracked .py files. IGNORE_DIRS excludes .assets, .git, .github, .idea, __pycache__, Datasets, env, Logs and venv. Normalize capitalization and inline spacing using comment tokens. Modified files are overwritten as UTF-8 without a backup. Check directives, encoding and the entire diff before keeping changes. A failure can leave a partial rewrite.
Invocation: make comments_standardizer
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/comments_standardizer.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/comments_standardizer.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/comments_standardizer.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker has no YAML settings. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Back up writable Python sources, including untracked work. A custom VENV inside the scan tree may be rewritten if its name is outside IGNORE_DIRS.
Outputs: Review changes in place, including files outside Git. Check diffs before staging anything.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ../Logs/comments_standardizer.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/comments_standardizer.log. The default script log is outside the repository. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make comments_standardizer help
Example: make comments_standardizer DETACH=
endef

# Contract: Store literal help for configuration_sections_standardizer. Read only through the Make value function.
override define HELP_PAGE_configuration_sections_standardizer
Target: configuration_sections_standardizer
Purpose: Sort repository config.yaml recursively and group sections using Python filenames from the root and Scripts. Write the resulting YAML first to config.yaml and then to config.yaml.example. Private values can enter the tracked example without redaction. Use sanitized input only and back up both files. Missing or empty input can replace the example with an empty configuration plus headers. Comments and formatting can change. Check both outputs even on a successful exit.
Invocation: make configuration_sections_standardizer
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/configuration_sections_standardizer.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/configuration_sections_standardizer.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/configuration_sections_standardizer.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker rewrites repository config.yaml as data. Its contents do not select the operation. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Provide sanitized repository config.yaml. Check both destination paths and permissions first.
Outputs: Inspect config.yaml and config.yaml.example for lost settings or exposed secrets before staging. The writes are sequential and can leave the files inconsistent.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ./Logs/configuration_sections_standardizer.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/configuration_sections_standardizer.log. The defaults collide. Startup may erase prior output and mirrored lines can appear twice. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make configuration_sections_standardizer help
Example: make configuration_sections_standardizer DETACH=
endef

# Contract: Store literal help for dataset-descriptor. Read only through the Make value function.
override define HELP_PAGE_dataset-descriptor
Target: dataset-descriptor
Purpose: Alias for dataset_descriptor. Delegate to dataset_descriptor without additional flags. Summarize CSV datasets and assess class separability with t-SNE.
Invocation: make dataset-descriptor
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./dataset_descriptor.py. Detached runs use -m utils.detached launch with a log path and ./dataset_descriptor.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./dataset_descriptor.py in the foreground only.
Prerequisites: The dataset-descriptor goal requires dataset_descriptor and has no recipe of its own. Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected options, positional inputs or subcommands. Use full option spellings. The worker discards unknown arguments, so a typo can leave a default in effect. The supervisor rejects --version, -V, --dry-run and --dry_run. Make setup can still run first.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. Provider selection checks telegram.enabled. In the selected file, telegram.enabled and telegram.verify_env are booleans defaulting to true. Service setup failure can suppress delivery. execution.cross_dataset_validate (boolean, true) requests a comparison for multiple dataset names. execution.play_sound (boolean, true) allows a completion sound outside Windows. paths.logs_dir sets the application log directory (path, default ./Logs).
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: Map dataset names to lists of CSV files or directories in dataset_descriptor.datasets. An empty mapping falls back to top-level datasets. Both default to empty. Generated outputs are excluded. The ignore_dirs lists under execution, dataset_descriptor and paths add directory exclusions. paths.ignore_files and dataset_descriptor.ignore_files list names or trailing paths. execution.ignore_files adds filename substrings except reserved output suffixes. These case-insensitive filters also apply to explicit CSV inputs. User lists default to empty. Check dataset_descriptor.dataset_labels for per-dataset class columns.
Outputs: Reports use paths.dataset_description_subdir (Dataset_Description) and dataset_descriptor.csv_output_suffix (_description, with .csv appended when missing). Look for TSNE_sampling_summary.csv under the working directory's report folder. Projection plots and sampling metadata use paths.data_separability_subdir (Data_Separability).
Side effects: Creates the log directory, clears the terminal and may provision Linux services, send Telegram messages, restart after OOM and reuse verified projections. File and pooled t-SNE can consume substantial memory and CPU. Detached launch success does not establish report completion.
Logs: The application opens paths.logs_dir/dataset_descriptor.log, clearing it on the initial attempt. Unix detached output also opens LOG_DIR/LOG_FILE for append (defaults ./Logs and dataset_descriptor.log). Use a distinct LOG_FILE name to separate these streams. These variables do not relocate the application log.
Common errors: Check missing inputs, class columns, write permissions and memory limits. Inspect the sampling summary and logs for skipped inputs or failed comparisons even on success.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --low-memory, --no-low-memory
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone. Prefer full option names across startup parsers.
  YAML: None
  Precedence: Help exits before analysis.
--process-name PROCESS_NAME  Set a preliminary process title
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Requires setproctitle. Applied before reading configuration and removed from overrides.
  YAML: process_name, runtime.process_name, execution.process_name or dataset_descriptor.process_name
  Precedence: After loading, the first configured title in that order or a generated title replaces the CLI title.
  Parser default: null
  Converter: builtins.str
--low-memory  Enable low-memory mode for readers that accept it
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Repeatable. Opposing switches conflict. The chunked projection reader sets low_memory to false.
  YAML: dataset_descriptor.low_memory
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-low-memory  Disable low-memory mode for readers that accept it
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Repeatable. Opposing switches conflict. The chunked projection reader sets low_memory to false.
  YAML: dataset_descriptor.low_memory
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--include_preprocessing_metrics  Set the preference for preprocessing metrics to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.include_preprocessing_metrics
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-include_preprocessing_metrics  Set the preference for preprocessing metrics to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.include_preprocessing_metrics
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--include_data_augmentation_info  Set the preference for augmentation information to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.include_data_augmentation_info
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-include_data_augmentation_info  Set the preference for augmentation information to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.include_data_augmentation_info
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--generate_table_image  Set the preference for table images to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.generate_table_image
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-generate_table_image  Set the preference for table images to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.generate_table_image
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--table_image_format TABLE_IMAGE_FORMAT  Choose the report image extension
  Optional / store value / values per occurrence 1
  Values: Extension string without a leading dot
  Default: png
  Usage: Last value wins. Use png. The renderer produces PNG bytes even if the suffix changes. Tables over 100 rows skip this export.
  YAML: dataset_descriptor.table_image_format
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--csv_output_suffix CSV_OUTPUT_SUFFIX  Name descriptor CSV reports
  Optional / store value / values per occurrence 1
  Values: Filename suffix string
  Default: _description
  Usage: Last value wins. Use a plain filename component. The report resolver appends .csv if absent.
  YAML: dataset_descriptor.csv_output_suffix
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--class_column_name CLASS_COLUMN_NAME  Request the class column
  Optional / store value / values per occurrence 1
  Values: Column name string
  Default: Label
  Usage: Last value wins. Quote spaces. The descriptor strips surrounding whitespace.
  YAML: dataset_descriptor.class_column_name and dataset_descriptor.dataset_labels
  Precedence: A dataset-specific label overrides even the CLI name, then CLI, YAML name and default.
  Parser default: null
--dropna_before_analysis  Set the preference for dropping missing rows to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.dropna_before_analysis
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-dropna_before_analysis  Set the preference for dropping missing rows to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.dropna_before_analysis
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--compute_class_distribution  Set the preference for class distribution to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.compute_class_distribution
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-compute_class_distribution  Set the preference for class distribution to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.compute_class_distribution
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--compute_feature_statistics  Set the preference for feature statistics to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.compute_feature_statistics
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-compute_feature_statistics  Set the preference for feature statistics to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.compute_feature_statistics
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--round_decimals ROUND_DECIMALS  Set the decimal precision preference
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 4
  Usage: Last value wins. Validated and stored. The current report code does not use this value to round statistics.
  YAML: dataset_descriptor.round_decimals
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--batch_threshold_gb BATCH_THRESHOLD_GB  Limit the target size of CSV batches
  Optional / store value / values per occurrence 1
  Values: Positive number in GiB, or YAML null
  Default: null (automatic chunk sizing)
  Usage: Last value wins. Can lower the streaming chunk target. Does not guarantee a process memory limit.
  YAML: dataset_descriptor.batch_threshold_gb
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--config CONFIG  Choose descriptor settings and dataset paths
  Optional / store value / values per occurrence 1
  Values: YAML mapping file path
  Default: config.yaml in the working directory
  Usage: Last value wins. Quote spaces. An existing non-YAML extension bypasses primary-process supervision.
  YAML: dataset_descriptor.datasets then top-level datasets, both default to no inputs
  Precedence: CLI selects the file. The worker treats missing or unreadable files as empty overrides.
  Parser default: "config.yaml"
--descriptor-memory-mb DESCRIPTOR_MEMORY_MB  Descriptor workspace budget in MiB (default 24576)
  Optional / store value / values per occurrence 1
  Values: Integer >= 256 MiB
  Default: 24576 MiB
  Usage: Last value wins. Soft workspace budget. Streaming also checks available memory. This is not a process limit.
  YAML: dataset_descriptor.descriptor_memory_mb
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--tsne-drop-empty-columns  When no rows survive, retry projections without entirely missing non-target columns
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last value wins. Projection-only retry. Report statistics retain the original columns.
  YAML: dataset_descriptor.tsne_drop_empty_columns
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--retry-skipped  Recheck skipped t-SNE samples
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last value wins. Bypasses the normal completed-report shortcut. Does not relax sample acceptance.
  YAML: dataset_descriptor.retry_skipped
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--dataset-tsne  Pool files by dataset for t-SNE
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last value wins. Last of the paired switches wins. Adds a pooled projection to the per-file analysis.
  YAML: dataset_descriptor.dataset_tsne
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-dataset-tsne  Disable the additional pooled projection
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Pooling enabled
  Usage: Last of the paired switches wins. Per-file projections remain eligible.
  YAML: dataset_descriptor.dataset_tsne
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--tsne-variability-percent TSNE_VARIABILITY_PERCENT  Minimum per-class variance agreement in percent (0, 100], default 95
  Optional / store value / values per occurrence 1
  Values: Number greater than 0 and at most 100
  Default: 95 percent
  Usage: Last value wins. At 95 the relative variance tolerance is 5 percent. All classes must pass or the projection is skipped.
  YAML: dataset_descriptor.tsne_variability_percent
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--tsne-max-samples TSNE_MAX_SAMPLES  Maximum rows per embedding (default 2000000)
  Optional / store value / values per occurrence 1
  Values: Integer >= 32 rows
  Default: 2000000 rows
  Usage: Last value wins. Upper bound on the selected sample. Class quotas, population and workspace can limit the sample. The first search tier is capped at 150000 rows. Larger tiers follow failed searches.
  YAML: dataset_descriptor.tsne_max_samples
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--tsne-max-iter TSNE_MAX_ITER  Maximum iterations per embedding (minimum 251)
  Optional / store value / values per occurrence 1
  Values: Integer >= 251
  Default: 1000
  Usage: Last value wins. Upper bound per embedding. Does not control sample selection.
  YAML: dataset_descriptor.tsne_max_iter
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--tsne-jobs TSNE_JOBS  Worker count for t-SNE (default 1)
  Optional / store value / values per occurrence 1
  Values: Integer >= 1
  Default: 1
  Usage: Last value wins. Sets n_jobs and limits OpenMP during fitting. BLAS is limited to one thread.
  YAML: dataset_descriptor.tsne_jobs
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--tsne-heartbeat-seconds TSNE_HEARTBEAT_SECONDS  Stage heartbeat interval (default 60 seconds)
  Optional / store value / values per occurrence 1
  Values: Integer >= 1 second
  Default: 60 seconds
  Usage: Last value wins. Controls stage progress messages during long calls.
  YAML: dataset_descriptor.tsne_heartbeat_seconds
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: dataset_descriptor.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: dataset_descriptor.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: dataset_descriptor.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: dataset_descriptor.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: dataset_descriptor.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: dataset_descriptor.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: dataset_descriptor.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make dataset-descriptor
Example: make dataset-descriptor ARGS='--config "profiles/sample set.yaml" --no-dataset-tsne'
Example: make dataset-descriptor DETACH=1 LOG_FILE=descriptor-launch.log ARGS=--tsne-jobs=1
endef

# Contract: Store literal help for dataset_converter. Read only through the Make value function.
override define HELP_PAGE_dataset_converter
Target: dataset_converter
Purpose: Convert local datasets between supported formats without training models.
Invocation: make dataset_converter
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./dataset_converter.py. Detached runs use -m utils.detached launch with a log path and ./dataset_converter.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./dataset_converter.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected options, positional arguments or subcommands. Use full option spellings.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. Provider selection checks telegram.enabled. In the selected file, telegram.enabled and telegram.verify_env are booleans defaulting to true. Service setup failure can suppress delivery. Recursive discovery uses case-insensitive substring lists under dataset_converter. ignore_dirs defaults to Classifiers, Classifiers_Hyperparameters, Converted, Data_Separability, Dataset_Description, Feature_Analysis and Results. ignore_files defaults to results and summary. If recursion finds nothing, the top-level retry ignores both lists but still filters formats.
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: Use --input for a file or directory or configure dataset_converter.datasets. Discovery skips .ddos-oom-work directories. Allow enough memory and free disk for multiple formats.
Outputs: Writes converted files and may publish .conversion_meta.json sidecars. A separate destination can also receive a cleaned copy in the source format. In-place cleaning uses scratch space beside the input. Use a separate destination for new results.
Side effects: Creates the log directory, clears the terminal and may provision Linux services, send Telegram messages, restart after OOM and play a local completion sound. Supervised runs check completion against input bytes, settings, code identity and destination. Unsupervised runs can skip existing outputs by path alone. Detached launch success does not guarantee conversion.
Logs: The application opens ./Logs/dataset_converter.log, clearing it on the initial attempt. Unix detached output also opens LOG_DIR/LOG_FILE for append (defaults ./Logs and dataset_converter.log). Use a distinct LOG_FILE name to separate these streams. These variables do not relocate the application log.
Common errors: Check input paths, format filters, permissions and disk space. Missing inputs can end the run without output. Inspect application and detached logs even when Make reports success.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone. The parser permits unambiguous long option prefixes. Use full spellings across startup parsers.
  YAML: None
  Precedence: Help exits during parsing.
--config CONFIG  Path to YAML configuration
  Optional / store value / values per occurrence 1
  Values: YAML mapping file path
  Default: config.yaml in the working directory
  Usage: Last value wins. Quote spaces. Use .yaml or .yml for supervision. An existing file with another extension bypasses primary-process supervision.
  YAML: Selects the configuration file
  Precedence: CLI selects the file before full parsing. Absent converter settings retain built-in values.
  Parser default: null
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: dataset_converter.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides dataset_converter, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: dataset_converter.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides dataset_converter, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: dataset_converter.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides dataset_converter, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: dataset_converter.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides dataset_converter, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: dataset_converter.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides dataset_converter, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: dataset_converter.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides dataset_converter, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: dataset_converter.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides dataset_converter, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Quote spaces. Surrounding whitespace is stripped. Requires setproctitle.
  YAML: dataset_converter.process_name can set the preliminary title
  Precedence: After parsing, CLI then generated title replaces the preliminary title.
  Parser default: null
  Converter: builtins.str
-i INPUT, --input INPUT  Input file or directory instead of configured dataset paths
  Optional / store value / values per occurrence 1
  Values: Existing file or directory path
  Default: Configured dataset paths, none built in
  Usage: Last value wins. Quote spaces. Missing paths are skipped. No valid input ends conversion early.
  YAML: dataset_converter.datasets maps names to paths, lists or mappings with path/input and paths/inputs
  Precedence: A nonempty CLI input replaces the configured paths. input_directory is not a fallback here.
  Parser default: null
  Converter: builtins.str
-o OUTPUT, --output OUTPUT  Output directory or in-place to write beside each source
  Optional / store value / values per occurrence 1
  Values: Directory path or in-place
  Default: ./Converted
  Usage: Last value wins. Quote spaces. Use in-place to write beside each source. Relative destinations start under the input directory or the input file's parent. Absolute paths select the base directly. Subdirectories are preserved.
  YAML: dataset_converter.output_directory
  Precedence: Nonempty CLI path then YAML then default. An empty configured directory falls back to ./Output.
  Parser default: null
  Converter: builtins.str
-f FORMATS, --formats FORMATS  Fallback output formats when no supported configured formats apply
  Optional / store value / values per occurrence 1
  Values: Comma-separated string of arff, csv, parquet, txt
  Default: arff, csv, parquet, txt
  Usage: Last value wins. CLI strips spaces and leading dots and ignores case. Prefer --output-file-formats to override configuration.
  YAML: dataset_converter.output_file_formats (list)
  Precedence: A nonempty --output-file-formats takes priority. Valid configured formats, including built-ins, override --formats. The latter is a fallback when the configured list has no supported entries.
  Parser default: null
  Converter: builtins.str
--input-file-formats INPUT_FILE_FORMATS  Comma-separated input formats for discovery, including pcap and stats
  Optional / store value / values per occurrence 1
  Values: Comma-separated string of arff, csv, parquet, txt, pcap, stats
  Default: arff, csv, parquet, pcap, stats, txt
  Usage: Last value wins. CLI strips spaces and leading dots and ignores case. Unsupported entries are filtered. With no supported entries discovery falls back to arff, csv, parquet, txt.
  YAML: dataset_converter.input_file_formats (list)
  Precedence: Nonempty parsed CLI list then YAML then defaults.
  Parser default: null
  Converter: builtins.str
--output-file-formats OUTPUT_FILE_FORMATS  Override configured output formats with a comma-separated list
  Optional / store value / values per occurrence 1
  Values: Comma-separated string of arff, csv, parquet, txt
  Default: arff, csv, parquet, txt
  Usage: Last value wins. CLI strips spaces and leading dots and ignores case. Excludes the source format. Use supported names only. The parser does not validate this list.
  YAML: dataset_converter.output_file_formats (list)
  Precedence: Nonempty parsed CLI list replaces YAML and takes priority over --formats, then configured defaults.
  Parser default: null
  Converter: builtins.str
-v, --verbose  Enable verbose output
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Enables verbose messages after resolving paths.
  YAML: dataset_converter.verbose
  Precedence: CLI enables verbosity. Otherwise YAML then default.
  Parser default: false
  Constant: true
--low-memory  Enable low memory mode
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Low memory enabled
  Usage: Repeatable. Passing both switches fails during resolution. Non-boolean YAML falls back to false.
  YAML: dataset_converter.low_memory
  Precedence: CLI then YAML then initialized default.
  Parser default: false
  Constant: true
--no-low-memory  Disable low memory mode
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Low memory enabled
  Usage: Repeatable. Passing both switches fails during resolution. Non-boolean YAML falls back to false.
  YAML: dataset_converter.low_memory
  Precedence: CLI then YAML then initialized default.
  Parser default: false
  Constant: true
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make dataset_converter
Example: make dataset_converter ARGS='--input "data/sample set.csv" --output Converted --output-file-formats txt'
Example: make dataset_converter DETACH=1 LOG_FILE=conversion-launch.log ARGS=--config=profiles/local.yaml
endef

# Contract: Store literal help for dataset_descriptor. Read only through the Make value function.
override define HELP_PAGE_dataset_descriptor
Target: dataset_descriptor
Purpose: Summarize CSV datasets and assess class separability with t-SNE.
Invocation: make dataset_descriptor
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./dataset_descriptor.py. Detached runs use -m utils.detached launch with a log path and ./dataset_descriptor.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./dataset_descriptor.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected options, positional inputs or subcommands. Use full option spellings. The worker discards unknown arguments, so a typo can leave a default in effect. The supervisor rejects --version, -V, --dry-run and --dry_run. Make setup can still run first.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. Provider selection checks telegram.enabled. In the selected file, telegram.enabled and telegram.verify_env are booleans defaulting to true. Service setup failure can suppress delivery. execution.cross_dataset_validate (boolean, true) requests a comparison for multiple dataset names. execution.play_sound (boolean, true) allows a completion sound outside Windows. paths.logs_dir sets the application log directory (path, default ./Logs).
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: Map dataset names to lists of CSV files or directories in dataset_descriptor.datasets. An empty mapping falls back to top-level datasets. Both default to empty. Generated outputs are excluded. The ignore_dirs lists under execution, dataset_descriptor and paths add directory exclusions. paths.ignore_files and dataset_descriptor.ignore_files list names or trailing paths. execution.ignore_files adds filename substrings except reserved output suffixes. These case-insensitive filters also apply to explicit CSV inputs. User lists default to empty. Check dataset_descriptor.dataset_labels for per-dataset class columns.
Outputs: Reports use paths.dataset_description_subdir (Dataset_Description) and dataset_descriptor.csv_output_suffix (_description, with .csv appended when missing). Look for TSNE_sampling_summary.csv under the working directory's report folder. Projection plots and sampling metadata use paths.data_separability_subdir (Data_Separability).
Side effects: Creates the log directory, clears the terminal and may provision Linux services, send Telegram messages, restart after OOM and reuse verified projections. File and pooled t-SNE can consume substantial memory and CPU. Detached launch success does not establish report completion.
Logs: The application opens paths.logs_dir/dataset_descriptor.log, clearing it on the initial attempt. Unix detached output also opens LOG_DIR/LOG_FILE for append (defaults ./Logs and dataset_descriptor.log). Use a distinct LOG_FILE name to separate these streams. These variables do not relocate the application log.
Common errors: Check missing inputs, class columns, write permissions and memory limits. Inspect the sampling summary and logs for skipped inputs or failed comparisons even on success.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --low-memory, --no-low-memory
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone. Prefer full option names across startup parsers.
  YAML: None
  Precedence: Help exits before analysis.
--process-name PROCESS_NAME  Set a preliminary process title
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Requires setproctitle. Applied before reading configuration and removed from overrides.
  YAML: process_name, runtime.process_name, execution.process_name or dataset_descriptor.process_name
  Precedence: After loading, the first configured title in that order or a generated title replaces the CLI title.
  Parser default: null
  Converter: builtins.str
--low-memory  Enable low-memory mode for readers that accept it
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Repeatable. Opposing switches conflict. The chunked projection reader sets low_memory to false.
  YAML: dataset_descriptor.low_memory
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-low-memory  Disable low-memory mode for readers that accept it
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Repeatable. Opposing switches conflict. The chunked projection reader sets low_memory to false.
  YAML: dataset_descriptor.low_memory
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--include_preprocessing_metrics  Set the preference for preprocessing metrics to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.include_preprocessing_metrics
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-include_preprocessing_metrics  Set the preference for preprocessing metrics to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.include_preprocessing_metrics
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--include_data_augmentation_info  Set the preference for augmentation information to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.include_data_augmentation_info
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-include_data_augmentation_info  Set the preference for augmentation information to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.include_data_augmentation_info
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--generate_table_image  Set the preference for table images to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.generate_table_image
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-generate_table_image  Set the preference for table images to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.generate_table_image
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--table_image_format TABLE_IMAGE_FORMAT  Choose the report image extension
  Optional / store value / values per occurrence 1
  Values: Extension string without a leading dot
  Default: png
  Usage: Last value wins. Use png. The renderer produces PNG bytes even if the suffix changes. Tables over 100 rows skip this export.
  YAML: dataset_descriptor.table_image_format
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--csv_output_suffix CSV_OUTPUT_SUFFIX  Name descriptor CSV reports
  Optional / store value / values per occurrence 1
  Values: Filename suffix string
  Default: _description
  Usage: Last value wins. Use a plain filename component. The report resolver appends .csv if absent.
  YAML: dataset_descriptor.csv_output_suffix
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--class_column_name CLASS_COLUMN_NAME  Request the class column
  Optional / store value / values per occurrence 1
  Values: Column name string
  Default: Label
  Usage: Last value wins. Quote spaces. The descriptor strips surrounding whitespace.
  YAML: dataset_descriptor.class_column_name and dataset_descriptor.dataset_labels
  Precedence: A dataset-specific label overrides even the CLI name, then CLI, YAML name and default.
  Parser default: null
--dropna_before_analysis  Set the preference for dropping missing rows to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.dropna_before_analysis
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-dropna_before_analysis  Set the preference for dropping missing rows to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.dropna_before_analysis
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--compute_class_distribution  Set the preference for class distribution to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.compute_class_distribution
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-compute_class_distribution  Set the preference for class distribution to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.compute_class_distribution
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--compute_feature_statistics  Set the preference for feature statistics to true
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.compute_feature_statistics
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-compute_feature_statistics  Set the preference for feature statistics to false
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Validated and stored. The current report path does not branch on this setting.
  YAML: dataset_descriptor.compute_feature_statistics
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--round_decimals ROUND_DECIMALS  Set the decimal precision preference
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 4
  Usage: Last value wins. Validated and stored. The current report code does not use this value to round statistics.
  YAML: dataset_descriptor.round_decimals
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--batch_threshold_gb BATCH_THRESHOLD_GB  Limit the target size of CSV batches
  Optional / store value / values per occurrence 1
  Values: Positive number in GiB, or YAML null
  Default: null (automatic chunk sizing)
  Usage: Last value wins. Can lower the streaming chunk target. Does not guarantee a process memory limit.
  YAML: dataset_descriptor.batch_threshold_gb
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--config CONFIG  Choose descriptor settings and dataset paths
  Optional / store value / values per occurrence 1
  Values: YAML mapping file path
  Default: config.yaml in the working directory
  Usage: Last value wins. Quote spaces. An existing non-YAML extension bypasses primary-process supervision.
  YAML: dataset_descriptor.datasets then top-level datasets, both default to no inputs
  Precedence: CLI selects the file. The worker treats missing or unreadable files as empty overrides.
  Parser default: "config.yaml"
--descriptor-memory-mb DESCRIPTOR_MEMORY_MB  Descriptor workspace budget in MiB (default 24576)
  Optional / store value / values per occurrence 1
  Values: Integer >= 256 MiB
  Default: 24576 MiB
  Usage: Last value wins. Soft workspace budget. Streaming also checks available memory. This is not a process limit.
  YAML: dataset_descriptor.descriptor_memory_mb
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--tsne-drop-empty-columns  When no rows survive, retry projections without entirely missing non-target columns
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last value wins. Projection-only retry. Report statistics retain the original columns.
  YAML: dataset_descriptor.tsne_drop_empty_columns
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--retry-skipped  Recheck skipped t-SNE samples
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last value wins. Bypasses the normal completed-report shortcut. Does not relax sample acceptance.
  YAML: dataset_descriptor.retry_skipped
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--dataset-tsne  Pool files by dataset for t-SNE
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last value wins. Last of the paired switches wins. Adds a pooled projection to the per-file analysis.
  YAML: dataset_descriptor.dataset_tsne
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-dataset-tsne  Disable the additional pooled projection
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Pooling enabled
  Usage: Last of the paired switches wins. Per-file projections remain eligible.
  YAML: dataset_descriptor.dataset_tsne
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: false
--tsne-variability-percent TSNE_VARIABILITY_PERCENT  Minimum per-class variance agreement in percent (0, 100], default 95
  Optional / store value / values per occurrence 1
  Values: Number greater than 0 and at most 100
  Default: 95 percent
  Usage: Last value wins. At 95 the relative variance tolerance is 5 percent. All classes must pass or the projection is skipped.
  YAML: dataset_descriptor.tsne_variability_percent
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--tsne-max-samples TSNE_MAX_SAMPLES  Maximum rows per embedding (default 2000000)
  Optional / store value / values per occurrence 1
  Values: Integer >= 32 rows
  Default: 2000000 rows
  Usage: Last value wins. Upper bound on the selected sample. Class quotas, population and workspace can limit the sample. The first search tier is capped at 150000 rows. Larger tiers follow failed searches.
  YAML: dataset_descriptor.tsne_max_samples
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--tsne-max-iter TSNE_MAX_ITER  Maximum iterations per embedding (minimum 251)
  Optional / store value / values per occurrence 1
  Values: Integer >= 251
  Default: 1000
  Usage: Last value wins. Upper bound per embedding. Does not control sample selection.
  YAML: dataset_descriptor.tsne_max_iter
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--tsne-jobs TSNE_JOBS  Worker count for t-SNE (default 1)
  Optional / store value / values per occurrence 1
  Values: Integer >= 1
  Default: 1
  Usage: Last value wins. Sets n_jobs and limits OpenMP during fitting. BLAS is limited to one thread.
  YAML: dataset_descriptor.tsne_jobs
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--tsne-heartbeat-seconds TSNE_HEARTBEAT_SECONDS  Stage heartbeat interval (default 60 seconds)
  Optional / store value / values per occurrence 1
  Values: Integer >= 1 second
  Default: 60 seconds
  Usage: Last value wins. Controls stage progress messages during long calls.
  YAML: dataset_descriptor.tsne_heartbeat_seconds
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: dataset_descriptor.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: dataset_descriptor.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: dataset_descriptor.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: dataset_descriptor.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: dataset_descriptor.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: dataset_descriptor.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: dataset_descriptor.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides dataset_descriptor, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make dataset_descriptor
Example: make dataset_descriptor ARGS='--config "profiles/sample set.yaml" --no-dataset-tsne'
Example: make dataset_descriptor DETACH=1 LOG_FILE=descriptor-launch.log ARGS=--tsne-jobs=1
endef

# Contract: Store literal help for dependencies. Read only through the Make value function.
override define HELP_PAGE_dependencies
Target: dependencies
Purpose: Install experiment dependencies, verify image support and prepare configured services.
Invocation: make dependencies
Unix: venv/bin/python3 -m pip install --no-user -r requirements.txt then PYTHON -m utils.table_images then recursive Make runs venv/bin/python3 -m utils.service_setup. Only Linux provisions services. Other systems report SKIP.
Windows: venv/Scripts/python.exe -m pip install --no-user -r requirements.txt then PYTHON -m utils.table_images then recursive Make runs venv/Scripts/python.exe -m utils.service_setup. Reports SKIP after imports.
Prerequisites: Run experiment-dependencies before recursive make services-setup. Run GNU Make from the repository root. If the VENV path is missing, Make runs PYTHON_CMD -m venv with that directory, then PYTHON -m pip install --no-user --upgrade pip. An existing path skips both steps even if incomplete. The package install runs on each invocation.
Presets: After pip succeeds, run preflight with no options. The internal --render, --timeout-ms and --backend controls in utils.table_images.build_cli_parser are unavailable through Make. Inspect them with python -B -m utils.table_images --help. Default setup only. No prepare-experiment, run-experiment or run-telegram command. Neither --role nor --env-file is forwarded. See utils.service_cli.build_cli_parser via python -B -m utils.service_setup --help.
Make variables: VENV selects the environment directory and defaults to venv. PYTHON selects the executable and defaults to VENV/bin/python3 on Unix or VENV/Scripts/python.exe on Windows. ARGS is not forwarded. PYTHON_CMD bootstraps with python3 on Unix or python on Windows by default.
Environment: OS selects the platform. Check PATH for Python and pip settings for indexes and proxies. Preflight subprocesses set PIP_USER=0, override PLAYWRIGHT_BROWSERS_PATH with sys.prefix/playwright-browsers and default PLAYWRIGHT_DOWNLOAD_CONNECTION_TIMEOUT to 30000 ms. Under absolute XDG_CONFIG_HOME (default ~/.config), ddos-telegram/authority.env selects relay, producer.env selects producer and local.env selects local delivery. Local excludes distributed roles. Without explicit providers, checkout .env can select local, routed, peer or first-start delivery. For boot or service state, use XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. Require an absolute path. A conflict with an existing host binding blocks setup. Provider settings do not redirect XDG_CONFIG_HOME.
YAML: Package installation and table checks use no YAML. Linux reads repository config.yaml only. Missing file means SKIP. telegram.enabled (boolean, default true) gates Telegram independently of boot installation. execution.boot_recovery.policy defaults to auto and follows execution.oom_recovery.enabled (default true). enabled requests boot even without OOM recovery. disabled conflicts with active OOM restart. boot_recovery.backend accepts auto (default), systemd or cron.
Precedence: Command-line Make assignments override ordinary Makefile defaults and inherited settings. Keep PYTHON inside the chosen environment. An explicit PYTHON overrides the path computed from VENV. Per-script boot_recovery and oom_recovery override execution keys. stacking.oom_recovery.enabled overrides stacking.auto_restart_on_oom (default true), which overrides the shared flag. Conflicting explicit boot backends block setup. Command-line overrides propagate to recursive Make.
Inputs: requirements.txt. Use a writable environment with pip, compatible Python and access to the required packages. Linux needs a YAML mapping and private owned providers (0600, no symlinks) for notifications.
Outputs: Installs or updates packages in the selected Python environment. Tests temporary PNGs. Native fallback can differ in CSS styling. Read JSON status. SKIP or Telegram NOT CONFIGURED can succeed. Blocked setup fails Make.
Side effects: Can create directories, download packages, update caches and replace installed versions. Can wait 1500 seconds for a setup lock, reinstall pinned Playwright, download Chromium, install Linux libraries as root or via sudo -n and start headless browsers. Can register hosts, write credentials and state, configure user systemd or boot cron, enable lingering and start Telegram services via systemd. Uses network as needed. Retains boot pauses.
Common errors: Check venv support, permissions, wheels, versions and network. Partial installs can remain. If managed Chromium fails, setup can try system browsers and then native rendering. Check filelock, Pillow, Beautiful Soup and Matplotlib. A failed native probe stops setup. Check provider ownership, conflicting routing, absolute state paths and user service availability. A service failure leaves installed packages in place.
Quoting: Quote paths containing spaces as one assignment, for example VENV="local tools". Keep flags out of paths.
Arguments
No script arguments are accepted.
Example: make dependencies
Example: make dependencies VENV="local tools"
endef

# Contract: Store literal help for dev-dependencies. Read only through the Make value function.
override define HELP_PAGE_dev-dependencies
Target: dev-dependencies
Purpose: Install development tools and type stubs without running checks, browser preflight or service setup.
Invocation: make dev-dependencies
Unix: venv/bin/python3 -m pip install --no-user -c requirements.txt -r requirements-dev.txt
Windows: venv/Scripts/python.exe -m pip install --no-user -c requirements.txt -r requirements-dev.txt
Prerequisites: Run GNU Make from the repository root. If the VENV path is missing, Make runs PYTHON_CMD -m venv with that directory, then PYTHON -m pip install --no-user --upgrade pip. An existing path skips both steps even if incomplete. The package install runs on each invocation.
Presets: Fixed pip arguments. No package selectors or additional flags.
Make variables: VENV selects the environment directory and defaults to venv. PYTHON selects the executable and defaults to VENV/bin/python3 on Unix or VENV/Scripts/python.exe on Windows. ARGS is not forwarded. PYTHON_CMD bootstraps with python3 on Unix or python on Windows by default.
Environment: OS selects the platform. Check PATH for Python and pip settings for indexes and proxies.
YAML: No YAML settings. Neither execution nor telegram controls package installation.
Precedence: Command-line Make assignments override ordinary Makefile defaults and inherited settings. Keep PYTHON inside the chosen environment. An explicit PYTHON overrides the path computed from VENV.
Inputs: requirements-dev.txt selects packages. requirements.txt constrains versions without requesting the full runtime install. Run experiment-dependencies first for a complete development environment. Use a writable environment with pip, compatible Python and access to the required packages.
Outputs: Installs or updates packages in the selected Python environment.
Side effects: Can create directories, download packages, update caches and replace installed versions.
Common errors: Check venv support, permissions, wheels, versions and network. Partial installs can remain.
Quoting: Quote paths containing spaces as one assignment, for example VENV="local tools". Keep flags out of paths.
Arguments
No script arguments are accepted.
Example: make dev-dependencies
Example: make dev-dependencies VENV="local tools"
endef

# Contract: Store literal help for download_datasets. Read only through the Make value function.
override define HELP_PAGE_download_datasets
Target: download_datasets
Purpose: Download and extract the three configured CSV archives for CICDDoS2019 and CICIDS2017.
Invocation: make download_datasets
Unix: Run chmod +x ./download_datasets.sh then ./download_datasets.sh from the repository root. Requires /bin/bash, chmod, basename, wget and unzip.
Windows: The same chmod and Bash commands follow cls. Native Command Prompt alone is unsupported. The Windows branch uses python and venv/Scripts/python.exe for setup.
Prerequisites: GNU Make runs dependencies first. experiment-dependencies creates a missing virtual environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. A recursive make then runs services-setup before any archive transfer.
Presets: All three archives in script order. No selectors, positional inputs, subcommands or dry run.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD selects the bootstrap executable (python3 on Unix). PYTHON selects the environment interpreter (venv/bin/python3 on Unix). LOG_DIR selects the directory Make creates (./Logs). ARGS is not forwarded. DETACH and LOG_FILE do not control this foreground recipe.
Environment: OS selects the platform. PATH must provide the tools. Wget can use proxy settings. Linux service setup uses XDG_CONFIG_HOME (default ~/.config).
YAML: No dataset YAML settings. Linux services-setup independently reads repository config.yaml if present and may provision Telegram services (telegram.enabled defaults to true) and boot recovery. Per-script boot_recovery and oom_recovery settings override execution defaults for service setup. The downloader itself has no restart supervisor.
Precedence: Command-line Make assignments override setup defaults. Only DATASET_KEYS and case mappings in download_datasets.sh select sources and destinations.
Inputs: The script fetches CSV-01-12.zip and CSV-03-11.zip for CICDDoS2019 and GeneratedLabelledFlows.zip for CICIDS2017 from cicresearch.ca over HTTP. No checksum verification. Verify source trust before use.
Outputs: Retains archives and extracted files under Datasets/CICDDoS2019 and Datasets/CICIDS2017 respectively. Allow space for both copies.
Side effects: Creates directories, clears the terminal, changes script permissions and uses the network. The wget continue option (-c) attempts to resume existing downloads. unzip -o overwrites matching files without prompting. Back up local changes before running.
Logs: Progress and errors go to the terminal. Make does not capture a download log.
Common errors: Check setup, terminal, permissions, tools, connectivity, archive integrity and free space. A failed transfer or extraction stops the script and fails Make. Partial files remain.
Quoting: Quote Make path assignments in the calling shell. Request help separately from execution.
Arguments
No script arguments are accepted.
Example: make download_datasets
Example: make download_datasets VENV=venv-data
endef

# Contract: Store literal help for experiment-dependencies. Read only through the Make value function.
override define HELP_PAGE_experiment-dependencies
Target: experiment-dependencies
Purpose: Install packages and test PNGs.
Invocation: make experiment-dependencies
Unix: venv/bin/python3 -m pip install --no-user -r requirements.txt then PYTHON -m utils.table_images
Windows: venv/Scripts/python.exe -m pip install --no-user -r requirements.txt then PYTHON -m utils.table_images
Prerequisites: Run GNU Make from the repository root. If the VENV path is missing, Make runs PYTHON_CMD -m venv with that directory, then PYTHON -m pip install --no-user --upgrade pip. An existing path skips both steps even if incomplete. The package install runs on each invocation.
Presets: After pip succeeds, run preflight with no options. The internal --render, --timeout-ms and --backend controls in utils.table_images.build_cli_parser are unavailable through Make. Inspect them with python -B -m utils.table_images --help.
Make variables: VENV selects the environment directory and defaults to venv. PYTHON selects the executable and defaults to VENV/bin/python3 on Unix or VENV/Scripts/python.exe on Windows. ARGS is not forwarded. PYTHON_CMD bootstraps with python3 on Unix or python on Windows by default.
Environment: OS selects the platform. Check PATH for Python and pip settings for indexes and proxies. Preflight subprocesses set PIP_USER=0, override PLAYWRIGHT_BROWSERS_PATH with sys.prefix/playwright-browsers and default PLAYWRIGHT_DOWNLOAD_CONNECTION_TIMEOUT to 30000 ms.
YAML: No YAML settings. Neither execution nor telegram controls package installation.
Precedence: Command-line Make assignments override ordinary Makefile defaults and inherited settings. Keep PYTHON inside the chosen environment. An explicit PYTHON overrides the path computed from VENV.
Inputs: requirements.txt. Use a writable environment with pip, compatible Python and access to the required packages.
Outputs: Installs or updates packages in the selected Python environment. Tests temporary PNGs. Native fallback can differ in CSS styling.
Side effects: Can create directories, download packages, update caches and replace installed versions. Can wait 1500 seconds for a setup lock, reinstall pinned Playwright, download Chromium, install Linux libraries as root or via sudo -n and start headless browsers.
Common errors: Check venv support, permissions, wheels, versions and network. Partial installs can remain. If managed Chromium fails, setup can try system browsers and then native rendering. Check filelock, Pillow, Beautiful Soup and Matplotlib. A failed native probe stops setup.
Quoting: Quote paths containing spaces as one assignment, for example VENV="local tools". Keep flags out of paths.
Arguments
No script arguments are accepted.
Example: make experiment-dependencies
Example: make experiment-dependencies VENV="local tools"
endef

# Contract: Store literal help for extratrees. Read only through the Make value function.
override define HELP_PAGE_extratrees
Target: extratrees
Purpose: Rank numeric features by Extra Trees importance for downstream stacking. Fit on the training partition and evaluate the fitted forest on a separate stratified holdout.
Invocation: make extratrees
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./extratrees.py. Detached runs use -m utils.detached launch with a log path and ./extratrees.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./extratrees.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected options, subcommands or positional inputs. Use the full names from utils.extratrees_cli.build_cli_parser. Use --combined-files only with a directory.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. In the worker, extra_trees.execution and extra_trees.dataset override matching root keys. execution.low_memory controls CSV parsing (false). dataset.test_size sets the holdout fraction (0.2, strictly between 0 and 1). dataset.remove_zero_variance defaults to true. extra_trees.model.criterion defaults to gini and extra_trees.model.max_features to sqrt. telegram.enabled and telegram.verify_env default to true. With verification off, complete environment credentials can replace the repository .env file.
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: Supply a labeled CSV or a directory of distinct CSVs with common columns. Rows with missing, infinite or out-of-range numeric values are dropped. Keep at least two target classes with enough examples for stratification and eligible numeric predictors after filtering.
Outputs: Training-v1 holds the ranked CSV and its .selection.json receipt. Supervised runs also write an .oom-complete.json record. An automatic retry can reuse a verified completed result, including a matching legacy result when the training CSV is absent and no target column was configured. Interrupted fitting restarts from the beginning.
Side effects: Creates log and output directories, clears the terminal and may prepare Linux services, send Telegram notifications, record provenance and restart after OOM. Allow memory for all combined rows. Writers to the same result wait for its lock. Detached startup does not confirm completion.
Logs: The worker appends to paths.logs_dir/extratrees.log (default ./Logs/extratrees.log). An initial unsupervised launch clears it first if logging.clean is true (default). Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and extratrees.log). Choose a distinct LOG_FILE to separate streams. Make log settings do not relocate the worker log.
Common errors: Check header uniqueness, target agreement, class sizes and output permissions. If existing selection evidence is incompatible, choose a separate --results-dir. Keep the CSV and receipt together and never remove an active lock.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Show usage and exit during parsing.
--config CONFIG  Path to config.yaml
  Optional / store value / values per occurrence 1
  Values: Path to a YAML mapping
  Default: Working directory config.yaml then config.yaml.example then built-in settings
  Usage: Last value wins. The worker expands ~ but the supervisor does not. An existing file without a .yaml or .yml suffix (case insensitive), including config.yaml.example, disables OOM supervision.
  YAML: None
  Precedence: A nonempty path replaces discovery. The worker rejects missing files.
  Parser default: null
  Converter: builtins.str
--target-column TARGET_COLUMN  Exact target name overriding dataset.target_column
  Optional / store value / values per occurrence 1
  Values: Exact nonblank column name shared by every input
  Default: Last column subject to dataset.label_candidates and ambiguity checks
  Usage: Last value wins. Quote spaces. Resolve ambiguous labels before preprocessing.
  YAML: extra_trees.dataset.target_column or dataset.target_column
  Precedence: Explicit CLI then extra_trees scope then root YAML then built-in default.
  Parser default: null
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: extra_trees.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides extra_trees, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: extra_trees.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides extra_trees, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: extra_trees.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides extra_trees, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: extra_trees.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides extra_trees, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: extra_trees.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides extra_trees, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: extra_trees.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides extra_trees, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: extra_trees.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides extra_trees, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Apply after parsing and resolve again after merging configuration.
  YAML: process_name, runtime.process_name, extra_trees.execution.process_name, execution.process_name, extra_trees.process_name or extratrees.process_name
  Precedence: CLI then first configured name in that order then generated title.
  Parser default: null
  Converter: builtins.str
--dataset-path DATASET_PATH, --dataset_path DATASET_PATH  Path to dataset CSV
  Optional / store value / values per occurrence 1
  Values: Readable CSV path or directory in combined mode
  Default: ./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv
  Usage: Last value wins. Both spellings accept ~ and paths relative to the working directory. Quote spaces.
  YAML: extra_trees.execution.dataset_path or execution.dataset_path
  Precedence: Explicit CLI then extra_trees scope then root YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--combined-files  Treat dataset path as a directory of CSV files and combine them in memory
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Combine common columns of direct *.csv files in memory, largest files first. Requires at least one CSV and agreement on the target.
  YAML: extra_trees.execution.combined_files or execution.combined_files
  Precedence: Explicit CLI then extra_trees scope then root YAML then built-in default.
  Parser default: false
  Constant: true
--n-features-to-select N_FEATURES_TO_SELECT  Number of Extra Trees features to select
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 20
  Usage: Last value wins. Mark the highest importances up to the eligible predictor count. Export the full ranking.
  YAML: extra_trees.selection.n_features_to_select
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--n-estimators N_ESTIMATORS  Number of Extra Trees estimators
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 200
  Usage: Last value wins. Trees per forest.
  YAML: extra_trees.model.n_estimators
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--random-state RANDOM_STATE  Random seed
  Optional / store value / values per occurrence 1
  Values: Integer seed from 0 to 4294967295 for fitting and splitting
  Default: 42 for both seeds
  Usage: Last value wins. Zero is explicit. The dataset seed controls the stratified split and shuffled CV folds.
  YAML: extra_trees.dataset.random_state or dataset.random_state, plus extra_trees.model.random_state
  Precedence: CLI sets both. Otherwise resolve the model independently and prefer scoped dataset YAML over root.
  Parser default: null
  Converter: builtins.int
--n-jobs N_JOBS  Extra Trees worker threads
  Optional / store value / values per occurrence 1
  Values: Nonzero integer
  Default: 1
  Usage: Last value wins. Use -1 for all available CPUs or -2 for all but one, with at least one job.
  YAML: extra_trees.model.n_jobs
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--cv-folds CV_FOLDS  Training-partition StratifiedKFold count for selector diagnostics
  Optional / store value / values per occurrence 1
  Values: Positive integer even when disabled
  Default: 10
  Usage: Last value wins. Cap at the smallest training class size. Skip diagnostics below two effective folds.
  YAML: extra_trees.cross_validation.n_folds
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--disable-cv  Disable training-partition CV diagnostics
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: CV enabled
  Usage: Repeatable. Set enabled to false. Final fitting and holdout evaluation still run.
  YAML: extra_trees.cross_validation.enabled
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: false
  Constant: true
--results-dir RESULTS_DIR, --results_dir RESULTS_DIR  Results directory relative to dataset directory
  Optional / store value / values per occurrence 1
  Values: Directory path
  Default: Feature_Analysis/Extra_Trees
  Usage: Last value wins. Both spellings expand ~. Resolve relative paths against the CSV parent or combined input directory. Append Training-v1/<24-character digest of the input basename>/.
  YAML: extra_trees.export.results_dir
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--results-filename RESULTS_FILENAME  Results CSV filename
  Optional / store value / values per occurrence 1
  Values: CSV filename ending in .csv (case insensitive)
  Default: Extra_Trees_Results.csv
  Usage: Last value wins. Use a basename. The resolved parent must equal the results root before adding Training-v1.
  YAML: extra_trees.export.results_filename
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--results-csv-columns RESULTS_CSV_COLUMNS  Comma-separated Extra Trees result CSV columns
  Optional / store value / values per occurrence 1
  Values: Comma-separated names on CLI or YAML list of nonblank names
  Default: timestamp, tool, run_index, model, dataset, dataset_path, hyperparameters, cv_method, train_test_split, scaling, cv_accuracy, cv_precision, cv_recall, cv_f1_score, cv_fpr, cv_fnr, test_accuracy, test_precision, test_recall, test_f1_score, test_fpr, test_fnr, feature_extraction_time_s, training_time_s, testing_time_s, elapsed_run_time, hardware, best_features, union_features_across_runs, rfe_ranking, feature_name, original_feature_index, extra_trees_importance, importance_rank, selected, configured_selected_feature_count, actual_selected_feature_count, n_estimators, random_state, n_jobs, n_train, n_test, source_feature_count, eligible_feature_count, target_column, excluded_columns
  Usage: Last value wins. Trim CLI names and drop empty entries. Include feature_name, extra_trees_importance, importance_rank and selected. Insert missing hardware after elapsed_time_s or append it if absent. Duplicate hardware aliases fail.
  YAML: extra_trees.export.results_csv_columns
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--verbose  Enable verbose logging
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Sets the flag but the selector logs progress regardless of this value.
  YAML: extra_trees.execution.verbose or execution.verbose
  Precedence: Explicit CLI then extra_trees scope then root YAML then built-in default.
  Parser default: false
  Constant: true
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make extratrees
Example: make extratrees ARGS='--dataset-path "data set/sample.csv" --target-column Class'
Example: make extratrees ARGS='--combined-files --dataset-path data --n-features-to-select 10 --cv-folds 5'
Example: make extratrees DETACH=1 LOG_FILE=selection-launch.log ARGS=--config=selection.yaml
endef

# Contract: Store literal help for fix-style. Read only through the Make value function.
override define HELP_PAGE_fix-style
Target: fix-style
Purpose: Rewrite tracked Python files in place. Preserve a backup of local edits first.
Invocation: make fix-style
Unix: venv/bin/python3 -W error -m black then PYTHON -W error -m ruff check --fix --fixable W291,W292,W293
Windows: venv/Scripts/python.exe -W error -m black then PYTHON -W error -m ruff check --fix --fixable W291,W292,W293
Prerequisites: Use GNU Make at the repository root. A missing VENV path triggers PYTHON_CMD -m venv followed by PYTHON -m pip install --no-user --upgrade pip, which may use the network. Existing paths skip both steps, even if incomplete. No project or developer packages are installed automatically.
Presets: CHECK_PYTHON runs PYTHON -W error -c to launch each module with -W error and the tracked paths. Black uses pyproject.toml with Python 3.12, 120 columns, preview, string processing and skipped normalization. Ruff fixes only trailing whitespace, missing final newline and blank-line whitespace.
Make variables: VENV defaults to venv. PYTHON_CMD creates it using python3 on Unix or python on Windows. PYTHON defaults to VENV/bin/python3 or VENV/Scripts/python.exe respectively. No positional arguments, subcommands or ARGS forwarding.
Environment: OS selects platform defaults. PATH must resolve the bootstrap command and any required Git.
YAML: No YAML settings or configuration overrides through ARGS.
Precedence: Command-line assignments override Makefile defaults. Explicit executable paths override paths derived from VENV. Use a trusted environment and one executable path per variable.
Inputs: TRACKED_PYTHON uses git ls-files -z -- '*.py' and splits NUL-delimited UTF-8 names. Tools receive indexed paths as separate arguments and read working files, including unstaged edits. Add new files to the index for coverage. Untracked files are absent from the list. Install dev-dependencies first. Avoid simultaneous edits.
Outputs: Review git diff and rerun check-build. Other enabled Ruff rules can still report findings.
Side effects: Black can reformat whole files beyond the three Ruff rules. Both passes can change unstaged work.
Common errors: Make reports failures as nonzero. Check the selected environment and permissions. Black failure normally stops Ruff. Either pass can leave partial edits even if Make fails.
Quoting: Quote assignments containing spaces. Pass Make variables outside ARGS.
Arguments
No script arguments are accepted.
Example: make fix-style
Example: make fix-style VENV="quality tools"
endef

# Contract: Store literal help for function_order_validator. Read only through the Make value function.
override define HELP_PAGE_function_order_validator
Target: function_order_validator
Purpose: Report repeated synchronous function names and possible calls before definition within each file. Recursively walk ROOT_DIR, the repository root, including untracked .py files. IGNORE_DIRS excludes .assets, .git, .github, .idea, __pycache__, Datasets, env, Logs and venv. This AST heuristic checks simple call names, skips attribute calls and can conflate scopes or flag recursion. Parse errors can stop the scan. Findings overwrite Scripts/functions_order_report.json. No findings leave any previous report in place. Findings alone do not cause a failing exit.
Invocation: make function_order_validator
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/function_order_validator.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/function_order_validator.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/function_order_validator.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker has no YAML settings. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Provide readable UTF-8 Python sources. The scan can include custom environment directories.
Outputs: Check the current run for findings before relying on Scripts/functions_order_report.json.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ./Logs/function_order_validator.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/function_order_validator.log. The defaults collide. Startup may erase prior output and mirrored lines can appear twice. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make function_order_validator help
Example: make function_order_validator DETACH=
Example: make function_order_validator DETACH=1 LOG_DIR="launch logs" LOG_FILE=report-launch.log
endef

# Contract: Store literal help for function_size_reporter. Read only through the Make value function.
override define HELP_PAGE_function_size_reporter
Target: function_size_reporter
Purpose: Measure line spans for synchronous and asynchronous functions, methods and nested functions. With TARGET_FILE_PATH empty and MIN_FUNCTION_SIZE at 0 lines, scan .py files directly in the working directory and ./Scripts, including untracked files. No recursion. Overwrite ./Scripts/function_size_report-general.json. Equal filenames can replace earlier entries. A configured single file uses ./Scripts/function_size_report-<stem>.json instead.
Invocation: make function_size_reporter
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/function_size_reporter.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/function_size_reporter.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/function_size_reporter.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker has no YAML settings. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Provide parseable Python files in the repository root and Scripts. Check for duplicate basenames.
Outputs: Inspect Scripts/function_size_report-general.json for per-file statistics ordered by largest function.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ./Logs/function_size_reporter.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/function_size_reporter.log. The defaults collide. Startup may erase prior output and mirrored lines can appear twice. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make function_size_reporter help
Example: make function_size_reporter DETACH=
Example: make function_size_reporter DETACH=1 LOG_DIR="launch logs" LOG_FILE=report-launch.log
endef

# Contract: Store literal help for functions_committer. Read only through the Make value function.
override define HELP_PAGE_functions_committer
Target: functions_committer
Purpose: Warning! This command rewrites a file, creates real Git commits and runs git push. FILE_PATH defaults to ./class_block_functions_committer.py relative to the working directory. The script attempts to remove the inclusive range from START_FUNCTION validate_markers through END_FUNCTION extract_methods_between, then restore functions in reverse insertion order with three newlines as FUNCTION_SEPARATOR. Each step runs git add and git commit with COMMIT_PREFIX 'FEAT: Adding the' and waits three seconds. Unrelated staged changes can enter a commit. Missing files or invalid markers can return early. Extraction can fail on ordinary definitions. No rollback protects against incomplete files or partial history. Verify authorization, backups, branch, clean index, hooks and push destination before any run.
Invocation: make functions_committer
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/functions_committer.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/functions_committer.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/functions_committer.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker has no YAML settings. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Requires Git on PATH, an authorized checkout, valid source markers and configured Git identity. Confirm the target file, branch, staged content, upstream and authentication before execution.
Outputs: Inspect the working file, index, local history and remote. A successful commit does not guarantee a successful push. Do not retry automatically after a failure.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ./Logs/functions_committer.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/functions_committer.log. The defaults collide. Startup may erase prior output and mirrored lines can appear twice. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make functions_committer help
Example: make functions_committer DETACH=
endef

# Contract: Store literal help for generate_requirements. Read only through the Make value function.
override define HELP_PAGE_generate_requirements
Target: generate_requirements
Purpose: Replace requirements.txt with a package snapshot. Back up the existing file before running.
Invocation: make generate_requirements
Unix: venv/bin/pip freeze > requirements.txt
Windows: venv/Scripts/pip.exe freeze > requirements.txt
Prerequisites: Use GNU Make at the repository root. A missing VENV path triggers PYTHON_CMD -m venv followed by PYTHON -m pip install --no-user --upgrade pip, which may use the network. Existing paths skip both steps, even if incomplete. No project or developer packages are installed automatically.
Presets: PIP freeze without filters and without --all. PYTHON does not select PIP.
Make variables: VENV defaults to venv. PYTHON_CMD creates it using python3 on Unix or python on Windows. PYTHON defaults to VENV/bin/python3 or VENV/Scripts/python.exe respectively. No positional arguments, subcommands or ARGS forwarding. PIP defaults to VENV/bin/pip on Unix or VENV/Scripts/pip.exe on Windows.
Environment: OS selects platform defaults. PATH must resolve the bootstrap command and any required Git.
YAML: No YAML settings or configuration overrides through ARGS.
Precedence: Command-line assignments override Makefile defaults. Explicit executable paths override paths derived from VENV. Use a trusted environment and one executable path per variable.
Inputs: Use the intended populated environment. No Git inventory. A new environment may yield an empty snapshot.
Outputs: Review requirements.txt for development packages, local paths and private URLs before sharing.
Side effects: Shell redirection truncates requirements.txt before pip starts, even if the executable is missing.
Common errors: Make reports failures as nonzero. Check the selected environment and permissions. Check PIP and the output directory. A failed command can leave an empty or partial file.
Quoting: Quote assignments containing spaces. Pass Make variables outside ARGS.
Arguments
No script arguments are accepted.
Example: make generate_requirements
Example: make generate_requirements VENV="quality tools"
endef

# Contract: Store literal help for genetic_algorithm. Read only through the Make value function.
override define HELP_PAGE_genetic_algorithm
Target: genetic_algorithm
Purpose: Select features for one CSV. Compare binary feature masks using random forests, weighted F1 and feature count. Keep the outer holdout separate from selection.
Invocation: make genetic_algorithm
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./genetic_algorithm.py. Detached runs use -m utils.detached launch with a log path and ./genetic_algorithm.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./genetic_algorithm.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected options, subcommands or positional inputs. Use the full option names from utils.ga_cli.build_cli_parser. For a single population size set --min-pop and --max-pop equally. Keep --n-jobs 1 with --ga-performance-candidate and specify a positive --hybrid-cpu-budget.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. In the worker, paths.logs_dir sets the application log directory (default ./Logs). telegram.enabled defaults to true. dataset.remove_zero_variance defaults to true. Under genetic_algorithm, progress.state_dir_name defaults to ga_progress and must stay inside the training output directory. caching.enabled defaults to true. The fitness database requires both caching and execution.resume_progress. Checkpoints are saved each generation during resumable runs. The legacy execution.progress_save_interval does not change that cadence.
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: Supply one labeled CSV with numeric predictors and at least two classes. Allow enough examples of each class for a stratified split. Use --target-column for ambiguous labels. The default input is ./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv.
Outputs: The results root contains a Training-v1 directory partitioned by input filename digest. Expect results CSV, model artifacts, plots and progress files. Resume only with compatible source, data, settings and paths. Keep the previous writer stopped. Legacy migrations are rejected.
Side effects: Creates the log directory, clears the terminal and may prepare Linux services, send Telegram messages, play a sound and start resource monitoring and parallel workers. Allow CPU, memory and disk space. OOM supervision requires resume and excludes existing .env files selected as configuration. Boot recovery requires an eligible Linux launch. Detached startup does not confirm completion.
Logs: The application opens paths.logs_dir/genetic_algorithm.log, clearing it on the initial attempt. Unix detached output also opens LOG_DIR/LOG_FILE for append (defaults ./Logs and genetic_algorithm.log). Use a distinct LOG_FILE name to separate these streams. These variables do not relocate the application log.
Common errors: Check the CSV, target, population bounds, CPU budget, export name and available disk space. A busy sweep lock exits with status 75. Inspect the current owner and logs before retrying. Never delete a live lock or edit active checkpoints.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Display usage and exit during parsing.
--target-column TARGET_COLUMN  Classification target (overrides dataset.target_column)
  Optional / store value / values per occurrence 1
  Values: Nonempty column name present in the raw CSV
  Default: Final column subject to dataset.label_candidates checks
  Usage: Last value wins. Resolve ambiguous labels explicitly before preprocessing.
  YAML: dataset.target_column
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--csv-path CSV_PATH  Path to CSV dataset file or directory
  Optional / store value / values per occurrence 1
  Values: Readable CSV file path
  Default: ./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv
  Usage: Last value wins. Supply a file. The sweep reads one CSV directly even though parser help mentions a directory.
  YAML: paths.csv_path
  Precedence: Nonempty CLI path then nonempty YAML path then built-in file.
  Parser default: null
  Converter: builtins.str
--files-to-ignore [FILES_TO_IGNORE ...]  List of files to ignore
  Optional / store value / values per occurrence zero or more
  Values: Zero or more space-separated filenames or paths
  Default: Empty list
  Usage: Last list replaces earlier lists. Omit values to clear. Exact matches apply to directory discovery only, so this will not exclude the direct CSV input.
  YAML: dataset.files_to_ignore
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--test-size TEST_SIZE  Test set size (0.0-1.0)
  Optional / store value / values per occurrence 1
  Values: Floating-point fraction between 0 and 1
  Default: 0.2
  Usage: Last value wins. Clamped to dataset.min_test_fraction and dataset.max_test_fraction (0.05 and 0.50 by default).
  YAML: dataset.test_size
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--verbose  Enable verbose output
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Include diagnostic output.
  YAML: execution.verbose
  Precedence: CLI then YAML then built-in default.
  Parser default: false
  Constant: true
--runs RUNS  Number of GA runs
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 5
  Usage: Last value wins. Repeat for each population size.
  YAML: execution.runs
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--skip-train  Skip training if model exists
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Try evaluating exported artifacts. Training can still run when no model loads.
  YAML: execution.skip_train_if_model_exists
  Precedence: CLI then YAML then built-in default.
  Parser default: false
  Constant: true
--no-resume  Disable progress resumption
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Resume enabled
  Usage: Repeatable. Disables progress reuse and OOM supervision. The supervisor requires execution.resume_progress to be absent or boolean true.
  YAML: execution.resume_progress
  Precedence: CLI then YAML then built-in default.
  Parser default: false
  Constant: true
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: genetic_algorithm.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides genetic_algorithm, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: genetic_algorithm.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides genetic_algorithm, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: genetic_algorithm.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides genetic_algorithm, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: genetic_algorithm.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides genetic_algorithm, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: genetic_algorithm.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides genetic_algorithm, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: genetic_algorithm.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides genetic_algorithm, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: genetic_algorithm.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides genetic_algorithm, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--no-sound  Disable sound notification
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Sound enabled
  Usage: Repeatable. Silence the completion sound.
  YAML: execution.play_sound
  Precedence: CLI then YAML then built-in default.
  Parser default: false
  Constant: true
--n-generations N_GENERATIONS  Number of GA generations
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 200
  Usage: Last value wins. Upper limit per run.
  YAML: genetic_algorithm.n_generations
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--min-pop MIN_POP  Minimum population size
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 20
  Usage: Last value wins. Start the inclusive sweep at or below --max-pop.
  YAML: genetic_algorithm.min_pop
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--max-pop MAX_POP  Maximum population size
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 20
  Usage: Last value wins. End the inclusive sweep at or above --min-pop.
  YAML: genetic_algorithm.max_pop
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--cxpb CXPB  Crossover probability
  Optional / store value / values per occurrence 1
  Values: Floating-point probability from 0 to 1 inclusive
  Default: 0.5
  Usage: Last value wins. Apply to pairs.
  YAML: genetic_algorithm.cxpb
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--mutpb MUTPB  Mutation probability
  Optional / store value / values per occurrence 1
  Values: Floating-point probability from 0 to 1 inclusive
  Default: 0.01
  Usage: Last value wins. Apply to offspring.
  YAML: genetic_algorithm.mutpb
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--cv-folds CV_FOLDS  Number of cross-validation folds
  Optional / store value / values per occurrence 1
  Values: Integer >= 2
  Default: 10
  Usage: Last value wins. Use a holdout when the smallest training class has fewer examples than folds.
  YAML: genetic_algorithm.cross_validation.n_folds
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--early-stop-acc EARLY_STOP_ACC  Early stop accuracy threshold
  Optional / store value / values per occurrence 1
  Values: Floating-point accuracy from 0 to 1
  Default: 0.75
  Usage: Last value wins. Assign worst fitness if an early fold falls below this threshold.
  YAML: genetic_algorithm.early_stop.acc_threshold
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--early-stop-folds EARLY_STOP_FOLDS  Early stop folds
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Check the first N validation folds. Zero skips the accuracy test.
  YAML: genetic_algorithm.early_stop.folds
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--early-stop-gens EARLY_STOP_GENS  Early stop generations
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 10
  Usage: Last value wins. Stop after N generations without best F1 improvement.
  YAML: genetic_algorithm.early_stop.generations
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--n-jobs N_JOBS  Number of parallel jobs (-1 for all)
  Optional / store value / values per occurrence 1
  Values: Integer -1 (all CPUs) or positive
  Default: -1
  Usage: Last value wins. Multiple mask workers use one forest job each unless hybrid scheduling assigns jobs.
  YAML: genetic_algorithm.multiprocessing.n_jobs
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--cpu-processes CPU_PROCESSES  Initial CPU processes
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: Available CPUs
  Usage: Last value wins. Mask workers are capped by CPU affinity or CPU count, maximum population and any hybrid budget. Windows caps the available count at 61.
  YAML: genetic_algorithm.multiprocessing.cpu_processes
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--hybrid-cpu-budget HYBRID_CPU_BUDGET  Total RF job budget across concurrent GA masks; reallocate between folds
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: Off
  Usage: Last value wins. Cap at available CPUs and divide forest jobs across active masks. Overrides ordinary job allocation.
  YAML: genetic_algorithm.multiprocessing.hybrid_cpu_budget
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--ga-performance-candidate  Opt in to experimental GA performance execution; validate before production
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Requires a hybrid CPU budget and n_jobs set to 1. Applies the CPU quota and reserves jobs.
  YAML: genetic_algorithm.multiprocessing.performance_candidate
  Precedence: CLI then YAML then built-in default.
  Parser default: false
  Constant: true
--migrate-ga-hybrid-from MIGRATE_GA_HYBRID_FROM  Stopped approved hybrid recovery snapshot (after validation)
  Optional / store value / values per occurrence 1
  Values: Legacy hybrid snapshot directory
  Default: Unset
  Usage: Last value wins. Training-v1 rejects any nonempty legacy source because preprocessing changed. Leave both migration paths unset. Enabling caching and resume cannot make these snapshots compatible.
  YAML: genetic_algorithm.multiprocessing.migrate_hybrid_from
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--migrate-ga-v2-from MIGRATE_GA_V2_FROM  Stopped v2 recovery backup containing source snapshots and ga_progress
  Optional / store value / values per occurrence 1
  Values: Legacy v2 backup directory
  Default: Unset
  Usage: Last value wins. Training-v1 rejects any nonempty legacy source because preprocessing changed. Leave both migration paths unset. Enabling caching and resume cannot make these snapshots compatible.
  YAML: genetic_algorithm.multiprocessing.migrate_v2_from
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--telegram-progress-pct TELEGRAM_PROGRESS_PCT  Send Telegram progress updates every N percent of generations (default from config)
  Optional / store value / values per occurrence 1
  Values: Integer percent
  Default: 10
  Usage: Last value wins. Use 1 to 100 for generation milestones. Nonpositive values suppress milestones only. Delivery also requires telegram.enabled.
  YAML: telegram.progress_pct
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--no-monitor  Disable resource monitoring
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Monitoring enabled
  Usage: Repeatable. Prevent the background resource monitor from starting.
  YAML: genetic_algorithm.resource_monitor.enabled
  Precedence: CLI then YAML then built-in default.
  Parser default: false
  Constant: true
--monitor-interval MONITOR_INTERVAL  Monitor interval in seconds
  Optional / store value / values per occurrence 1
  Values: Integer seconds
  Default: 30 seconds
  Usage: Last value wins. Monitor waits at least one second. Ignored when monitoring is disabled.
  YAML: genetic_algorithm.resource_monitor.interval_seconds
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--config CONFIG  Path to configuration file (YAML or .env)
  Optional / store value / values per occurrence 1
  Values: File path ending in .yaml, .yml or .env (case sensitive)
  Default: First available config.yaml, config.yml or .env in the working directory
  Usage: Last value wins. Use YAML for nested settings. The worker reads dotenv keys as a flat mapping. Selecting an existing .env or other non-YAML file disables OOM supervision even with --auto-restart-on-oom.
  YAML: None
  Precedence: An explicit path replaces discovery. Missing or unsupported files give no worker overrides.
  Parser default: null
  Converter: builtins.str
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Applied before configuration and resolved again after merging.
  YAML: process_name, runtime.process_name, execution.process_name or genetic_algorithm.process_name
  Precedence: CLI then first configured value in that order then generated title.
  Parser default: null
  Converter: builtins.str
--results_dir RESULTS_DIR  Override results directory for GA exports (overrides genetic_algorithm.export.results_dir)
  Optional / store value / values per occurrence 1
  Values: Directory path
  Default: Feature_Analysis/Genetic_Algorithm
  Usage: Last value wins. Expand ~ and resolve relative paths against the input CSV directory. Empty uses the default. Training appends Training-v1/<24-character digest of the CSV filename>/ to this root.
  YAML: genetic_algorithm.export.results_dir
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--results_filename RESULTS_FILENAME  Override results filename for GA exports (overrides genetic_algorithm.export.results_filename)
  Optional / store value / values per occurrence 1
  Values: Nonempty .csv basename without directories
  Default: Genetic_Algorithm_Results.csv
  Usage: Last value wins. Write inside the resolved training directory. The extension check ignores case.
  YAML: genetic_algorithm.export.results_filename
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make genetic_algorithm
Example: make genetic_algorithm ARGS='--csv-path "data set/sample.csv" --target-column Class'
Example: make genetic_algorithm ARGS='--config search.yaml --runs 1 --min-pop 20 --max-pop 20 --n-jobs 1'
Example: make genetic_algorithm DETACH=1 LOG_FILE=ga-launch.log ARGS=--config=search.yaml
endef

# Contract: Store literal help for hyperparameters_optimization. Read only through the Make value function.
override define HELP_PAGE_hyperparameters_optimization
Target: hyperparameters_optimization
Purpose: Tune classifiers with resumable trials. Compare parameter combinations by mean weighted F1 over ten stratified folds on training data. Keep the outer test split out of selection.
Invocation: make hyperparameters_optimization
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./hyperparameters_optimization.py. Detached runs use -m utils.detached launch with a log path and ./hyperparameters_optimization.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./hyperparameters_optimization.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected options, subcommands or positional inputs. Use full flag names. Repeat --trial-workers-by-model MODEL=COUNT once per enabled classifier to limit managed trials. --adaptive-trials refills available slots during a batch. Use --no-adaptive-trials for fixed batches. CPU and memory limits can reduce grants. Parallel fits use one job each.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. Provider selection checks telegram.enabled. In the chosen file telegram.enabled and telegram.verify_env default to true. Service setup failures can suppress delivery. Under hyperparameters_optimization, search_grids maps exact model names to parameter grids (default empty, use built-in grids). classifier_performance supplies model-specific settings over stacking defaults for KNN, Random Forest and Gradient Boosting. Search owns its scheduler.
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: Use labeled CSVs with numeric predictors. Process files separately. Under hyperparameters_optimization.dataset_processing, match_filenames_to_process defaults to all, ignore_files excludes Hyperparameter_Optimization_Results.csv by default and ignore_dirs defaults to Classifiers_Hyperparameters, Dataset_Description, Data_Separability and Feature_Analysis. Provide the selected feature artifacts and enough rows for stratified sampling.
Outputs: Each CSV directory anchors relative export paths. The results table and selection receipts accompany trial caches and exported model pipelines. Unchanged studies resume validated trials. Stop the previous writer first. Changing the feature representation or grid can start a new study.
Side effects: Creates the log directory, clears the terminal and may provision Linux services, send Telegram messages, play a sound and restart after confirmed OOM. Boot recovery requires an eligible Linux launch and matching source. Trials can consume substantial memory, CPU and disk. Detached launch success does not establish search completion.
Logs: The application opens ./Logs/hyperparameters_optimization.log, clearing it on the initial attempt. Unix detached output also opens LOG_DIR/LOG_FILE for append (defaults ./Logs and hyperparameters_optimization.log). Use a distinct LOG_FILE name to separate these streams. These variables do not relocate the application log.
Common errors: Check label selection, missing feature artifacts, class counts, unavailable classifiers, conflicting model aliases and output locks. Inspect logs before retrying. Keep active runs on their original code.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Show usage and exit during argument parsing.
--target-column TARGET_COLUMN  Override dataset.target_column for HPO
  Optional / custom action TargetColumn / values per occurrence 1
  Values: Nonempty column name
  Default: Check the final column against label candidates and fall back to it if none match
  Usage: Conflicting repetitions fail. Specify the target explicitly if detection is ambiguous.
  YAML: dataset.target_column
  Precedence: CLI then YAML then built-in default.
--config CONFIG  Path to config.yaml file
  Optional / store value / values per occurrence 1
  Values: YAML file path
  Default: config.yaml in the working directory
  Usage: Last value wins. A missing file contributes no settings to the search configuration.
  YAML: None
  Precedence: Select the file before merging settings. An empty string selects the default.
  Parser default: null
  Converter: builtins.str
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Applied before loading settings and resolved again after merging.
  YAML: process_name, runtime.process_name, execution.process_name or hyperparameters_optimization.process_name
  Precedence: CLI then first configured value in that order then generated title.
  Parser default: null
  Converter: builtins.str
--verbose  Enable verbose output (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Enabling verbose output forces low-memory CSV reads.
  YAML: hyperparameters_optimization.execution.verbose
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-verbose  Disable verbose output (overrides config)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Enabling verbose output forces low-memory CSV reads.
  YAML: hyperparameters_optimization.execution.verbose
  Precedence: CLI then YAML then built-in default.
  Parser default: true
  Constant: false
--n-jobs N_JOBS, --n_jobs N_JOBS  Number of parallel jobs (overrides config)
  Optional / store value / values per occurrence 1
  Values: Nonzero integer
  Default: -2
  Usage: Last value wins. Positive counts are capped at available CPUs. -1 uses all and -2 reserves one. Each further decrement reserves another, leaving at least one. Managed search sets n_jobs to one.
  YAML: hyperparameters_optimization.execution.n_jobs
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--skip-train-if-model-exists, --skip_train_if_model_exists  Skip training if model exists (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Reuse requires verified exports. Restart attempts also request reuse. Trial recovery is separate.
  YAML: hyperparameters_optimization.execution.skip_train_if_model_exists
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-skip-train-if-model-exists, --no-skip_train_if_model_exists  Disable skip training if model exists (overrides config)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Reuse requires verified exports. Restart attempts also request reuse. Trial recovery is separate.
  YAML: hyperparameters_optimization.execution.skip_train_if_model_exists
  Precedence: CLI then YAML then built-in default.
  Parser default: true
  Constant: false
--low-memory, --low_memory  Enable low memory mode (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Controls pandas CSV parsing. Verbose mode forces true even after --no-low-memory.
  YAML: hyperparameters_optimization.execution.low_memory
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-low-memory, --no-low_memory  Disable low memory mode (overrides config)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Controls pandas CSV parsing. Verbose mode forces true even after --no-low-memory.
  YAML: hyperparameters_optimization.execution.low_memory
  Precedence: CLI then YAML then built-in default.
  Parser default: true
  Constant: false
--results-dir RESULTS_DIR, --results_dir RESULTS_DIR  Results directory (overrides config)
  Optional / store value / values per occurrence 1
  Values: Nonblank directory path
  Default: Hyperparameter_Optimization
  Usage: Last value wins. Relative paths start at the input CSV directory.
  YAML: hyperparameters_optimization.export.results_dir
  Precedence: Nonempty CLI value then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--results-filename RESULTS_FILENAME, --results_filename RESULTS_FILENAME  Results CSV filename (overrides config)
  Optional / store value / values per occurrence 1
  Values: Filename ending in .csv
  Default: Hyperparameter_Optimization_Results.csv
  Usage: Last value wins. Use a filename within the results directory.
  YAML: hyperparameters_optimization.export.results_filename
  Precedence: Nonempty CLI value then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--model-export-base-dir MODEL_EXPORT_BASE_DIR, --model_export_base_dir MODEL_EXPORT_BASE_DIR  Model export base directory (overrides config)
  Optional / store value / values per occurrence 1
  Values: Directory path
  Default: Hyperparameter_Optimization/Models
  Usage: Last value wins. Relative paths start at the input CSV directory. Models go under HPO_v1.
  YAML: hyperparameters_optimization.export.model_export_base_dir
  Precedence: Nonempty CLI value then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--cache-prefix CACHE_PREFIX, --cache_prefix CACHE_PREFIX  Cache file prefix (overrides config)
  Optional / store value / values per occurrence 1
  Values: Directory name prefix string
  Default: Cache_
  Usage: Last value wins. Prefix HPO_v1 beside the results table. Changing the prefix selects a different cache.
  YAML: hyperparameters_optimization.export.cache_prefix
  Precedence: Nonempty CLI value then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--svm-max-iter SVM_MAX_ITER, --svm_max_iter SVM_MAX_ITER  Maximum SVC solver iterations (overrides config)
  Optional / store value / values per occurrence 1
  Values: Integer, -1 or a nonnegative iteration count
  Default: -1
  Usage: Last value wins. Use -1 for unlimited SVC iterations. Substituted LinearSVC uses 10000 for a negative setting.
  YAML: hyperparameters_optimization.execution.svm_max_iter
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--sample-fraction SAMPLE_FRACTION, --sample_fraction SAMPLE_FRACTION  Subsample fraction for grid-search training data (overrides config)
  Optional / store value / values per occurrence 1
  Values: Float greater than zero and at most one
  Default: null (full training split)
  Usage: Last value wins. Fractions below one select a stratified training sample. Each class needs ten sampled rows for CV.
  YAML: hyperparameters_optimization.execution.sample_fraction
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--use-linear-svc-for-linear-kernel  Enable LinearSVC substitution for linear kernel (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Substitute LinearSVC only for linear SVM trials. Changing this setting can change results.
  YAML: hyperparameters_optimization.execution.use_linear_svc_for_linear_kernel
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-use-linear-svc-for-linear-kernel  Disable LinearSVC substitution for linear kernel (overrides config)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: false
  Usage: Last switch wins. Substitute LinearSVC only for linear SVM trials. Changing this setting can change results.
  YAML: hyperparameters_optimization.execution.use_linear_svc_for_linear_kernel
  Precedence: CLI then YAML then built-in default.
  Parser default: true
  Constant: false
--enable-parallel-for-non-n-jobs-classifiers, --enable_parallel_for_non_n_jobs_classifiers  Enable parallel execution for non-n_jobs classifiers (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Allow parallel trials for SVM, Nearest Centroid, Gradient Boosting and MLP. Managed scheduling disables this path. ThunderSVM is excluded.
  YAML: hyperparameters_optimization.execution.enable_parallel_for_non_n_jobs_classifiers
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--disable-parallel-for-non-n-jobs-classifiers, --no-enable_parallel_for_non_n_jobs_classifiers  Disable parallel execution for non-n_jobs classifiers (overrides config)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: true
  Usage: Last switch wins. Allow parallel trials for SVM, Nearest Centroid, Gradient Boosting and MLP. Managed scheduling disables this path. ThunderSVM is excluded.
  YAML: hyperparameters_optimization.execution.enable_parallel_for_non_n_jobs_classifiers
  Precedence: CLI then YAML then built-in default.
  Parser default: true
  Constant: false
--dataset-path DATASET_PATH, --dataset_path DATASET_PATH  Path to a dataset directory or single CSV file to process
  Optional / store value / values per occurrence 1
  Values: Existing directory or CSV file path
  Default: CICDDoS2019-Dataset under ./Datasets/CICDDoS2019/01-12/ and ./Datasets/CICDDoS2019/03-11/
  Usage: Last value wins. Expand ~. A file selects its directory and basename. Ignore rules still apply. A directory preserves the configured filename filter.
  YAML: hyperparameters_optimization.datasets and hyperparameters_optimization.dataset_processing.match_filenames_to_process
  Precedence: Nonblank --csv then nonblank --dataset-path then YAML then built-in directories.
  Parser default: null
  Converter: builtins.str
--csv CSV  Path to a single CSV file to process
  Optional / store value / values per occurrence 1
  Values: Existing CSV file path
  Default: CICDDoS2019-Dataset under ./Datasets/CICDDoS2019/01-12/ and ./Datasets/CICDDoS2019/03-11/
  Usage: Last value wins. Expand ~. A file selects its directory and basename. Ignore rules still apply.
  YAML: hyperparameters_optimization.datasets and hyperparameters_optimization.dataset_processing.match_filenames_to_process
  Precedence: Nonblank --csv then nonblank --dataset-path then YAML then built-in directories.
  Parser default: null
  Converter: builtins.str
--feature-sets FEATURE_SETS  Comma-separated independent strategies: full,ga,rfe,pca,extra_trees,explicit; default full
  Optional / store value / values per occurrence 1
  Values: Comma-separated strategies or YAML list. Also accept extratrees and explicit_features.
  Default: full
  Usage: Last list wins. Normalize case and hyphens to lowercase and underscores. Keep first occurrences. Set hyperparameters_optimization.artifact_paths for custom ga, rfe, pca or extra_trees CSVs. Only missing_feature_policy=error is supported.
  YAML: hyperparameters_optimization.feature_sets
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--explicit-features EXPLICIT_FEATURES  Ordered JSON array of feature names, e.g. ["Flow Duration","Packet Length"]
  Optional / store value / values per occurrence 1
  Values: Ordered JSON array or YAML list of nonblank strings
  Default: Empty list
  Usage: Last list wins. Include explicit in feature_sets to use it. That strategy requires at least one feature. Names must remain unique after sanitization.
  YAML: hyperparameters_optimization.explicit_features
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--models MODELS  Comma-separated enabled classifier names (overrides YAML)
  Optional / store value / values per occurrence 1
  Values: Comma-separated exact names or YAML list. In addition to the defaults, accept FT-Transformer, Tabular ResNet, ResNet18, AutoEncoder, LSTM, Extra Trees and Decision Tree.
  Default: Random Forest, SVM, XGBoost, Logistic Regression, KNN, Nearest Centroid, Gradient Boosting, LightGBM, MLP (Neural Net)
  Usage: Last CLI list wins. Trim names, discard empty entries and duplicates and keep at least one model. Use --models "MLP (Neural Net)" with the scheduler alias --trial-workers-by-model mlp=2.
  YAML: hyperparameters_optimization.enabled_models
  Precedence: CLI then YAML then built-in default.
  Parser default: null
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: hyperparameters_optimization.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides hyperparameters_optimization, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: hyperparameters_optimization.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides hyperparameters_optimization, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: hyperparameters_optimization.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides hyperparameters_optimization, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: hyperparameters_optimization.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides hyperparameters_optimization, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: hyperparameters_optimization.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides hyperparameters_optimization, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: hyperparameters_optimization.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides hyperparameters_optimization, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: hyperparameters_optimization.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides hyperparameters_optimization, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
top level / HPO classifier scheduling
--classifier-workers CLASSIFIER_WORKERS  Maximum simultaneous classifiers (default 1, -1 automatic)
  Optional / store value / values per occurrence 1
  Values: Positive integer or -1 for the usable CPU budget
  Default: 1 in managed mode. Without scheduling settings the original sequential search remains active.
  Usage: Any scheduling count or model mapping selects managed search. CPU and memory can reduce concurrency. Managed runs require deterministic random states where supported and reject accelerator settings, ThunderSVM, conflicting native thread overrides and XGBoost gblinear.
  YAML: hyperparameters_optimization.execution.classifier_workers
  Precedence: Last CLI occurrence wins over YAML and the built-in default. Invalid YAML settings still fail validation.
  Parser default: null
  Converter: partial(utils.hpo_controls._parse_count, 'classifier_workers')
--classifier-cpu-budget CLASSIFIER_CPU_BUDGET  Total logical CPU slots (-1 all usable, -2 leave one free when possible)
  Optional / store value / values per occurrence 1
  Values: Positive integer ceiling, -1 for all usable slots or -2 to leave one free when possible
  Default: Use the effective n_jobs setting (built-in -2).
  Usage: The system caps the request at usable capacity. With one available slot, -2 still allows one. Fixed thread counts above a positive configured CPU budget fail validation.
  YAML: hyperparameters_optimization.execution.classifier_cpu_budget
  Precedence: Last CLI occurrence wins over YAML and the built-in default. Invalid YAML settings still fail validation.
  Parser default: null
  Converter: partial(utils.hpo_controls._parse_count, 'classifier_cpu_budget')
--classifier-threads CLASSIFIER_THREADS  Slots per classifier (-1 shared dynamically, the default with concurrency)
  Optional / store value / values per occurrence 1
  Values: Positive integer slot request or -1 for dynamic sharing
  Default: Dynamic for multiple or automatic workers and parallel trials. Otherwise use available jobs.
  Usage: A model-specific request takes priority. Actual concurrency depends on model capabilities, available slots, the trial grid and memory. Each concurrent trial fits with one job.
  YAML: hyperparameters_optimization.execution.classifier_threads
  Precedence: Last CLI occurrence wins over YAML and the built-in default. Invalid YAML settings still fail validation.
  Parser default: null
  Converter: partial(utils.hpo_controls._parse_count, 'classifier_threads')
--classifier-memory-budget-mb CLASSIFIER_MEMORY_BUDGET_MB  Estimated total memory ceiling in MiB (positive integer)
  Optional / store value / values per occurrence 1
  Values: Positive integer in MiB
  Default: No explicit ceiling. The scheduler estimates available memory.
  Usage: Shared input counts against the ceiling. Reserve at least 128 MiB or 15 percent of available memory, whichever is greater. Low-memory mode halves remaining free headroom. Estimates cannot prevent every OOM.
  YAML: hyperparameters_optimization.execution.classifier_memory_budget_mb
  Precedence: Last CLI occurrence wins over YAML and the built-in default. Invalid YAML settings still fail validation.
  Parser default: null
  Converter: partial(utils.hpo_controls._parse_count, 'classifier_memory_budget_mb')
--adaptive-trials, --no-adaptive-trials  Enable rolling replenishment for managed CPU trial limits above one. Adapt memory estimates for Logistic Regression, Gradient Boosting and MLP. Default off. Last flag wins over hyperparameters_optimization.execution.adaptive_trials. Requires --trial-workers-by-model or equivalent YAML limits.
  Optional / enable or disable / values per occurrence 0
  Values: Boolean switch pair without a value. YAML accepts true or false.
  Default: false
  Usage: Enable only with a per-model trial limit above one. An adaptive OOM retry runs serially. Disabling adaptive trials alone leaves the original search active.
  YAML: hyperparameters_optimization.execution.adaptive_trials
  Precedence: Last CLI occurrence wins over YAML and the built-in default. Invalid YAML settings still fail validation.
  Parser default: null
--trial-workers-by-model MODEL=COUNT  Enable managed HPO and cap concurrent trials for one enabled CPU classifier. Repeat once per model, e.g. logistic_regression=4. Positive integers only. Overrides execution.trial_workers_by_model by name. Default one in managed mode. Subject to CPU and memory leases. Each parallel fit uses one job. Torch requires one trial.
  Optional / append / values per occurrence 1
  Values: MODEL=COUNT with a positive integer. YAML maps model names to integer counts.
  Default: 1 trial per model in managed mode
  Usage: Use one assignment per enabled model per layer. Quote names with spaces. Names and catalog module names ignore case, whitespace, underscores, hyphens and parentheses. Additional aliases include rf, support_vector_machine, k_nearest_neighbors, neural_net, xgb, lgbm and extra_trees_classifier. Unknown, ambiguous, disabled or duplicate models fail validation. Torch models require a single trial, one torch thread and zero data loader workers. Catalog names (enable separately with --models): Random Forest, SVM, XGBoost, Logistic Regression, KNN, Nearest Centroid, Gradient Boosting, LightGBM, MLP (Neural Net), FT-Transformer, Tabular ResNet, ResNet18, AutoEncoder, LSTM, Extra Trees, Decision Tree. Use mlp for MLP (Neural Net).
  YAML: hyperparameters_optimization.execution.trial_workers_by_model
  Precedence: CLI overrides YAML by normalized model name. Other configured models retain their settings.
  Parser default: null
  Converter: partial(utils.hpo_controls._parse_override, 'trial_workers_by_model')
--classifier-threads-by-model MODEL=COUNT  Override one classifier with a positive slot request or -1 for dynamic sharing (repeatable)
  Optional / append / values per occurrence 1
  Values: MODEL=COUNT with a positive integer or -1. YAML maps model names to integer slot requests.
  Default: Use classifier_threads and its fallback for models without a request.
  Usage: Use one assignment per enabled model per layer. Quote names with spaces. Names and catalog module names ignore case, whitespace, underscores, hyphens and parentheses. Additional aliases include rf, support_vector_machine, k_nearest_neighbors, neural_net, xgb, lgbm and extra_trees_classifier. Unknown, ambiguous, disabled or duplicate models fail validation. Example --classifier-threads-by-model=rf=2.
  YAML: hyperparameters_optimization.execution.classifier_threads_by_model
  Precedence: CLI overrides YAML by normalized model name. Other configured models retain their settings. Per-model settings override the global thread request.
  Parser default: null
  Converter: partial(utils.hpo_controls._parse_override, 'classifier_threads_by_model')
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make hyperparameters_optimization
Example: make hyperparameters_optimization ARGS='--csv "data set/sample.csv" --models "Decision Tree"'
Example: make hyperparameters_optimization ARGS='--config hpo.yaml --csv tiny.csv --classifier-workers 2 --trial-workers-by-model logistic_regression=4 --trial-workers-by-model mlp=2'
Example: make hyperparameters_optimization DETACH=1 LOG_FILE=search-launch.log ARGS=--config=study.yaml
endef

# Contract: Store literal help for imports_placement. Read only through the Make value function.
override define HELP_PAGE_imports_placement
Target: imports_placement
Purpose: Report import and from-import statements inside functions, async functions and classes. Recursively walk PROJECT_ROOT, the repository root, including untracked .py files. IGNORE_DIRS excludes .assets, .git, .github, .idea, __pycache__, Datasets, env, Logs and venv. Record line numbers and the nearest enclosing definition. Unreadable files and syntax errors contribute no findings. Overwrite Scripts/imports_placement_report.json even for an empty report. The scan leaves import statements in place.
Invocation: make imports_placement
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/imports_placement.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/imports_placement.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/imports_placement.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker has no YAML settings. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Provide readable UTF-8 Python sources and write access to Scripts and the parent-level Logs directory.
Outputs: Check Scripts/imports_placement_report.json for import locations. Review lazy imports before moving any.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ../Logs/imports_placement.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/imports_placement.log. The default script log is outside the repository. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make imports_placement help
Example: make imports_placement DETACH=
Example: make imports_placement DETACH=1 LOG_DIR="launch logs" LOG_FILE=report-launch.log
endef

# Contract: Store literal help for imports_scanner. Read only through the Make value function.
override define HELP_PAGE_imports_scanner
Target: imports_scanner
Purpose: Print scanned files and unique top-level module names from absolute Python imports in any scope. Include .py files directly under the repository root and recursively under Scripts, even if untracked. Skip relative imports. Unreadable files and parse errors contribute no names. Results include standard library and local modules. No dependency manifest is written or package installed by this script.
Invocation: make imports_scanner
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/imports_scanner.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/imports_scanner.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/imports_scanner.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker has no YAML settings. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Provide readable UTF-8 Python files. The scan omits sibling trees such as utils and tests.
Outputs: Read the file count, paths and sorted module list in console output or the log. No JSON report.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ./Logs/imports_scanner.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/imports_scanner.log. The defaults collide. Startup may erase prior output and mirrored lines can appear twice. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make imports_scanner help
Example: make imports_scanner DETACH=
Example: make imports_scanner DETACH=1 LOG_DIR="launch logs" LOG_FILE=report-launch.log
endef

# Contract: Store literal help for main. Read only through the Make value function.
override define HELP_PAGE_main
Target: main
Purpose: Train and evaluate baseline classifiers on the datasets selected in main.py.
Invocation: make main
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./main.py. Detached runs use -m utils.detached launch with a log path and ./main.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./main.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected script options, subcommands, positional inputs or flag abbreviations.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. Linux provider selection also checks telegram.enabled there. In the selected evaluation file, telegram.enabled controls notifications and telegram.verify_env controls environment verification (both boolean, default true). Service setup failure can suppress delivery. The models section does not select baseline classifiers.
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: DATASETS in main.py selects Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv and Feature_Analysis/Genetic_Algorithm_Results.txt under that dataset directory. Strict provenance rejects this legacy feature list even when present because the training population is unknown. Compatibility mode warns and continues without feature selection if the list is missing.
Outputs: Dataset Results directories hold classification reports, extended metrics and summaries.
Side effects: Creates the log directory, clears the terminal and may provision Linux services, send Telegram notifications, record provenance and restart after OOM. Training can consume substantial CPU and memory. Successful evaluation can play a local completion sound on exit. Detached launch success does not establish training success.
Logs: The application opens ./Logs/main.log, clearing it on the initial attempt. Unix detached output also opens LOG_DIR/LOG_FILE for append (defaults ./Logs and main.log). Use a distinct LOG_FILE name to separate these streams. These variables do not relocate the application log.
Common errors: Check interpreter paths, terminal settings, service preparation, input files and label selection. Make reports failed recipes. Inspect detached logs for later errors.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before operational startup.
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from the script and its arguments
  Usage: Last value wins. Surrounding whitespace is stripped. Quote spaces.
  YAML: None for the baseline worker title
  Precedence: CLI then generated name.
  Parser default: null
--config CONFIG  YAML configuration for classification, provenance, OOM and Telegram
  Optional / store value / values per occurrence 1
  Values: Existing YAML mapping file, use .yaml or .yml for recovery settings
  Default: config.yaml in the working directory if present, otherwise built-in defaults
  Usage: Last path wins. Quote spaces. Other extensions bypass primary-process supervision.
  YAML: Selects the configuration file
  Precedence: Explicit CLI path then local discovery.
  Parser default: null
--target-column TARGET_COLUMN  Override dataset.target_column
  Optional / store value / values per occurrence 1
  Values: Exact nonblank column name in the input
  Default: Last column, rejecting ambiguous label candidates
  Usage: Last value wins. An explicit name scopes results to that target.
  YAML: dataset.target_column, null for detection. dataset.label_candidates guides detection.
  Precedence: CLI then YAML then detection.
  Parser default: null
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: main.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides main, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: main.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: main.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: main.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: main.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: main.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: main.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides main, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make main
Example: make main ARGS='--config "profiles/local run.yaml" --target-column Label'
Example: make main DETACH=1 LOG_FILE=baseline-launch.log ARGS=--oom-max-restart-attempts=2
endef

# Contract: Store literal help for pca. Read only through the Make value function.
override define HELP_PAGE_pca
Target: pca
Purpose: Compare PCA component counts using training folds. Select by mean weighted F1 across folds, then evaluate only the winner on the 20 percent holdout.
Invocation: make pca
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./pca.py. Detached runs use -m utils.detached launch with a log path and ./pca.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./pca.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected arguments, subcommands or positional inputs. Use the spellings from utils.pca_cli.build_cli_parser. The evaluator is a 100-tree random forest regardless of pca.model.estimator.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. The option defaults below are built in. config.yaml.example supplies pca.execution.dataset_path and sets pca.dimensionality.n_components_list to 8, 16, 24, 32, 48, 64, 128. Root execution.play_sound defaults to false. telegram.enabled and telegram.verify_env default to true. With verification off, complete environment credentials can replace the repository .env file.
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: Provide one labeled CSV with unique headers and numeric predictors. Retain at least two classes and enough rows per class for the stratified split and requested training folds.
Outputs: Training-v1 stores a CSV report with a .selection.json receipt and attempts a PNG table. Models contains PCA pickles, fitted classifiers and optional scalers with matching receipts. Keep these together. Supervised retries can reuse verified component checkpoints from .oom_recovery when the input, settings, code identity and supervising run match.
Side effects: Creates log and output directories, clears the terminal and checks table rendering, which may install Chromium. Can prepare Linux services, start worker processes, record provenance, send Telegram messages, restart after OOM and play a sound on exit. Detached startup does not confirm completion.
Logs: The worker appends to paths.logs_dir/pca.log (default ./Logs/pca.log). An initial unsupervised launch clears it first if logging.clean is true (default). Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and pca.log). Choose a distinct LOG_FILE to separate streams. Make log settings do not relocate the worker log.
Common errors: Check the CSV path, target, class counts, component limits and available memory. Use a separate --results_dir for incompatible selection evidence. Never edit live checkpoints.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Display usage and exit during parsing.
--config CONFIG  Path to config.yaml (overrides auto-detection)
  Optional / store value / values per occurrence 1
  Values: Path to a YAML mapping
  Default: Worker and provenance look beside pca.py for config.yaml then config.yaml.example, then use defaults
  Usage: Last value wins. The supervisor checks only config.yaml in the working directory by default. An explicitly selected existing file without a .yaml or .yml suffix (case insensitive) disables OOM supervision.
  YAML: None
  Precedence: A nonempty path replaces discovery. Resolve relative to the working directory. Missing files fail.
  Parser default: null
  Converter: builtins.str
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Requires setproctitle. The parser applies this title and removes it from the returned settings.
  YAML: process_name, runtime.process_name, execution.process_name or pca.process_name
  Precedence: After merging, main replaces the CLI title for itself and pool workers with the first configured name in that order or the generated title.
  Parser default: null
  Converter: builtins.str
--dataset_path DATASET_PATH  Path to the CSV dataset file
  Optional / store value / values per occurrence 1
  Values: Readable labeled CSV file path
  Default: Unset. Supply a path by CLI or YAML
  Usage: Last value wins. Quote spaces. Use an absolute path or a path relative to the working directory.
  YAML: pca.execution.dataset_path
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--n_components N_COMPONENTS  Single number of PCA components to test (overrides n_components_list)
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 8 for the scalar setting only. The list drives the sweep
  Usage: Last value wins. Replace the scalar and list with one count. Even a malformed --n_components_list is ignored.
  YAML: pca.dimensionality.n_components and pca.dimensionality.n_components_list
  Precedence: An explicit single count wins in either order. A YAML scalar alone leaves the list intact.
  Parser default: null
  Converter: builtins.int
--n_components_list N_COMPONENTS_LIST  Comma-separated list of PCA component counts to test
  Optional / store value / values per occurrence 1
  Values: Comma-separated positive integers or YAML list of positive integers
  Default: 8, 16, 32, 64
  Usage: Last value wins. Trim CLI entries and skip empty fields. Keep first occurrences in order. Drop counts exceeding the row count or retained predictor count of any training fold. At least one count must survive.
  YAML: pca.dimensionality.n_components_list
  Precedence: --n_components then CLI list then YAML list then default. The scalar setting must still be positive.
  Parser default: null
  Converter: builtins.str
--random_state RANDOM_STATE  Random seed for reproducibility (overrides config)
  Optional / store value / values per occurrence 1
  Values: Integer seed from 0 to 4294967295 for fitting and splitting
  Default: 42
  Usage: Last value wins. Zero is explicit. Seed the 80/20 split, shuffled folds, PCA and random forest.
  YAML: pca.model.random_state
  Precedence: CLI then YAML then default. A YAML null also selects 42.
  Parser default: null
  Converter: builtins.int
--scale_data  Enable scaling (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Fit StandardScaler separately on each training fold and on the full training partition.
  YAML: pca.preprocessing.scale_data
  Precedence: The last switch in this pair wins. Omit both to retain YAML or the default.
  Parser default: null
  Constant: true
--no-scale_data  Disable scaling (overrides config)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Scaling enabled
  Usage: Skip StandardScaler and scaler export. PCA still centers the predictors.
  YAML: pca.preprocessing.scale_data
  Precedence: The last switch in this pair wins. Omit both to retain YAML or the default.
  Parser default: true
  Constant: false
--remove_zero_variance  Remove zero-variance features (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Drop constant predictors using each fitting partition before scaling. Keep at least one predictor.
  YAML: pca.preprocessing.remove_zero_variance
  Precedence: The last switch in this pair wins. Omit both to retain YAML or the default.
  Parser default: null
  Constant: true
--no-remove_zero_variance  Do not remove zero-variance features (overrides config)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Removal enabled
  Usage: Retain constant numeric predictors in each fit.
  YAML: pca.preprocessing.remove_zero_variance
  Precedence: The last switch in this pair wins. Omit both to retain YAML or the default.
  Parser default: true
  Constant: false
--max_workers MAX_WORKERS  Number of parallel workers (overrides config)
  Optional / store value / values per occurrence 1
  Values: Integer, parsed but ignored
  Default: Automatic pool sizing
  Usage: Last value wins. main passes None regardless of this value. Use --cpu_processes to cap the pool.
  YAML: None
  Precedence: No configuration override.
  Parser default: null
  Converter: builtins.int
--n_folds N_FOLDS  Number of CV folds (overrides config.cross_validation.n_folds)
  Optional / store value / values per occurrence 1
  Values: Integer >= 2
  Default: 10
  Usage: Last value wins. Stratified CV needs at least this many training rows per class and at least two classes. Evaluate only the highest CV F1 projection on the holdout. Ties favor fewer components.
  YAML: pca.cross_validation.n_folds
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--n_jobs N_JOBS  Number of parallel jobs for estimators/CV (-1 uses all cores)
  Optional / store value / values per occurrence 1
  Values: Nonzero integer for the random forest, -1 uses all available CPUs
  Default: -1 in the main process
  Usage: Last value wins. Forked workers inherit the configured global. Freshly spawned workers use -1 for a pool of one and 1 for larger pools. CV folds run in sequence inside each component job.
  YAML: pca.multiprocessing.n_jobs
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--cpu_processes CPU_PROCESSES  Number of CPU processes for multiprocessing (overrides config.multiprocessing.cpu_processes)
  Optional / store value / values per occurrence 1
  Values: Positive integer for pool execution
  Default: 1
  Usage: Last value wins. Cap the smaller of the retained count list length and CPU count. One component runs sequentially. A nonpositive pool size can trigger sequential fallback.
  YAML: pca.multiprocessing.cpu_processes
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--caching_enabled CACHING_ENABLED  Enable/disable caching (true/false). Overrides config.caching.enabled
  Optional / store value / values per occurrence 1
  Values: CLI string or YAML boolean
  Default: True
  Usage: Last value wins. Only 1, true, yes and y enable it, ignoring case without trimming. Every other string is false. The setting contributes to recovery identity but does not gate model export or component checkpoints.
  YAML: pca.caching.enabled
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: utils.pca_cli.cache_enabled
--pickle_protocol PICKLE_PROTOCOL  Pickle protocol (0-5) to use when caching
  Optional / store value / values per occurrence 1
  Values: Integer protocol 0 to 5 on Python 3.12
  Default: 4
  Usage: Last value wins. Zero is explicit. Used for PCA pickle and joblib exports even with caching disabled. Component checkpoints always use protocol 4.
  YAML: pca.caching.pickle_protocol
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--verbose  Enable verbose output (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Print additional diagnostics and individual component results.
  YAML: pca.execution.verbose
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--skip_train_if_model_exists  Skip training if exported model exists (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. On the initial attempt require a matching report and verified PCA, classifier and applicable scaler artifacts for every retained count. Supervised retries use component checkpoints instead.
  YAML: pca.execution.skip_train_if_model_exists
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--results_dir RESULTS_DIR  Override results directory for PCA exports (overrides config.pca.export.results_dir)
  Optional / store value / values per occurrence 1
  Values: Writable directory path
  Default: Feature_Analysis/PCA
  Usage: Last value wins. Expand ~ and resolve relative paths against the CSV directory. Append Training-v1/<24-character digest of the CSV filename>/. Models holds fitted artifacts and .oom_recovery holds supervised checkpoints under this run directory.
  YAML: pca.export.results_dir
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--results_filename RESULTS_FILENAME  Override results filename for PCA exports (overrides config.pca.export.results_filename)
  Optional / store value / values per occurrence 1
  Values: Nonempty .csv basename without directories, extension case insensitive
  Default: PCA_Results.csv
  Usage: Last value wins. Write the report in the training directory. Keep its .selection.json receipt. Supervised exports require timestamp in pca.export.results_csv_columns.
  YAML: pca.export.results_filename
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--target-column TARGET_COLUMN  Exact target name overriding dataset.target_column
  Optional / store value / values per occurrence 1
  Values: Exact nonblank column name
  Default: Final column subject to dataset.label_candidates and ambiguity checks
  Usage: Last value wins. Use the raw header before preprocessing. Quote names containing spaces.
  YAML: dataset.target_column
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: pca.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides pca, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: pca.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides pca, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: pca.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides pca, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: pca.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides pca, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: pca.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides pca, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: pca.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides pca, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: pca.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides pca, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make pca ARGS='--dataset_path "data set/sample.csv" --target-column Class --n_components 2'
Example: make pca ARGS='--config projection.yaml --n_components_list 2,4,8 --n_jobs -1 --no-scale_data'
Example: make pca DETACH=1 LOG_FILE=projection-launch.log ARGS=--config=projection.yaml
endef

# Contract: Store literal help for readme_committer. Read only through the Make value function.
override define HELP_PAGE_readme_committer
Target: readme_committer
Purpose: Warning! Configured runs can rewrite README.md, create Git commits and run git push. FILE_PATH defaults to ./README.md relative to the working directory. START_SECTION and END_SECTION default to empty, so marker validation stops before rewriting or Git. Use exact level-two heading names without leading hashes, in document order. The first matches bound an inclusive range. The script removes that range, then restores it top to bottom with two newlines as SECTION_SEPARATOR. It runs git add and git commit for each level-three subsection or whole unsplit section with COMMIT_PREFIX 'DOCS: Adding the' and waits three seconds after each level-two section. Unrelated staged changes can enter commits. Verify authorization, backups, branch, clean index, hooks and upstream first. Failure can leave partial edits or history without rollback.
Invocation: make readme_committer
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/readme_sections_committer.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/readme_sections_committer.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/readme_sections_committer.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker has no YAML settings. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Back up README.md. Configured runs require write access, Git on PATH, an authorized branch, configured identity and push access. Check heading matches, including lines inside code fences.
Outputs: Empty markers can yield a validation message and a successful exit without commits. After a configured run inspect the document, index, history and remote before retrying.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ./Logs/readme_sections_committer.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/readme_sections_committer.log. The defaults collide. Startup may erase prior output and mirrored lines can appear twice. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make readme_committer help
Example: make readme_committer DETACH=
endef

# Contract: Store literal help for reproduction-package. Read only through the Make value function.
override define HELP_PAGE_reproduction-package
Target: reproduction-package
Purpose: Create and read back a private reviewer ZIP from approved checkout files.
Invocation: make reproduction-package
Unix: python3 -B -W error -m Scripts.reproduction reproduction-package
Windows: Unsupported
Prerequisites: No Make prerequisites or automatic installs. Use the repository root, Python with PyYAML and POSIX directory descriptors and no-follow opens. Packaging also requires hard links.
Presets: Make supplies reproduction-package as the required action. No extra flags. Do not repeat the action.
Make variables: PYTHON_CMD selects one executable, default python3 on Unix. The unsupported Windows recipe tries python. Set it outside ARGS. Neither VENV nor PYTHON selects this interpreter. Runs in the foreground with bytecode writes disabled and warnings treated as errors. DETACH has no effect. Make freezes and exports literal ARGS without inserting them into the recipe.
Environment: PATH locates a bare executable. HOME affects ~ expansion. Command-line ARGS replaces inherited ARGS, default empty. Python appends the POSIX shlex.split words after the recipe arguments.
YAML: Repository config.yaml or --config. Use a mapping or null. Only reproduction may start with that prefix. Unknown reproduction or provenance fields and duplicate keys fail. Benchmark settings do not apply. The bundled config.yaml uses a fixed demo profile.
Precedence: CLI options in ARGS override the selected YAML file, then built-in defaults apply. Use full names. Ask for -h or --help alone in command-line ARGS for offline Make help.
Inputs: Both actions read Scripts/reviewer.sha256, Scripts/reviewer.md and the pinned files. Choose an unused ZIP path.
Outputs: Success prints JSON with the pinned source commit, SHA-256, member count and extraction status. The archive includes SOURCE.json, SHA256SUMS and a nested results.zip.
Side effects: Publish locally by linking a private temporary file without replacing an existing archive. Both actions record provenance by default. No upload occurs. Review manually before distribution.
Logs: JSON on stdout, diagnostics on stderr. No Make log or background launcher.
Common errors: Check quoting, permissions, source pins and separate paths. Treat any byte or metadata mismatch as a failed verification. Do not distribute failed or partial output.
Quoting: In a POSIX shell, single-quote the ARGS assignment value and double-quote paths with spaces inside. Separate options with spaces. Omit a standalone -- separator. Unbalanced quotes fail.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / positional arguments
{reproduction-package,reproduction-verify}  Create or verify the fixed local reviewer package.
  Required / store value / values per occurrence 1
  Values: One exact action name
  Default: Required
  Usage: Supply once. reproduction-package writes a new ZIP and reads it back. reproduction-verify checks an existing ZIP and can extract verified content. Both rebuild expected bytes from pinned checkout files and compare the entire archive.
  YAML: None
  Precedence: Make supplies its target name. Do not add another action in ARGS.
  Choices: "reproduction-package", "reproduction-verify"
  Parser default: null
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone or with an action.
  YAML: None
  Precedence: Exit before artifact access.
--config CONFIG  Select a YAML profile instead of config.yaml
  Optional / append / values per occurrence 1
  Values: Readable UTF-8 YAML file path
  Default: Repository config.yaml if present, otherwise built-in defaults
  Usage: Repeat only with identical text. Quote paths containing spaces. An explicit file must exist. Relative paths use the working directory. The loader does not expand a literal ~ here. Empty or null YAML uses defaults.
  YAML: No selector key. Use reproduction and provenance mappings.
  Precedence: The explicit file replaces the default profile. CLI options override the selected settings.
  Parser default: null
--reproduction-archive REPRODUCTION_ARCHIVE  Reviewer ZIP (default ~/.local/state/ddos-detector/reviewer-v1.zip)
  Optional / append / values per occurrence 1
  Values: File path ending in lowercase .zip
  Default: ~/.local/state/ddos-detector/reviewer-v1.zip
  Usage: Repeat only with identical text. Quote paths containing spaces. The worker expands ~. Use printable nonblank paths outside the checkout, never its ancestors. Avoid links and .. components. Keep the archive, extraction directory and enabled provenance directory separate without nesting. Packaging creates parents and refuses overwrite. Verification requires a regular file with one link. The read limit is 8 MiB.
  YAML: reproduction.archive
  Precedence: CLI then YAML then built-in path.
  Parser default: null
--reproduction-extract REPRODUCTION_EXTRACT  New directory for verified files (default none)
  Optional / append / values per occurrence 1
  Values: New directory path, YAML null disables extraction
  Default: No extraction
  Usage: Repeat only with identical text. Quote paths containing spaces. The worker expands ~. Use printable nonblank paths outside the checkout, never its ancestors. Avoid links and .. components. Keep the archive, extraction directory and enabled provenance directory separate without nesting. Only reproduction-verify accepts this flag. After an exact match, create parents and a new directory, write trusted members and audit the tree. The nested results.zip stays packed. Failure can leave partial output.
  YAML: reproduction.extract
  Precedence: Verification uses CLI then YAML then default. Packaging ignores the YAML extraction path.
  Parser default: null
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Both actions write local attempt records, including on verification. A failed operation can leave evidence. Conflicts with --disable-provenance.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip attempt records only. Archive and source checks still apply. Conflicts with --enable-provenance.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled. Use printable nonblank paths outside the checkout, never its ancestors. Avoid links and .. components. Keep the archive, extraction directory and enabled provenance directory separate without nesting. Disabling recording skips provenance writes.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Validated even when recording is off. Both policies require identical archive bytes. This command does not use the policy to select or relax checks.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make reproduction-package help
Example: make reproduction-package ARGS='--reproduction-archive "~/review files/package.zip"'
endef

# Contract: Store literal help for reproduction-verify. Read only through the Make value function.
override define HELP_PAGE_reproduction-verify
Target: reproduction-verify
Purpose: Require an exact match to the approved reviewer ZIP before any optional extraction.
Invocation: make reproduction-verify
Unix: python3 -B -W error -m Scripts.reproduction reproduction-verify
Windows: Unsupported
Prerequisites: No Make prerequisites or automatic installs. Use the repository root, Python with PyYAML and POSIX directory descriptors and no-follow opens. Packaging also requires hard links.
Presets: Make supplies reproduction-verify as the required action. No extra flags. Do not repeat the action.
Make variables: PYTHON_CMD selects one executable, default python3 on Unix. The unsupported Windows recipe tries python. Set it outside ARGS. Neither VENV nor PYTHON selects this interpreter. Runs in the foreground with bytecode writes disabled and warnings treated as errors. DETACH has no effect. Make freezes and exports literal ARGS without inserting them into the recipe.
Environment: PATH locates a bare executable. HOME affects ~ expansion. Command-line ARGS replaces inherited ARGS, default empty. Python appends the POSIX shlex.split words after the recipe arguments.
YAML: Repository config.yaml or --config. Use a mapping or null. Only reproduction may start with that prefix. Unknown reproduction or provenance fields and duplicate keys fail. Benchmark settings do not apply. The bundled config.yaml uses a fixed demo profile.
Precedence: CLI options in ARGS override the selected YAML file, then built-in defaults apply. Use full names. Ask for -h or --help alone in command-line ARGS for offline Make help.
Inputs: Both actions read Scripts/reviewer.sha256, Scripts/reviewer.md and the pinned files. Supply the existing ZIP or use the default path.
Outputs: Success prints JSON with the pinned source commit, SHA-256, member count and extraction status. The archive includes SOURCE.json, SHA256SUMS and a nested results.zip.
Side effects: The archive stays unchanged. Check reproduction.extract before running as YAML can request writes. Both actions record provenance by default. No upload occurs. Review manually before distribution.
Logs: JSON on stdout, diagnostics on stderr. No Make log or background launcher.
Common errors: Check quoting, permissions, source pins and separate paths. Treat any byte or metadata mismatch as a failed verification. Do not distribute failed or partial output.
Quoting: In a POSIX shell, single-quote the ARGS assignment value and double-quote paths with spaces inside. Separate options with spaces. Omit a standalone -- separator. Unbalanced quotes fail.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / positional arguments
{reproduction-package,reproduction-verify}  Create or verify the fixed local reviewer package.
  Required / store value / values per occurrence 1
  Values: One exact action name
  Default: Required
  Usage: Supply once. reproduction-package writes a new ZIP and reads it back. reproduction-verify checks an existing ZIP and can extract verified content. Both rebuild expected bytes from pinned checkout files and compare the entire archive.
  YAML: None
  Precedence: Make supplies its target name. Do not add another action in ARGS.
  Choices: "reproduction-package", "reproduction-verify"
  Parser default: null
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone or with an action.
  YAML: None
  Precedence: Exit before artifact access.
--config CONFIG  Select a YAML profile instead of config.yaml
  Optional / append / values per occurrence 1
  Values: Readable UTF-8 YAML file path
  Default: Repository config.yaml if present, otherwise built-in defaults
  Usage: Repeat only with identical text. Quote paths containing spaces. An explicit file must exist. Relative paths use the working directory. The loader does not expand a literal ~ here. Empty or null YAML uses defaults.
  YAML: No selector key. Use reproduction and provenance mappings.
  Precedence: The explicit file replaces the default profile. CLI options override the selected settings.
  Parser default: null
--reproduction-archive REPRODUCTION_ARCHIVE  Reviewer ZIP (default ~/.local/state/ddos-detector/reviewer-v1.zip)
  Optional / append / values per occurrence 1
  Values: File path ending in lowercase .zip
  Default: ~/.local/state/ddos-detector/reviewer-v1.zip
  Usage: Repeat only with identical text. Quote paths containing spaces. The worker expands ~. Use printable nonblank paths outside the checkout, never its ancestors. Avoid links and .. components. Keep the archive, extraction directory and enabled provenance directory separate without nesting. Packaging creates parents and refuses overwrite. Verification requires a regular file with one link. The read limit is 8 MiB.
  YAML: reproduction.archive
  Precedence: CLI then YAML then built-in path.
  Parser default: null
--reproduction-extract REPRODUCTION_EXTRACT  New directory for verified files (default none)
  Optional / append / values per occurrence 1
  Values: New directory path, YAML null disables extraction
  Default: No extraction
  Usage: Repeat only with identical text. Quote paths containing spaces. The worker expands ~. Use printable nonblank paths outside the checkout, never its ancestors. Avoid links and .. components. Keep the archive, extraction directory and enabled provenance directory separate without nesting. Only reproduction-verify accepts this flag. After an exact match, create parents and a new directory, write trusted members and audit the tree. The nested results.zip stays packed. Failure can leave partial output.
  YAML: reproduction.extract
  Precedence: Verification uses CLI then YAML then default. Packaging ignores the YAML extraction path.
  Parser default: null
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Both actions write local attempt records, including on verification. A failed operation can leave evidence. Conflicts with --disable-provenance.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip attempt records only. Archive and source checks still apply. Conflicts with --enable-provenance.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled. Use printable nonblank paths outside the checkout, never its ancestors. Avoid links and .. components. Keep the archive, extraction directory and enabled provenance directory separate without nesting. Disabling recording skips provenance writes.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Validated even when recording is off. Both policies require identical archive bytes. This command does not use the policy to select or relax checks.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make reproduction-verify help
Example: make reproduction-verify ARGS='--reproduction-archive "~/review files/package.zip" --reproduction-extract "~/review files/unpacked"'
endef

# Contract: Store literal help for rfe. Read only through the Make value function.
override define HELP_PAGE_rfe
Target: rfe
Purpose: Select predictors by recursive feature elimination. Fit scaling and selection on training data only. Evaluate the final random forest on the 20 percent holdout.
Invocation: make rfe
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./rfe.py. Detached runs use -m utils.detached launch with a log path and ./rfe.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./rfe.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected options, subcommands or positional inputs. Use the full spellings from utils.rfe_cli.build_cli_parser. The feature count applies per fit.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation and provider selection consult repository config.yaml independently of --config. The supervisor reads recovery settings before the worker merges rfe and dataset settings. Root telegram.enabled can affect service setup. The worker still defaults to checking the repository .env file. Neither logging.clean nor paths.logs_dir controls the RFE worker log.
Precedence: Command-line Make assignments override recipe defaults. See each option for CLI and YAML priority.
Inputs: Supply one labeled CSV with unique headers, numeric predictors and at least two training classes after cleaning and splitting. Each fit needs a varying predictor.
Outputs: Training-v1 holds the CSV report, .selection.json receipts and optional PNG table. Models contains the classifier, scaler, selected features and parameters. CV can also write .rfe_folds_meta.json dashboard records. Supervised retries can reuse verified folds and the matching final model bundle.
Side effects: Creates log and output directories, clears the terminal and checks table rendering, which may install Chromium. Can prepare Linux services, send Telegram messages, record provenance and restart after OOM. Successful runs can play a sound on exit outside Windows regardless of execution.play_sound. Detached startup does not confirm completion.
Logs: The worker clears ./Logs/rfe.log on the initial unsupervised attempt and appends otherwise. Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and rfe.log). Choose a distinct LOG_FILE to separate streams. Make log settings do not relocate the worker log.
Common errors: Check target spelling, class counts, selection settings, output permissions and available memory. Keep receipts with their artifacts and never edit active checkpoints. Inspect detached logs for failures.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Display usage and exit during parsing.
--config CONFIG  Choose the configuration file for recursive feature elimination.
  Optional / store value / values per occurrence 1
  Values: Path to a YAML mapping
  Default: Worker and provenance look beside rfe.py for config.yaml then config.yaml.example, then use defaults
  Usage: Last value wins. Resolve relative paths from the working directory. The supervisor checks only config.yaml there by default. An existing explicit file outside .yaml or .yml (case insensitive) disables OOM supervision.
  YAML: None
  Precedence: A nonempty path replaces discovery. A missing file leaves worker defaults. Without an rfe section, the worker treats the whole mapping as rfe. Keep dataset and recovery keys at their documented paths. Only rfe and selected dataset keys reach the merged configuration. Worker Telegram setup therefore defaults to enabled with .env verification even when root telegram settings say otherwise.
  Parser default: null
  Converter: builtins.str
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Requires setproctitle. Parsing applies the title and removes it from the CLI settings.
  YAML: rfe.process_name
  Precedence: After merging, the worker replaces the CLI title with the configured name or a generated title. Root process_name is discarded when an rfe section exists.
  Parser default: null
  Converter: builtins.str
--dataset_path DATASET_PATH  Select the input CSV for training and holdout evaluation.
  Optional / store value / values per occurrence 1
  Values: Readable labeled CSV path with unique headers and numeric predictors
  Default: Unset. config.yaml.example supplies ./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv
  Usage: Last value wins. Supply a path by CLI or YAML. Quote spaces. Relative paths use the working directory.
  YAML: rfe.execution.dataset_path
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--n_features_to_select N_FEATURES_TO_SELECT  Set the selection count per fit. The final count can differ.
  Optional / store value / values per occurrence 1
  Values: Positive integer or YAML null for all eligible predictors
  Default: 10
  Usage: Last value wins. Cap each fit at its number of varying numeric predictors. With CV, keep features supported by a strict majority of folds. Only if none qualify, use mean rank to choose up to the requested count.
  YAML: rfe.selection.n_features_to_select
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--step STEP  Remove up to this many low-ranked predictors per elimination round.
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 1
  Usage: Last value wins. Stop at the selection count. A single remaining predictor needs no elimination.
  YAML: rfe.selection.step
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--estimator ESTIMATOR  Use a 100-tree random forest for selection, fold evaluation and the final classifier.
  Optional / store value / values per occurrence 1
  Values: String containing random (case insensitive)
  Default: random_forest
  Usage: Last value wins. Empty string or YAML null also selects random_forest. Other names fail at selection.
  YAML: rfe.model.estimator
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--random_state RANDOM_STATE  Seed the holdout split, shuffled training folds and random forests.
  Optional / store value / values per occurrence 1
  Values: Integer from 0 to 4294967295
  Default: 42
  Usage: Last value wins. Zero is explicit. Stratify the 80/20 split when feasible, otherwise split without stratification.
  YAML: rfe.model.random_state
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--n_folds N_FOLDS  Limit the number of stratified training folds.
  Optional / store value / values per occurrence 1
  Values: Integer >= 2
  Default: 10
  Usage: Last value wins. Cap folds at the smallest training class size. If it is one, select once on the training partition without CV. Evaluate the final classifier on the reserved holdout.
  YAML: rfe.cross_validation.n_folds
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--n_jobs N_JOBS  Set parallel jobs inside each random forest.
  Optional / store value / values per occurrence 1
  Values: Nonzero integer for fitting, -1 uses all available CPUs
  Default: -1
  Usage: Last value wins. Configuration accepts zero but forest fitting rejects it. RFE processes folds sequentially.
  YAML: rfe.multiprocessing.n_jobs
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--cpu_processes CPU_PROCESSES  Record the CPU process setting without changing RFE parallelism.
  Optional / store value / values per occurrence 1
  Values: Positive integer
  Default: 1
  Usage: Last value wins. Validated and included in recovery identity. It does not create a process pool.
  YAML: rfe.multiprocessing.cpu_processes
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--caching_enabled CACHING_ENABLED  Set the caching value included in recovery identity.
  Optional / store value / values per occurrence 1
  Values: CLI string or YAML boolean
  Default: True
  Usage: Last value wins. Only 1, true, yes and y enable it, ignoring case without trimming. All other strings are false. Disabling it does not stop model exports, reuse checks or supervised fold checkpoints.
  YAML: rfe.caching.enabled
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: utils.rfe_cli.cache_enabled
--pickle_protocol PICKLE_PROTOCOL  Record a protocol in recovery settings without changing serialization.
  Optional / store value / values per occurrence 1
  Values: Integer from 0 to 5
  Default: 4
  Usage: Last value wins. Zero is explicit. Joblib exports use their own default and fold checkpoints use JSON.
  YAML: rfe.caching.pickle_protocol
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--verbose  Print extra diagnostics, including CV metrics and feature ranks.
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. The worker logs to ./Logs/rfe.log even when quiet. An initial unsupervised launch truncates it. Supervised launches and retries append.
  YAML: rfe.execution.verbose
  Precedence: The switch enables diagnostics. Omit it to retain YAML or the default.
  Parser default: false
  Constant: true
--skip_train_if_model_exists  Try to reuse the final classifier, scaler, feature list and parameters.
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Selection still runs. Check the newest matching model by modification time. Missing models trigger training. Conflicting selection evidence or selected features fail. Supervised retries only reuse verified bundles from the same recovery identity.
  YAML: rfe.execution.skip_train_if_model_exists
  Precedence: The switch requests reuse. Omit it to retain YAML or the default.
  Parser default: false
  Constant: true
--results_dir RESULTS_DIR  Override results directory for RFE exports (overrides config.rfe.export.results_dir)
  Optional / store value / values per occurrence 1
  Values: Nonempty writable directory path
  Default: Feature_Analysis/RFE
  Usage: Last value wins. Resolve relative paths under the CSV directory. Use an absolute path instead of a literal ~. Append Training-v1/<24-character digest of the CSV filename>/. Models holds the fitted bundle. Supervised runs store fold checkpoints under .oom_recovery. Retries verify the input, script, settings, selection and supervising run. Use a separate directory for incompatible reports.
  YAML: rfe.export.results_dir
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--results_filename RESULTS_FILENAME  Override results filename for RFE exports (overrides config.rfe.export.results_filename)
  Optional / store value / values per occurrence 1
  Values: Nonempty .csv basename without directories, extension case insensitive
  Default: RFE_Results.csv
  Usage: Last value wins. Merge compatible report rows and attempt a PNG table. Keep .selection.json receipts. Supervised runs require timestamp in the nonempty rfe.export.results_csv_columns list.
  YAML: rfe.export.results_filename
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--target-column TARGET_COLUMN  Classification target (overrides dataset.target_column)
  Optional / store value / values per occurrence 1
  Values: Exact nonblank raw column name
  Default: Final column subject to dataset.label_candidates and ambiguity checks
  Usage: Last value wins. Quote spaces. Keep at least two classes in the training partition after cleaning.
  YAML: dataset.target_column
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: rfe.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides rfe, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: rfe.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides rfe, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: rfe.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides rfe, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: rfe.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides rfe, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: rfe.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides rfe, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: rfe.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides rfe, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: rfe.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides rfe, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make rfe ARGS='--dataset_path "data set/sample.csv" --target-column Class --n_features_to_select 5'
Example: make rfe ARGS='--config elimination.yaml --step 2 --n_folds 5 --n_jobs -1'
Example: make rfe DETACH=1 LOG_FILE=elimination-launch.log ARGS=--config=elimination.yaml
endef

# Contract: Store literal help for services-setup. Read only through the Make value function.
override define HELP_PAGE_services-setup
Target: services-setup
Purpose: Provision configured user services without launching or replaying experiments.
Invocation: make services-setup
Unix: venv/bin/python3 -m utils.service_setup. Only Linux provisions services. Other systems report SKIP.
Windows: venv/Scripts/python.exe -m utils.service_setup. Reports SKIP after imports.
Prerequisites: GNU Make at the repository root. No prerequisites. Supply an environment with dependencies.
Presets: Default setup only. No prepare-experiment, run-experiment or run-telegram command. Neither --role nor --env-file is forwarded. See utils.service_cli.build_cli_parser via python -B -m utils.service_setup --help.
Make variables: VENV selects the environment directory and defaults to venv. PYTHON selects the executable and defaults to VENV/bin/python3 on Unix or VENV/Scripts/python.exe on Windows. ARGS is not forwarded. OS selects the platform. PYTHON_CMD is unused.
Environment: Under absolute XDG_CONFIG_HOME (default ~/.config), ddos-telegram/authority.env selects relay, producer.env selects producer and local.env selects local delivery. Local excludes distributed roles. Without explicit providers, checkout .env can select local, routed, peer or first-start delivery. For boot or service state, use XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. Require an absolute path. A conflict with an existing host binding blocks setup. Provider settings do not redirect XDG_CONFIG_HOME.
YAML: Linux reads repository config.yaml only. Missing file means SKIP. telegram.enabled (boolean, default true) gates Telegram independently of boot installation. execution.boot_recovery.policy defaults to auto and follows execution.oom_recovery.enabled (default true). enabled requests boot even without OOM recovery. disabled conflicts with active OOM restart. boot_recovery.backend accepts auto (default), systemd or cron.
Precedence: Command-line Make assignments override ordinary Makefile defaults and inherited settings. Keep PYTHON inside the chosen environment. An explicit PYTHON overrides the path computed from VENV. Per-script boot_recovery and oom_recovery override execution keys. stacking.oom_recovery.enabled overrides stacking.auto_restart_on_oom (default true), which overrides the shared flag. Conflicting explicit boot backends block setup.
Inputs: Linux needs a YAML mapping and private owned providers (0600, no symlinks) for notifications.
Outputs: Read JSON status. SKIP or Telegram NOT CONFIGURED can succeed. Blocked setup fails Make.
Side effects: Can register hosts, write credentials and state, configure user systemd or boot cron, enable lingering and start Telegram services via systemd. Uses network as needed. Retains boot pauses.
Common errors: Check provider ownership, conflicting routing, absolute state paths and user service availability.
Quoting: Quote paths containing spaces as one assignment, for example VENV="local tools". Keep flags out of paths.
Arguments
No script arguments are accepted.
Example: make services-setup
Example: make services-setup VENV="local tools"
endef

# Contract: Store literal help for stacking. Read only through the Make value function.
override define HELP_PAGE_stacking
Target: stacking
Purpose: Evaluate classifiers with configured methods and optional ensemble and AutoML searches.
Invocation: make stacking
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./stacking.py. Detached runs use -m utils.detached launch with a log path and ./stacking.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./stacking.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: No injected flags. Pass only ARGS to stacking.py. Omission of --test-augmentation replaces execution.test_data_augmentation with false even when YAML enables it. Use stacking-full for a verbose combined comparison with the regular ensemble and AutoML disabled by preset.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. The worker reads --config or config.yaml beside stacking.py over built-in defaults. With defaults, all stacking.methods are enabled, stacking.combined_files_evaluation is true and both formats are csv. The combined grid can lead to AutoML even though automl.enabled defaults to false. automl sets search budgets. evaluation controls parallelism and run selection. Neither recipe sets explainability.enabled (true) or evaluation.experiment_run_workers (no selected IDs). memory_watcher.enabled defaults to false.
Precedence: Use the full options from utils.stacking.cli_config.build_cli_parser in ARGS. No positional inputs or subcommands. CLI generally overrides YAML. The last method toggle wins, but --stacking-only or --automl-only overrides ordinary method choices even when isolation comes from YAML. See each option for exceptions and preflight checks.
Inputs: Provide labeled data via --dataset-path or configured datasets. Combined files need common numeric predictors. Supply compatible feature selections, tuned parameters and synthetic samples for the corresponding comparisons. --allow-generator-holdout is a CLI switch, default off, with no value. Requires compatibility provenance. Accept legacy generators trained on the original CSV for exploratory use. Scores may be optimistic. Repeat the switch on resume. See docs/augmentation.md.
Outputs: Look under stacking.results_dir (Stacking within the dataset directory) for run-specific CSV results and caches. Model retention, AutoML and explanation settings affect additional artifacts. With generator holdout consent, results and caches use a GeneratorHoldout subdirectory.
Side effects: Creates the log directory, clears the terminal and can prepare Linux services, send Telegram messages, record provenance, spawn processes and restart after OOM. Training can use substantial CPU, RAM and disk. Cache maintenance can delete models when explicitly requested. Detached launch does not confirm completion.
Logs: Training logs to paths.logs_dir (./Logs) using stacking.log, stacking_only.log or automl_only.log according to mode. With logging.clean true (default), the worker clears its log before appending unless supervised or replaying at boot. Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and stacking.log for both targets). Choose a distinct LOG_FILE to separate streams. Make log variables do not relocate worker logs.
Common errors: Check the dataset path, formats, target headers, artifact provenance and available memory. For missing methods inspect isolation switches, combination filters and cache hits. Do not modify active caches or remove locks. Inspect detached logs for later failures.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --rf-profile, --no-rf-profile
top level / At most one of --stacking-only, --automl-only
top level / At most one of --enable-explainability, --disable-explainability
top level / At most one of --enable-model-recovery, --disable-model-recovery
top level / At most one of --keep-trained-models, --discard-completed-models
top level / At most one of --cache-statistics-only, --prune-completed-models
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / At most one of --sort-pending-by-elapsed-time, --no-sort-pending-by-elapsed-time, --sort-pending-by-f1, --sort-pending-by-accuracy, --sort-pending-by-metrics, --no-sort-pending-by-metrics
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Display usage and exit during parsing.
--config CONFIG  Path to config.yaml file
  Optional / store value / values per occurrence 1
  Values: Path to a UTF-8 YAML mapping
  Default: config.yaml beside stacking.py, then built-in defaults. No config.yaml.example fallback
  Usage: Last value wins. Quote spaces. Resolve relative paths from the working directory. Normal startup checks run selection and recovery before full parsing. Invalid YAML or worker settings can stop the launch there.
  YAML: None
  Precedence: An explicit path replaces discovery. Missing files leave defaults. The worker merges file settings over defaults, then applies CLI overrides. Cache recovery also consults execution.cache_recovery_only.
  Parser default: null
  Converter: builtins.str
--gb-profile-dir GB_PROFILE_DIR  Opt-in Gradient Boosting profile directory outside experiment caches
  Optional / store value / values per occurrence 1
  Values: Writable directory path outside dataset and cache directories
  Default: Unset (YAML null). No fit profiles
  Usage: Last value wins. Quote spaces. Prefer an absolute path. The writer expands ~, resolves relative paths from the working directory and creates missing directories. Each profiled fit attempts a gb-fit-*.json file containing timing, resources, class counts and run context, including on failure. Keep these files private.
  YAML: stacking.gradient_boosting_performance.profile_directory
  Precedence: Nonempty DDOS_GB_PROFILE_DIR then CLI then YAML. An empty effective path disables fit profiling.
  Parser default: null
--gb-detailed-profile  Enable diagnostic cProfile for GB fits
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Requires an effective profile directory. Include cProfile statistics in the fit JSON. Profiling adds overhead. Disable it for throughput measurements.
  YAML: stacking.gradient_boosting_performance.detailed_profile
  Precedence: DDOS_GB_DETAILED_PROFILE=1 or the CLI switch enables detail. Otherwise use YAML then default.
  Parser default: null
  Constant: true
--gb-training-workers GB_TRAINING_WORKERS  Exact multiclass GB tree worker cap: auto (default), 0/1 native, 2-4 explicit cap
  Optional / store value / values per occurrence 1
  Values: Lowercase auto or integer 0 through 4 (ASCII digits on CLI)
  Default: auto, up to 4 workers
  Usage: Last value wins. 0 or 1 keeps native fitting. Values 2 through 4 cap concurrent class trees within a boosting stage. Admission requires a supported model and library, at least 3 classes and 4096 training rows, single-job evaluation and feature extraction, no feature workers and enough CPU and memory. Unsupported stages fall back to native fitting.
  YAML: stacking.gradient_boosting_performance.training_workers
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
--gb-prediction-block-rows GB_PREDICTION_BLOCK_ROWS  Serial GB inference: auto (default, eligible cache-sized blocks), positive row count, or 0 (native)
  Optional / store value / values per occurrence 1
  Values: Lowercase auto or nonnegative integer rows (ASCII digits on CLI)
  Default: auto, cache-sized serial blocks for eligible large queries
  Usage: Last value wins. Zero uses native prediction. A positive value limits rows per call for supported dense arrays. Automatic blocking requires 68 columns, at least 65536 rows, at least 13 classes and 100 or more stages. In auto mode, small or unsupported inputs retain whole-array prediction.
  YAML: stacking.gradient_boosting_performance.prediction_block_rows
  Precedence: CLI overrides YAML then default. At prediction time DDOS_GB_PREDICTION_BLOCK_ROWS overrides the validated setting. It accepts auto or integer text. Negative or invalid values select zero.
  Parser default: null
--rf-prediction-workers RF_PREDICTION_WORKERS  Random Forest inference worker cap: auto (default, up to 4), 0/1 native, 2-8 resource-admitted cap; does not change fitting
  Optional / store value / values per occurrence 1
  Values: Lowercase auto or one decimal digit from 0 through 8
  Default: auto, up to 4 workers
  Usage: Last value wins. 0 or 1 uses native inference. Values 2 through 8 cap prediction threads only. Parallel inference requires a supported in-memory forest, a sequential single-job owner without feature workers, at least 65536 query rows and sufficient CPU and memory. Otherwise use native prediction.
  YAML: stacking.random_forest_performance.prediction_workers
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
--rf-profile  Log Random Forest inference admission and timing
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Excludes --no-rf-profile. Log prefixed JSON to stderr for Random Forest predictions, including elapsed time, worker count and the reason for native fallback.
  YAML: stacking.random_forest_performance.profile
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-rf-profile  Disable Random Forest inference diagnostics
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Excludes --rf-profile. Suppress per-call prediction diagnostics without changing worker caps.
  YAML: stacking.random_forest_performance.profile
  Precedence: Explicit false overrides YAML true. Omit both switches to inherit YAML or the default.
  Parser default: null
  Constant: false
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Quote spaces. Leading and trailing whitespace is stripped. Supervisors and workers may add role labels. The coordinator warns after configuration if setproctitle is unavailable.
  YAML: process_name, runtime.process_name, execution.process_name or stacking.process_name
  Precedence: CLI then the first non-null YAML name in the listed order, then the generated title.
  Parser default: null
  Converter: builtins.str
--verbose  Enable verbose output
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Print extra diagnostics. Ordinary progress can still appear when off. stacking passes only ARGS. stacking-full enables verbosity with no inverse switch.
  YAML: execution.verbose
  Precedence: The switch enables verbose output over YAML. Cache recovery forces verbosity off.
  Parser default: false
  Constant: true
--cache-recovery-only  Report recovery for every configured run without training or modifying artifacts
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Spell the switch in full to bypass supervision. Inspect selected runs, cache coverage and resource estimates without training or repairing results. Supply an existing --dataset-path or --csv, or set execution.dataset_path or execution.csv_file. Quote spaces.
  YAML: execution.cache_recovery_only
  Precedence: The exact switch or YAML true selects reporting before statistics or pruning. Normal argument and configuration checks still apply. No CLI switch cancels YAML true.
  Parser default: null
  Constant: true
--cache-recovery-format {summary,json,csv}  Read-only recovery report format, written to standard output
  Optional / store value / values per occurrence 1
  Values: String, summary, json or csv
  Default: summary
  Usage: Last value wins. Choose human-readable totals, a JSON report or CSV details on stdout. This option alone does not enable read-only mode.
  YAML: execution.cache_recovery_format
  Precedence: The CLI default summary overrides YAML even when the option is omitted.
  Choices: "summary", "json", "csv"
  Parser default: "summary"
--skip-train-if-model-exists  Load existing models instead of retraining
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Despite the flag name, this setting alone does not load a model or bypass fitting. It requires model retention, blocks pruning and disables sequential combined preprocessing reuse. Cache misses can still train.
  YAML: execution.skip_train_if_model_exists
  Precedence: The switch enables this policy. Omit it to inherit YAML or the default.
  Parser default: false
  Constant: true
--csv CSV  Path to specific CSV file to process
  Optional / store value / values per occurrence 1
  Values: File path string
  Default: Unset, discover matching files
  Usage: Last value wins. Quote spaces. Resolve relative paths from the working directory. Normal processing bypasses directory filters for this file and skips inputs whose absolute paths do not prefix the absolute file path. This prefix check can also match sibling names. Cache recovery with a directory checks that the resolved file exists inside it.
  YAML: execution.csv_file
  Precedence: A nonempty CLI value overrides YAML. A single file supplied through the effective dataset path replaces this selection. Keep the dataset format consistent with the file.
  Parser default: null
  Converter: builtins.str
--dataset-path DATASET_PATH  Path to a dataset directory or single CSV file to process
  Optional / store value / values per occurrence 1
  Values: Existing directory or single .csv file for normal execution
  Default: Unset, use dataset.datasets
  Usage: Last value wins. Quote spaces. Normal execution resolves from the working directory. A file selects its parent directory and replaces --csv. A directory retains the CSV override or scans nonrecursively with stacking.ignore_files and stacking.match_filenames_to_process. Cache statistics and model pruning require this explicit CLI option.
  YAML: execution.dataset_path or dataset.datasets
  Precedence: CLI then execution.dataset_path. Any non-null path replaces the dataset map for normal processing. An empty CLI path resolves to the working directory.
  Parser default: null
  Converter: builtins.str
--enable-automl  Enable AutoML pipeline method toggle
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On for the method, off in stacking-full
  Usage: Repeatable. Allow AutoML on original data after the combined grid. The regular separate-file grid has no such follow-up. Use --automl-only to request isolated per-file searches with --separate-files. The automl.enabled field does not gate this method.
  YAML: stacking.methods.automl
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: null
  Constant: true
--disable-automl  Disable AutoML pipeline method toggle
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: AutoML method on, off in stacking-full
  Usage: Repeatable. Skip both AutoML searches while retaining regular grid settings.
  YAML: stacking.methods.automl
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: true
  Constant: false
--target-column TARGET_COLUMN  Exact normalized classification target name (overrides dataset.target_column)
  Optional / custom action TargetColumn / values per occurrence 1
  Values: Nonblank case-sensitive source column name, YAML null for detection
  Default: Unset, use the final column if candidate detection is consistent or finds no match
  Usage: Identical repeats allowed. Conflicting names fail parsing. Quote spaces. Use the exact name after header whitespace is stripped. The supplied value is not trimmed. A missing target, duplicate names or ambiguous automatic detection cause errors. The selected target moves last for positional readers. Combined data uses attack_type.
  YAML: dataset.target_column, dataset.label_candidates for detection
  Precedence: CLI then YAML then automatic detection. Detection checks candidate names and attack_type except y, then label or target substrings if needed, ignoring case. Explicit targets scope results and caches under Target-v1- followed by the first 24 hexadecimal digits of the target name's SHA-256 digest.
  Parser default: null
--automl-trials AUTOML_TRIALS  Number of AutoML trials
  Optional / store value / values per occurrence 1
  Values: Integer trial count per model study
  Default: 50
  Usage: The CLI accepts any integer. Nonpositive counts allow no trials. Fresh sequential trials optimize weighted F1 on training folds. Pruned attempts count toward the limit. Without a completed model trial the pipeline returns before ensemble search and holdout evaluation.
  YAML: automl.n_trials
  Precedence: Last value wins. Explicit CLI then YAML then built-in default. Budget options alone do not enable AutoML.
  Parser default: null
  Converter: builtins.int
--automl-stacking-trials AUTOML_STACKING_TRIALS  Number of stacking trials
  Optional / store value / values per occurrence 1
  Values: Integer trial count per AutoML ensemble study
  Default: 20
  Usage: The CLI accepts any integer. Nonpositive counts skip this search. It needs at least two distinct model types among the completed candidates retained by automl.stacking_top_n (default 5). --disable-stacking affects only the regular grid. AutoML freezes search choices before evaluating on the holdout.
  YAML: automl.stacking_trials
  Precedence: Last value wins. Explicit CLI then YAML then built-in default. Budget options alone do not enable AutoML.
  Parser default: null
  Converter: builtins.int
--automl-timeout AUTOML_TIMEOUT  AutoML timeout in seconds
  Optional / store value / values per occurrence 1
  Values: Integer seconds per study
  Default: 3600 seconds
  Usage: The CLI accepts any integer. Optuna checks before starting each trial, so an active trial can overrun. Zero or negative prevents trials. Each study gets its own timeout. Completed counts can vary even with fixed seeds. Final evaluation and export are outside this limit.
  YAML: automl.timeout
  Precedence: Last value wins. Explicit CLI then YAML then built-in default. Budget options alone do not enable AutoML.
  Parser default: null
  Converter: builtins.int
--test-augmentation  Enable data augmentation testing
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off on CLI, on in stacking-full
  Usage: Repeatable. With stacking.methods.augmentation enabled and usable samples, compare original training with training that includes synthetic rows. Evaluation keeps the original test data fixed.
  YAML: execution.test_data_augmentation
  Precedence: The last test or no-test switch wins. Omission replaces YAML with false even when YAML is true. stacking-full supplies --test-augmentation before ARGS. Both isolated modes force testing off.
  Parser default: false
  Constant: true
--no-test-augmentation  Disable data augmentation testing
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Testing off on CLI, on in stacking-full
  Usage: Repeatable. Skip synthetic training comparisons while preserving the augmentation method setting.
  YAML: execution.test_data_augmentation
  Precedence: The last test or no-test switch wins. Omission replaces YAML with false even when YAML is true. stacking-full supplies --test-augmentation before ARGS. Both isolated modes force testing off.
  Parser default: true
  Constant: false
--allow-generator-holdout  Exploratory augmentation only (CLI switch, default off, no value). Permit a legacy generator whose recorded source is an original classification CSV. Test scores may be optimistic. Requires compatibility provenance. Writes separate GeneratorHoldout results and caches.
  Optional / enable / values per occurrence 0
  Values: Switch, no value
  Default: Off
  Usage: Repeatable. Spell --allow-generator-holdout in full. Under compatibility provenance only, allow a generator source path matching an original classification CSV for legacy manifests lacking both training_input_population and population. Other validation still applies. The generator may have seen test rows, making scores optimistic. Treat results as exploratory. This consent alone does not enable augmentation.
  YAML: CLI only. Strict provenance conflicts even with optional recording disabled.
  Precedence: Consent is required on each invocation. Saved consent is discarded. Results, caches and models use a separate GeneratorHoldout directory. Comparison filenames gain a GeneratorHoldout- prefix. Cached augmented rows with mismatched consent are rejected.
  Parser default: false
  Constant: true
--augmentation-selection {legacy,nested_v1}  Override the reproducible synthetic row selection policy
  Optional / store value / values per occurrence 1
  Values: String, legacy or nested_v1
  Default: legacy
  Usage: Last value wins. Sample without replacement by class. Legacy uses ratio-specific seeds for 0.25, 0.50, 0.75 and 1.00 synthetic rows per original training row. nested_v1 also accepts 0.05, 0.10 and 0.15 and takes prefixes of a fixed per-class priority order for the same seed and population. Available samples can limit quotas. The policy enters augmented model identity.
  YAML: stacking.augmentation_selection, stacking.augmentation_ratios, stacking.augmentation_allocation and evaluation.random_state
  Precedence: CLI overrides the selection policy only. Ratios default to the four legacy values and allocation defaults to proportional. The evaluation seed defaults to 42 before run adjustments.
  Choices: "legacy", "nested_v1"
  Parser default: null
--combined-files  Enable combined files evaluation mode (directory-based batch processing)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: Repeatable. Pool the selected files within each directory using common numeric predictors. stacking-full supplies this switch before ARGS. This is the only mode supporting feature-set workers with a selected run.
  YAML: stacking.combined_files_evaluation
  Precedence: --both wins in any position. Otherwise the last --combined-files or --separate-files wins, then YAML true selects combined and false selects separate. CLI launch replaces execution.execution_mode even after execution.classification_mode translation.
  Parser default: null
  Constant: true
--separate-files  Enable separate files evaluation mode (single-file processing)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Evaluate each selected file independently. Can override stacking-full's combined preset. The mode switches leave stacking.combined_files_evaluation unchanged. Some HPO lookups still read it.
  YAML: stacking.combined_files_evaluation
  Precedence: --both wins in any position. Otherwise the last --combined-files or --separate-files wins, then YAML true selects combined and false selects separate. CLI launch replaces execution.execution_mode even after execution.classification_mode translation.
  Parser default: true
  Constant: false
--both  Run both separate_files and combined_files pipelines sequentially
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Repeatable. The regular pipeline evaluates separate files first, then combines them within the same input path. Cache recovery lists combined references first.
  YAML: CLI only
  Precedence: --both wins in any position. Otherwise the last --combined-files or --separate-files wins, then YAML true selects combined and false selects separate. CLI launch replaces execution.execution_mode even after execution.classification_mode translation.
  Parser default: false
  Constant: true
--stacking-results-dir STACKING_RESULTS_DIR  Directory to save stacking results (relative to dataset root)
  Optional / store value / values per occurrence 1
  Values: Nonblank relative directory within the dataset root
  Default: Stacking
  Usage: Last value wins. Quote spaces. Use a dedicated subdirectory per output scope. The Stacking output helper creates directories relative to the dataset directory or a file's parent. Avoid traversal and symlink escapes because the resolved containment check follows directory creation.
  YAML: stacking.results_dir
  Precedence: Nonempty CLI then YAML then default. Target-specific scoping applies after this override.
  Parser default: null
  Converter: builtins.str
--top-n-features TOP_N_FEATURES  Number of top features to show in heatmap (overrides config)
  Optional / store value / values per occurrence 1
  Values: Positive integer feature count
  Default: 15
  Usage: Last value wins. Nonpositive CLI values fail during configuration. Limit the separate-file feature usage CSV and heatmap to the most frequent features across models, capped at available features. Training predictors are unchanged.
  YAML: stacking.top_n_features_heatmap
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--enable-augmentation  Enable data augmentation method toggle
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: Repeatable. Also request --test-augmentation and supply matching synthetic samples for ratio runs. This switch does not train a generator.
  YAML: stacking.methods.augmentation
  Precedence: The last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full enables the method before ARGS. Both isolated modes force it off.
  Parser default: null
  Constant: true
--disable-augmentation  Disable data augmentation method toggle
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Method on
  Usage: Repeatable. Suppress augmentation ratios even with --test-augmentation.
  YAML: stacking.methods.augmentation
  Precedence: The last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full enables the method before ARGS. Both isolated modes force it off.
  Parser default: true
  Constant: false
--enable-feature-selection  Enable feature selection method toggle
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: Repeatable. Permit configured predictors and selector artifacts in the regular evaluation grid. Each strategy still needs its own inputs. This switch alone does not launch selector scripts.
  YAML: stacking.methods.feature_selection
  Precedence: The last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full enables the method before ARGS. Both isolated modes force it off.
  Parser default: null
  Constant: true
--disable-feature-selection  Disable feature selection method toggle
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Method on
  Usage: Repeatable. Restrict regular evaluation to Full Features even when --feature-sets omits full or --features supplies an explicit list.
  YAML: stacking.methods.feature_selection
  Precedence: The last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full enables the method before ARGS. Both isolated modes force it off.
  Parser default: true
  Constant: false
--enable-hyperparameters  Enable hyperparameter optimization method toggle
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On, also enabled by stacking-full
  Usage: Repeatable. Add eligible optimized variants alongside defaults using existing HPO artifacts. No optimization job starts. stacking.hpo_artifact_policy defaults to exact_or_single. Missing compatible parameters can leave only defaults. Feature-aware HPO can conflict with cache-driven reruns.
  YAML: stacking.methods.hyperparameter_optimization
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: null
  Constant: true
--disable-hyperparameters  Disable hyperparameter optimization method toggle
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Imported hyperparameters on, also enabled by stacking-full
  Usage: Repeatable. Keep the regular grid on default model settings. AutoML search budgets are independent.
  YAML: stacking.methods.hyperparameter_optimization
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: true
  Constant: false
--enable-stacking  Enable stacking classifier evaluation
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On, off in stacking-full
  Usage: Repeatable. Include StackingClassifier in the regular evaluation plan. With imported tuned parameters its inner predictions depend on prior tuning. This is not nested cross-validation. Strict provenance rejects tuned ensemble rows.
  YAML: stacking.methods.stacking
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: null
  Constant: true
--disable-stacking  Disable stacking classifier evaluation
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: StackingClassifier on, off in stacking-full
  Usage: Repeatable. Exclude the regular ensemble. Individual models remain eligible. To skip the AutoML ensemble search too, set --automl-stacking-trials 0.
  YAML: stacking.methods.stacking
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: true
  Constant: false
--stacking-only  Run only StackingClassifier with full features and default hyperparameters
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Force StackingClassifier with full features and default model settings. Clear explicit features and exclude individual classifier rows and AutoML. Allowlist and skip rules still apply. Both isolated modes disable feature selection, imported hyperparameters, augmentation, augmented testing, explainability and the memory watcher.
  YAML: stacking.stacking_only
  Precedence: One CLI mode clears the opposite YAML mode. Two CLI modes conflict. With neither switch, both YAML modes true cause an error. Isolation overrides method switches in any order.
  Parser default: null
  Constant: true
--automl-only  Run only the AutoML pipeline without the regular classifier grid
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Force AutoML on original inputs and bypass the regular classifier grid. AutoML can still search ensembles. Successful runs export to a fresh attempt directory under AutoML in the Stacking output directory. Both isolated modes disable feature selection, imported hyperparameters, augmentation, augmented testing, explainability and the memory watcher.
  YAML: stacking.automl_only
  Precedence: One CLI mode clears the opposite YAML mode. Two CLI modes conflict. With neither switch, both YAML modes true cause an error. Isolation overrides method switches in any order.
  Parser default: null
  Constant: true
--enable-explainability  Enable model explainability (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: Repeatable. Explain eligible original-only models on original test rows. Cached metrics need the matching model artifact. SHAP, LIME, permutation and model importance have separate settings. Reports use explainability.output_subdir (default explainability). RAM checks govern child process dispatch with synchronous fallback.
  YAML: explainability.enabled
  Precedence: CLI then YAML then default. Opposite switches conflict. Both isolated modes disable explanations.
  Parser default: null
  Constant: true
--disable-explainability  Disable model explainability (overrides config)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Explanations on
  Usage: Repeatable. Skip explanation jobs while retaining method settings and evaluation.
  YAML: explainability.enabled
  Precedence: CLI then YAML then default. Opposite switches conflict. Both isolated modes disable explanations.
  Parser default: null
  Constant: false
--enable-model-recovery  Enable historical persisted-model recovery for missing recoverable metrics and artifacts
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Excludes --disable-model-recovery. Eligible runs can read saved models and evaluation evidence to backfill missing metrics in cache and final results. Requires model retention and disables sequential combined preprocessing reuse.
  YAML: stacking.model_recovery
  Precedence: The CLI requires explicit opt-in. Omitting both switches overrides YAML true with false.
  Parser default: false
  Constant: true
--disable-model-recovery  Disable historical persisted-model recovery (default)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Historical recovery off
  Usage: Repeatable. Excludes --enable-model-recovery. Ordinary cache hits and cached reruns remain available.
  YAML: stacking.model_recovery
  Precedence: Explicit false and the CLI default both override YAML.
  Parser default: false
  Constant: false
--keep-trained-models  Retain completed classifier models for later inference or analysis
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Excludes --discard-completed-models. Retain completed classifier artifacts for later use. Allow disk space for exports. This blocks offline pruning.
  YAML: stacking.keep_trained_models
  Precedence: Explicit true overrides YAML. Omit both switches to inherit the validated boolean or default.
  Parser default: null
  Constant: true
--discard-completed-models  Avoid unnecessary completed classifier exports when no configured consumer needs them (default)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Retain only when required
  Usage: Repeatable. Excludes --keep-trained-models. Avoid optional exports without deleting existing files. Historical recovery, skip-train, original-only explainability and required model consumers still retain artifacts. AutoML best-model export is separate.
  YAML: stacking.keep_trained_models
  Precedence: Explicit false overrides YAML true. Omit both switches to inherit the validated boolean or default.
  Parser default: null
  Constant: false
--cache-statistics-only  Refresh reports for all cached runs in the explicit dataset output directory; do not train
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Repeatable. Excludes --prune-completed-models. Use an existing dataset path. Read all cache families and runs. A shared interprocess lock requires an existing sibling lock file. Without it only the local thread lock applies. Avoid concurrent writers. Write CSV and PNG reports under Statistics with an exclusive Manifest.csv lock. Exit before training.
  YAML: None. stacking.cache_statistics.enabled controls automatic refresh only (boolean, default true).
  Precedence: CLI only. Requires an explicit --dataset-path and no positive run workers. Clear run selection with --experiment-run-workers 1=0. Recovery reporting takes precedence.
  Parser default: false
  Constant: true
--prune-completed-models {preview,apply}  Offline maintenance only: preview or delete verified completed classifier binaries for one explicit --dataset-path; stop all other jobs first
  Optional / store value / values per occurrence 1
  Values: String, preview or apply
  Default: Off
  Usage: Last value wins. Excludes --cache-statistics-only. Use one existing source file or combined dataset directory. Stop all readers and writers, including other checkouts. Disable retention, historical recovery, skip-train and explainability. Both modes take a nonblocking exclusive session lock and lock artifact directories. Never remove lock files. Preview first. Apply permanently deletes eligible binaries and original metadata after saving .retired.json receipts. Requires unique links, matching primary and backup rows, verified model metadata and confusion matrices. Inspect partial failures. CSV files, backups, PCA and AutoML artifacts remain.
  YAML: None
  Precedence: CLI only. Requires an explicit --dataset-path and no positive run workers. Clear run selection with --experiment-run-workers 1=0. Recovery reporting takes precedence.
  Choices: "preview", "apply"
  Parser default: null
--n-jobs N_JOBS  Override evaluation.n_jobs for estimators that support parallel fitting (-1 uses all processors; 1 is memory-safe)
  Optional / store value / values per occurrence 1
  Values: Nonzero integer job count
  Default: 1
  Usage: Last value wins. Request parallelism for supported estimators. Use -1 for all processors or 1 for serial work. CLI accepts other negatives but estimator support varies. evaluation.threads_limit equal to 1 also forces one job. A reduction can send a Telegram notice. Low-memory mode or total RAM at or below evaluation.ram_threshold_gb forces one (128 GiB built in, 32 GiB in config.yaml.example).
  YAML: evaluation.n_jobs
  Precedence: CLI then YAML then default, subject to the resource guard after startup summaries.
  Parser default: null
  Converter: builtins.int
--feature-extraction-n-jobs FEATURE_EXTRACTION_N_JOBS  Override evaluation.feature_extraction_n_jobs for feature extraction/transformation stages such as PCA, not classifier training (-1 uses available CPUs; 1 is memory-safe)
  Optional / store value / values per occurrence 1
  Values: Integer thread count, -1 or positive
  Default: 1
  Usage: Last value wins. Set PCA numerical threads independently of estimator jobs. Use -1 for the CPU count. Positive requests are capped at the CPU count with a fallback of one CPU. Low-memory mode or total RAM at or below evaluation.ram_threshold_gb forces one (128 GiB built in, 32 GiB in config.yaml.example).
  YAML: evaluation.feature_extraction_n_jobs
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--feature-set-workers FEATURE_SET_WORKERS  Persistent process counts by feature set, for example full=1,ga=1,pca=1,rfe=1,extra_trees=1; only 0 or 1 is supported
  Optional / store value / values per occurrence 1
  Values: Comma-separated full, ga, pca, rfe or extra_trees assignments to integer 0 or 1, or YAML mapping
  Default: All zero, sequential feature processing
  Usage: Last value wins. Example full=1,ga=1. Text keys ignore case and surrounding spaces. Empty entries are skipped. An empty text map, duplicate text keys or unknown names fail. With any positive count, assign one worker to every active combined-grid strategy and none to inactive ones. Explicit Features are unsupported. Workers spawn and memory pressure can limit simultaneous work. Linux adds termination on coordinator death. With selected run IDs only one ID in combined mode is compatible.
  YAML: evaluation.feature_set_workers
  Precedence: CLI replaces the whole YAML map. Omitted keys are zero. YAML null disables feature workers.
  Parser default: null
  Converter: builtins.str
--skip-combinations SKIP_COMBINATION, --skip-combination SKIP_COMBINATION  Skip combinations by shell-quoted rule because '&' and '||' are shell operators; '&' means all terms match, '||' means either clause matches, missing dimensions are wildcards, augmentation uses 0-100 with 0 off, repeat option for multiple rules
  Optional / append / values per occurrence 1
  Values: Nonempty rule string per occurrence, YAML list of strings
  Default: Empty list, skip nothing
  Usage: Quote each expression. Use & for all terms in a clause and || between alternative clauses. Omitted fields match anything. No parentheses, negation, &&, single |, empty terms or contradictory values in a clause. Use field=value or a bare alias. Names ignore case and separators. feature or feature_set accepts full, explicit, extra_trees, ga, pca, rfe. Longer aliases include full_features, explicit_features, extra_trees_features, genetic_algorithm, ga_features, pca_components and rfe_features. classifier or model accepts random_forest, svm, xgboost, xgb, logistic_regression, knn, nearest_centroid, gradient_boosting, lightgbm, lgbm, mlp, ft_transformer, tabular_resnet, resnet18, autoencoder, lstm, extra_trees, decision_tree, stacking. Bare extra_trees means the feature set. Other classifier aliases include support_vector_machine, k_nearest_neighbors, mlp_neural_net, neural_net, extra_trees_classifier and stacking_classifier. hyperparameters or hyperparameter_mode accepts default or optimized, optionally followed by _hyperparameters. augmentation or augmentation_ratio takes integer percentages 0 through 100 without a percent sign. Zero means original only. Example --skip-combinations 'model=extra_trees & optimized & 25 || pca & svm'. The legacy --skip-combination appends to the same list. Confirmed feature-worker OOM recovery can append an exact skip rule while retaining existing rules.
  YAML: stacking.skip_combinations
  Precedence: Repeat to match any rule. CLI replaces the corresponding YAML list independently. Apply the allowlist first, then skip rules, before cache checks. Overlaps never duplicate work.
  Parser default: null
--only-combination ONLY_COMBINATION  Run only combinations matched by a shell-quoted rule using the same syntax as --skip-combinations; repeat for additional allowed combinations
  Optional / append / values per occurrence 1
  Values: Nonempty rule string per occurrence, YAML list of strings
  Default: Empty list, allow every generated combination
  Usage: Quote each expression. Use & for all terms in a clause and || between alternative clauses. Omitted fields match anything. No parentheses, negation, &&, single |, empty terms or contradictory values in a clause. Use field=value or a bare alias. Names ignore case and separators. feature or feature_set accepts full, explicit, extra_trees, ga, pca, rfe. Longer aliases include full_features, explicit_features, extra_trees_features, genetic_algorithm, ga_features, pca_components and rfe_features. classifier or model accepts random_forest, svm, xgboost, xgb, logistic_regression, knn, nearest_centroid, gradient_boosting, lightgbm, lgbm, mlp, ft_transformer, tabular_resnet, resnet18, autoencoder, lstm, extra_trees, decision_tree, stacking. Bare extra_trees means the feature set. Other classifier aliases include support_vector_machine, k_nearest_neighbors, mlp_neural_net, neural_net, extra_trees_classifier and stacking_classifier. hyperparameters or hyperparameter_mode accepts default or optimized, optionally followed by _hyperparameters. augmentation or augmentation_ratio takes integer percentages 0 through 100 without a percent sign. Zero means original only. Example --only-combination 'full & stacking & default & 0'. Unmatched rules can leave no eligible work. Rules cannot enable missing methods. Strict provenance rejects retained StackingClassifier combinations with tuned parameters, augmentation or fixed GA, RFE, PCA or Extra Trees selection before inner folds.
  YAML: stacking.only_combinations
  Precedence: Repeat to match any rule. CLI replaces the corresponding YAML list independently. Apply the allowlist first, then skip rules, before cache checks. Overlaps never duplicate work.
  Parser default: null
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch. Enabled can request boot recovery even with OOM retries off. Boot has a separate attempt budget. Normal startup checks recovery before full parsing using --config or config.yaml beside stacking.py. Exact -h or --help, --cache-statistics-only, --prune-completed-models and cache recovery (--cache-recovery-only or execution.cache_recovery_only true) bypass supervision and optional recording. Maintenance and cache recovery still merge settings and validate OOM limits.
  YAML: stacking.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides stacking, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries. Persistent feature-worker recovery requires attributable OOM evidence and an exact skip rule. Multiple selected runs prevent this worker restart.
  YAML: stacking.oom_recovery.enabled or stacking.auto_restart_on_oom
  Precedence: CLI including explicit false, then stacking.oom_recovery.enabled, then stacking.auto_restart_on_oom, then true. Stacking ignores execution.oom_recovery.enabled. The worker writes an explicit CLI switch to both Stacking keys. Status displays can reflect the legacy value alone.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: stacking.oom_recovery.enabled or stacking.auto_restart_on_oom
  Precedence: CLI including explicit false, then stacking.oom_recovery.enabled, then stacking.auto_restart_on_oom, then true. Stacking ignores execution.oom_recovery.enabled. The worker writes an explicit CLI switch to both Stacking keys. Status displays can reflect the legacy value alone.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches. Zero leaves supervision enabled when requested but permits no extra OOM launches.
  YAML: stacking.oom_recovery.max_restart_attempts, stacking.oom_max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI, then the listed YAML keys in order, then the default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: stacking.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides stacking, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins. Multiply the initial delay by this factor for each retry after the first, up to the cap.
  YAML: stacking.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides stacking, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: stacking.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides stacking, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--sort-pending-by-elapsed-time  Sort pending classifier combinations by historical elapsed_time_s within comparable groups
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Conflicts with every other sorting switch. Order comparable combined-grid tasks by shorter cached elapsed_time_s first. Use positive finite seconds, preferring the exact-shape median, then group median, then classifier mean. Missing estimates go last and ties retain order. The sequential combined path requires complete feature metadata and keeps StackingClassifier last. Ordinary separate-file grids do not apply this elapsed-time sort.
  YAML: stacking.sort_pending_by_elapsed_time
  Precedence: CLI enables elapsed ordering and disables metric sorting after validating stacking.pending_sort. Enabled YAML metric sorting otherwise takes priority.
  Parser default: null
  Constant: true
--no-sort-pending-by-elapsed-time  Disable runtime-based pending classifier ordering
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Elapsed sorting off
  Usage: Repeatable. Conflicts with every other sorting switch. Disable elapsed-time queue ordering. A metric policy can still use time to break ties.
  YAML: stacking.sort_pending_by_elapsed_time
  Precedence: CLI false overrides YAML. Leave stacking.pending_sort unchanged.
  Parser default: null
  Constant: false
--sort-pending-by-f1  Sort pending classifiers by current-run cached weighted F1
  Optional / store constant / values per occurrence 0
  Values: Switch, weighted F1 from 0 to 1
  Default: Off
  Usage: Higher weighted F1 first, then shorter positive elapsed time. Rank pending classifiers within comparable groups using current-run cache evidence. Prefer exact ratio and mode, then the same training mode, then the other supported training mode within the same classifier, dataset, execution, attack, feature and hyperparameter scope. Missing primary scores cannot rank a classifier. Missing values sort last per criterion. Ties stay stable and StackingClassifier stays last in its group. Ranking cannot authorize cache reuse or dictate global worker completion order.
  YAML: stacking.pending_sort.enabled, criteria, cache_scope and missing_metrics
  Precedence: Repeat the same switch only. All six sorting switches are mutually exclusive. Validate YAML even when disabled. A metric preset replaces criteria and disables elapsed-time sorting. With no CLI override, enabled metric sorting takes priority. Incompatible with cached reruns.
  Parser default: null
  Constant: "f1"
--sort-pending-by-accuracy  Sort pending classifiers by current-run cached accuracy
  Optional / store constant / values per occurrence 0
  Values: Switch, accuracy from 0 to 1
  Default: Off
  Usage: Higher accuracy first, then shorter positive elapsed time. Rank pending classifiers within comparable groups using current-run cache evidence. Prefer exact ratio and mode, then the same training mode, then the other supported training mode within the same classifier, dataset, execution, attack, feature and hyperparameter scope. Missing primary scores cannot rank a classifier. Missing values sort last per criterion. Ties stay stable and StackingClassifier stays last in its group. Ranking cannot authorize cache reuse or dictate global worker completion order.
  YAML: stacking.pending_sort.enabled, criteria, cache_scope and missing_metrics
  Precedence: Repeat the same switch only. All six sorting switches are mutually exclusive. Validate YAML even when disabled. A metric preset replaces criteria and disables elapsed-time sorting. With no CLI override, enabled metric sorting takes priority. Incompatible with cached reruns.
  Parser default: null
  Constant: "accuracy"
--sort-pending-by-metrics  Sort pending classifiers by current-run cached weighted F1, then accuracy
  Optional / store constant / values per occurrence 0
  Values: Switch, weighted F1 and accuracy from 0 to 1
  Default: Off
  Usage: Higher weighted F1 first, then higher accuracy, then shorter positive elapsed time. This is also the default YAML criteria order. Supply a nonempty list of distinct single-key mappings starting with weighted_f1_score or accuracy (desc). Only elapsed_time_s (asc) may follow as a time tie-breaker and must come last. Use cache_scope current_run and missing_metrics last. Rank pending classifiers within comparable groups using current-run cache evidence. Prefer exact ratio and mode, then the same training mode, then the other supported training mode within the same classifier, dataset, execution, attack, feature and hyperparameter scope. Missing primary scores cannot rank a classifier. Missing values sort last per criterion. Ties stay stable and StackingClassifier stays last in its group. Ranking cannot authorize cache reuse or dictate global worker completion order.
  YAML: stacking.pending_sort.enabled, criteria, cache_scope and missing_metrics
  Precedence: Repeat the same switch only. All six sorting switches are mutually exclusive. Validate YAML even when disabled. A metric preset replaces criteria and disables elapsed-time sorting. With no CLI override, enabled metric sorting takes priority. Incompatible with cached reruns.
  Parser default: null
  Constant: "metrics"
--no-sort-pending-by-metrics  Disable pending metric ordering
  Optional / store constant / values per occurrence 0
  Values: Switch
  Default: Metric sorting off
  Usage: Repeatable. Conflicts with every other sorting switch. Keep the configured criteria but turn off metric ranking. Cached reruns can still use their own F1 ordering.
  YAML: stacking.pending_sort.enabled, criteria, cache_scope and missing_metrics
  Precedence: Override enabled after YAML validation. Leave stacking.sort_pending_by_elapsed_time unchanged.
  Parser default: null
  Constant: "disabled"
--rerun-cached-experiments [RERUN_CACHED_EXPERIMENTS]  Ensure cached experiments have every run from 1 through requested total, ordered by descending cached F1 score
  Optional / store value / values per occurrence zero or one
  Values: Optional positive integer. YAML true means 1 and false, null or 0 disables reruns
  Default: Off (0). A bare switch requests 1
  Usage: Last value wins. Target total coverage for runs 1 through the requested count, subject to --max-cached-experiments. Skip completed destinations and train missing compatible cached combinations in descending cached F1 order. Excludes positive run workers and enabled pending metric sorting.
  YAML: stacking.rerun_cached_experiments
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Constant: 1
--max-cached-experiments MAX_CACHED_EXPERIMENTS  Maximum total logical cached result runs allowed in cached rerun mode
  Optional / store value / values per occurrence 1
  Values: Positive integer. YAML null or false removes the cap
  Default: Unlimited
  Usage: Last value wins. Cap the requested total number of logical runs. Never delete higher runs or limit rows per run. The CLI cap requires --rerun-cached-experiments on the same command even when YAML enables reruns.
  YAML: stacking.max_cached_experiments
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
--experiment-run-workers RUN=0|1,...  Replace evaluation.experiment_run_workers. An absent or all-zero map runs 1 through --experiment-runs sequentially. Positive entries select only those IDs in numeric order, e.g. 2=1,6=1, regardless of the count. Multiple IDs use resource-admitted processes on Linux or macOS and require feature-set workers off. Feature workers support only a single selected ID in combined mode.
  Optional / custom action _RunWorkers / values per occurrence 1
  Values: One comma-separated RUN=0 or RUN=1 map. Decimal IDs 1 through 4294967295 without leading zeros
  Default: Empty map
  Usage: Example 2=1,6=1. No spaces, duplicate IDs, empty entries or repeated flags. Positive entries select only those IDs in numeric admission order regardless of --experiment-runs. Multiple IDs require Linux or macOS for execution and all feature workers off. Cache recovery can inspect multiple IDs on other platforms. CPU, memory and disk budgets can defer work. Positive selection conflicts with cached reruns, cache statistics and model pruning. Use 1=0 to clear selection.
  YAML: evaluation.experiment_run_workers, YAML mapping with integer or decimal string IDs and integer 0 or 1
  Precedence: CLI replaces YAML. Malformed YAML run maps can fail before overrides. Positive selection requires valid integer seeds in the range 0 through 4294967295.
  Parser default: null
--experiment-runs EXPERIMENT_RUNS  Total repeated runs required for every logical stacking experiment
  Optional / store value / values per occurrence 1
  Values: Integer run count >= 1
  Default: 1
  Usage: Last value wins. An absent or all-zero worker map normally schedules runs 1 through this count sequentially. Run 1 keeps configured seeds. Later runs add the run ID minus one modulo 4294967295 to each base seed. Keep IDs distinct for recovery.
  YAML: stacking.experiment_runs
  Precedence: CLI then YAML then default. Positive run selection and cache-driven reruns have their own allocation. The count must remain valid even when selecting specific IDs.
  Parser default: null
  Converter: builtins.int
--training-progress-interval-minutes TRAINING_PROGRESS_INTERVAL_MINUTES  Training, prediction and waiting progress interval in positive finite minutes (default: 15)
  Optional / store value / values per occurrence 1
  Values: Positive finite number of minutes
  Default: 15 minutes
  Usage: Last value wins. Set the recurring training, prediction and admission wait reporting interval. Fractional minutes are allowed. Phase changes can report sooner. Watcher sampling uses a separate seconds setting.
  YAML: evaluation.training_progress_interval_minutes
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--low-memory  Enable low memory mode for pandas operations
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Enable pandas low_memory for CSV and tab-separated TXT reads. The guard limits estimator jobs and PCA threads to one. This does not impose a process memory cap.
  YAML: execution.low_memory
  Precedence: The switch enables this over YAML. Omission preserves YAML. No inverse switch.
  Parser default: false
  Constant: true
--dataset-file-format DATASET_FILE_FORMAT  File format for dataset files: arff, csv, parquet, txt
  Optional / store value / values per occurrence 1
  Values: Lowercase string, arff, csv (comma), parquet or txt (tab)
  Default: csv
  Usage: Last value wins. stacking-full supplies csv before ARGS. The parser accepts arbitrary strings. Extension lookup lowercases the value and falls back to .csv for unknown names. The loader rejects unsupported values including uppercase spellings. Select the directory scan extension and the reader even for an explicit file.
  YAML: stacking.dataset_file_format
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--augmentation-file-format AUGMENTATION_FILE_FORMAT  File format for augmentation files: arff, csv, parquet, txt
  Optional / store value / values per occurrence 1
  Values: Lowercase string, arff, csv (comma), parquet or txt (tab)
  Default: csv
  Usage: Last value wins. stacking-full supplies csv before ARGS. The parser accepts arbitrary strings. Extension lookup lowercases the value and falls back to .csv for unknown names. The loader rejects unsupported values including uppercase spellings. Select the synthetic sample extension and reader independently of the original format. By default look under Data_Augmentation/Samples beside each original for its filename stem plus _data_augmented and the extension. This option alone does not enable augmentation.
  YAML: stacking.augmentation_file_format
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--feature-sets FEATURE_SETS  Comma-separated feature set strategies to enable: full,pca,rfe,ga,extra_trees (overrides config toggles)
  Optional / store value / values per occurrence 1
  Values: Comma-separated string of full, pca, rfe, ga, extra_trees
  Default: All five enabled
  Usage: Last value wins. Trim entries, ignore blanks, case and repeats. Unknown names fail. Only listed strategies remain enabled. An empty list clears all five toggles. Explicit predictors are independent. The planner considers Full, Explicit, Extra Trees, GA, PCA and RFE in that order, subject to available artifacts and duplicate suppression.
  YAML: stacking.feature_sets_config.use_full, use_pca, use_rfe, use_ga and use_extra_trees in the same section
  Precedence: CLI replaces the corresponding YAML settings. Disabling feature selection or choosing --stacking-only forces full features. --automl-only bypasses the regular grid.
  Parser default: null
  Converter: builtins.str
--features EXPLICIT_FEATURES  Comma-separated explicit feature names
  Optional / store value / values per occurrence 1
  Values: Comma-separated predictor names, YAML list
  Default: Empty list
  Usage: Last value wins. Quote spaces. Trim entries and discard blanks. At least one nonempty name is required on CLI. Add an Explicit Features set. Match without case distinctions and collapse repeated spaces. Preserve first-match order and skip duplicate or missing predictors. With no matches the planner omits this set and direct assembly can fail. Persistent feature-set workers do not support this set.
  YAML: stacking.feature_sets_config.explicit_features
  Precedence: CLI replaces the corresponding YAML settings. Disabling feature selection or choosing --stacking-only forces full features. --automl-only bypasses the regular grid.
  Parser default: null
  Converter: builtins.str
--enable-memory-watcher  Enable low-overhead memory watcher diagnostics
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off, on in stacking-full
  Usage: Repeatable. Normal execution attempts to start a diagnostic process. A unique directory under memory_watcher.output_directory (default Logs/Memory_Watch relative to the project) holds memory samples, phase events and a summary. Process tree capture defaults on and GPU capture defaults off.
  YAML: memory_watcher.enabled
  Precedence: The last watcher switch wins over YAML. stacking passes only ARGS. stacking-full enables the watcher before ARGS. Both isolated modes force it off.
  Parser default: null
  Constant: true
--disable-memory-watcher  Disable memory watcher diagnostics
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Watcher off, on in stacking-full
  Usage: Repeatable. Skip watcher startup and its allocation reports. Resource admission still applies.
  YAML: memory_watcher.enabled
  Precedence: The last watcher switch wins over YAML. stacking passes only ARGS. stacking-full enables the watcher before ARGS. Both isolated modes force it off.
  Parser default: true
  Constant: false
--memory-watch-interval-seconds MEMORY_WATCH_INTERVAL_SECONDS  Memory watcher sampling interval in seconds
  Optional / store value / values per occurrence 1
  Values: Float seconds, use a finite positive value
  Default: 2 seconds
  Usage: Last value wins. The parser imposes no range check. The watcher sleeps at least 0.1 seconds between samples even for zero or negative requests. Sampling itself adds time. This option does not start the watcher.
  YAML: memory_watcher.sample_interval_seconds
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--memory-watch-threshold-percent MEMORY_WATCH_THRESHOLD_PERCENT  System memory pressure threshold percent
  Optional / store value / values per occurrence 1
  Values: Float percent, use 0 through 100
  Default: 90 percent
  Usage: Last value wins. The parser imposes no range check. The watcher uses the supplied threshold for entry at or above it and exit below it. Run and feature worker admission clamp to 0 through 100 even with the watcher disabled. Low values reduce available memory for scheduling.
  YAML: memory_watcher.system_memory_threshold_percent
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--enable-memory-tracemalloc  Enable optional tracemalloc reports at selected phase boundaries
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Requires an enabled watcher for reports. Python allocation snapshots at selected phase boundaries add overhead and can miss native allocations. Text reports use the watcher run directory. memory_watcher.tracemalloc_frame_depth defaults to 25 frames.
  YAML: memory_watcher.capture_tracemalloc
  Precedence: The switch enables tracing over YAML. Omission preserves YAML. It does not enable the watcher.
  Parser default: false
  Constant: true
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence. Normal worker startup records on POSIX before full parsing.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks. Artifact policy still applies.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled. An explicit path is validated even when recording is disabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence. Strict rejects unverified HPO destination holdouts and StackingClassifier runs with tuned parameters even when recording is disabled.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make stacking
Example: make stacking ARGS='--dataset-path "data set/training" --target-column Label --n-jobs -1'
Example: make stacking ARGS='--separate-files --feature-sets full,pca --disable-automl'
Example: make stacking ARGS='--dataset-path "Datasets/Example" --enable-augmentation --test-augmentation --allow-generator-holdout'
Example: make stacking DETACH=1 LOG_FILE=training-launch.log ARGS=--config=training.yaml
endef

# Contract: Store literal help for stacking-full. Read only through the Make value function.
override define HELP_PAGE_stacking-full
Target: stacking-full
Purpose: Compare individual classifiers on combined data with augmentation testing and memory monitoring.
Invocation: make stacking-full
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./stacking.py. Detached runs use -m utils.detached launch with a log path and ./stacking.py.
Windows: venv/Scripts/python.exe -m utils.service_setup run-experiment ./stacking.py in the foreground only.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: Before ARGS, stacking.py receives --verbose --combined-files --disable-stacking --enable-augmentation --test-augmentation --enable-feature-selection --enable-hyperparameters --disable-automl --dataset-file-format=csv --augmentation-file-format=csv --enable-memory-watcher. This disables both the regular StackingClassifier and AutoML. Append --enable-stacking --enable-automl to restore both. Later format and watcher flags replace the preset. --both takes priority over --separate-files and --combined-files. There is no inverse for --verbose. Use stacking for no preset.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. The worker reads --config or config.yaml beside stacking.py over built-in defaults. With defaults, all stacking.methods are enabled, stacking.combined_files_evaluation is true and both formats are csv. The combined grid can lead to AutoML even though automl.enabled defaults to false. automl sets search budgets. evaluation controls parallelism and run selection. Neither recipe sets explainability.enabled (true) or evaluation.experiment_run_workers (no selected IDs). memory_watcher.enabled defaults to false.
Precedence: Use the full options from utils.stacking.cli_config.build_cli_parser in ARGS. No positional inputs or subcommands. CLI generally overrides YAML. The last method toggle wins, but --stacking-only or --automl-only overrides ordinary method choices even when isolation comes from YAML. See each option for exceptions and preflight checks.
Inputs: Provide labeled data via --dataset-path or configured datasets. Combined files need common numeric predictors. Supply compatible feature selections, tuned parameters and synthetic samples for the corresponding comparisons. --allow-generator-holdout is a CLI switch, default off, with no value. Requires compatibility provenance. Accept legacy generators trained on the original CSV for exploratory use. Scores may be optimistic. Repeat the switch on resume. See docs/augmentation.md.
Outputs: Look under stacking.results_dir (Stacking within the dataset directory) for run-specific CSV results and caches. Model retention, AutoML and explanation settings affect additional artifacts. With generator holdout consent, results and caches use a GeneratorHoldout subdirectory.
Side effects: Creates the log directory, clears the terminal and can prepare Linux services, send Telegram messages, record provenance, spawn processes and restart after OOM. Training can use substantial CPU, RAM and disk. Cache maintenance can delete models when explicitly requested. Detached launch does not confirm completion.
Logs: Training logs to paths.logs_dir (./Logs) using stacking.log, stacking_only.log or automl_only.log according to mode. With logging.clean true (default), the worker clears its log before appending unless supervised or replaying at boot. Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and stacking.log for both targets). Choose a distinct LOG_FILE to separate streams. Make log variables do not relocate worker logs.
Common errors: Check the dataset path, formats, target headers, artifact provenance and available memory. For missing methods inspect isolation switches, combination filters and cache hits. Do not modify active caches or remove locks. Inspect detached logs for later failures.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces.
Arguments
top level / At most one of --rf-profile, --no-rf-profile
top level / At most one of --stacking-only, --automl-only
top level / At most one of --enable-explainability, --disable-explainability
top level / At most one of --enable-model-recovery, --disable-model-recovery
top level / At most one of --keep-trained-models, --discard-completed-models
top level / At most one of --cache-statistics-only, --prune-completed-models
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / At most one of --sort-pending-by-elapsed-time, --no-sort-pending-by-elapsed-time, --sort-pending-by-f1, --sort-pending-by-accuracy, --sort-pending-by-metrics, --no-sort-pending-by-metrics
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Display usage and exit during parsing.
--config CONFIG  Path to config.yaml file
  Optional / store value / values per occurrence 1
  Values: Path to a UTF-8 YAML mapping
  Default: config.yaml beside stacking.py, then built-in defaults. No config.yaml.example fallback
  Usage: Last value wins. Quote spaces. Resolve relative paths from the working directory. Normal startup checks run selection and recovery before full parsing. Invalid YAML or worker settings can stop the launch there.
  YAML: None
  Precedence: An explicit path replaces discovery. Missing files leave defaults. The worker merges file settings over defaults, then applies CLI overrides. Cache recovery also consults execution.cache_recovery_only.
  Parser default: null
  Converter: builtins.str
--gb-profile-dir GB_PROFILE_DIR  Opt-in Gradient Boosting profile directory outside experiment caches
  Optional / store value / values per occurrence 1
  Values: Writable directory path outside dataset and cache directories
  Default: Unset (YAML null). No fit profiles
  Usage: Last value wins. Quote spaces. Prefer an absolute path. The writer expands ~, resolves relative paths from the working directory and creates missing directories. Each profiled fit attempts a gb-fit-*.json file containing timing, resources, class counts and run context, including on failure. Keep these files private.
  YAML: stacking.gradient_boosting_performance.profile_directory
  Precedence: Nonempty DDOS_GB_PROFILE_DIR then CLI then YAML. An empty effective path disables fit profiling.
  Parser default: null
--gb-detailed-profile  Enable diagnostic cProfile for GB fits
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Requires an effective profile directory. Include cProfile statistics in the fit JSON. Profiling adds overhead. Disable it for throughput measurements.
  YAML: stacking.gradient_boosting_performance.detailed_profile
  Precedence: DDOS_GB_DETAILED_PROFILE=1 or the CLI switch enables detail. Otherwise use YAML then default.
  Parser default: null
  Constant: true
--gb-training-workers GB_TRAINING_WORKERS  Exact multiclass GB tree worker cap: auto (default), 0/1 native, 2-4 explicit cap
  Optional / store value / values per occurrence 1
  Values: Lowercase auto or integer 0 through 4 (ASCII digits on CLI)
  Default: auto, up to 4 workers
  Usage: Last value wins. 0 or 1 keeps native fitting. Values 2 through 4 cap concurrent class trees within a boosting stage. Admission requires a supported model and library, at least 3 classes and 4096 training rows, single-job evaluation and feature extraction, no feature workers and enough CPU and memory. Unsupported stages fall back to native fitting.
  YAML: stacking.gradient_boosting_performance.training_workers
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
--gb-prediction-block-rows GB_PREDICTION_BLOCK_ROWS  Serial GB inference: auto (default, eligible cache-sized blocks), positive row count, or 0 (native)
  Optional / store value / values per occurrence 1
  Values: Lowercase auto or nonnegative integer rows (ASCII digits on CLI)
  Default: auto, cache-sized serial blocks for eligible large queries
  Usage: Last value wins. Zero uses native prediction. A positive value limits rows per call for supported dense arrays. Automatic blocking requires 68 columns, at least 65536 rows, at least 13 classes and 100 or more stages. In auto mode, small or unsupported inputs retain whole-array prediction.
  YAML: stacking.gradient_boosting_performance.prediction_block_rows
  Precedence: CLI overrides YAML then default. At prediction time DDOS_GB_PREDICTION_BLOCK_ROWS overrides the validated setting. It accepts auto or integer text. Negative or invalid values select zero.
  Parser default: null
--rf-prediction-workers RF_PREDICTION_WORKERS  Random Forest inference worker cap: auto (default, up to 4), 0/1 native, 2-8 resource-admitted cap; does not change fitting
  Optional / store value / values per occurrence 1
  Values: Lowercase auto or one decimal digit from 0 through 8
  Default: auto, up to 4 workers
  Usage: Last value wins. 0 or 1 uses native inference. Values 2 through 8 cap prediction threads only. Parallel inference requires a supported in-memory forest, a sequential single-job owner without feature workers, at least 65536 query rows and sufficient CPU and memory. Otherwise use native prediction.
  YAML: stacking.random_forest_performance.prediction_workers
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
--rf-profile  Log Random Forest inference admission and timing
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Excludes --no-rf-profile. Log prefixed JSON to stderr for Random Forest predictions, including elapsed time, worker count and the reason for native fallback.
  YAML: stacking.random_forest_performance.profile
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Constant: true
--no-rf-profile  Disable Random Forest inference diagnostics
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Excludes --rf-profile. Suppress per-call prediction diagnostics without changing worker caps.
  YAML: stacking.random_forest_performance.profile
  Precedence: Explicit false overrides YAML true. Omit both switches to inherit YAML or the default.
  Parser default: null
  Constant: false
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Quote spaces. Leading and trailing whitespace is stripped. Supervisors and workers may add role labels. The coordinator warns after configuration if setproctitle is unavailable.
  YAML: process_name, runtime.process_name, execution.process_name or stacking.process_name
  Precedence: CLI then the first non-null YAML name in the listed order, then the generated title.
  Parser default: null
  Converter: builtins.str
--verbose  Enable verbose output
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Print extra diagnostics. Ordinary progress can still appear when off. stacking passes only ARGS. stacking-full enables verbosity with no inverse switch.
  YAML: execution.verbose
  Precedence: The switch enables verbose output over YAML. Cache recovery forces verbosity off.
  Parser default: false
  Constant: true
--cache-recovery-only  Report recovery for every configured run without training or modifying artifacts
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Spell the switch in full to bypass supervision. Inspect selected runs, cache coverage and resource estimates without training or repairing results. Supply an existing --dataset-path or --csv, or set execution.dataset_path or execution.csv_file. Quote spaces.
  YAML: execution.cache_recovery_only
  Precedence: The exact switch or YAML true selects reporting before statistics or pruning. Normal argument and configuration checks still apply. No CLI switch cancels YAML true.
  Parser default: null
  Constant: true
--cache-recovery-format {summary,json,csv}  Read-only recovery report format, written to standard output
  Optional / store value / values per occurrence 1
  Values: String, summary, json or csv
  Default: summary
  Usage: Last value wins. Choose human-readable totals, a JSON report or CSV details on stdout. This option alone does not enable read-only mode.
  YAML: execution.cache_recovery_format
  Precedence: The CLI default summary overrides YAML even when the option is omitted.
  Choices: "summary", "json", "csv"
  Parser default: "summary"
--skip-train-if-model-exists  Load existing models instead of retraining
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Despite the flag name, this setting alone does not load a model or bypass fitting. It requires model retention, blocks pruning and disables sequential combined preprocessing reuse. Cache misses can still train.
  YAML: execution.skip_train_if_model_exists
  Precedence: The switch enables this policy. Omit it to inherit YAML or the default.
  Parser default: false
  Constant: true
--csv CSV  Path to specific CSV file to process
  Optional / store value / values per occurrence 1
  Values: File path string
  Default: Unset, discover matching files
  Usage: Last value wins. Quote spaces. Resolve relative paths from the working directory. Normal processing bypasses directory filters for this file and skips inputs whose absolute paths do not prefix the absolute file path. This prefix check can also match sibling names. Cache recovery with a directory checks that the resolved file exists inside it.
  YAML: execution.csv_file
  Precedence: A nonempty CLI value overrides YAML. A single file supplied through the effective dataset path replaces this selection. Keep the dataset format consistent with the file.
  Parser default: null
  Converter: builtins.str
--dataset-path DATASET_PATH  Path to a dataset directory or single CSV file to process
  Optional / store value / values per occurrence 1
  Values: Existing directory or single .csv file for normal execution
  Default: Unset, use dataset.datasets
  Usage: Last value wins. Quote spaces. Normal execution resolves from the working directory. A file selects its parent directory and replaces --csv. A directory retains the CSV override or scans nonrecursively with stacking.ignore_files and stacking.match_filenames_to_process. Cache statistics and model pruning require this explicit CLI option.
  YAML: execution.dataset_path or dataset.datasets
  Precedence: CLI then execution.dataset_path. Any non-null path replaces the dataset map for normal processing. An empty CLI path resolves to the working directory.
  Parser default: null
  Converter: builtins.str
--enable-automl  Enable AutoML pipeline method toggle
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On for the method, off in stacking-full
  Usage: Repeatable. Allow AutoML on original data after the combined grid. The regular separate-file grid has no such follow-up. Use --automl-only to request isolated per-file searches with --separate-files. The automl.enabled field does not gate this method.
  YAML: stacking.methods.automl
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: null
  Constant: true
--disable-automl  Disable AutoML pipeline method toggle
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: AutoML method on, off in stacking-full
  Usage: Repeatable. Skip both AutoML searches while retaining regular grid settings.
  YAML: stacking.methods.automl
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: true
  Constant: false
--target-column TARGET_COLUMN  Exact normalized classification target name (overrides dataset.target_column)
  Optional / custom action TargetColumn / values per occurrence 1
  Values: Nonblank case-sensitive source column name, YAML null for detection
  Default: Unset, use the final column if candidate detection is consistent or finds no match
  Usage: Identical repeats allowed. Conflicting names fail parsing. Quote spaces. Use the exact name after header whitespace is stripped. The supplied value is not trimmed. A missing target, duplicate names or ambiguous automatic detection cause errors. The selected target moves last for positional readers. Combined data uses attack_type.
  YAML: dataset.target_column, dataset.label_candidates for detection
  Precedence: CLI then YAML then automatic detection. Detection checks candidate names and attack_type except y, then label or target substrings if needed, ignoring case. Explicit targets scope results and caches under Target-v1- followed by the first 24 hexadecimal digits of the target name's SHA-256 digest.
  Parser default: null
--automl-trials AUTOML_TRIALS  Number of AutoML trials
  Optional / store value / values per occurrence 1
  Values: Integer trial count per model study
  Default: 50
  Usage: The CLI accepts any integer. Nonpositive counts allow no trials. Fresh sequential trials optimize weighted F1 on training folds. Pruned attempts count toward the limit. Without a completed model trial the pipeline returns before ensemble search and holdout evaluation.
  YAML: automl.n_trials
  Precedence: Last value wins. Explicit CLI then YAML then built-in default. Budget options alone do not enable AutoML.
  Parser default: null
  Converter: builtins.int
--automl-stacking-trials AUTOML_STACKING_TRIALS  Number of stacking trials
  Optional / store value / values per occurrence 1
  Values: Integer trial count per AutoML ensemble study
  Default: 20
  Usage: The CLI accepts any integer. Nonpositive counts skip this search. It needs at least two distinct model types among the completed candidates retained by automl.stacking_top_n (default 5). --disable-stacking affects only the regular grid. AutoML freezes search choices before evaluating on the holdout.
  YAML: automl.stacking_trials
  Precedence: Last value wins. Explicit CLI then YAML then built-in default. Budget options alone do not enable AutoML.
  Parser default: null
  Converter: builtins.int
--automl-timeout AUTOML_TIMEOUT  AutoML timeout in seconds
  Optional / store value / values per occurrence 1
  Values: Integer seconds per study
  Default: 3600 seconds
  Usage: The CLI accepts any integer. Optuna checks before starting each trial, so an active trial can overrun. Zero or negative prevents trials. Each study gets its own timeout. Completed counts can vary even with fixed seeds. Final evaluation and export are outside this limit.
  YAML: automl.timeout
  Precedence: Last value wins. Explicit CLI then YAML then built-in default. Budget options alone do not enable AutoML.
  Parser default: null
  Converter: builtins.int
--test-augmentation  Enable data augmentation testing
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off on CLI, on in stacking-full
  Usage: Repeatable. With stacking.methods.augmentation enabled and usable samples, compare original training with training that includes synthetic rows. Evaluation keeps the original test data fixed.
  YAML: execution.test_data_augmentation
  Precedence: The last test or no-test switch wins. Omission replaces YAML with false even when YAML is true. stacking-full supplies --test-augmentation before ARGS. Both isolated modes force testing off.
  Parser default: false
  Constant: true
--no-test-augmentation  Disable data augmentation testing
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Testing off on CLI, on in stacking-full
  Usage: Repeatable. Skip synthetic training comparisons while preserving the augmentation method setting.
  YAML: execution.test_data_augmentation
  Precedence: The last test or no-test switch wins. Omission replaces YAML with false even when YAML is true. stacking-full supplies --test-augmentation before ARGS. Both isolated modes force testing off.
  Parser default: true
  Constant: false
--allow-generator-holdout  Exploratory augmentation only (CLI switch, default off, no value). Permit a legacy generator whose recorded source is an original classification CSV. Test scores may be optimistic. Requires compatibility provenance. Writes separate GeneratorHoldout results and caches.
  Optional / enable / values per occurrence 0
  Values: Switch, no value
  Default: Off
  Usage: Repeatable. Spell --allow-generator-holdout in full. Under compatibility provenance only, allow a generator source path matching an original classification CSV for legacy manifests lacking both training_input_population and population. Other validation still applies. The generator may have seen test rows, making scores optimistic. Treat results as exploratory. This consent alone does not enable augmentation.
  YAML: CLI only. Strict provenance conflicts even with optional recording disabled.
  Precedence: Consent is required on each invocation. Saved consent is discarded. Results, caches and models use a separate GeneratorHoldout directory. Comparison filenames gain a GeneratorHoldout- prefix. Cached augmented rows with mismatched consent are rejected.
  Parser default: false
  Constant: true
--augmentation-selection {legacy,nested_v1}  Override the reproducible synthetic row selection policy
  Optional / store value / values per occurrence 1
  Values: String, legacy or nested_v1
  Default: legacy
  Usage: Last value wins. Sample without replacement by class. Legacy uses ratio-specific seeds for 0.25, 0.50, 0.75 and 1.00 synthetic rows per original training row. nested_v1 also accepts 0.05, 0.10 and 0.15 and takes prefixes of a fixed per-class priority order for the same seed and population. Available samples can limit quotas. The policy enters augmented model identity.
  YAML: stacking.augmentation_selection, stacking.augmentation_ratios, stacking.augmentation_allocation and evaluation.random_state
  Precedence: CLI overrides the selection policy only. Ratios default to the four legacy values and allocation defaults to proportional. The evaluation seed defaults to 42 before run adjustments.
  Choices: "legacy", "nested_v1"
  Parser default: null
--combined-files  Enable combined files evaluation mode (directory-based batch processing)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: Repeatable. Pool the selected files within each directory using common numeric predictors. stacking-full supplies this switch before ARGS. This is the only mode supporting feature-set workers with a selected run.
  YAML: stacking.combined_files_evaluation
  Precedence: --both wins in any position. Otherwise the last --combined-files or --separate-files wins, then YAML true selects combined and false selects separate. CLI launch replaces execution.execution_mode even after execution.classification_mode translation.
  Parser default: null
  Constant: true
--separate-files  Enable separate files evaluation mode (single-file processing)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Evaluate each selected file independently. Can override stacking-full's combined preset. The mode switches leave stacking.combined_files_evaluation unchanged. Some HPO lookups still read it.
  YAML: stacking.combined_files_evaluation
  Precedence: --both wins in any position. Otherwise the last --combined-files or --separate-files wins, then YAML true selects combined and false selects separate. CLI launch replaces execution.execution_mode even after execution.classification_mode translation.
  Parser default: true
  Constant: false
--both  Run both separate_files and combined_files pipelines sequentially
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Repeatable. The regular pipeline evaluates separate files first, then combines them within the same input path. Cache recovery lists combined references first.
  YAML: CLI only
  Precedence: --both wins in any position. Otherwise the last --combined-files or --separate-files wins, then YAML true selects combined and false selects separate. CLI launch replaces execution.execution_mode even after execution.classification_mode translation.
  Parser default: false
  Constant: true
--stacking-results-dir STACKING_RESULTS_DIR  Directory to save stacking results (relative to dataset root)
  Optional / store value / values per occurrence 1
  Values: Nonblank relative directory within the dataset root
  Default: Stacking
  Usage: Last value wins. Quote spaces. Use a dedicated subdirectory per output scope. The Stacking output helper creates directories relative to the dataset directory or a file's parent. Avoid traversal and symlink escapes because the resolved containment check follows directory creation.
  YAML: stacking.results_dir
  Precedence: Nonempty CLI then YAML then default. Target-specific scoping applies after this override.
  Parser default: null
  Converter: builtins.str
--top-n-features TOP_N_FEATURES  Number of top features to show in heatmap (overrides config)
  Optional / store value / values per occurrence 1
  Values: Positive integer feature count
  Default: 15
  Usage: Last value wins. Nonpositive CLI values fail during configuration. Limit the separate-file feature usage CSV and heatmap to the most frequent features across models, capped at available features. Training predictors are unchanged.
  YAML: stacking.top_n_features_heatmap
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--enable-augmentation  Enable data augmentation method toggle
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: Repeatable. Also request --test-augmentation and supply matching synthetic samples for ratio runs. This switch does not train a generator.
  YAML: stacking.methods.augmentation
  Precedence: The last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full enables the method before ARGS. Both isolated modes force it off.
  Parser default: null
  Constant: true
--disable-augmentation  Disable data augmentation method toggle
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Method on
  Usage: Repeatable. Suppress augmentation ratios even with --test-augmentation.
  YAML: stacking.methods.augmentation
  Precedence: The last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full enables the method before ARGS. Both isolated modes force it off.
  Parser default: true
  Constant: false
--enable-feature-selection  Enable feature selection method toggle
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: Repeatable. Permit configured predictors and selector artifacts in the regular evaluation grid. Each strategy still needs its own inputs. This switch alone does not launch selector scripts.
  YAML: stacking.methods.feature_selection
  Precedence: The last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full enables the method before ARGS. Both isolated modes force it off.
  Parser default: null
  Constant: true
--disable-feature-selection  Disable feature selection method toggle
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Method on
  Usage: Repeatable. Restrict regular evaluation to Full Features even when --feature-sets omits full or --features supplies an explicit list.
  YAML: stacking.methods.feature_selection
  Precedence: The last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full enables the method before ARGS. Both isolated modes force it off.
  Parser default: true
  Constant: false
--enable-hyperparameters  Enable hyperparameter optimization method toggle
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On, also enabled by stacking-full
  Usage: Repeatable. Add eligible optimized variants alongside defaults using existing HPO artifacts. No optimization job starts. stacking.hpo_artifact_policy defaults to exact_or_single. Missing compatible parameters can leave only defaults. Feature-aware HPO can conflict with cache-driven reruns.
  YAML: stacking.methods.hyperparameter_optimization
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: null
  Constant: true
--disable-hyperparameters  Disable hyperparameter optimization method toggle
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Imported hyperparameters on, also enabled by stacking-full
  Usage: Repeatable. Keep the regular grid on default model settings. AutoML search budgets are independent.
  YAML: stacking.methods.hyperparameter_optimization
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: true
  Constant: false
--enable-stacking  Enable stacking classifier evaluation
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On, off in stacking-full
  Usage: Repeatable. Include StackingClassifier in the regular evaluation plan. With imported tuned parameters its inner predictions depend on prior tuning. This is not nested cross-validation. Strict provenance rejects tuned ensemble rows.
  YAML: stacking.methods.stacking
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: null
  Constant: true
--disable-stacking  Disable stacking classifier evaluation
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: StackingClassifier on, off in stacking-full
  Usage: Repeatable. Exclude the regular ensemble. Individual models remain eligible. To skip the AutoML ensemble search too, set --automl-stacking-trials 0.
  YAML: stacking.methods.stacking
  Precedence: Isolation takes priority. Otherwise the last enable or disable switch for this method wins over YAML. stacking passes only ARGS. stacking-full supplies its preset before ARGS.
  Parser default: true
  Constant: false
--stacking-only  Run only StackingClassifier with full features and default hyperparameters
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Force StackingClassifier with full features and default model settings. Clear explicit features and exclude individual classifier rows and AutoML. Allowlist and skip rules still apply. Both isolated modes disable feature selection, imported hyperparameters, augmentation, augmented testing, explainability and the memory watcher.
  YAML: stacking.stacking_only
  Precedence: One CLI mode clears the opposite YAML mode. Two CLI modes conflict. With neither switch, both YAML modes true cause an error. Isolation overrides method switches in any order.
  Parser default: null
  Constant: true
--automl-only  Run only the AutoML pipeline without the regular classifier grid
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Force AutoML on original inputs and bypass the regular classifier grid. AutoML can still search ensembles. Successful runs export to a fresh attempt directory under AutoML in the Stacking output directory. Both isolated modes disable feature selection, imported hyperparameters, augmentation, augmented testing, explainability and the memory watcher.
  YAML: stacking.automl_only
  Precedence: One CLI mode clears the opposite YAML mode. Two CLI modes conflict. With neither switch, both YAML modes true cause an error. Isolation overrides method switches in any order.
  Parser default: null
  Constant: true
--enable-explainability  Enable model explainability (overrides config)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: Repeatable. Explain eligible original-only models on original test rows. Cached metrics need the matching model artifact. SHAP, LIME, permutation and model importance have separate settings. Reports use explainability.output_subdir (default explainability). RAM checks govern child process dispatch with synchronous fallback.
  YAML: explainability.enabled
  Precedence: CLI then YAML then default. Opposite switches conflict. Both isolated modes disable explanations.
  Parser default: null
  Constant: true
--disable-explainability  Disable model explainability (overrides config)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Explanations on
  Usage: Repeatable. Skip explanation jobs while retaining method settings and evaluation.
  YAML: explainability.enabled
  Precedence: CLI then YAML then default. Opposite switches conflict. Both isolated modes disable explanations.
  Parser default: null
  Constant: false
--enable-model-recovery  Enable historical persisted-model recovery for missing recoverable metrics and artifacts
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Excludes --disable-model-recovery. Eligible runs can read saved models and evaluation evidence to backfill missing metrics in cache and final results. Requires model retention and disables sequential combined preprocessing reuse.
  YAML: stacking.model_recovery
  Precedence: The CLI requires explicit opt-in. Omitting both switches overrides YAML true with false.
  Parser default: false
  Constant: true
--disable-model-recovery  Disable historical persisted-model recovery (default)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Historical recovery off
  Usage: Repeatable. Excludes --enable-model-recovery. Ordinary cache hits and cached reruns remain available.
  YAML: stacking.model_recovery
  Precedence: Explicit false and the CLI default both override YAML.
  Parser default: false
  Constant: false
--keep-trained-models  Retain completed classifier models for later inference or analysis
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Excludes --discard-completed-models. Retain completed classifier artifacts for later use. Allow disk space for exports. This blocks offline pruning.
  YAML: stacking.keep_trained_models
  Precedence: Explicit true overrides YAML. Omit both switches to inherit the validated boolean or default.
  Parser default: null
  Constant: true
--discard-completed-models  Avoid unnecessary completed classifier exports when no configured consumer needs them (default)
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Retain only when required
  Usage: Repeatable. Excludes --keep-trained-models. Avoid optional exports without deleting existing files. Historical recovery, skip-train, original-only explainability and required model consumers still retain artifacts. AutoML best-model export is separate.
  YAML: stacking.keep_trained_models
  Precedence: Explicit false overrides YAML true. Omit both switches to inherit the validated boolean or default.
  Parser default: null
  Constant: false
--cache-statistics-only  Refresh reports for all cached runs in the explicit dataset output directory; do not train
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Repeatable. Excludes --prune-completed-models. Use an existing dataset path. Read all cache families and runs. A shared interprocess lock requires an existing sibling lock file. Without it only the local thread lock applies. Avoid concurrent writers. Write CSV and PNG reports under Statistics with an exclusive Manifest.csv lock. Exit before training.
  YAML: None. stacking.cache_statistics.enabled controls automatic refresh only (boolean, default true).
  Precedence: CLI only. Requires an explicit --dataset-path and no positive run workers. Clear run selection with --experiment-run-workers 1=0. Recovery reporting takes precedence.
  Parser default: false
  Constant: true
--prune-completed-models {preview,apply}  Offline maintenance only: preview or delete verified completed classifier binaries for one explicit --dataset-path; stop all other jobs first
  Optional / store value / values per occurrence 1
  Values: String, preview or apply
  Default: Off
  Usage: Last value wins. Excludes --cache-statistics-only. Use one existing source file or combined dataset directory. Stop all readers and writers, including other checkouts. Disable retention, historical recovery, skip-train and explainability. Both modes take a nonblocking exclusive session lock and lock artifact directories. Never remove lock files. Preview first. Apply permanently deletes eligible binaries and original metadata after saving .retired.json receipts. Requires unique links, matching primary and backup rows, verified model metadata and confusion matrices. Inspect partial failures. CSV files, backups, PCA and AutoML artifacts remain.
  YAML: None
  Precedence: CLI only. Requires an explicit --dataset-path and no positive run workers. Clear run selection with --experiment-run-workers 1=0. Recovery reporting takes precedence.
  Choices: "preview", "apply"
  Parser default: null
--n-jobs N_JOBS  Override evaluation.n_jobs for estimators that support parallel fitting (-1 uses all processors; 1 is memory-safe)
  Optional / store value / values per occurrence 1
  Values: Nonzero integer job count
  Default: 1
  Usage: Last value wins. Request parallelism for supported estimators. Use -1 for all processors or 1 for serial work. CLI accepts other negatives but estimator support varies. evaluation.threads_limit equal to 1 also forces one job. A reduction can send a Telegram notice. Low-memory mode or total RAM at or below evaluation.ram_threshold_gb forces one (128 GiB built in, 32 GiB in config.yaml.example).
  YAML: evaluation.n_jobs
  Precedence: CLI then YAML then default, subject to the resource guard after startup summaries.
  Parser default: null
  Converter: builtins.int
--feature-extraction-n-jobs FEATURE_EXTRACTION_N_JOBS  Override evaluation.feature_extraction_n_jobs for feature extraction/transformation stages such as PCA, not classifier training (-1 uses available CPUs; 1 is memory-safe)
  Optional / store value / values per occurrence 1
  Values: Integer thread count, -1 or positive
  Default: 1
  Usage: Last value wins. Set PCA numerical threads independently of estimator jobs. Use -1 for the CPU count. Positive requests are capped at the CPU count with a fallback of one CPU. Low-memory mode or total RAM at or below evaluation.ram_threshold_gb forces one (128 GiB built in, 32 GiB in config.yaml.example).
  YAML: evaluation.feature_extraction_n_jobs
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--feature-set-workers FEATURE_SET_WORKERS  Persistent process counts by feature set, for example full=1,ga=1,pca=1,rfe=1,extra_trees=1; only 0 or 1 is supported
  Optional / store value / values per occurrence 1
  Values: Comma-separated full, ga, pca, rfe or extra_trees assignments to integer 0 or 1, or YAML mapping
  Default: All zero, sequential feature processing
  Usage: Last value wins. Example full=1,ga=1. Text keys ignore case and surrounding spaces. Empty entries are skipped. An empty text map, duplicate text keys or unknown names fail. With any positive count, assign one worker to every active combined-grid strategy and none to inactive ones. Explicit Features are unsupported. Workers spawn and memory pressure can limit simultaneous work. Linux adds termination on coordinator death. With selected run IDs only one ID in combined mode is compatible.
  YAML: evaluation.feature_set_workers
  Precedence: CLI replaces the whole YAML map. Omitted keys are zero. YAML null disables feature workers.
  Parser default: null
  Converter: builtins.str
--skip-combinations SKIP_COMBINATION, --skip-combination SKIP_COMBINATION  Skip combinations by shell-quoted rule because '&' and '||' are shell operators; '&' means all terms match, '||' means either clause matches, missing dimensions are wildcards, augmentation uses 0-100 with 0 off, repeat option for multiple rules
  Optional / append / values per occurrence 1
  Values: Nonempty rule string per occurrence, YAML list of strings
  Default: Empty list, skip nothing
  Usage: Quote each expression. Use & for all terms in a clause and || between alternative clauses. Omitted fields match anything. No parentheses, negation, &&, single |, empty terms or contradictory values in a clause. Use field=value or a bare alias. Names ignore case and separators. feature or feature_set accepts full, explicit, extra_trees, ga, pca, rfe. Longer aliases include full_features, explicit_features, extra_trees_features, genetic_algorithm, ga_features, pca_components and rfe_features. classifier or model accepts random_forest, svm, xgboost, xgb, logistic_regression, knn, nearest_centroid, gradient_boosting, lightgbm, lgbm, mlp, ft_transformer, tabular_resnet, resnet18, autoencoder, lstm, extra_trees, decision_tree, stacking. Bare extra_trees means the feature set. Other classifier aliases include support_vector_machine, k_nearest_neighbors, mlp_neural_net, neural_net, extra_trees_classifier and stacking_classifier. hyperparameters or hyperparameter_mode accepts default or optimized, optionally followed by _hyperparameters. augmentation or augmentation_ratio takes integer percentages 0 through 100 without a percent sign. Zero means original only. Example --skip-combinations 'model=extra_trees & optimized & 25 || pca & svm'. The legacy --skip-combination appends to the same list. Confirmed feature-worker OOM recovery can append an exact skip rule while retaining existing rules.
  YAML: stacking.skip_combinations
  Precedence: Repeat to match any rule. CLI replaces the corresponding YAML list independently. Apply the allowlist first, then skip rules, before cache checks. Overlaps never duplicate work.
  Parser default: null
--only-combination ONLY_COMBINATION  Run only combinations matched by a shell-quoted rule using the same syntax as --skip-combinations; repeat for additional allowed combinations
  Optional / append / values per occurrence 1
  Values: Nonempty rule string per occurrence, YAML list of strings
  Default: Empty list, allow every generated combination
  Usage: Quote each expression. Use & for all terms in a clause and || between alternative clauses. Omitted fields match anything. No parentheses, negation, &&, single |, empty terms or contradictory values in a clause. Use field=value or a bare alias. Names ignore case and separators. feature or feature_set accepts full, explicit, extra_trees, ga, pca, rfe. Longer aliases include full_features, explicit_features, extra_trees_features, genetic_algorithm, ga_features, pca_components and rfe_features. classifier or model accepts random_forest, svm, xgboost, xgb, logistic_regression, knn, nearest_centroid, gradient_boosting, lightgbm, lgbm, mlp, ft_transformer, tabular_resnet, resnet18, autoencoder, lstm, extra_trees, decision_tree, stacking. Bare extra_trees means the feature set. Other classifier aliases include support_vector_machine, k_nearest_neighbors, mlp_neural_net, neural_net, extra_trees_classifier and stacking_classifier. hyperparameters or hyperparameter_mode accepts default or optimized, optionally followed by _hyperparameters. augmentation or augmentation_ratio takes integer percentages 0 through 100 without a percent sign. Zero means original only. Example --only-combination 'full & stacking & default & 0'. Unmatched rules can leave no eligible work. Rules cannot enable missing methods. Strict provenance rejects retained StackingClassifier combinations with tuned parameters, augmentation or fixed GA, RFE, PCA or Extra Trees selection before inner folds.
  YAML: stacking.only_combinations
  Precedence: Repeat to match any rule. CLI replaces the corresponding YAML list independently. Apply the allowlist first, then skip rules, before cache checks. Overlaps never duplicate work.
  Parser default: null
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch. Enabled can request boot recovery even with OOM retries off. Boot has a separate attempt budget. Normal startup checks recovery before full parsing using --config or config.yaml beside stacking.py. Exact -h or --help, --cache-statistics-only, --prune-completed-models and cache recovery (--cache-recovery-only or execution.cache_recovery_only true) bypass supervision and optional recording. Maintenance and cache recovery still merge settings and validate OOM limits.
  YAML: stacking.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides stacking, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries. Persistent feature-worker recovery requires attributable OOM evidence and an exact skip rule. Multiple selected runs prevent this worker restart.
  YAML: stacking.oom_recovery.enabled or stacking.auto_restart_on_oom
  Precedence: CLI including explicit false, then stacking.oom_recovery.enabled, then stacking.auto_restart_on_oom, then true. Stacking ignores execution.oom_recovery.enabled. The worker writes an explicit CLI switch to both Stacking keys. Status displays can reflect the legacy value alone.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: stacking.oom_recovery.enabled or stacking.auto_restart_on_oom
  Precedence: CLI including explicit false, then stacking.oom_recovery.enabled, then stacking.auto_restart_on_oom, then true. Stacking ignores execution.oom_recovery.enabled. The worker writes an explicit CLI switch to both Stacking keys. Status displays can reflect the legacy value alone.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches. Zero leaves supervision enabled when requested but permits no extra OOM launches.
  YAML: stacking.oom_recovery.max_restart_attempts, stacking.oom_max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI, then the listed YAML keys in order, then the default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: stacking.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides stacking, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins. Multiply the initial delay by this factor for each retry after the first, up to the cap.
  YAML: stacking.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides stacking, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: stacking.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides stacking, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--sort-pending-by-elapsed-time  Sort pending classifier combinations by historical elapsed_time_s within comparable groups
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Conflicts with every other sorting switch. Order comparable combined-grid tasks by shorter cached elapsed_time_s first. Use positive finite seconds, preferring the exact-shape median, then group median, then classifier mean. Missing estimates go last and ties retain order. The sequential combined path requires complete feature metadata and keeps StackingClassifier last. Ordinary separate-file grids do not apply this elapsed-time sort.
  YAML: stacking.sort_pending_by_elapsed_time
  Precedence: CLI enables elapsed ordering and disables metric sorting after validating stacking.pending_sort. Enabled YAML metric sorting otherwise takes priority.
  Parser default: null
  Constant: true
--no-sort-pending-by-elapsed-time  Disable runtime-based pending classifier ordering
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Elapsed sorting off
  Usage: Repeatable. Conflicts with every other sorting switch. Disable elapsed-time queue ordering. A metric policy can still use time to break ties.
  YAML: stacking.sort_pending_by_elapsed_time
  Precedence: CLI false overrides YAML. Leave stacking.pending_sort unchanged.
  Parser default: null
  Constant: false
--sort-pending-by-f1  Sort pending classifiers by current-run cached weighted F1
  Optional / store constant / values per occurrence 0
  Values: Switch, weighted F1 from 0 to 1
  Default: Off
  Usage: Higher weighted F1 first, then shorter positive elapsed time. Rank pending classifiers within comparable groups using current-run cache evidence. Prefer exact ratio and mode, then the same training mode, then the other supported training mode within the same classifier, dataset, execution, attack, feature and hyperparameter scope. Missing primary scores cannot rank a classifier. Missing values sort last per criterion. Ties stay stable and StackingClassifier stays last in its group. Ranking cannot authorize cache reuse or dictate global worker completion order.
  YAML: stacking.pending_sort.enabled, criteria, cache_scope and missing_metrics
  Precedence: Repeat the same switch only. All six sorting switches are mutually exclusive. Validate YAML even when disabled. A metric preset replaces criteria and disables elapsed-time sorting. With no CLI override, enabled metric sorting takes priority. Incompatible with cached reruns.
  Parser default: null
  Constant: "f1"
--sort-pending-by-accuracy  Sort pending classifiers by current-run cached accuracy
  Optional / store constant / values per occurrence 0
  Values: Switch, accuracy from 0 to 1
  Default: Off
  Usage: Higher accuracy first, then shorter positive elapsed time. Rank pending classifiers within comparable groups using current-run cache evidence. Prefer exact ratio and mode, then the same training mode, then the other supported training mode within the same classifier, dataset, execution, attack, feature and hyperparameter scope. Missing primary scores cannot rank a classifier. Missing values sort last per criterion. Ties stay stable and StackingClassifier stays last in its group. Ranking cannot authorize cache reuse or dictate global worker completion order.
  YAML: stacking.pending_sort.enabled, criteria, cache_scope and missing_metrics
  Precedence: Repeat the same switch only. All six sorting switches are mutually exclusive. Validate YAML even when disabled. A metric preset replaces criteria and disables elapsed-time sorting. With no CLI override, enabled metric sorting takes priority. Incompatible with cached reruns.
  Parser default: null
  Constant: "accuracy"
--sort-pending-by-metrics  Sort pending classifiers by current-run cached weighted F1, then accuracy
  Optional / store constant / values per occurrence 0
  Values: Switch, weighted F1 and accuracy from 0 to 1
  Default: Off
  Usage: Higher weighted F1 first, then higher accuracy, then shorter positive elapsed time. This is also the default YAML criteria order. Supply a nonempty list of distinct single-key mappings starting with weighted_f1_score or accuracy (desc). Only elapsed_time_s (asc) may follow as a time tie-breaker and must come last. Use cache_scope current_run and missing_metrics last. Rank pending classifiers within comparable groups using current-run cache evidence. Prefer exact ratio and mode, then the same training mode, then the other supported training mode within the same classifier, dataset, execution, attack, feature and hyperparameter scope. Missing primary scores cannot rank a classifier. Missing values sort last per criterion. Ties stay stable and StackingClassifier stays last in its group. Ranking cannot authorize cache reuse or dictate global worker completion order.
  YAML: stacking.pending_sort.enabled, criteria, cache_scope and missing_metrics
  Precedence: Repeat the same switch only. All six sorting switches are mutually exclusive. Validate YAML even when disabled. A metric preset replaces criteria and disables elapsed-time sorting. With no CLI override, enabled metric sorting takes priority. Incompatible with cached reruns.
  Parser default: null
  Constant: "metrics"
--no-sort-pending-by-metrics  Disable pending metric ordering
  Optional / store constant / values per occurrence 0
  Values: Switch
  Default: Metric sorting off
  Usage: Repeatable. Conflicts with every other sorting switch. Keep the configured criteria but turn off metric ranking. Cached reruns can still use their own F1 ordering.
  YAML: stacking.pending_sort.enabled, criteria, cache_scope and missing_metrics
  Precedence: Override enabled after YAML validation. Leave stacking.sort_pending_by_elapsed_time unchanged.
  Parser default: null
  Constant: "disabled"
--rerun-cached-experiments [RERUN_CACHED_EXPERIMENTS]  Ensure cached experiments have every run from 1 through requested total, ordered by descending cached F1 score
  Optional / store value / values per occurrence zero or one
  Values: Optional positive integer. YAML true means 1 and false, null or 0 disables reruns
  Default: Off (0). A bare switch requests 1
  Usage: Last value wins. Target total coverage for runs 1 through the requested count, subject to --max-cached-experiments. Skip completed destinations and train missing compatible cached combinations in descending cached F1 order. Excludes positive run workers and enabled pending metric sorting.
  YAML: stacking.rerun_cached_experiments
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Constant: 1
--max-cached-experiments MAX_CACHED_EXPERIMENTS  Maximum total logical cached result runs allowed in cached rerun mode
  Optional / store value / values per occurrence 1
  Values: Positive integer. YAML null or false removes the cap
  Default: Unlimited
  Usage: Last value wins. Cap the requested total number of logical runs. Never delete higher runs or limit rows per run. The CLI cap requires --rerun-cached-experiments on the same command even when YAML enables reruns.
  YAML: stacking.max_cached_experiments
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
--experiment-run-workers RUN=0|1,...  Replace evaluation.experiment_run_workers. An absent or all-zero map runs 1 through --experiment-runs sequentially. Positive entries select only those IDs in numeric order, e.g. 2=1,6=1, regardless of the count. Multiple IDs use resource-admitted processes on Linux or macOS and require feature-set workers off. Feature workers support only a single selected ID in combined mode.
  Optional / custom action _RunWorkers / values per occurrence 1
  Values: One comma-separated RUN=0 or RUN=1 map. Decimal IDs 1 through 4294967295 without leading zeros
  Default: Empty map
  Usage: Example 2=1,6=1. No spaces, duplicate IDs, empty entries or repeated flags. Positive entries select only those IDs in numeric admission order regardless of --experiment-runs. Multiple IDs require Linux or macOS for execution and all feature workers off. Cache recovery can inspect multiple IDs on other platforms. CPU, memory and disk budgets can defer work. Positive selection conflicts with cached reruns, cache statistics and model pruning. Use 1=0 to clear selection.
  YAML: evaluation.experiment_run_workers, YAML mapping with integer or decimal string IDs and integer 0 or 1
  Precedence: CLI replaces YAML. Malformed YAML run maps can fail before overrides. Positive selection requires valid integer seeds in the range 0 through 4294967295.
  Parser default: null
--experiment-runs EXPERIMENT_RUNS  Total repeated runs required for every logical stacking experiment
  Optional / store value / values per occurrence 1
  Values: Integer run count >= 1
  Default: 1
  Usage: Last value wins. An absent or all-zero worker map normally schedules runs 1 through this count sequentially. Run 1 keeps configured seeds. Later runs add the run ID minus one modulo 4294967295 to each base seed. Keep IDs distinct for recovery.
  YAML: stacking.experiment_runs
  Precedence: CLI then YAML then default. Positive run selection and cache-driven reruns have their own allocation. The count must remain valid even when selecting specific IDs.
  Parser default: null
  Converter: builtins.int
--training-progress-interval-minutes TRAINING_PROGRESS_INTERVAL_MINUTES  Training, prediction and waiting progress interval in positive finite minutes (default: 15)
  Optional / store value / values per occurrence 1
  Values: Positive finite number of minutes
  Default: 15 minutes
  Usage: Last value wins. Set the recurring training, prediction and admission wait reporting interval. Fractional minutes are allowed. Phase changes can report sooner. Watcher sampling uses a separate seconds setting.
  YAML: evaluation.training_progress_interval_minutes
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--low-memory  Enable low memory mode for pandas operations
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Enable pandas low_memory for CSV and tab-separated TXT reads. The guard limits estimator jobs and PCA threads to one. This does not impose a process memory cap.
  YAML: execution.low_memory
  Precedence: The switch enables this over YAML. Omission preserves YAML. No inverse switch.
  Parser default: false
  Constant: true
--dataset-file-format DATASET_FILE_FORMAT  File format for dataset files: arff, csv, parquet, txt
  Optional / store value / values per occurrence 1
  Values: Lowercase string, arff, csv (comma), parquet or txt (tab)
  Default: csv
  Usage: Last value wins. stacking-full supplies csv before ARGS. The parser accepts arbitrary strings. Extension lookup lowercases the value and falls back to .csv for unknown names. The loader rejects unsupported values including uppercase spellings. Select the directory scan extension and the reader even for an explicit file.
  YAML: stacking.dataset_file_format
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--augmentation-file-format AUGMENTATION_FILE_FORMAT  File format for augmentation files: arff, csv, parquet, txt
  Optional / store value / values per occurrence 1
  Values: Lowercase string, arff, csv (comma), parquet or txt (tab)
  Default: csv
  Usage: Last value wins. stacking-full supplies csv before ARGS. The parser accepts arbitrary strings. Extension lookup lowercases the value and falls back to .csv for unknown names. The loader rejects unsupported values including uppercase spellings. Select the synthetic sample extension and reader independently of the original format. By default look under Data_Augmentation/Samples beside each original for its filename stem plus _data_augmented and the extension. This option alone does not enable augmentation.
  YAML: stacking.augmentation_file_format
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--feature-sets FEATURE_SETS  Comma-separated feature set strategies to enable: full,pca,rfe,ga,extra_trees (overrides config toggles)
  Optional / store value / values per occurrence 1
  Values: Comma-separated string of full, pca, rfe, ga, extra_trees
  Default: All five enabled
  Usage: Last value wins. Trim entries, ignore blanks, case and repeats. Unknown names fail. Only listed strategies remain enabled. An empty list clears all five toggles. Explicit predictors are independent. The planner considers Full, Explicit, Extra Trees, GA, PCA and RFE in that order, subject to available artifacts and duplicate suppression.
  YAML: stacking.feature_sets_config.use_full, use_pca, use_rfe, use_ga and use_extra_trees in the same section
  Precedence: CLI replaces the corresponding YAML settings. Disabling feature selection or choosing --stacking-only forces full features. --automl-only bypasses the regular grid.
  Parser default: null
  Converter: builtins.str
--features EXPLICIT_FEATURES  Comma-separated explicit feature names
  Optional / store value / values per occurrence 1
  Values: Comma-separated predictor names, YAML list
  Default: Empty list
  Usage: Last value wins. Quote spaces. Trim entries and discard blanks. At least one nonempty name is required on CLI. Add an Explicit Features set. Match without case distinctions and collapse repeated spaces. Preserve first-match order and skip duplicate or missing predictors. With no matches the planner omits this set and direct assembly can fail. Persistent feature-set workers do not support this set.
  YAML: stacking.feature_sets_config.explicit_features
  Precedence: CLI replaces the corresponding YAML settings. Disabling feature selection or choosing --stacking-only forces full features. --automl-only bypasses the regular grid.
  Parser default: null
  Converter: builtins.str
--enable-memory-watcher  Enable low-overhead memory watcher diagnostics
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off, on in stacking-full
  Usage: Repeatable. Normal execution attempts to start a diagnostic process. A unique directory under memory_watcher.output_directory (default Logs/Memory_Watch relative to the project) holds memory samples, phase events and a summary. Process tree capture defaults on and GPU capture defaults off.
  YAML: memory_watcher.enabled
  Precedence: The last watcher switch wins over YAML. stacking passes only ARGS. stacking-full enables the watcher before ARGS. Both isolated modes force it off.
  Parser default: null
  Constant: true
--disable-memory-watcher  Disable memory watcher diagnostics
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Watcher off, on in stacking-full
  Usage: Repeatable. Skip watcher startup and its allocation reports. Resource admission still applies.
  YAML: memory_watcher.enabled
  Precedence: The last watcher switch wins over YAML. stacking passes only ARGS. stacking-full enables the watcher before ARGS. Both isolated modes force it off.
  Parser default: true
  Constant: false
--memory-watch-interval-seconds MEMORY_WATCH_INTERVAL_SECONDS  Memory watcher sampling interval in seconds
  Optional / store value / values per occurrence 1
  Values: Float seconds, use a finite positive value
  Default: 2 seconds
  Usage: Last value wins. The parser imposes no range check. The watcher sleeps at least 0.1 seconds between samples even for zero or negative requests. Sampling itself adds time. This option does not start the watcher.
  YAML: memory_watcher.sample_interval_seconds
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--memory-watch-threshold-percent MEMORY_WATCH_THRESHOLD_PERCENT  System memory pressure threshold percent
  Optional / store value / values per occurrence 1
  Values: Float percent, use 0 through 100
  Default: 90 percent
  Usage: Last value wins. The parser imposes no range check. The watcher uses the supplied threshold for entry at or above it and exit below it. Run and feature worker admission clamp to 0 through 100 even with the watcher disabled. Low values reduce available memory for scheduling.
  YAML: memory_watcher.system_memory_threshold_percent
  Precedence: Explicit CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--enable-memory-tracemalloc  Enable optional tracemalloc reports at selected phase boundaries
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Requires an enabled watcher for reports. Python allocation snapshots at selected phase boundaries add overhead and can miss native allocations. Text reports use the watcher run directory. memory_watcher.tracemalloc_frame_depth defaults to 25 frames.
  YAML: memory_watcher.capture_tracemalloc
  Precedence: The switch enables tracing over YAML. Omission preserves YAML. It does not enable the watcher.
  Parser default: false
  Constant: true
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence. Normal worker startup records on POSIX before full parsing.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks. Artifact policy still applies.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled. An explicit path is validated even when recording is disabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence. Strict rejects unverified HPO destination holdouts and StackingClassifier runs with tuned parameters even when recording is disabled.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make stacking-full
Example: make stacking-full ARGS='--dataset-path "data set/training" --target-column Label --n-jobs -1'
Example: make stacking-full ARGS='--enable-stacking --enable-automl --no-test-augmentation --disable-memory-watcher'
Example: make stacking-full ARGS='--dataset-path "Datasets/Example" --enable-augmentation --test-augmentation --allow-generator-holdout'
Example: make stacking-full DETACH=1 LOG_FILE=training-launch.log ARGS=--config=training.yaml
endef

# Contract: Store literal help for standalone_comments_cleaner. Read only through the Make value function.
override define HELP_PAGE_standalone_comments_cleaner
Target: standalone_comments_cleaner
Purpose: Rewrite the 19 paths in FILES relative to the working directory, including main.py and selected Scripts files. Skip missing files. COMMENT_PATTERN removes full comment lines except selected case-sensitive header prefixes such as Logger Setup. This text regex can also remove shebangs, encoding directives and lines in multiline strings. Existing files are rewritten as UTF-8 even without matches. Back up first. Check the success count and diffs because per-file failures can leave partial edits without a failing exit.
Invocation: make standalone_comments_cleaner
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/standalone_comments_cleaner.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/standalone_comments_cleaner.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/standalone_comments_cleaner.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker has no YAML settings. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Check FILES in Scripts/standalone_comments_cleaner.py for the exact writable targets. The list covers 11 root files and 8 paths under Scripts. It does not use the Git index.
Outputs: Review each file in place, including untracked edits. No backup or automatic rollback is created.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ./Logs/standalone_comments_cleaner.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/standalone_comments_cleaner.log. The defaults collide. Startup may erase prior output and mirrored lines can appear twice. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make standalone_comments_cleaner help
Example: make standalone_comments_cleaner DETACH=
endef

# Contract: Store literal help for telegram_bot. Read only through the Make value function.
override define HELP_PAGE_telegram_bot
Target: telegram_bot
Purpose: Inspect the bot CLI or explicitly queue one real test notification. Use make telegram_bot help for offline inspection. The bare target runs setup first, then the script prints usage without a test.
Invocation: make telegram_bot
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./telegram_bot.py. Detached launches use -m utils.detached launch with a log path and the same script and provider checks.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./telegram_bot.py. Offline help works. Real queue writes require POSIX file locks and are unsupported on native Windows.
Prerequisites: Use GNU Make at the repository root. dependencies runs experiment-dependencies to create a missing virtual environment, upgrade pip on creation, install requirements.txt and run utils.table_images. Recursive make services-setup runs utils.service_setup. Allow network access for installation.
Presets: No injected flags, positional arguments or subcommands. ARGS goes to utils.telegram_bot_cli.build_cli_parser. Delivery worker and relay options are unsupported. There is no dry run for --send-test.
Make variables: VENV selects the environment directory (venv). PYTHON_CMD sets the bootstrap interpreter (python3 on Unix, python on Windows). PYTHON overrides the environment interpreter. Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests detachment.
Environment: OS selects the platform. Unix detachment sets PYTHONUNBUFFERED=1. DDOS_NOTIFICATIONS_DISABLED=1 blocks acceptance. On Linux with Telegram enabled, DDOS_NOTIFICATION_SETUP_FAILED=1 also disables notifications for this launch. Linux checks XDG_CONFIG_HOME (default ~/.config) for ddos-telegram providers.
YAML: The script has no YAML options. Linux services-setup reads repository config.yaml when present. telegram.enabled (boolean, default true) controls Telegram service setup and Linux launch provider selection. False skips Telegram setup and provider selection. The bot can still queue a real test. telegram.verify_env does not gate this command.
Precedence: Make command-line assignments override defaults and inherited ARGS (empty by default). Linux provider selection prefers a configured producer or local role, with checkout .env fallback. The selected provider replaces inherited Telegram settings. Without a provider, a complete unrouted environment can suffice. The script loads .env without overriding existing variables.
Inputs: Only use the final example on POSIX with explicit permission to send to the verified chat. Supply TELEGRAM_API_KEY and CHAT_ID privately and grant the bot permission to send.
Outputs: A successful test queues Test message in a private host and account outbox under XDG_STATE_HOME/ddos-detector/telegram (default ~/.local/state/ddos-detector/telegram). Portable routing uses the home-based location. Queue acceptance does not confirm delivery.
Side effects: Make creates the log directory, clears the terminal and may provision Linux boot recovery and Telegram services. A test can wake or launch a delivery worker, contact Telegram and play a completion sound. Repeating the command can send another notification.
Logs: Foreground prints to the terminal. Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and telegram_bot.log). Detached startup does not confirm queue acceptance.
Common errors: Linux provider errors can stop launch. Missing credentials can also produce a warning and normal exit without queuing. Check private provider permissions, queue storage, locks and delivery worker status before retrying.
Quoting: Keep credentials out of ARGS. Quote Make path assignments with spaces. The last example requests a real test.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Usage also appears without arguments
  Usage: Use alone.
  YAML: None
  Precedence: Exit during parsing.
--send-test  durably queue a real Telegram test notification
  Optional / enable / values per occurrence 0
  Values: Boolean switch without a value
  Default: Off, show usage
  Usage: Repeat for the same single request. Even unique prefixes such as --s can send. Only use with permission to send a real message. A private outbox entry can trigger background delivery. Acceptance does not confirm receipt.
  YAML: No bot CLI key
  Precedence: Explicit switch only. DDOS_NOTIFICATIONS_DISABLED=1 blocks acceptance.
  Parser default: false
  Constant: true
Example: make telegram_bot help
Example: make telegram_bot ARGS="--help"
Example: make telegram_bot ARGS="--send-test"
endef

# Contract: Store literal help for unused_functions_finder. Read only through the Make value function.
override define HELP_PAGE_unused_functions_finder
Target: unused_functions_finder
Purpose: Report potentially unused synchronous definitions except __init__. Recursively walk ROOT_DIR, the repository root, including untracked .py files. IGNORE_DIRS excludes .assets, .git, .github, .idea, __pycache__, Datasets, env, Logs and venv. Compare names across all scanned files with simple calls and named first arguments to atexit.register and executor.submit. Attribute calls, dynamic dispatch and duplicate names can mislead the analysis. Read and parse errors can stop it. Findings overwrite Scripts/unused_functions_report.json. No findings leave an older report untouched. Review candidates manually. The script deletes no definitions.
Invocation: make unused_functions_finder
Unix: Foreground uses venv/bin/python3 -m utils.service_setup run-experiment ./Scripts/unused_functions_finder.py. Detached launch uses the same interpreter with -m utils.detached launch, a log path and ./Scripts/unused_functions_finder.py. RUN_AND_LOG skips prepare-experiment for this maintenance target.
Windows: Foreground only via venv/Scripts/python.exe -m utils.service_setup run-experiment ./Scripts/unused_functions_finder.py. DETACH and LOG_FILE have no effect.
Prerequisites: From the repository root GNU Make runs dependencies. experiment-dependencies creates a missing environment, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Recursive make services-setup invokes utils.service_setup before the script.
Presets: No injected flags, positional inputs, subcommands or dry run. RUN_AND_LOG appends ARGS but only standalone -h or --help requests inspection. Scripts.maintenance_help.build_parser declares help. Mixed help is invalid. Unknown arguments can still run the full operation.
Make variables: VENV defaults to venv. PYTHON_CMD selects the bootstrap executable, python3 on Unix or python on Windows. PYTHON selects the environment interpreter. CLEAR_CMD defaults to clear or cls respectively. LOG_DIR defaults to ./Logs. LOG_FILE defaults to empty for automatic naming. On Unix DETACH defaults to empty for foreground. Any nonempty value including 0 requests background execution.
Environment: OS selects the platform. Linux service discovery uses XDG_CONFIG_HOME, default ~/.config. For setup state use absolute XDG_STATE_HOME from the selected producer or local provider, then the inherited value, then ~/.local/state. See make dependencies help for installation and provider settings. Unix detachment sets PYTHONUNBUFFERED=1 and disconnects standard input.
YAML: The worker has no YAML settings. Linux service setup independently reads repository config.yaml when present. telegram.enabled defaults to true. Per-script boot_recovery and oom_recovery override execution defaults. Maintenance scripts do not run as supervised experiments.
Precedence: Command-line assignments override Make defaults and inherited ARGS, empty by default. Explicit PYTHON overrides the path derived from VENV. Only script constants control the task. VERBOSE defaults to false and RUN_FUNCTIONS enables completion sound.
Inputs: Provide readable UTF-8 Python sources and write access to Scripts. Custom environments can enter the scan.
Outputs: Check the latest run before using Scripts/unused_functions_report.json. Findings alone do not fail Make.
Side effects: Setup can download packages and browsers, install Linux libraries and provision user services. Make creates LOG_DIR and clears the terminal. The script can change its process title and play a local sound on completion outside Windows. Only the help example skips setup and execution.
Logs: The worker normally truncates ./Logs/unused_functions_finder.log on startup and mirrors output there. Unix detachment appends stdout and stderr to LOG_DIR/LOG_FILE, default ./Logs/unused_functions_finder.log. The defaults collide. Startup may erase prior output and mirrored lines can appear twice. Choose a distinct LOG_FILE. Make log settings do not relocate the worker log.
Common errors: Check setup errors, terminal support, file permissions and script output. A successful detached launch does not establish task success. Avoid competing runs and preserve backups.
Quoting: Use trusted Make assignments outside ARGS. Quote paths with spaces. Examples use POSIX syntax.
Arguments
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before maintenance imports.
Example: make unused_functions_finder help
Example: make unused_functions_finder DETACH=
Example: make unused_functions_finder DETACH=1 LOG_DIR="launch logs" LOG_FILE=report-launch.log
endef

# Contract: Store literal help for wgangp. Read only through the Make value function.
override define HELP_PAGE_wgangp
Target: wgangp
Purpose: Train a conditional WGAN-GP, generate synthetic flow records from a checkpoint, or do both.
Invocation: make wgangp
Unix: venv/bin/python3 -m utils.service_setup prepare-experiment before launch. Foreground uses the same interpreter with -m utils.service_setup run-experiment ./wgangp.py. Detached runs use -m utils.detached launch with a log path and ./wgangp.py.
Windows: The recipe uses POSIX shell conditionals and cannot run under plain cmd.exe. With a compatible shell and cls available, the Windows branch invokes venv/Scripts/python.exe -m utils.service_setup run-experiment ./wgangp.py in the foreground only. DETACH and LOG_FILE have no effect there.
Prerequisites: Run GNU Make at the repository root. experiment-dependencies creates a missing venv with python3 on Unix or python on Windows, upgrades pip on creation, installs requirements.txt and runs utils.table_images. Allow network access for installation.
Presets: With all seven Make inputs empty, RUN_AND_LOG passes only ARGS to ./wgangp.py, even when the message says no arguments. Otherwise the recipe adds each nonempty input in the order below, then appends ARGS. Without CSV_PATH it announces batch mode and omits --csv_path. With CSV_PATH it announces a directory or single file and passes the same path option in either case.
Make variables: All seven inputs default to empty. CSV_PATH adds --csv_path (file or directory), MODE adds --mode (train, gen or both), EPOCHS adds --epochs (integer total), N_SAMPLES adds --n_samples (0 through 1 for a per-class ratio, above 1 for a total row count). USE_AMP adds --use_amp, COMPILE adds --compile and FROM_SCRATCH adds --from_scratch. Any nonempty toggle value, including 0 or false, enables its switch. Leave empty to preserve YAML. VENV selects the environment directory (venv). PYTHON_CMD overrides the bootstrap interpreter. PYTHON overrides the environment interpreter for installation and launch. Unix DETACH defaults to empty (foreground). Any nonempty value, including 0, requests background launch.
Environment: OS selects the platform. Command-line ARGS overrides inherited ARGS (default empty). Unix may export a validated XDG_STATE_HOME for recovery and sets PYTHONUNBUFFERED=1 when detached.
YAML: Linux service preparation reads repository config.yaml independently of --config. The worker merges the selected YAML over built-in defaults. wgangp selects inputs and mode. training sets optimizer and epoch controls. generator and discriminator configure network layers. gradient_penalty.epsilon stabilizes the norm while training.lambda_gp sets its weight. generation controls sampling, quality configures audits and dataloader controls training batches. Neither Make nor the worker requires a separate batch switch.
Precedence: Command-line Make assignments override inherited inputs. Use utils.wgangp_cli.build_cli_parser options in ARGS. No subcommands or positional inputs. Later scalar options override injected values, then YAML and defaults apply. No inverse CLI switches for the three Make toggles. In gen mode saved training settings can replace YAML or reject conflicting CLI values. See each option below.
Inputs: Use labeled CSVs with numeric predictors and keep evaluation holdouts separate. Only a null effective wgangp.csv_path selects batch processing over dataset.datasets. Missing batch directories are skipped. Existing directories select a nonrecursive CSV scan. Other paths select a single file. For gen supply a trusted matching generator checkpoint via --checkpoint or generation.checkpoint.
Outputs: Look beside each input under Data_Augmentation for Checkpoints, synthetic CSVs in Samples, quality and provenance receipts and data_augmentation_results.csv (variant suffixes can apply). Only single-file generation honors an explicit --out_file. Verified existing outputs can skip work.
Side effects: Creates log directories, clears the terminal and can prepare Linux services, send Telegram messages, play a sound and retry after OOM. Allow for CPU, GPU, memory and disk use. Training may resume and write checkpoints. Generation can persist recovery blocks and replace outputs. FROM_SCRATCH=1 bypasses training resume, can overwrite same-epoch files and does not force regeneration. Use a fresh location. Detached launch does not confirm completion.
Logs: With logging.enabled, worker output goes to paths.logs_dir/wgangp.log (default ./Logs/wgangp.log). logging.clean clears it on an initial unsupervised attempt by default. Unix detached output appends to LOG_DIR/LOG_FILE (defaults ./Logs and wgangp.log). Choose a distinct LOG_FILE to separate streams. Make log variables do not relocate worker logs.
Common errors: Check CSV paths, label headers, available memory, disk space and checkpoint provenance. For unexpected skips check filters, resume state and output reuse. Inspect detached logs for later failures. Never remove locks or journals from active runs.
Quoting: Keep Make assignments outside ARGS. Only pass trusted text through Make and the shell. Examples use POSIX quoting with double quotes around paths containing spaces. CSV_PATH is forwarded unquoted. For spaces leave it empty and quote the path inside ARGS. Separate list values with spaces. Use --option=-1 for negative numeric syntax only where the option permits it. Negative sample counts are invalid.
Arguments
top level / At most one of --enable-provenance, --disable-provenance
top level / At most one of --auto-restart-on-oom, --no-auto-restart-on-oom
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Display usage and exit during parsing.
--boot-recovery {auto,enabled,disabled}  Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)
  Optional / store value / values per occurrence 1
  Values: String, auto, enabled or disabled
  Default: auto
  Usage: Last value wins. Auto follows effective OOM recovery. Disabled conflicts with enabled OOM recovery. Boot recovery requires a supported Linux launch.
  YAML: wgangp.boot_recovery.policy or execution.boot_recovery.policy
  Precedence: CLI overrides wgangp, then execution, then the built-in default.
  Choices: "auto", "enabled", "disabled"
  Parser default: null
--auto-restart-on-oom  Enable automatic recovery after confirmed OOM
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Ordinary errors do not trigger retries.
  YAML: wgangp.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides wgangp, then execution, then the built-in default.
  Parser default: null
  Constant: true
--no-auto-restart-on-oom  Disable automatic OOM recovery
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled for confirmed OOM. Primary-process supervision requires POSIX.
  Usage: Repeatable. Disable automatic OOM retries.
  YAML: wgangp.oom_recovery.enabled or execution.oom_recovery.enabled
  Precedence: CLI overrides wgangp, then execution, then the built-in default.
  Parser default: null
  Constant: false
--oom-max-restart-attempts OOM_MAX_RESTART_ATTEMPTS  Maximum automatic OOM restarts
  Optional / store value / values per occurrence 1
  Values: Integer >= 0
  Default: 3
  Usage: Last value wins. Count extra launches.
  YAML: wgangp.oom_recovery.max_restart_attempts or execution.oom_recovery.max_restart_attempts
  Precedence: CLI overrides wgangp, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.int
--oom-restart-delay OOM_RESTART_DELAY  Initial restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 10 seconds
  Usage: Last value wins. Zero skips the delay.
  YAML: wgangp.oom_recovery.restart_delay_seconds or execution.oom_recovery.restart_delay_seconds
  Precedence: CLI overrides wgangp, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-backoff-factor OOM_RESTART_BACKOFF_FACTOR  Multiplier for successive restart delays
  Optional / store value / values per occurrence 1
  Values: Finite multiplier >= 1
  Default: 2
  Usage: Last value wins.
  YAML: wgangp.oom_recovery.backoff_factor or execution.oom_recovery.backoff_factor
  Precedence: CLI overrides wgangp, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--oom-restart-max-delay OOM_RESTART_MAX_DELAY  Maximum restart delay in seconds
  Optional / store value / values per occurrence 1
  Values: Finite number of seconds >= 0
  Default: 300 seconds
  Usage: Last value wins. Cap each wait.
  YAML: wgangp.oom_recovery.max_restart_delay_seconds or execution.oom_recovery.max_restart_delay_seconds
  Precedence: CLI overrides wgangp, then execution, then the built-in default.
  Parser default: null
  Converter: builtins.float
--config CONFIG  Path to configuration YAML file (default: config.yaml)
  Optional / store value / values per occurrence 1
  Values: Path to a YAML mapping
  Default: config.yaml then config.yaml.example then built-in defaults
  Usage: Last value wins. Quote spaces. Relative paths use the working directory. Use a trusted file. The supervisor checks settings before full parsing. An explicit missing file prevents OOM retries. An existing file without a .yaml or .yml suffix (case insensitive) also bypasses OOM supervision, including the example file.
  YAML: None
  Precedence: The worker selects the explicit path instead of config.yaml. If absent on disk it tries config.yaml.example. Read or parse failure there or in an existing primary file leaves defaults without another lookup. CLI overrides the selected file merged over defaults.
  Parser default: null
  Converter: builtins.str
--process-name PROCESS_NAME  Process title displayed by htop and similar tools
  Optional / store value / values per occurrence 1
  Values: Nonblank string without NUL
  Default: Generated from script and arguments
  Usage: Last value wins. Quote spaces. Surrounding whitespace is stripped. Titles are visible to other users. Normal startup requires setproctitle even for the generated name.
  YAML: process_name, runtime.process_name, execution.process_name, wgangp.process_name
  Precedence: Apply the CLI or generated title before loading settings. Then prefer CLI, the first non-null YAML name in the listed order, then the generated title.
  Parser default: null
  Converter: builtins.str
--verbose  Enable verbose output messages
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Show additional discovery and preprocessing diagnostics. Ordinary progress still prints when disabled. File logging is independent.
  YAML: execution.verbose
  Precedence: CLI enables verbosity. Omission preserves YAML. No inverse switch.
  Parser default: false
  Constant: true
--no_sound  Disable sound notification
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean for playback
  Default: Playback enabled, skipped on Windows
  Usage: Repeatable. Suppress the completion sound registered at successful exit. Telegram is independent. Playback needs an existing sound.file and a local player from sound.commands.
  YAML: sound.enabled
  Precedence: CLI forces false. Omission preserves YAML. execution.play_sound does not control this callback.
  Parser default: false
  Constant: true
--mode {train,gen,both}  Mode: train, gen, or both
  Optional / store value / values per occurrence 1
  Values: Lowercase train, gen or both
  Default: both
  Usage: Last value wins. train fits only and conflicts with --only-missing-augmented. gen requires a trusted checkpoint (--checkpoint or generation.checkpoint) for generation. both trains then generates using the saved checkpoint or in-memory model. Existing outputs can skip work. Use only the listed modes in YAML.
  YAML: wgangp.mode
  Precedence: Trailing ARGS overrides Make MODE, then YAML then default. wgangp.execution_mode does not select this pipeline.
  Choices: "train", "gen", "both"
  Parser default: null
--csv_path CSV_PATH  Path to CSV training data
  Optional / store value / values per occurrence 1
  Values: Labeled CSV file or directory path, YAML null for batch
  Default: Batch over dataset.datasets, initially ./Datasets/CICDDoS2019/01-12/ and ./Datasets/CICDDoS2019/03-11/
  Usage: Last value wins. Quote spaces. Relative paths use the working directory. Make forwards CSV_PATH unquoted. For spaces omit CSV_PATH. Use ARGS='--csv_path "data set/a.csv"'. Batch skips missing directories. Directory scans are nonrecursive and match .csv ignoring case. execution.ignore_files excludes exact basenames or joined paths (default _data_augmented). execution.match_filenames_to_process restricts exact basenames (default unrestricted). wgangp.generating_order accepts Ascending or Descending by size, otherwise sorted paths (off by default, Ascending in the example).
  YAML: wgangp.csv_path or dataset.datasets
  Precedence: Trailing ARGS overrides Make CSV_PATH then YAML. Only a null effective path selects batch, regardless of Make's status message. Any non-directory path selects single-file processing without the filters.
  Parser default: null
  Converter: builtins.str
--label_col LABEL_COL  Column name for class label
  Optional / store value / values per occurrence 1
  Values: Case-sensitive column name
  Default: Label
  Usage: Last value wins. Quote spaces. Headers are stripped and must be unique. If absent, try the first lowercased header matching dataset.label_candidates (label, class, target, y, category), then the first containing target or label. Missing labels on retained rows fail training. Generated CSVs use the source label.
  YAML: wgangp.label_col
  Precedence: Training uses CLI then YAML then default. In gen mode a saved training setting replaces YAML and conflicts with a different explicit CLI value.
  Parser default: null
  Converter: builtins.str
--feature_cols FEATURE_COLS [FEATURE_COLS ...]  List of feature column names
  Optional / store value / values per occurrence one or more
  Values: One or more space-separated names, YAML list or null
  Default: All eligible numeric predictors in source order
  Usage: The last list replaces earlier lists. Quote each name with spaces. Keep names unique and ordered. Exclude the label and index metadata. Invalid rows are filtered across numeric predictors before selection. Missing or filtered columns fail training, including constants removed when dataset.remove_zero_variance is true (default).
  YAML: wgangp.feature_cols
  Precedence: Training uses CLI then YAML then default. In gen mode a saved training setting replaces YAML and conflicts with a different explicit CLI value.
  Parser default: null
--out_dir OUT_DIR  Output directory for models/logs
  Optional / store value / values per occurrence 1
  Values: Writable directory path
  Default: outputs
  Usage: Last value wins. Quote spaces. Relative paths use the working directory. Training creates this directory as a fallback for checkpoints and plots. CSV training saves checkpoints under Data_Augmentation/Checkpoints beside the input. Keep paths.data_augmentation_dir and paths.checkpoint_subdir consistent for lookup. Worker logs and sample paths are independent.
  YAML: paths.out_dir
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--logs_dir LOGS_DIR  Directory for log files
  Optional / store value / values per occurrence 1
  Values: Writable directory path
  Default: ./Logs
  Usage: Last value wins. Quote spaces. Relative paths use the working directory. With logging.enabled true (default), create the directory and redirect worker output to wgangp.log. logging.clean defaults to true and clears the log on an initial unsupervised attempt. Otherwise the logger appends. Make LOG_DIR and LOG_FILE separately control detached output on Unix.
  YAML: paths.logs_dir
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.str
--epochs EPOCHS  Number of training epochs
  Optional / store value / values per occurrence 1
  Values: Integer total training epochs
  Default: 60
  Usage: Last value wins. Use a positive target. Resume starts at the completed epoch count. A target at or below that count, including zero or negative values accepted by parsing, runs no further epochs. In both mode a lower recorded generator epoch can prevent reuse of existing output.
  YAML: training.epochs
  Precedence: Trailing ARGS overrides Make EPOCHS then YAML then default. In gen mode a checkpoint with a positive epoch restores its saved total or falls back to its epoch, even over an explicit CLI target.
  Parser default: null
  Converter: builtins.int
--batch_size BATCH_SIZE  Training batch size
  Optional / store value / values per occurrence 1
  Values: Integer rows per adversarial minibatch, effective size from 2 through the usable source row count
  Default: 64 before scaling
  Usage: Last value wins. An explicit value sets training.batch_size_cli_override and skips scaling. Otherwise CPU uses the configured size and CUDA multiplies it by twice the visible GPU count, capped at a multiplier of 8, even with --gpu pinning. Training rejects zero and drops an incomplete final batch. Resume requires a compatible effective size.
  YAML: training.batch_size
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.int
--fidelity-batch-size FIDELITY_BATCH_SIZE  Dedicated synthetic rows per class per objective (32 recommended, 0 uses historical minibatches)
  Optional / store value / values per occurrence 1
  Values: Integer synthetic rows per selected class, 0 or 8 through 1024
  Default: 0 (historical minibatches)
  Usage: Last value wins. Positive sizes rotate one eligible class per active objective per generator update, sharing rows for the same class. With available references, enabled correlation needs 16 rows and quantiles need 16 for training.class_sampler_policy balanced_batch or 32 for weighted_random. Smaller dedicated sizes fail these checks. Dedicated size and positive optional weights change checkpoint identity and default output names. Keep incompatible samples separate.
  YAML: training.fidelity_batch_size
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.int
--mmd-fidelity-weight MMD_FIDELITY_WEIGHT  Optional mmd loss weight
  Optional / store value / values per occurrence 1
  Values: Finite nonnegative float, dimensionless. YAML integer or float, excluding booleans
  Default: 0 (off)
  Usage: Last value wins. Zero disables this loss. Positive values require --fidelity-batch-size or its YAML equivalent. Use up to 128 generated rows per selected class. Without eligible references the loss is inactive. Weight squared maximum mean discrepancy with Gaussian kernels. Match the encoded joint distribution against a fixed sample of up to 128 real rows per class. Each class needs at least 8 real rows.
  YAML: training.mmd_fidelity_weight
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.float
--diversity-fidelity-weight DIVERSITY_FIDELITY_WEIGHT  Optional diversity loss weight
  Optional / store value / values per occurrence 1
  Values: Finite nonnegative float, dimensionless. YAML integer or float, excluding booleans
  Default: 0 (off)
  Usage: Last value wins. Zero disables this loss. Positive values require --fidelity-batch-size or its YAML equivalent. Use up to 128 generated rows per selected class. Without eligible references the loss is inactive. Penalize a shortfall in average capped pairwise separation within a class. Share the distribution reference sample of 8 to 128 real rows per eligible class even when the MMD weight is zero.
  YAML: training.diversity_fidelity_weight
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.float
--classification-fidelity-weight CLASSIFICATION_FIDELITY_WEIGHT  Optional classification loss weight
  Optional / store value / values per occurrence 1
  Values: Finite nonnegative float, dimensionless. YAML integer or float, excluding booleans
  Default: 0 (off)
  Usage: Last value wins. Zero disables this loss. Positive values require --fidelity-batch-size or its YAML equivalent. Use up to 128 generated rows per selected class. Without eligible references the loss is inactive. Encourage generated features to predict their conditioning label using a frozen logistic regression fitted on standardized encoded training rows. Requires at least two classes with 8 or more real rows each. Fit on up to 512 real rows per eligible class.
  YAML: training.classification_fidelity_weight
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.float
--critic_steps CRITIC_STEPS  Discriminator updates per generator update
  Optional / store value / values per occurrence 1
  Values: Integer critic updates per generator update
  Default: 5
  Usage: Last value wins. Use a positive count. Each update reuses the real minibatch with fresh generator noise. The parser imposes no minimum. Zero or negative counts skip critic updates while generator updates still run.
  YAML: training.critic_steps
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.int
--lr LR  Learning rate
  Optional / store value / values per occurrence 1
  Values: Nonnegative floating-point learning rate
  Default: 0.0001
  Usage: Last value wins. Use a finite value for both Adam optimizers. Negative rates fail at optimizer construction. Zero prevents parameter updates but the training loop and optimizer state can still advance.
  YAML: training.lr
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.float
--beta1 BETA1  Adam optimizer beta1
  Optional / store value / values per occurrence 1
  Values: Float from 0 inclusive to 1 exclusive, validated by Adam after parsing
  Default: 0.5
  Usage: Last value wins. Control first-moment decay for both Adam optimizers. Zero discards previous gradient averages.
  YAML: training.beta1
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.float
--beta2 BETA2  Adam optimizer beta2
  Optional / store value / values per occurrence 1
  Values: Float from 0 inclusive to 1 exclusive, validated by Adam after parsing
  Default: 0.9
  Usage: Last value wins. Control second-moment decay for both Adam optimizers. Zero uses only the current squared gradient.
  YAML: training.beta2
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.float
--lambda_gp LAMBDA_GP  Gradient penalty coefficient
  Optional / store value / values per occurrence 1
  Values: Floating-point loss coefficient, no parser bounds
  Default: 10.0
  Usage: Last value wins. Use a finite nonnegative value. Weight the mean squared deviation of the interpolated gradient norm from one. Zero removes its contribution but still computes and checks the penalty. Negative values reverse its effect. gradient_penalty.epsilon (default 1e-12) stabilizes the norm independently.
  YAML: training.lambda_gp
  Precedence: CLI then YAML then default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.float
--seed SEED  Random seed
  Optional / store value / values per occurrence 1
  Values: Integer from 0 through 4294967295 for NumPy seeding
  Default: 42
  Usage: Seed Python, NumPy and PyTorch for training. Reseed before generation. Allow for sampling offsets such as 731 near the upper bound. Training resume restores saved random states. CUDA continuation with saved GPU states requires matching visible device counts. A seed alone cannot guarantee identical results across hardware.
  YAML: wgangp.seed
  Precedence: Last value wins. CLI then YAML then built-in default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.int
--save_every SAVE_EVERY  Save checkpoint every N epochs
  Optional / store value / values per occurrence 1
  Values: Integer interval in epochs, use a positive value
  Default: 5
  Usage: Attempt a generator and critic checkpoint pair at each multiple and the final epoch. Keep numbered pairs and refresh the latest generator weights. Zero fails the modulo check. Negative intervals match the same multiples as their magnitude. The disk guard can skip saving when free space on the working filesystem is below 1.1 times the measured dataset size. Verify both files before resuming.
  YAML: training.save_every
  Precedence: Last value wins. CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--log_interval LOG_INTERVAL  Log metrics every N steps
  Optional / store value / values per occurrence 1
  Values: Integer interval in training minibatches, use a positive value
  Default: 50
  Usage: Sample losses at global step 0 and each multiple, retaining the step count on resume. Zero fails the modulo check. Negative intervals behave like their magnitude. Progress refresh uses training.progress_description_interval separately (default 25 batches).
  YAML: training.log_interval
  Precedence: Last value wins. CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--sample_batch SAMPLE_BATCH  Number of samples for fixed noise
  Optional / store value / values per occurrence 1
  Values: Nonnegative integer rows
  Default: 16
  Usage: Allocate fixed noise and random labels at training setup. Zero creates empty tensors. Negative sizes fail allocation. This consumes random draws and can change training even though these tensors are unused in the loop. It does not set --batch_size or --n_samples.
  YAML: training.sample_batch
  Precedence: Last value wins. CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--force_cpu  Force CPU usage
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Run training and generation on CPU even with CUDA available. This disables automatic GPU batch scaling and BF16 autocast. Incompatible with primary critic training.
  YAML: wgangp.force_cpu
  Precedence: CLI enables CPU execution over YAML. Omission preserves YAML. No inverse switch. A supplied GPU index must pass validation before CPU selection.
  Parser default: false
  Constant: true
--gpu N  Pin this process to visible CUDA GPU N (zero-based); unavailable N falls back to GPU 0, or CPU if no CUDA
  Optional / store value / values per occurrence 1
  Values: Nonnegative integer visible CUDA index, zero-based. YAML null for automatic selection
  Default: CUDA device 0 when available, otherwise CPU. Automatic multi-GPU training when unpinned
  Usage: Pin training and generation after CUDA_VISIBLE_DEVICES remapping. Unavailable indexes use GPU 0 or CPU without CUDA. Pinning disables DataParallel even on fallback. Automatic batch scaling still counts all visible GPUs on CUDA.
  YAML: wgangp.gpu
  Precedence: Last value wins. CLI then YAML. After validation, --force_cpu takes priority over any index.
  Parser default: null
  Converter: builtins.int
--use_amp  Use automatic mixed precision
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off (FP32)
  Usage: Request generator training with BF16 autocast and no loss scaling. The critic and gradient penalty remain FP32. Without CUDA autocast or BF16 support on every active GPU, training falls back to FP32. Checkpoint identity uses the effective setting.
  YAML: training.use_amp
  Precedence: Make USE_AMP defaults to empty. Any nonempty value including 0 adds the switch before ARGS. Repeatable. Presence enables it over YAML. Omission preserves YAML. No inverse switch. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: false
  Constant: true
--compile  Use torch.compile()
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Request torch.compile in reduce-overhead mode for the generator then the critic during training. Skip both when the generator uses DataParallel. Setup errors warn and continue with any successful compilation retained. Later execution failures can still stop training.
  YAML: training.compile
  Precedence: Make COMPILE defaults to empty. Any nonempty value including 0 adds the switch before ARGS. Repeatable. Presence enables it over YAML. Omission preserves YAML. No inverse switch.
  Parser default: false
  Constant: true
--critic-execution {legacy,primary}  Experimental: keep generator DataParallel but run critic on primary GPU; default legacy
  Optional / store value / values per occurrence 1
  Values: Lowercase legacy or primary
  Default: legacy
  Usage: Legacy distributes both models with DataParallel in automatic multi-GPU training. Primary keeps the critic on the primary GPU and distributes the generator with the same global batch. Requires multiple visible CUDA GPUs without --gpu or forced CPU. This changes checkpoint identity. Verify numerical behavior and sample quality before use.
  YAML: training.critic_execution
  Precedence: Last value wins. CLI then YAML then built-in default. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Choices: "legacy", "primary"
  Parser default: null
--coalesce-critic-forwards, --no-coalesce-critic-forwards  Experimental paired critic forwards; benchmark before use
  Optional / enable or disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Experimental. Score real and generated inputs in one critic call with a shared label embedding and separate network passes. Gradient penalty remains separate. Reduction grouping can change, so enabling this changes checkpoint identity. Benchmark and validate quality.
  YAML: training.coalesce_critic_forwards
  Precedence: Last positive or --no-coalesce-critic-forwards switch wins over YAML. In gen mode saved training settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
--from_scratch  Train from scratch
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off, resume compatible training checkpoints when present
  Usage: Skip training resume and disable OOM supervision in train and both modes. Existing output checks can still skip both-mode work. This does not force regeneration or remove prior checkpoints. Use a fresh location. Same-epoch saves can overwrite files and both mode can select an existing checkpoint if saving fails. gen still requires a checkpoint and retains its own retry rules.
  YAML: wgangp.from_scratch
  Precedence: Make FROM_SCRATCH defaults to empty. Any nonempty value including 0 adds the switch before ARGS. Repeatable. Presence enables it over YAML. Omission preserves YAML. No inverse switch.
  Parser default: false
  Constant: true
--latent_dim LATENT_DIM  Noise vector dimensionality
  Optional / store value / values per occurrence 1
  Values: Integer noise coordinates per row
  Default: 100
  Usage: Last value wins. Use a positive width for standard normal noise in training and generation. The generator concatenates each noise vector with the class embedding. Zero removes the noise input. Negative dimensions fail tensor allocation after parsing.
  YAML: generator.latent_dim
  Precedence: CLI then YAML then default. Training resume checks model provenance. In gen mode checkpoint settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.int
--g_hidden G_HIDDEN [G_HIDDEN ...]  Generator hidden layer sizes
  Optional / store value / values per occurrence one or more
  Values: One or more space-separated integer layer widths, YAML list
  Default: 256 512
  Usage: The last list replaces the entire earlier list. Specify positive widths in input-to-output order. The parser checks integer syntax only. Negative dimensions fail construction and zero widths can collapse the model. YAML null uses the constructor defaults and an empty YAML list skips hidden layers. For example, --g_hidden 128 256 builds two linear layers with batch normalization and LeakyReLU. The last width feeds the residual blocks and output projection.
  YAML: generator.hidden_dims
  Precedence: CLI then YAML then default. Training resume checks model provenance. In gen mode checkpoint settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.int
--g_embed_dim G_EMBED_DIM  Generator label embedding dim
  Optional / store value / values per occurrence 1
  Values: Integer coordinates per class embedding
  Default: 32
  Usage: Last value wins. Set the width of both the generator and critic label embeddings. Their learned tables are separate. Use a positive width. Zero removes the embedding coordinates from both inputs. Negative dimensions fail construction. --d_embed_dim cannot override this width.
  YAML: generator.embed_dim
  Precedence: CLI then YAML then default. Training resume checks model provenance. In gen mode checkpoint settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.int
--n_resblocks N_RESBLOCKS  Number of residual blocks
  Optional / store value / values per occurrence 1
  Values: Integer count of generator residual blocks
  Default: 3
  Usage: Last value wins. Each block preserves its input width and adds a two-layer transformation to the shortcut. Zero skips residual blocks. A negative count also creates no blocks but retains a distinct value in checkpoint provenance.
  YAML: generator.n_resblocks
  Precedence: CLI then YAML then default. Training resume checks model provenance. In gen mode checkpoint settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.int
--g_leaky_relu_alpha G_LEAKY_RELU_ALPHA  Generator LeakyReLU alpha
  Optional / store value / values per occurrence 1
  Values: Dimensionless float. Use a finite nonnegative slope
  Default: 0.2
  Usage: Last value wins. Zero gives ReLU behavior and one gives the identity. The parser imposes no bounds. Negative slopes can fail during backpropagation with in-place LeakyReLU. Set the negative-input slope in generator hidden layers, inside residual branches and after shortcut addition. The same setting applies when rebuilding the generator for inference.
  YAML: generator.leaky_relu_alpha
  Precedence: CLI then YAML then default. Training resume checks model provenance. In gen mode checkpoint settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.float
--d_hidden D_HIDDEN [D_HIDDEN ...]  Discriminator hidden layer sizes
  Optional / store value / values per occurrence one or more
  Values: One or more space-separated integer layer widths, YAML list
  Default: 512 256 128
  Usage: The last list replaces the entire earlier list. Specify positive widths in input-to-output order. The parser checks integer syntax only. Negative dimensions fail construction and zero widths can collapse the model. YAML null uses the constructor defaults and an empty YAML list skips hidden layers. For example, --d_hidden 256 128 maps encoded features and a class embedding through two linear layers with LeakyReLU before the scalar critic output. Generation checks the saved training widths even though it rebuilds only the generator.
  YAML: discriminator.hidden_dims
  Precedence: CLI then YAML then default. Training resume checks model provenance. In gen mode checkpoint settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.int
--d_embed_dim D_EMBED_DIM  Discriminator label embedding dim
  Optional / store value / values per occurrence 1
  Values: Integer configuration value, no range check
  Default: 32 in configuration. Effective width follows generator.embed_dim
  Usage: Last value wins. The worker stores this override but passes the generator embedding width to the critic. Even zero or negative values here leave the model unchanged. Use --g_embed_dim to set both widths.
  YAML: discriminator.embed_dim
  Precedence: CLI replaces this YAML value only. The worker neither records it as a separate model dimension nor checks it as an explicit generation conflict. Option order relative to --g_embed_dim has no effect.
  Parser default: null
  Converter: builtins.int
--d_leaky_relu_alpha D_LEAKY_RELU_ALPHA  Discriminator LeakyReLU alpha
  Optional / store value / values per occurrence 1
  Values: Dimensionless float. Use a finite nonnegative slope
  Default: 0.2
  Usage: Last value wins. Zero gives ReLU behavior and one gives the identity. The parser imposes no bounds. Negative slopes can fail during backpropagation with in-place LeakyReLU. Set the negative-input slope after each critic hidden layer. The scalar output remains linear. This training setting still participates in generation compatibility checks.
  YAML: discriminator.leaky_relu_alpha
  Precedence: CLI then YAML then default. Training resume checks model provenance. In gen mode checkpoint settings override YAML and reject conflicting explicit CLI values.
  Parser default: null
  Converter: builtins.float
--checkpoint CHECKPOINT  Generator checkpoint path
  Optional / store value / values per occurrence 1
  Values: Trusted local generator checkpoint path
  Default: Unset. Required for gen when generation proceeds
  Usage: Last value wins. Quote spaces. Relative paths use the working directory. Use a full generator epoch checkpoint with matching source and preprocessing evidence. Loading can execute code. The latest weights alone lack required metadata. In gen mode the worker checks compatibility even for ordinary reuse. Supply the matching source CSV.
  YAML: generation.checkpoint
  Precedence: CLI then YAML. Training resume discovers checkpoint pairs independently. After training, both mode looks for the target epoch then the highest available epoch, falling back to the in-memory generator when no checkpoint is found.
  Parser default: null
  Converter: builtins.str
--n_samples N_SAMPLES  Number/percentage of samples to generate
  Optional / store value / values per occurrence 1
  Values: Finite nonnegative float. Ratio from 0 through 1 inclusive, absolute row count above 1
  Default: 1.0 (100 percent of each selected preprocessed class)
  Usage: Last value wins. Floor each selected class count times the ratio independently, then sum. For example, 0.5 gives 1 and 2 rows for classes of 3 and 5 usable rows. Zero or an all-zero rounded allocation cannot produce a new dataset. Above 1 truncate to an integer total, so 10.9 requests 10 synthetic rows. The parser accepts floats before these checks.
  YAML: generation.n_samples
  Precedence: Trailing ARGS overrides Make N_SAMPLES then YAML then default. generation.small_class_threshold and generation.small_class_min_samples are converted to integers but impose no minimum here.
  Parser default: null
  Converter: builtins.float
--force-regenerate-samples, --force_regenerate_samples, --force_new_samples  Force regeneration even if generated samples already exist
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Bypass verified output reuse in gen and both modes. In both mode this also bypasses the pre-training output skip. Training can still resume. A real replacement requires compatible output settings and successful validation. Keep backups of prior results.
  YAML: generation.force_regenerate_samples or legacy generation.force_new_samples
  Precedence: Last force or no-force spelling wins over YAML. Use the legacy key only when the current key is absent. Missing-only selection takes priority in either order.
  Parser default: null
  Constant: true
--only-missing-augmented, --only_missing_augmented  Only process source CSV files without an existing augmented output CSV; takes precedence over force regeneration
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off
  Usage: Repeatable. Only valid in gen and both modes. Skip a source before model work when its resolved output is a file, even if empty, incomplete or unverified. Skip even with forced regeneration. Generation checks existence again under the output lock. Directory and results setup can still run.
  YAML: generation.only_missing_augmented
  Precedence: Last missing-only switch or its negative wins over YAML. The force switches control a separate setting.
  Parser default: null
  Constant: true
--no-only-missing-augmented, --no_only_missing_augmented  Disable missing-only selection even when enabled in the YAML configuration
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Existence filter off
  Usage: Repeatable. Restore normal output verification or allow forced replacement. Use this to clear a configured missing-only filter for train mode. It does not set the force flag.
  YAML: generation.only_missing_augmented
  Precedence: Last missing-only switch or its negative wins over YAML. The force switches control a separate setting.
  Parser default: true
  Constant: false
--no-force-regenerate-samples, --no_force_regenerate_samples  Disable forced regeneration and use existing generated samples
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Forced regeneration off
  Usage: Repeatable. Permit reuse subject to provenance, quality, uniqueness and allocation checks. The both-mode pre-training skip requires the exact row count. Generation checks for at least the expected count. An unverified output can trigger regeneration or require a separate destination.
  YAML: generation.force_regenerate_samples or legacy generation.force_new_samples
  Precedence: Last force or no-force spelling wins over YAML. Use the legacy key only when the current key is absent. Missing-only selection takes priority in either order.
  Parser default: true
  Constant: false
--gen_label GEN_LABEL  Specific class ID to generate
  Optional / store value / values per occurrence 1
  Values: Integer encoded class ID from 0 through class count minus one
  Default: YAML null. Ratios cover all classes and absolute counts draw labels uniformly at random
  Usage: Last value wins. Select a single training label by encoder index, including 0. Use its preprocessed population as the sole denominator for ratios or assign every absolute-count row to that class. Missing class IDs fail during allocation or vocabulary checks. Inspect the training vocabulary before choosing.
  YAML: generation.label
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--out_file OUT_FILE  Output CSV filename
  Optional / store value / values per occurrence 1
  Values: Writable CSV path distinct from source, checkpoint, validation inputs and output sidecars
  Default: generated.csv selects automatic naming under Data_Augmentation/Samples beside the source
  Usage: Last value wins. Quote spaces. Relative paths use the working directory. Publish synthetic rows only with .quality.json and .provenance.json receipts. Avoid symlinks and hard links. Automatic names combine the source stem, wgangp.results_suffix (_data_augmented), optional fidelity and precision suffixes and the source extension. Use a separate explicit file for generation.selection_validation.
  YAML: generation.out_file, paths.data_augmentation_dir and paths.data_augmentation_sample_dir
  Precedence: Single file in gen or both mode uses CLI then YAML then automatic naming. Directory and batch processing always replace this value with a per-source path, precluding explicit validation output.
  Parser default: null
  Converter: builtins.str
--gen_batch_size GEN_BATCH_SIZE  Generation batch size
  Optional / store value / values per occurrence 1
  Values: Positive integer candidate rows per inference batch
  Default: 256
  Usage: Last value wins. A final partial batch is allowed. Zero and negative values fail during generation. Larger batches can require more device memory. This controls model draws separately from --batch_size and --n_samples. Changing it selects a different unique-generation journal.
  YAML: generation.gen_batch_size
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--distribution-diagnostic-rows DISTRIBUTION_DIAGNOSTIC_ROWS  Rows per class for final pairwise distribution diagnostics (2–2048, 0 disables)
  Optional / store value / values per occurrence 1
  Values: Integer 0 or 2 through 2048 inclusive, rows per class
  Default: 0 (disabled)
  Usage: Last value wins, including zero. Limit pairwise comparisons in the persisted final audit when both samples are available. Descriptive only. Changing this setting leaves the quality policy identity unchanged and does not force regeneration of verified samples.
  YAML: quality.distribution_diagnostic_rows
  Precedence: CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--preserve-source-precision, --no-preserve-source-precision  Use Float64 raw features for fitting and decoded generation (encoded training remains Float32)
  Optional / enable or disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Off (Float32)
  Usage: Use Float64 for raw fitting and decoded features while retaining Float32 encoded training. Precision affects provenance and journal compatibility. Supply --csv_path for variant naming or use a separate --out_file. Use --no-preserve-source-precision to request Float32.
  YAML: quality.preserve_source_precision
  Precedence: Last positive or negative switch wins. CLI then YAML then built-in default. In gen mode, nonempty checkpoint settings override YAML and reject explicit conflicts. Legacy settings without this field imply off.
  Parser default: null
--max-duplicate-refill-rounds MAX_DUPLICATE_REFILL_ROUNDS, --max_duplicate_refill_rounds MAX_DUPLICATE_REFILL_ROUNDS  Minimum adaptive refill-round allowance (draw multiplier remains the hard bound)
  Optional / store value / values per occurrence 1
  Values: Integer >= 1, rounds
  Default: 64
  Usage: Minimum adaptive allowance, subject to remaining draws. Recompute from the missing rows and observed unique yield (at least 1% for estimation), with 25% extra draws and four tail rounds. The effective round limit can exceed this setting.
  YAML: generation.max_duplicate_refill_rounds
  Precedence: Last hyphenated or underscore spelling wins. CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--max-duplicate-draw-multiplier MAX_DUPLICATE_DRAW_MULTIPLIER, --max_duplicate_draw_multiplier MAX_DUPLICATE_DRAW_MULTIPLIER  Hard candidate-draw budget as a multiple of requested rows
  Optional / store value / values per occurrence 1
  Values: Finite float >= 1, multiple of requested rows
  Default: 5.0
  Usage: Allow ceil(total requested rows * multiplier) candidate draws across the initial population and all duplicate refills, including resumed draws. At 1 there is no refill capacity. Exhaustion with a remaining class deficit fails generation and preserves the previous accepted CSV.
  YAML: generation.max_duplicate_draw_multiplier
  Precedence: Last hyphenated or underscore spelling wins. CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--duplicate-refill-batch-rows DUPLICATE_REFILL_BATCH_ROWS, --duplicate_refill_batch_rows DUPLICATE_REFILL_BATCH_ROWS  Maximum rows per duplicate-refill block
  Optional / store value / values per occurrence 1
  Values: Integer >= 1, rows per refill block
  Default: 32768
  Usage: Limit each refill to the smallest of this value, the remaining draw budget and the total deficit. This affects the adaptive round estimate. Initial blocks use --gen_batch_size for alignment.
  YAML: generation.duplicate_refill_batch_rows
  Precedence: Last hyphenated or underscore spelling wins. CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--quality-recovery-max-draw-rows-per-class QUALITY_RECOVERY_MAX_DRAW_ROWS_PER_CLASS, --quality_recovery_max_draw_rows_per_class QUALITY_RECOVERY_MAX_DRAW_ROWS_PER_CLASS  Absolute per-class draw cap; scalable when dynamic budget is enabled
  Optional / store value / values per occurrence 1
  Values: Integer >= 1, candidate rows
  Default: 52000000
  Usage: With dynamic scaling off, cap each class independently in each new trial. A cap below the class quota prevents a complete new population. With scaling on, the cap rises as needed to allow the multiplier budget. The same rule applies separately to a repair's replacement count.
  YAML: generation.quality_recovery_max_draw_rows_per_class
  Precedence: Last hyphenated or underscore spelling wins. CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.int
--quality-recovery-max-draw-multiplier QUALITY_RECOVERY_MAX_DRAW_MULTIPLIER, --quality_recovery_max_draw_multiplier QUALITY_RECOVERY_MAX_DRAW_MULTIPLIER  Hard per-class quality-recovery draw multiplier
  Optional / store value / values per occurrence 1
  Values: Finite float from 1 through 20 inclusive
  Default: 3.0
  Usage: Scale the class quota or repair count by this factor and round up to whole draws. The first trial reuses the original population. Incomplete new trials cannot pass the audit. Increasing the draw allowance changes neither the required quotas nor the quality thresholds.
  YAML: generation.quality_recovery_max_draw_multiplier
  Precedence: Last hyphenated or underscore spelling wins. CLI then YAML then built-in default.
  Parser default: null
  Converter: builtins.float
--historical-training-time-s HISTORICAL_TRAINING_TIME_S, --historical_training_time_s HISTORICAL_TRAINING_TIME_S  Verified historical training duration for a generation-only checkpoint
  Optional / store value / values per occurrence 1
  Values: Finite float > 0, seconds
  Default: Unset (null)
  Usage: Supply only a verified training duration for --mode gen, rounded up to whole seconds for reporting. Checkpoint generation rejects an override in both mode. This does not change weights or set the epoch duration.
  YAML: generation.historical_training_time_s
  Precedence: Last hyphenated or underscore spelling wins. CLI then YAML then built-in default. Without an override, prefer live training time outside gen, then a .timing.json sidecar matching epoch and checkpoint SHA-256, then embedded timing. Missing legacy time stays blank.
  Parser default: null
  Converter: builtins.float
--resume-unique-generation, --no-resume-unique-generation  Persist first-unique generation blocks and RNG state
  Optional / enable or disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: Persist first-unique blocks, counters and RNG state under .<output>.generation-resume beside the output. Resume matching identities only. Keep journal files trusted and private. Cleanup follows successful output and results. --no-resume-unique-generation uses memory and prevents supervised OOM recovery in gen and both modes.
  YAML: generation.resume_unique_generation
  Precedence: Last positive or negative switch wins. CLI then YAML then built-in default.
  Parser default: null
--quality-recovery-dynamic-draw-budget, --no-quality-recovery-dynamic-draw-budget  Scale the absolute quality-recovery cap to the requested class quota
  Optional / enable or disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: On
  Usage: For each recovery quota, let scaled = ceil(quota * multiplier). On allows scaled draws even above the configured row cap. --no-quality-recovery-dynamic-draw-budget allows min(cap, scaled). Neither switch enables disabled quality recovery or changes the initial duplicate refill budget.
  YAML: generation.quality_recovery_dynamic_draw_budget
  Precedence: Last positive or negative switch wins. CLI then YAML then built-in default.
  Parser default: null
--feature_dim FEATURE_DIM  Feature dimensionality
  Optional / store value / values per occurrence 1
  Values: Integer, encoded feature count compatible with the checkpoint. No parser range check.
  Default: Unset (null), infer for checkpoint generation
  Usage: Training takes its width from the transformed dataset. When rebuilding the generator, a V5 scaler's model_feature_dim fixes the mixed feature width, which can differ from the raw column count. A configured mismatch fails. Legacy width lookup uses the supplied integer or the first dimension of scaler.mean_ and fails on missing or scalar means without an override. Supplying a width cannot make a legacy scaler compatible with strict class-conditional generation.
  YAML: generation.feature_dim
  Precedence: Last CLI value wins over YAML. Neither can override a known V5 width.
  Parser default: null
  Converter: builtins.int
--num_workers NUM_WORKERS  Number of DataLoader workers
  Optional / store value / values per occurrence 1
  Values: Integer >= 0, training DataLoader subprocesses. Negative values parse but fail at the loader.
  Default: 8 configured, effectively 0 with fast in-memory batches enabled by default
  Usage: Zero loads in the training process and disables persistent workers and prefetching. Positive counts prevent GPU-resident source caching. With fast batches off and no explicit override, use floor(3 * available RAM / CSV size) capped at logical CPUs for a nonempty file with psutil. Without psutil use the nonnegative configured count. Only on CUDA, a legacy automatic zero becomes the logical CPU count if total RAM is unknown or at least 8 GiB.
  YAML: dataloader.num_workers, dataloader.fast_in_memory_batches, dataloader.num_workers_cli_override
  Precedence: Last CLI value wins over YAML and sets the override marker. Explicit counts including zero bypass automatic adjustment and the CPU cap on all platforms.
  Parser default: null
  Converter: builtins.int
--remove_zero_variance  Remove zero-variance features
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Switch absent, removal enabled by default
  Usage: Repeatable. Drop numeric predictors with exactly zero population variance after row cleaning and before feature selection. The label is excluded. Naming a dropped column in --feature_cols fails validation. This setting is recorded in training provenance.
  YAML: dataset.remove_zero_variance
  Precedence: --no_remove_zero_variance wins in either order. Otherwise --remove_zero_variance overrides YAML. In gen mode a saved setting replaces YAML and rejects a conflicting explicit choice.
  Parser default: false
  Constant: true
--no_remove_zero_variance  Don't remove zero-variance features
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Switch absent, removal enabled by default
  Usage: Repeatable. Keep constant numeric predictors during preprocessing. Index metadata exclusion, row cleaning and feature selection still apply. The restored preprocessing setting also applies when missing checkpoint objects must be reconstructed from the source CSV.
  YAML: dataset.remove_zero_variance
  Precedence: --no_remove_zero_variance wins in either order. Otherwise --remove_zero_variance overrides YAML. In gen mode a saved setting replaces YAML and rejects a conflicting explicit choice.
  Parser default: false
  Constant: true
top level / provenance
--enable-provenance  Record provenance (default)
  Optional / enable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Enabled
  Usage: Repeatable. Record optional evidence.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: true
--disable-provenance  Skip optional provenance recording
  Optional / disable / values per occurrence 0
  Values: Switch, YAML boolean
  Default: Recording enabled
  Usage: Repeatable. Skip optional recording without disabling checkpoint checks.
  YAML: provenance.enabled
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Constant: false
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
  Optional / store value / values per occurrence 1
  Values: Nonblank path without NUL. YAML null selects the default.
  Default: ~/.local/state/ddos-detector/provenance
  Usage: Last value wins. Quote spaces. The settings resolver expands ~ when recording is enabled.
  YAML: provenance.directory
  Precedence: CLI overrides provenance YAML, then the built-in default.
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
  Optional / store value / values per occurrence 1
  Values: String, compatibility or strict
  Default: compatibility
  Usage: Last value wins. Use strict when reading artifacts requires matching evidence.
  YAML: provenance.policy
  Precedence: CLI overrides provenance YAML, then the built-in default.
  Choices: "compatibility", "strict"
Example: make wgangp
Example: make wgangp MODE=train EPOCHS=60 USE_AMP=1 COMPILE=1
Example: make wgangp CSV_PATH=data/train.csv MODE=both N_SAMPLES=0.5
Example: make wgangp MODE=gen N_SAMPLES=1000 ARGS='--csv_path "data set/train.csv" --checkpoint "saved models/generator_epoch60.pt"'
Example: make wgangp CSV_PATH=data/train.csv MODE=train EPOCHS=20 ARGS='--epochs 30 --g_hidden 256 512'
Example: make wgangp DETACH=1 LOG_FILE=generator-launch.log ARGS=--config=training.yaml
endef

# Contract: Store literal help for zenodo-bundle-all. Read only through the Make value function.
override define HELP_PAGE_zenodo-bundle-all
Target: zenodo-bundle-all
Purpose: Prepare one local snapshot of all eligible datasets.
Invocation: make zenodo-bundle-all
Unix: python3 -m Scripts.zenodo_bundle all
Windows: python -m Scripts.zenodo_bundle all (requires lsof, use a POSIX environment)
Prerequisites: Use the Git checkout root with Python 3.12, Git, lsof and Zstandard CLI 1.5 or newer 1.x.
Presets: Make supplies all. No script arguments via ARGS. Other subcommands below are standalone only.
Make variables: Set PYTHON_CMD to override python3. DATASET is ignored.
Environment: MODE defaults to results-only. Use full for private storage including models and traffic. ZSTD_LEVEL is an integer from 1 to 9 (default 3). DASHBOARD=1 adds verified results-only copies, any other value or omission disables them.
YAML: None.
Precedence: Make assignments override inherited environment values, then built-in defaults. Zero is invalid for ZSTD_LEVEL.
Inputs: Use immediate, visible dataset directories under Datasets. Skip links, system metadata and these generated names (exact, case-insensitive matches only at the root): ablation, Cache, Cache_Results, Classifiers, Classifiers_Hyperparameters, Converted, Data_Augmentation, Data_Separability, Dataset_Description, Explainability, Feature_Analysis, ga_progress, Hyperparameter_Optimization, Logs, Output, outputs, Preprocessing_Summary, Results, Stacking, __pycache__. Nested directories follow normal file rules.
Outputs: A new Bundle/ snapshot with JSON manifest, compressed tar archive or parts and optional dashboard.
Side effects: Runs offline in the foreground. Reads files and checks active writers. No upload.
Common errors: Missing datasets, changing files, invalid mode or compression level and insufficient space stop generation.
Quoting: Quote names with spaces. Supply Make assignments outside ARGS.
Arguments
top level / positional arguments
Required command
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone at this command level.
  YAML: None
  Precedence: Exit before work.
Command all  Combine all eligible datasets in sorted order. Ignore DATASET.
all / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone at this command level.
  YAML: None
  Precedence: Exit before work.
Command dataset  Package one exact directory name from the required DATASET variable.
dataset / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone at this command level.
  YAML: None
  Precedence: Exit before work.
Command restore  Verify a local bundle and extract it outside Datasets.
restore / positional arguments
folder  Existing snapshot directory with one manifest and all archive parts.
  Required / store value / values per occurrence 1
  Values: Directory path
  Default: Required
  Usage: First, once.
  YAML: None
  Precedence: CLI only.
  Parser default: null
  Converter: pathlib.Path
destination  New directory outside Datasets with an existing parent.
  Required / store value / values per occurrence 1
  Values: Directory path
  Default: Required
  Usage: Second, once.
  YAML: None
  Precedence: CLI only.
  Parser default: null
  Converter: pathlib.Path
restore / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone at this command level.
  YAML: None
  Precedence: Exit before work.
Example: make zenodo-bundle-all
Example: make zenodo-bundle-all MODE=full ZSTD_LEVEL=5 DASHBOARD=1
endef

# Contract: Store literal help for zenodo-bundle-dataset. Read only through the Make value function.
override define HELP_PAGE_zenodo-bundle-dataset
Target: zenodo-bundle-dataset
Purpose: Prepare one local snapshot of one named dataset.
Invocation: make zenodo-bundle-dataset
Unix: python3 -m Scripts.zenodo_bundle dataset
Windows: python -m Scripts.zenodo_bundle dataset (requires lsof, use a POSIX environment)
Prerequisites: Use the Git checkout root with Python 3.12, Git, lsof and Zstandard CLI 1.5 or newer 1.x.
Presets: Make supplies dataset. No script arguments via ARGS. Other subcommands below are standalone only.
Make variables: Set PYTHON_CMD to override python3. DATASET requires one exact name.
Environment: MODE defaults to results-only. Use full for private storage including models and traffic. ZSTD_LEVEL is an integer from 1 to 9 (default 3). DASHBOARD=1 adds verified results-only copies, any other value or omission disables them.
YAML: None.
Precedence: Make assignments override inherited environment values, then built-in defaults. Zero is invalid for ZSTD_LEVEL.
Inputs: Use immediate, visible dataset directories under Datasets. Skip links, system metadata and these generated names (exact, case-insensitive matches only at the root): ablation, Cache, Cache_Results, Classifiers, Classifiers_Hyperparameters, Converted, Data_Augmentation, Data_Separability, Dataset_Description, Explainability, Feature_Analysis, ga_progress, Hyperparameter_Optimization, Logs, Output, outputs, Preprocessing_Summary, Results, Stacking, __pycache__. Nested directories follow normal file rules.
Outputs: A new Bundle/ snapshot with JSON manifest, compressed tar archive or parts and optional dashboard.
Side effects: Runs offline in the foreground. Reads files and checks active writers. No upload.
Common errors: Missing datasets, changing files, invalid mode or compression level and insufficient space stop generation.
Quoting: Quote names with spaces. Supply Make assignments outside ARGS.
Arguments
top level / positional arguments
Required command
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone at this command level.
  YAML: None
  Precedence: Exit before work.
Command all  Combine all eligible datasets in sorted order. Ignore DATASET.
all / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone at this command level.
  YAML: None
  Precedence: Exit before work.
Command dataset  Package one exact directory name from the required DATASET variable.
dataset / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone at this command level.
  YAML: None
  Precedence: Exit before work.
Command restore  Verify a local bundle and extract it outside Datasets.
restore / positional arguments
folder  Existing snapshot directory with one manifest and all archive parts.
  Required / store value / values per occurrence 1
  Values: Directory path
  Default: Required
  Usage: First, once.
  YAML: None
  Precedence: CLI only.
  Parser default: null
  Converter: pathlib.Path
destination  New directory outside Datasets with an existing parent.
  Required / store value / values per occurrence 1
  Values: Directory path
  Default: Required
  Usage: Second, once.
  YAML: None
  Precedence: CLI only.
  Parser default: null
  Converter: pathlib.Path
restore / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone at this command level.
  YAML: None
  Precedence: Exit before work.
Example: make zenodo-bundle-dataset DATASET="Example Dataset"
Example: make zenodo-bundle-dataset DATASET="Example Dataset" MODE=full ZSTD_LEVEL=5 DASHBOARD=1
endef

# Contract: Store literal help for zenodo-publish. Read only through the Make value function.
override define HELP_PAGE_zenodo-publish
Target: zenodo-publish
Purpose: Generate or verify local snapshots and optionally deposit results with the project Zenodo community.
Invocation: make zenodo-publish
Unix: python3 -m Scripts.zenodo_publish followed by ARGS
Windows: Unsupported
Prerequisites: macOS or Linux, Python 3.12 and the checkout root. Bundles need Zstandard CLI 1.5 or newer 1.x. Generation also needs Make, Git and lsof.
Presets: Without a source, use the interactive menu. Noninteractive bundle processing requires one source and one action. Full bundles are local only.
Make variables: Pass trusted options through command-line ARGS (default empty). PYTHON_CMD overrides python3.
Environment: ZENODO_ACCESS_TOKEN is required for account checks and uploads. NO_COLOR=1 disables color. ZSTD_LEVEL defaults to 3 (integer 1 to 9) for generation.
YAML: None.
Precedence: Process token precedes the checkout .env, even when empty (an error). Keep credentials out of ARGS.
Inputs: Use Datasets/ to generate or select an existing snapshot directory. Review each manifest and redistribution rights before publication.
Outputs: Generation writes Bundle/ snapshots. Verification prints a preview. Local journals, owner and review files live in .zenodo-local/.
Side effects: Foreground. Generation writes files even on dry runs. Upload plans check the account first. Publication may submit for community review.
Common errors: For inconsistent Statistics reports check the manifest and regenerate the complete set. After uncertain uploads reconcile the journal and remote draft before retrying.
Quoting: Quote paths and names with spaces inside ARGS. Put Make assignments outside ARGS.
Arguments
top level / At most one of --bundle, --confirm-caida, --dataset, --all, --separate, --check-config, --check-account
top level / At most one of --draft-only, --publish, --dry-run
top level / options
-h, --help  show this help message and exit
  Optional / show help and exit / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Use alone.
  YAML: None
  Precedence: Exit before operations.
--bundle BUNDLE  Existing snapshot directory (repeat with an explicit action)
  Optional / append / values per occurrence 1
  Values: Directory path
  Default: None
  Usage: Process in supplied order. Multiple paths require an action.
  YAML: None
  Precedence: Explicit source replaces the menu.
  Parser default: null
  Converter: pathlib.Path
--confirm-caida DOI  Record a received CAIDA confirmation locally
  Optional / store value / values per occurrence 1
  Values: Exact version DOI string in the local journal
  Default: None
  Usage: Run alone without an action. Last value wins. Never sends a form.
  YAML: None
  Precedence: Explicit source replaces the menu.
  Parser default: null
--dataset DATASET  Generate one results-only snapshot for the named dataset.
  Optional / store value / values per occurrence 1
  Values: Exact discovered directory name
  Default: None
  Usage: Last name wins. Quote spaces.
  YAML: None
  Precedence: Explicit source replaces the menu.
  Parser default: null
--all  Generate one combined bundle
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Repeating the same switch has no additional effect. Results-only.
  YAML: None
  Precedence: Explicit source replaces the menu.
  Parser default: false
  Constant: true
--separate  Generate one bundle per dataset
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Repeating the same switch has no additional effect. Results-only in sorted dataset order.
  YAML: None
  Precedence: Explicit source replaces the menu.
  Parser default: false
  Constant: true
--check-config  Check local token and owner settings offline
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Run alone without an action. Repeating the same switch has no additional effect.
  YAML: None
  Precedence: Explicit source replaces the menu.
  Parser default: false
  Constant: true
--check-account  Check the authenticated Zenodo account without uploading
  Optional / enable / values per occurrence 0
  Values: Switch
  Default: Off
  Usage: Run alone without an action. Repeating the same switch has no additional effect. May record the verified owner locally.
  YAML: None
  Precedence: Explicit source replaces the menu.
  Parser default: false
  Constant: true
--draft-only  Upload results to a community draft without submitting it.
  Optional / store constant / values per occurrence 0
  Values: Switch
  Default: Prompt on a terminal, required for unattended bundle processing
  Usage: Repeating the same switch has no additional effect. Before or after the source.
  YAML: None
  Precedence: Explicit action replaces the prompt.
  Parser default: null
  Constant: "draft-only"
--publish  Request publication after approval of the exact manifest and community checks.
  Optional / store constant / values per occurrence 0
  Values: Switch
  Default: Prompt on a terminal, required for unattended bundle processing
  Usage: Repeating the same switch has no additional effect. Before or after the source.
  YAML: None
  Precedence: Explicit action replaces the prompt.
  Parser default: null
  Constant: "publish"
--dry-run  Verify locally without contacting Zenodo. Generation still creates snapshots.
  Optional / store constant / values per occurrence 0
  Values: Switch
  Default: Prompt on a terminal, required for unattended bundle processing
  Usage: Repeating the same switch has no additional effect. Before or after the source.
  YAML: None
  Precedence: Explicit action replaces the prompt.
  Parser default: null
  Constant: "dry-run"
Example: make zenodo-publish
Example: make zenodo-publish ARGS="--separate --dry-run"
Example: make zenodo-publish ARGS="--dataset 'Example Dataset' --dry-run"
endef
ifeq ($(HELP_PAGE),all)
$(info $(value HELP_PAGE_all))
endif
ifeq ($(HELP_PAGE),benchmark-pipeline)
$(info $(value HELP_PAGE_benchmark-pipeline))
endif
ifeq ($(HELP_PAGE),check-build)
$(info $(value HELP_PAGE_check-build))
endif
ifeq ($(HELP_PAGE),check-dependencies)
$(info $(value HELP_PAGE_check-dependencies))
endif
ifeq ($(HELP_PAGE),check-docstrings)
$(info $(value HELP_PAGE_check-docstrings))
endif
ifeq ($(HELP_PAGE),check-format)
$(info $(value HELP_PAGE_check-format))
endif
ifeq ($(HELP_PAGE),check-help)
$(info $(value HELP_PAGE_check-help))
endif
ifeq ($(HELP_PAGE),check-lint)
$(info $(value HELP_PAGE_check-lint))
endif
ifeq ($(HELP_PAGE),check-syntax)
$(info $(value HELP_PAGE_check-syntax))
endif
ifeq ($(HELP_PAGE),check-types)
$(info $(value HELP_PAGE_check-types))
endif
ifeq ($(HELP_PAGE),clean)
$(info $(value HELP_PAGE_clean))
endif
ifeq ($(HELP_PAGE),comments_standardizer)
$(info $(value HELP_PAGE_comments_standardizer))
endif
ifeq ($(HELP_PAGE),configuration_sections_standardizer)
$(info $(value HELP_PAGE_configuration_sections_standardizer))
endif
ifeq ($(HELP_PAGE),dataset-descriptor)
$(info $(value HELP_PAGE_dataset-descriptor))
endif
ifeq ($(HELP_PAGE),dataset_converter)
$(info $(value HELP_PAGE_dataset_converter))
endif
ifeq ($(HELP_PAGE),dataset_descriptor)
$(info $(value HELP_PAGE_dataset_descriptor))
endif
ifeq ($(HELP_PAGE),dependencies)
$(info $(value HELP_PAGE_dependencies))
endif
ifeq ($(HELP_PAGE),dev-dependencies)
$(info $(value HELP_PAGE_dev-dependencies))
endif
ifeq ($(HELP_PAGE),download_datasets)
$(info $(value HELP_PAGE_download_datasets))
endif
ifeq ($(HELP_PAGE),experiment-dependencies)
$(info $(value HELP_PAGE_experiment-dependencies))
endif
ifeq ($(HELP_PAGE),extratrees)
$(info $(value HELP_PAGE_extratrees))
endif
ifeq ($(HELP_PAGE),fix-style)
$(info $(value HELP_PAGE_fix-style))
endif
ifeq ($(HELP_PAGE),function_order_validator)
$(info $(value HELP_PAGE_function_order_validator))
endif
ifeq ($(HELP_PAGE),function_size_reporter)
$(info $(value HELP_PAGE_function_size_reporter))
endif
ifeq ($(HELP_PAGE),functions_committer)
$(info $(value HELP_PAGE_functions_committer))
endif
ifeq ($(HELP_PAGE),generate_requirements)
$(info $(value HELP_PAGE_generate_requirements))
endif
ifeq ($(HELP_PAGE),genetic_algorithm)
$(info $(value HELP_PAGE_genetic_algorithm))
endif
ifeq ($(HELP_PAGE),hyperparameters_optimization)
$(info $(value HELP_PAGE_hyperparameters_optimization))
endif
ifeq ($(HELP_PAGE),imports_placement)
$(info $(value HELP_PAGE_imports_placement))
endif
ifeq ($(HELP_PAGE),imports_scanner)
$(info $(value HELP_PAGE_imports_scanner))
endif
ifeq ($(HELP_PAGE),main)
$(info $(value HELP_PAGE_main))
endif
ifeq ($(HELP_PAGE),pca)
$(info $(value HELP_PAGE_pca))
endif
ifeq ($(HELP_PAGE),readme_committer)
$(info $(value HELP_PAGE_readme_committer))
endif
ifeq ($(HELP_PAGE),reproduction-package)
$(info $(value HELP_PAGE_reproduction-package))
endif
ifeq ($(HELP_PAGE),reproduction-verify)
$(info $(value HELP_PAGE_reproduction-verify))
endif
ifeq ($(HELP_PAGE),rfe)
$(info $(value HELP_PAGE_rfe))
endif
ifeq ($(HELP_PAGE),services-setup)
$(info $(value HELP_PAGE_services-setup))
endif
ifeq ($(HELP_PAGE),stacking)
$(info $(value HELP_PAGE_stacking))
endif
ifeq ($(HELP_PAGE),stacking-full)
$(info $(value HELP_PAGE_stacking-full))
endif
ifeq ($(HELP_PAGE),standalone_comments_cleaner)
$(info $(value HELP_PAGE_standalone_comments_cleaner))
endif
ifeq ($(HELP_PAGE),telegram_bot)
$(info $(value HELP_PAGE_telegram_bot))
endif
ifeq ($(HELP_PAGE),unused_functions_finder)
$(info $(value HELP_PAGE_unused_functions_finder))
endif
ifeq ($(HELP_PAGE),wgangp)
$(info $(value HELP_PAGE_wgangp))
endif
ifeq ($(HELP_PAGE),zenodo-bundle-all)
$(info $(value HELP_PAGE_zenodo-bundle-all))
endif
ifeq ($(HELP_PAGE),zenodo-bundle-dataset)
$(info $(value HELP_PAGE_zenodo-bundle-dataset))
endif
ifeq ($(HELP_PAGE),zenodo-publish)
$(info $(value HELP_PAGE_zenodo-publish))
endif
# End generated operation help
ifneq ($(filter $(ABLATION_TARGETS),$(HELP_PAGE)),)
# Keep the existing ablation parser surface available offline, including from -f.
# The parser comparison in test_make_help.py checks every invocation and description.
$(info Analyze published experiment results with make ablation ARGS="--list-datasets".)
$(info Available options)
override define ABLATION_USAGE
-h, --help  show this help message and exit
--version  show program's version number and exit
--resource-monitoring, --no-resource-monitoring    --resource-sampling-interval SECONDS
--resource-monitor-cpu, --no-resource-monitor-cpu
--resource-monitor-memory, --no-resource-monitor-memory
--resource-monitor-disk, --no-resource-monitor-disk
--resource-monitor-execution-time, --no-resource-monitor-execution-time
--resource-monitor-process-tree, --no-resource-monitor-process-tree
--resource-per-dataset, --no-resource-per-dataset    --resource-per-stage, --no-resource-per-stage
--resource-include-system-context, --no-resource-include-system-context
--resource-include-hardware-details, --no-resource-include-hardware-details
--resource-summary, --no-resource-summary
--resource-history-export, --no-resource-history-export
--resource-samples, --no-resource-samples    --resource-plots, --no-resource-plots
--resource-keep-last RESOURCE_KEEP_LAST    --resource-max-age-days RESOURCE_MAX_AGE_DAYS
--enable-provenance  Record provenance (default)
--disable-provenance  Skip optional provenance recording
--provenance-dir PROVENANCE_DIR  Directory for local provenance records
--provenance-policy {compatibility,strict}  Artifact consumer policy (default compatibility)
--config CONFIG
--after-workflow  Run only when the YAML post-processing flag is set
--dataset-root DATASET_ROOT    --dataset-path DATASET_PATHS    --exclude-dataset EXCLUDE_DATASETS
--archive ARCHIVES    --classifier CLASSIFIERS    --feature-set FEATURE_SETS
--classifier-type CLASSIFIER_TYPES    --execution-mode EXECUTION_MODES
--hyperparameter-mode HYPERPARAMETER_MODES
--runs VALUES  Comma-separated values
--metrics VALUES  Comma-separated values
--studies VALUES  Comma-separated values
--augmentation-ratios VALUES  Comma-separated values
--bootstrap-iterations BOOTSTRAP_ITERATIONS    --random-seed RANDOM_SEED    --workers WORKERS
--comparison-limit COMPARISON_LIMIT    --confidence-level CONFIDENCE_LEVEL    --output-dir DIRECTORY
--benchmark-repetitions BENCHMARK_REPETITIONS  Fresh benchmark publications (1 to 100)
--plot-format {svg,png}    --execution-strategy {memory,streaming,disk,auto}
--chunk-size CHUNK_SIZE    --fetch-size FETCH_SIZE    --memory-budget-mb MEMORY_BUDGET_MB
--temporary-storage-budget-mb TEMPORARY_STORAGE_BUDGET_MB
--minimum-free-disk-mb MINIMUM_FREE_DISK_MB    --streaming-enabled, --no-streaming-enabled
--spill-to-disk, --no-spill-to-disk    --cleanup-temporary-files, --no-cleanup-temporary-files
--temporary-directory TEMPORARY_DIRECTORY
--cross-component-contributions, --no-cross-component-contributions
--cross-direction-consistency, --no-cross-direction-consistency
--cross-magnitude-consistency, --no-cross-magnitude-consistency
--cross-classifier-rankings, --no-cross-classifier-rankings
--cross-feature-selection, --no-cross-feature-selection
--cross-augmentation-effectiveness, --no-cross-augmentation-effectiveness
--cross-augmentation-dose-response, --no-cross-augmentation-dose-response
--cross-hyperparameter-optimization, --no-cross-hyperparameter-optimization
--cross-ensemble-contributions, --no-cross-ensemble-contributions
--cross-per-class, --no-cross-per-class
--cross-computational-efficiency, --no-cross-computational-efficiency
--cross-pareto-efficiency, --no-cross-pareto-efficiency
--cross-dataset-associations, --no-cross-dataset-associations
--cross-heterogeneity, --no-cross-heterogeneity    --cross-meta-analysis, --no-cross-meta-analysis
--cross-sensitivity-analysis, --no-cross-sensitivity-analysis
--cross-methodological-robustness, --no-cross-methodological-robustness
--associations-enabled, --no-associations-enabled
--associations-minimum-independent-sources ASSOCIATIONS_MINIMUM_INDEPENDENT_SOURCES
--meta-estimator {reml,paule_mandel}
--meta-minimum-independent-sources META_MINIMUM_INDEPENDENT_SOURCES
--meta-confidence-level META_CONFIDENCE_LEVEL    --meta-enabled, --no-meta-enabled
--meta-prediction-interval, --no-meta-prediction-interval
--sensitivity-enabled, --no-sensitivity-enabled
--sensitivity-leave-one-source-out, --no-sensitivity-leave-one-source-out
--sensitivity-leave-one-dataset-out, --no-sensitivity-leave-one-dataset-out
--practical-equivalence, --no-practical-equivalence    --neutral-threshold METRIC=VALUE
--cross-dataset-compatibility {exact,harmonized,descriptive}
--allow-harmonized, --no-allow-harmonized    --include-descriptive, --no-include-descriptive
--coverage-compatibility, --no-coverage-compatibility
--combined-report-mode {compact,standard,full,index}    --recursive, --no-recursive
--cross-dataset, --no-cross-dataset    --cross-dataset-inference, --no-cross-dataset-inference
--publish-individual-subsets, --no-publish-individual-subsets
--individual-reports, --no-individual-reports    --combined-report, --no-combined-report
--incremental, --no-incremental    --plots, --no-plots    --latex, --no-latex
--markdown, --no-markdown    --csv, --no-csv    --json, --no-json    --progress, --no-progress
--include-legacy-results, --no-include-legacy-results
--prefer-cache-results, --no-prefer-cache-results    --strict-matching, --no-strict-matching
--include-partial-runs    --exclude-partial-runs    --force    --dashboard-events
--no-dashboard-events    --experiment-metadata    --no-experiment-metadata    --confusion-matrices
--no-confusion-matrices
--local-inventory LOCAL_INVENTORY  Approved local results-only manifest JSON
--publication-inventory PUBLICATION_INVENTORY  Supplied publication manifest JSON
--inventory-output INVENTORY_OUTPUT  New comparison JSON file (default stdout)
--report-root REPORT_ROOTS    --snapshot-id SNAPSHOT_ID
--retention-policy {disabled,latest,count,age,size,hybrid,manual}    --keep-last KEEP_LAST
--minimum-valid-snapshots MINIMUM_VALID_SNAPSHOTS    --max-age-days MAX_AGE_DAYS
--max-size-mb MAX_SIZE_MB    --no-auto-cleanup    --cleanup    --cleanup-dry-run    --pin    --unpin
--compare-inventories    --benchmark    --resources    --resource-history    --snapshots    --storage
--verify    --dry-run    --coverage-only    --missing-only    --list-datasets    --list-studies
--list-classifiers    --list-metrics
--verbose, --no-verbose  Print dataset JSON and diagnostics
--quiet  Suppress analysis progress and summaries
endef
$(info $(value ABLATION_USAGE))
endif
ifneq ($(filter demo-bootstrap demo-smoke demo-assets,$(HELP_PAGE)),)
$(info Use --demo-parent DIRECTORY to choose storage and --config FILE for configuration.)
endif
endif
.SILENT:
$(sort $(MAKECMDGOALS)): ; @
else

# Freeze literal arguments before GNU Make exports them to the first shell probe.
# Independent analysis. Keep user paths out of both Make expansion and shell evaluation.
ifneq ($(filter $(ABLATION_TARGETS) ablation-test check-docstrings check-help provenance-verify demo demo-recovery demo-analysis demo-bootstrap demo-smoke demo-assets demo-container-build demo-container-run benchmark-pipeline reproduction-package reproduction-verify,$(MAKECMDGOALS)),)
override ARGS := $(value ARGS)
export ARGS
endif

# Variables
VENV := venv
# Make splits targets and prerequisites before the shell sees the recipe.
# Escape spaces only in the dependency graph. Recipes need the original path.
empty :=
space := $(empty) $(empty)
VENV_TARGET := $(subst $(space),\$(space),$(VENV))
ifeq ($(OS),Windows_NT)
	OS := Windows
else
	OS := $(shell uname 2>/dev/null || echo Windows)
endif
ifneq ($(filter MINGW% MSYS% CYGWIN%,$(OS)),)
	OS := Windows
endif

# Detect correct Python and Pip commands based on OS
ifeq ($(OS), Windows) # Windows
	PYTHON := $(VENV)/Scripts/python.exe
	PIP := $(VENV)/Scripts/pip.exe
	PYTHON_CMD := python
	CLEAR_CMD := cls
	TIME_CMD :=
else # Unix-like
	PYTHON := $(VENV)/bin/python3
	PIP := $(VENV)/bin/pip
	PYTHON_CMD := python3
	CLEAR_CMD := clear
	TIME_CMD := time
endif

# Logs directory
LOG_DIR := ./Logs
LOG_FILE :=

# Ensure logs directory exists (cross-platform)
ENSURE_LOG_DIR := @mkdir -p "$(LOG_DIR)" 2>/dev/null || "$(PYTHON_CMD)" -c "import os; os.makedirs('$(LOG_DIR)', exist_ok=True)"

# Run-and-log function
# On Windows: simply runs the Python script normally
# On Unix-like systems: supports DETACH and LOG_FILE variables
#   - If DETACH is set, runs the script detached and redirects all output to the selected log file
#   - If LOG_FILE is set, uses that filename inside LOG_DIR
#   - Else, uses the script basename as the log filename
#   - The caller is responsible for tailing the log file
#   - If DETACH is not set, runs the script normally
ifeq ($(OS), Windows) # Windows
RUN_AND_LOG = "$(PYTHON)" -m utils.service_setup run-experiment $(1)
else
# Complete required boot setup before detaching. Only a diagnosed notification failure
# returns 42. Pass that result to this launch alone, including its detached log.
EXPERIMENT_TARGETS := main dataset_converter dataset_descriptor hyperparameters_optimization genetic_algorithm extratrees pca rfe stacking-full stacking wgangp
# Capture only the validated recovery root on fd 3. Keep diagnostics on stderr.
PREPARE_EXPERIMENT = state_root=$$(DDOS_CAPTURE_STATE_ROOT=1 "$(PYTHON)" -m utils.service_setup prepare-experiment 3>&1 >&2) || { \
    status=$$?; [ "$$status" = 42 ] || exit "$$status"; export DDOS_NOTIFICATION_SETUP_FAILED=1; \
}; if [ -n "$$state_root" ]; then export XDG_STATE_HOME="$$state_root"; fi;
RUN_AND_LOG = \
$(if $(filter $@,$(EXPERIMENT_TARGETS)),$(PREPARE_EXPERIMENT)) \
if [ -z "$(DETACH)" ]; then \
	"$(PYTHON)" -m utils.service_setup run-experiment $(1); \
else \
	set -- $(1); \
	if [ -n "$(LOG_FILE)" ]; then \
		ACTIVE_LOG_FILE="$(LOG_DIR)/$(LOG_FILE)"; \
	else \
		ACTIVE_LOG_FILE="$(LOG_DIR)/$$(basename "$$1" .py).log"; \
	fi; \
	PYTHONUNBUFFERED=1 "$(PYTHON)" -m utils.detached launch "$$ACTIVE_LOG_FILE" "$$@" || exit $$?; \
	echo "Detached process launched | Log: $$ACTIVE_LOG_FILE"; \
fi
endif

# Default target
all: main

# Make Rules
main: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./main.py $(ARGS))

dataset_converter: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./dataset_converter.py $(ARGS))

dataset-descriptor: dataset_descriptor

dataset_descriptor: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./dataset_descriptor.py $(ARGS))

download_datasets: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	chmod +x ./download_datasets.sh
	./download_datasets.sh

hyperparameters_optimization: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./hyperparameters_optimization.py $(ARGS))

genetic_algorithm: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./genetic_algorithm.py $(ARGS))

extratrees: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./extratrees.py $(ARGS))

pca: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./pca.py $(ARGS))

rfe: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./rfe.py $(ARGS))

stacking-full: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./stacking.py --verbose --combined-files --disable-stacking --enable-augmentation --test-augmentation --enable-feature-selection --enable-hyperparameters --disable-automl --dataset-file-format=csv --augmentation-file-format=csv --enable-memory-watcher $(ARGS))

stacking: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./stacking.py $(ARGS))

telegram_bot: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./telegram_bot.py $(ARGS))

wgangp: experiment-dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	@if [ -z "$(CSV_PATH)" ] && [ -z "$(MODE)" ] && [ -z "$(EPOCHS)" ] && [ -z "$(N_SAMPLES)" ] && [ -z "$(USE_AMP)" ] && [ -z "$(COMPILE)" ] && [ -z "$(FROM_SCRATCH)" ]; then \
		echo "Running wgangp with no args (using script defaults)"; \
		$(call RUN_AND_LOG, ./wgangp.py $(ARGS)); \
	else \
		if [ -z "$(CSV_PATH)" ]; then \
			echo "Running in batch mode (processing all datasets from DATASETS dictionary)"; \
			echo "To run on a specific file, use: make wgangp CSV_PATH=path/to/file.csv [OPTIONS]"; \
			echo "Available options: MODE=train|gen|both EPOCHS=60 N_SAMPLES=0.1|1000 USE_AMP=1 COMPILE=1 FROM_SCRATCH=1"; \
			$(call RUN_AND_LOG, ./wgangp.py $(if $(MODE),--mode $(MODE),) \
				$(if $(EPOCHS),--epochs $(EPOCHS),) \
				$(if $(N_SAMPLES),--n_samples $(N_SAMPLES),) \
				$(if $(USE_AMP),--use_amp,) \
				$(if $(COMPILE),--compile,) \
				$(if $(FROM_SCRATCH),--from_scratch,) $(ARGS)); \
		else \
			if [ -d "$(CSV_PATH)" ]; then \
				echo "Running on directory: $(CSV_PATH)"; \
			else \
				echo "Running on single file: $(CSV_PATH)"; \
			fi; \
			$(call RUN_AND_LOG, ./wgangp.py --csv_path $(CSV_PATH) \
				$(if $(MODE),--mode $(MODE),) \
				$(if $(EPOCHS),--epochs $(EPOCHS),) \
				$(if $(N_SAMPLES),--n_samples $(N_SAMPLES),) \
				$(if $(USE_AMP),--use_amp,) \
				$(if $(COMPILE),--compile,) \
				$(if $(FROM_SCRATCH),--from_scratch,) $(ARGS)); \
		fi; \
	fi

# Create virtual environment if missing
$(VENV_TARGET):
	@echo "Creating virtual environment..."
	"$(PYTHON_CMD)" -m venv "$(VENV)"
	"$(PYTHON)" -m pip install --no-user --upgrade pip

experiment-dependencies: $(VENV_TARGET)
	@echo "Installing/Updating Python dependencies..."
	"$(PYTHON)" -m pip install --no-user -r requirements.txt
	"$(PYTHON)" -m utils.table_images

dependencies: experiment-dependencies
	$(MAKE) services-setup

# Configure supported user services after dependency installation succeeds.
services-setup:
	@"$(PYTHON)" -m utils.service_setup

# Development tools are separate from pinned production and dashboard dependencies.
dev-dependencies: $(VENV_TARGET)
	"$(PYTHON)" -m pip install --no-user -c requirements.txt -r requirements-dev.txt

# Git is the source inventory; datasets, outputs and virtual environments are not checked.
COMMA := ,
TRACKED_PYTHON = [p for p in subprocess.check_output(['git', 'ls-files', '-z', '--', '*.py']).decode().split('\0') if p]
define CHECK_PYTHON
	"$(PYTHON)" -W error -c "import subprocess, sys; subprocess.check_call([sys.executable, '-W', 'error', '-m', '$(1)' $(2)] + $(TRACKED_PYTHON))"
endef

check-docstrings:
	@"$(PYTHON)" -B -W error -m Scripts.check_docstrings

check-help:
	@"$(PYTHON)" -B -W error -m Scripts.make_check_help

check-build: check-syntax check-lint check-format check-types check-dependencies

check-syntax: $(VENV_TARGET)
	"$(PYTHON)" -W error -c "import subprocess; from pathlib import Path; files = $(TRACKED_PYTHON); assert files, 'No tracked Python source files'; [compile(Path(p).read_bytes(), p, 'exec') for p in files]; print(f'Compiled {len(files)} tracked Python files.')"

check-lint: $(VENV_TARGET)
	$(call CHECK_PYTHON,ruff,$(COMMA) 'check')
	$(call CHECK_PYTHON,flake8)

check-format: $(VENV_TARGET)
	$(call CHECK_PYTHON,black,$(COMMA) '--check')

check-types: $(VENV_TARGET)
	$(call CHECK_PYTHON,mypy,$(COMMA) '--explicit-package-bases')

check-dependencies: $(VENV_TARGET)
	"$(PYTHON)" -m pip check

# AST-scoped GA identities tolerate formatting and whitespace fixes.
fix-style: $(VENV_TARGET)
	$(call CHECK_PYTHON,black)
	$(call CHECK_PYTHON,ruff,$(COMMA) 'check'$(COMMA) '--fix'$(COMMA) '--fixable'$(COMMA) 'W291$(COMMA)W292$(COMMA)W293')

# Generate requirements.txt from current venv
generate_requirements: $(VENV_TARGET)
	"$(PIP)" freeze > requirements.txt

# Comments standardizer
comments_standardizer: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/comments_standardizer.py $(ARGS))

# Configuration Sections Standardizer
configuration_sections_standardizer: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/configuration_sections_standardizer.py $(ARGS))

# Functions Order Validator
function_order_validator: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/function_order_validator.py $(ARGS))

# Function Size Reporter
function_size_reporter: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/function_size_reporter.py $(ARGS))

# Function Committer
functions_committer: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/functions_committer.py $(ARGS))

# Imports Placement
imports_placement: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/imports_placement.py $(ARGS))

# Imports Scanner
imports_scanner: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/imports_scanner.py $(ARGS))

# README Committer
readme_committer: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/readme_sections_committer.py $(ARGS))

# Standalone Comments Cleaner
standalone_comments_cleaner: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/standalone_comments_cleaner.py $(ARGS))

# Find unused functions in the codebase
unused_functions_finder: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./Scripts/unused_functions_finder.py $(ARGS))

# Clean artifacts
clean:
	rm -rf -- "$(VENV)" || rmdir /S /Q "$(VENV)" 2>nul
	find . -type f -name '*.pyc' -delete || del /S /Q *.pyc 2>nul
	find . -type d -name '__pycache__' -delete || rmdir /S /Q __pycache__ 2>nul


reproduction-package reproduction-verify:
	@"$(PYTHON_CMD)" -B -W error -m Scripts.reproduction $@

# Clean CPU demo. Never reuse the training or dashboard environments.
benchmark-pipeline:
	@"$(PYTHON_CMD)" -B -W error -m Scripts.benchmark_pipeline

demo-dashboard-test:
	@"$(PYTHON_CMD)" -B -W error -m Scripts.demo_dashboard_check

demo-recovery:
	@"$(PYTHON_CMD)" -B -W error -m demo_recovery

demo-analysis:
	@"$(PYTHON_CMD)" -B -W error -m demo_analysis

demo:
	@"$(PYTHON_CMD)" -B -W error -m demo

demo-bootstrap demo-smoke demo-assets:
	@"$(PYTHON_CMD)" -I -B Scripts/demo_setup.py $@

demo-container-build demo-container-run:
	@"$(PYTHON_CMD)" -B -W error -m Scripts.demo_container $@

demo-verify:
	@"$(PYTHON_CMD)" -B -W error -m Scripts.demo_verify

demo-lock demo-lock-check:
	@"$(PYTHON_CMD)" -I -B Scripts/demo_lock.py $@

# Independent experiment results dashboard.
DDOS_DASHBOARD_VENV ?= $(if $(HOME),$(HOME),$(USERPROFILE))/.venvs/ddos-results-dashboard
DASHBOARD_RESULTS_ROOT ?= $(CURDIR)/Datasets
DASHBOARD_PORT ?= 8517
DASHBOARD_BASE_URL_PATH ?= DDoS-Detector
DASHBOARD_AUTO_PORT ?= true
DASHBOARD_MAX_PORT_ATTEMPTS ?= 100
DASHBOARD_HEADLESS ?= false
DASHBOARD_FILE_WATCHER ?= poll

ifeq ($(OS), Windows)
DASHBOARD_PYTHON := $(DDOS_DASHBOARD_VENV)/Scripts/python.exe
else
DASHBOARD_PYTHON := $(DDOS_DASHBOARD_VENV)/bin/python
endif

dashboard-dependencies:
	@"$(PYTHON_CMD)" -m Dashboards.environment --venv "$(DDOS_DASHBOARD_VENV)" --requirements requirements-dashboard.txt

dashboards: export DDOS_RESULTS_ROOT := $(DASHBOARD_RESULTS_ROOT)
dashboards: export PYTHONPATH := $(CURDIR)
dashboards: export DASHBOARD_PORT := $(DASHBOARD_PORT)
dashboards: export DASHBOARD_BASE_URL_PATH := $(DASHBOARD_BASE_URL_PATH)
dashboards: export DASHBOARD_AUTO_PORT := $(DASHBOARD_AUTO_PORT)
dashboards: export DASHBOARD_MAX_PORT_ATTEMPTS := $(DASHBOARD_MAX_PORT_ATTEMPTS)
dashboards: export DASHBOARD_HEADLESS := $(DASHBOARD_HEADLESS)
dashboards: export DASHBOARD_FILE_WATCHER := $(DASHBOARD_FILE_WATCHER)
dashboards: dashboard-dependencies
	@"$(DASHBOARD_PYTHON)" -m Dashboards.launcher

# Backward-compatible launcher alias.
dashboard: dashboards

dashboards-test: export PYTHONPATH := $(CURDIR)
dashboards-test: dashboard-dependencies
	@"$(DASHBOARD_PYTHON)" -m Dashboards.smoke_check


# User-owned Linux recovery management; these targets never install dependencies.
ifneq ($(filter stop-experiments stop-all-experiments,$(MAKECMDGOALS)),)
ifneq ($(words $(MAKECMDGOALS)),1)
$(error Run experiment termination on its own)
endif
ifeq ($(MAKECMDGOALS),stop-experiments)
ifneq ($(origin ARGS),command line)
$(error stop-experiments requires ARGS="stacking.py main.py")
endif
endif
# Keep filenames literal across Make and shell expansion.
ifneq ($(origin ARGS),undefined)
override export ARGS := $(value ARGS)
endif
endif

stop-experiments stop-all-experiments:
	@exec "$(PYTHON)" -m utils.boot_recovery $@ $(if $(filter undefined,$(origin ARGS)),,-- "$$ARGS")

boot-recovery-install:
	@"$(PYTHON)" -m utils.boot_recovery install $(ARGS)

boot-recovery-enable:
	@"$(PYTHON)" -m utils.boot_recovery enable $(ARGS)

boot-recovery-disable:
	@"$(PYTHON)" -m utils.boot_recovery disable $(ARGS)

boot-recovery-uninstall:
	@"$(PYTHON)" -m utils.boot_recovery uninstall $(ARGS)

boot-recovery-status:
	@"$(PYTHON)" -m utils.boot_recovery status $(ARGS)

boot-recovery-logs:
	@"$(PYTHON)" -m utils.boot_recovery logs $(ARGS)

boot-recovery-resume:
	@"$(PYTHON)" -m utils.boot_recovery resume $(ARGS)

boot-recovery-cancel:
	@"$(PYTHON)" -m utils.boot_recovery cancel $(ARGS)

boot-recovery-test:
	@"$(PYTHON)" -m utils.boot_recovery test $(ARGS)

# Durable Telegram management; no dependency installation or test messages.
telegram-registry-prepare:
	@"$(PYTHON)" -m utils.telegram_registry prepare $(ARGS)

telegram-registry telegram-registry-join: export DDOS_REGISTRY_TARGET := $(if $(filter command line,$(origin TARGET)),$(value TARGET))
telegram-registry: export DDOS_REGISTRY_RECEIVE := $(if $(filter command line,$(origin REGISTRY_RECEIVE)),$(value REGISTRY_RECEIVE))
telegram-registry:
	@"$(PYTHON)" -m utils.telegram_registry serve

telegram-registry-join:
	@"$(PYTHON)" -m utils.telegram_registry join
	@$(MAKE) services-setup

telegram-queue-status:
	@"$(PYTHON)" -m utils.telegram_delivery status $(ARGS)

telegram-queue-logs:
	@"$(PYTHON)" -m utils.telegram_delivery logs $(ARGS)

telegram-queue-retry:
	@"$(PYTHON)" -m utils.telegram_delivery retry $(ARGS)

telegram-queue-legacy-audit:
	@"$(PYTHON)" -m utils.telegram_delivery legacy-audit $(ARGS)

telegram-queue-test:
	@"$(PYTHON)" -m pytest -ra -W error tests/test_telegram_delivery.py tests/test_telegram_relay.py tests/test_telegram_delivery_cli.py tests/test_telegram_shared*.py tests/test_telegram_control_client.py

telegram-queue-service:
	@"$(PYTHON)" -m utils.telegram_delivery serve $(ARGS)

telegram-relay-service:
	@"$(PYTHON)" -m utils.telegram_relay serve $(ARGS)


# Local, read-only results packaging. Pass dataset names as data, never shell code.
zenodo-bundle-dataset zenodo-bundle-all: export DATASET := $(value DATASET)
zenodo-bundle-dataset zenodo-bundle-all:
	@"$(PYTHON_CMD)" -m Scripts.zenodo_bundle $(@:zenodo-bundle-%=%)

# Only explicit command-line ARGS may bypass the interactive publisher menu.
zenodo-publish: ARGS :=
zenodo-publish:
	@"$(PYTHON_CMD)" -m Scripts.zenodo_publish $(ARGS)

# Verify local evidence without preparing an experiment or installing services.
provenance-verify:
	@"$(PYTHON)" -c "from Scripts.provenance_verify import make_main; raise SystemExit(make_main())"

ablation-compare: ABLATION_FLAG := --compare-inventories
ablation-benchmark: ABLATION_FLAG := --benchmark
ablation: ABLATION_FLAG :=
ablation-cleanup: ABLATION_FLAG := --cleanup
ablation-cleanup-dry-run: ABLATION_FLAG := --cleanup-dry-run
ablation-pin: ABLATION_FLAG := --pin
ablation-unpin: ABLATION_FLAG := --unpin
ablation-snapshots: ABLATION_FLAG := --snapshots
ablation-storage: ABLATION_FLAG := --storage
ablation-cross-dataset: ABLATION_FLAG := --cross-dataset
ablation-verify: ABLATION_FLAG := --verify
ablation-resources: ABLATION_FLAG := --resources
ablation-resource-history: ABLATION_FLAG := --resource-history
ablation-help: ABLATION_FLAG := --help
ablation-dry-run: ABLATION_FLAG := --dry-run
ablation-coverage: ABLATION_FLAG := --coverage-only
ablation-missing: ABLATION_FLAG := --missing-only
ablation-force: ABLATION_FLAG := --force
$(ABLATION_TARGETS):
	@"$(PYTHON)" -c "from ablation import make_main; raise SystemExit(make_main())" $(ABLATION_FLAG)

ablation-test:
	@"$(PYTHON)" -c "from ablation import make_pytest; raise SystemExit(make_pytest())"

endif

.PHONY: $(PUBLIC_COMMANDS) services-setup
