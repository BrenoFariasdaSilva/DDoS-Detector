ABLATION_TARGETS := ablation-compare ablation-benchmark ablation-resources ablation-resource-history ablation-cross-dataset ablation-cleanup ablation-cleanup-dry-run ablation-pin ablation-unpin ablation-snapshots ablation-storage ablation-verify ablation ablation-help ablation-dry-run ablation-coverage ablation-missing ablation-force
# Select a graph before expanding any operational setting. Treat command-line
# values as literal text, including dollar signs in forwarded arguments.
ifneq ($(filter-out default undefined,$(origin MAKECMDGOALS)),)
$(error MAKECMDGOALS is reserved for GNU Make)
endif
override HELP_FLAGS := --help -h '--help' '-h' "--help" "-h"
override HELP_REQUEST := $(filter help ablation-help,$(MAKECMDGOALS))
ifneq ($(filter $(HELP_FLAGS),$(value ARGS)),)
# Inspect only potential argument help. Keep complete flags intact and isolate
# quotes in other words so a path like "saved --help results" remains data.
# Escaping differs across launchers. Do not guess at quote boundaries when
# a backslash touches a delimiter alongside a possible help token.
ifneq ($(or $(findstring \",$(value ARGS)),$(findstring \',$(value ARGS))),)
$(error Request help separately from escaped quotes)
endif
override help_quotes = $(filter " ',$(subst ", " ,$(subst ', ' ,$(1))))
override HELP_TOKENS := $(foreach w,$(value ARGS),$(if $(filter $(HELP_FLAGS),$(w)),$(w),$(call help_quotes,$(w))))
# Walk the remaining tokens with the open quote as argument two. A matching
# quote closes it. Treat incomplete quoting around a possible flag as ambiguous.
override define scan_help
$(if $(1),$(call scan_token,$(firstword $(1)),$(2),$(wordlist 2,$(words $(1)),$(1))),$(2))
endef
override define scan_token
$(if $(2),$(call scan_help,$(3),$(filter-out $(1),$(2))),$(if $(filter $(HELP_FLAGS),$(1)),yes,$(call scan_help,$(3),$(1))))
endef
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
$(info make dataset_converter  Convert local datasets to other formats)
$(info make dataset-descriptor  Alias for dataset_descriptor)
$(info make dataset_descriptor  Summarize CSV datasets and assess class separability)
$(info make download_datasets  Download and extract three dataset archives)
$(info make main  Train and evaluate baseline classifiers)
$(info make check-help  Check public help and command arguments against local history)
$(info make check-docstrings  Check for new documentation gaps against local origin/main)
$(info make provenance-verify ARGS="--config config.yaml"  Verify local manifests without training)
$(info make ablation ARGS="--config config.yaml"  Analyze saved results across datasets)
$(info make ablation-cleanup-dry-run / ablation-cleanup / ablation-pin / ablation-unpin  Manage generations)
$(info make ablation-cross-dataset  Analyze shared designs independently of combined publication)
$(info make ablation-snapshots / ablation-storage / ablation-verify  Inspect existing reports)
$(info make ablation-resources  Display the latest resource summary)
$(info make ablation-resource-history  Display retained execution measurements)
$(info make reproduction-package / reproduction-verify  Build or check the private reviewer ZIP)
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
ifeq ($(HELP_PAGE),check-docstrings)
$(info $(value HELP_PAGE_check-docstrings))
endif
ifeq ($(HELP_PAGE),check-help)
$(info $(value HELP_PAGE_check-help))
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
ifeq ($(HELP_PAGE),download_datasets)
$(info $(value HELP_PAGE_download_datasets))
endif
ifeq ($(HELP_PAGE),extratrees)
$(info $(value HELP_PAGE_extratrees))
endif
ifeq ($(HELP_PAGE),genetic_algorithm)
$(info $(value HELP_PAGE_genetic_algorithm))
endif
ifeq ($(HELP_PAGE),hyperparameters_optimization)
$(info $(value HELP_PAGE_hyperparameters_optimization))
endif
ifeq ($(HELP_PAGE),main)
$(info $(value HELP_PAGE_main))
endif
ifeq ($(HELP_PAGE),pca)
$(info $(value HELP_PAGE_pca))
endif
ifeq ($(HELP_PAGE),rfe)
$(info $(value HELP_PAGE_rfe))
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
ifneq ($(filter stacking stacking-full,$(HELP_PAGE)),)
$(info Run classifier evaluation with an existing dataset and synthetic samples, for example:)
$(info make $(HELP_PAGE) ARGS='--dataset-path "Datasets/Example" --enable-augmentation --test-augmentation --allow-generator-holdout')
$(info --allow-generator-holdout is a CLI switch, default off, with no value. Requires compatibility provenance.)
$(info Accept legacy generators trained on the original CSV for exploratory use. Scores may be optimistic.)
$(info Results and caches use a GeneratorHoldout subdirectory. Repeat the switch on resume. See docs/augmentation.md.)
endif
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
