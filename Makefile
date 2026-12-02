# Variables
VENV := venv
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
ENSURE_LOG_DIR := @mkdir -p $(LOG_DIR) 2>/dev/null || $(PYTHON_CMD) -c "import os; os.makedirs('$(LOG_DIR)', exist_ok=True)"

# Run-and-log function
# On Windows: simply runs the Python script normally
# On Unix-like systems: supports DETACH and LOG_FILE variables
#   - If DETACH is set, runs the script detached and redirects all output to the selected log file
#   - If LOG_FILE is set, uses that filename inside LOG_DIR
#   - Else, uses the script basename as the log filename
#   - The caller is responsible for tailing the log file
#   - If DETACH is not set, runs the script normally
ifeq ($(OS), Windows) # Windows
RUN_AND_LOG = $(PYTHON) $(1)
else
RUN_AND_LOG = \
if [ -z "$(DETACH)" ]; then \
	$(PYTHON) $(1); \
else \
	SCRIPT_NAME="$(word 1,$(1))"; \
	if [ -n "$(LOG_FILE)" ]; then \
		ACTIVE_LOG_FILE="$(LOG_DIR)/$(LOG_FILE)"; \
	else \
		ACTIVE_LOG_FILE="$(LOG_DIR)/$$(basename "$$SCRIPT_NAME" .py).log"; \
	fi; \
	: > "$$ACTIVE_LOG_FILE"; \
	nohup setsid -f $(PYTHON) -u $(1) </dev/null >"$$ACTIVE_LOG_FILE" 2>&1; \
	sleep 2; \
	echo "Detached process started | Log: $$ACTIVE_LOG_FILE"; \
fi
endif

# Default target
all: main

# Make Rules
main: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./main.py $(ARGS))

dataset_converter: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./dataset_converter.py $(ARGS))

dataset_descriptor: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./dataset_descriptor.py $(ARGS))

download_datasets: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	chmod +x ./download_datasets.sh || ;
	./download_datasets.sh

hyperparameters_optimization: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./hyperparameters_optimization.py $(ARGS))

genetic_algorithm: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./genetic_algorithm.py $(ARGS))

extratrees: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./extratrees.py $(ARGS))

pca: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./pca.py $(ARGS))

rfe: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./rfe.py $(ARGS))

stacking-full: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./stacking.py --verbose --combined-files --disable-stacking --enable-augmentation --test-augmentation --enable-feature-selection --enable-hyperparameters --disable-automl --dataset-file-format=csv --augmentation-file-format=csv --enable-memory-watcher $(ARGS))

stacking: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./stacking.py $(ARGS))

telegram_bot: dependencies
	$(ENSURE_LOG_DIR)
	$(CLEAR_CMD)
	$(call RUN_AND_LOG, ./telegram_bot.py $(ARGS))

wgangp: dependencies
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
$(VENV):
	@echo "Creating virtual environment..."
	$(PYTHON_CMD) -m venv $(VENV)
	"$(PYTHON)" -m pip install --no-user --upgrade pip

dependencies: $(VENV)
	@echo "Installing/Updating Python dependencies..."
	"$(PYTHON)" -m pip install --no-user -r requirements.txt
	"$(PYTHON)" -m utils.table_images

# Run code quality checks: syntax, lint, and type checking
check-build: dependencies
	@echo "Running syntax check, flake8 linting, and mypy type checks..."
	# Ensure linters are installed in the venv
	$(PIP) install --upgrade flake8 mypy
	# Python syntax check (compile all .py files, excluding venv/.git/.github/.assets)
	find . -name "*.py" \
		-not -path "./venv/*" -not -path "./.venv/*" -not -path "./.git/*" -not -path "./.github/*" -not -path "./.assets/*" -print0 | xargs -0 -n1 $(PYTHON) -m py_compile
	# Run flake8 (excluding common directories)
	$(PYTHON) -m flake8 . --max-line-length=120 --exclude=.git,venv,.venv,.github,.assets
	# Run mypy (exclude via regex)
	$(PYTHON) -m mypy . --exclude '(^\.venv/|^venv/|^\.git/|^\.github/|^\.assets/)'

# Auto-fix Python style issues using ruff and black, then normalize tabs -> spaces
fix-style: dependencies
	@echo "Auto-fixing style with ruff and black, converting tabs to spaces..."
	# Ensure formatters are installed in the venv
	$(PIP) install --upgrade ruff black
	# Run ruff auto-fixes (exclude large/non-source dirs)
	$(PYTHON) -m ruff --fix . --extend-exclude venv,.venv,.git,.github,.assets || true
	# Run black to reformat and wrap long lines to the project's max length
	$(PYTHON) -m black . --line-length 120 --exclude 'venv|\.venv|\.git|\.github|\.assets' || true
	# Convert any remaining tabs to 4-space indentation for .py files (excluding venv/.git/.github/.assets)
	find . -name "*.py" \
		-not -path "./venv/*" -not -path "./.venv/*" -not -path "./.git/*" -not -path "./.github/*" -not -path "./.assets/*" -print0 \
		| xargs -0 -I {} sh -c 'expand -t 4 "{}" > "{}.exp" && mv "{}.exp" "{}"' || true

# Generate requirements.txt from current venv
generate_requirements: $(VENV)
	$(PIP) freeze > requirements.txt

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
	$(call RUN_AND_LOG, ./Scripts/readme_sections_committer $(ARGS))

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
	rm -rf $(VENV) || rmdir /S /Q $(VENV) 2>nul
	find . -type f -name '*.pyc' -delete || del /S /Q *.pyc 2>nul
	find . -type d -name '__pycache__' -delete || rmdir /S /Q __pycache__ 2>nul

.PHONY: all check-build clean comments_standardizer configuration_sections_standardizer dataset_converter dataset_descriptor dependencies download_datasets extratrees fix-style function_order_validator function_size_reporter functions_committer generate_requirements genetic_algorithm hyperparameters_optimization imports_placement imports_scanner main pca rfe stacking stacking-full telegram_bot readme_committer standalone_comments_cleaner unused_functions_finder wgangp

# Independent experiment results dashboard.
DDOS_DASHBOARD_VENV ?= $(if $(HOME),$(HOME),$(USERPROFILE))/.venvs/ddos-results-dashboard
DASHBOARD_RESULTS_ROOT ?= $(CURDIR)/Datasets
DASHBOARD_PORT ?= 8501
DASHBOARD_HEADLESS ?= false

ifeq ($(OS), Windows)
DASHBOARD_PYTHON := $(DDOS_DASHBOARD_VENV)/Scripts/python.exe
else
DASHBOARD_PYTHON := $(DDOS_DASHBOARD_VENV)/bin/python
endif

dashboard-dependencies:
	@echo "Preparing independent dashboard environment..."
	@"$(PYTHON_CMD)" -c "import pathlib, subprocess, sys; subprocess.check_call([sys.executable, '-m', 'venv', sys.argv[1]]) if not pathlib.Path(sys.argv[2]).is_file() else None" "$(DDOS_DASHBOARD_VENV)" "$(DASHBOARD_PYTHON)"
	@"$(DASHBOARD_PYTHON)" -m pip install --disable-pip-version-check --no-user -r requirements-dashboard.txt
	@"$(DASHBOARD_PYTHON)" -m pip check

dashboards: export DDOS_RESULTS_ROOT := $(DASHBOARD_RESULTS_ROOT)
dashboards: export PYTHONPATH := $(CURDIR)
dashboards: dashboard-dependencies
	@echo "Starting DDoS-Detector Results Dashboard..."
	@echo "URL: http://127.0.0.1:$(DASHBOARD_PORT)"
	@"$(DASHBOARD_PYTHON)" -m streamlit run results_dashboard/app.py --server.address=127.0.0.1 --server.port=$(DASHBOARD_PORT) --server.headless=$(DASHBOARD_HEADLESS) --server.showEmailPrompt=false --browser.serverAddress=127.0.0.1 --browser.serverPort=$(DASHBOARD_PORT) --browser.gatherUsageStats=false

# Backward-compatible launcher alias.
dashboard: dashboards

.PHONY: dashboard dashboards dashboard-dependencies
