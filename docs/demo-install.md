# Clean CPU demo installation

Use a checkout you trust, GNU Make, CPython 3.12 with ensurepip and venv,
and an internet connection to PyPI and the Playwright download service.
The lock targets macOS on Apple silicon and Linux x86-64 with glibc.
The validation jobs use Ubuntu 24.04 and a Mac with arm64 Python.
Windows, Intel macOS, Linux arm64, musl and other Python versions are
outside this matrix. System libraries such as those required by Chromium
must already be present. No command here installs OS packages or services.

The demo covers saved-result analysis with NumPy, pandas, SciPy,
scikit-learn and matplotlib, the Streamlit dashboard and headless
Chromium automation. Keep using the [regular setup](../README.md#setup)
for production experiments, training, CUDA, native estimators and optional
generators. These commands leave the production and dashboard environments
alone. They do not read traffic, provision a dataset or start a server.

## Verify or keep an installation

From the checkout root, choose one action. Both create a new private
directory, even on repeat runs. Neither requires activating a virtualenv.

```sh
make demo-smoke PYTHON_CMD=python3.12
make demo-bootstrap PYTHON_CMD=python3.12
```

The first command removes the environment after checking it. The second
retains a successful environment. Both remove a failed installation during
normal error handling. After power loss or a hard interruption, inspect
the chosen parent and confirm ownership before removing an abandoned
directory. Never reuse an incomplete environment.

The final JSON line gives the interpreter, architecture, lock SHA-256,
elapsed seconds for each stage and total elapsed seconds including parser
setup. The total ends before disposable cleanup. The installer verifies one private lock snapshot throughout setup. It refuses success if the source or copy changes. A retained environment
also reports its absolute path in `environment`. Use that path in place of
the example below. Playwright needs its private browser directory on later
runs.

```sh
DEMO="/path/to/ddos-demo-example"
make ablation-help PYTHON="$DEMO/bin/python"
PLAYWRIGHT_BROWSERS_PATH="$DEMO/browsers" "$DEMO/bin/python" -m Scripts.demo_verify
```

A successful run checks pip dependency consistency and exact installed
versions, imports the analysis and dashboard modules, calls the analysis
CLI help, runs JavaScript in a real offline Chromium page and navigates
the dashboard against generated fixtures. The browser smoke check uses
Playwright's headless shell. It does not certify a full browser installation
for unrelated export tools. Any failed stage returns a nonzero exit code.
A fresh install requires network access, including for the hash-checked
YAML parser used before selecting the parent.

## Settings

| CLI via Make ARGS | YAML | Default and constraints |
| --- | --- | --- |
| `--config PATH` | Selects one configuration file | Repository `config.yaml` if present. An explicit file must exist. |
| `--demo-parent PATH` | `demo_setup.parent` | Existing private directory outside the checkout. Defaults to the system temporary directory for smoke and the home directory for bootstrap. |

An explicit path overrides YAML. Use a local directory with adequate
space for wheels and Chromium. Avoid traversal, symlinks and the filesystem
root. A parent can contain spaces. Quote the argument inside `ARGS`.
Conflicting repeated flags and unknown keys inside `demo_setup` fail.
The setting stays out of scientific configuration hashes.

```yaml
demo_setup:
  parent: "/existing/private/demo area"
```

```sh
make demo-smoke PYTHON_CMD=python3.12 ARGS='--config "local demo.yaml" --demo-parent "/existing/private/test area"'
```

## Regenerate the lock

```sh
make demo-lock-check PYTHON_CMD=python3.12
make demo-lock PYTHON_CMD=python3.12
```

The check compares bytes without updating tracked files. The second
command replaces only [the generated lock](../requirements-demo.lock).
Use a task branch and inspect the resulting diff. The resolver runs in a
temporary environment, with [pinned resolver wheels](../requirements-demo-tools.in).
It reads [direct inputs](../requirements-demo.in) including the dashboard
requirements, applies the production versions as constraints, and resolves
both wheel targets at the UTC cutoff in [the generator](../Scripts/demo_lock.py).
Identical requirements are shared. Differences carry platform markers.
Each package pin includes acceptable SHA-256 digests. Installation allows
only binary wheels and does not resolve unlisted dependencies.

When updating dependencies, review the input files, resolver version,
cutoff and platform-specific packages. Refresh any browser version
assertions with the Playwright pin. Rerun both Make checks and inspect
the Linux dashboard integration result. The lock depends on the continued
availability of indexed wheels. The Playwright wheel pins Chromium and
FFmpeg revisions. Playwright downloads these separately over HTTPS.
The Python wheel hashes do not cover browser binaries or system libraries.
