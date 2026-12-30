# Reviewer exercise v1

Use a trusted checkout to verify and extract the ZIP before running anything.
SOURCE.json identifies the public source snapshot. SHA256SUMS covers each
payload file, including the stored ZIP of synthetic results. LICENSE and
NOTICE apply to this project and its generated fixture. No traffic, trained
models, browser, dependencies or real experiment outputs are bundled. Only the two recipes
below are supported. The Wine adapter and data are excluded. Keep exclusive
control of this directory. Before running any code, check all files against
the verified inventory with `shasum -a 256 -c SHA256SUMS` and reject extra files.

## Clean offline environment

Use GNU Make and CPython 3.12 on macOS arm64 or Linux x86-64. Use a private
working directory outside the checkout. On a connected machine of the same
platform prepare an empty wheel directory using the supplied lock.

```sh
python3.12 -I -m pip download --only-binary=:all: --require-hashes --no-deps -r requirements-demo.lock -d ../wheels
```

Transfer those verified wheels separately under their respective licenses.
From the extracted directory, with the network disconnected, use new paths.

```sh
python3.12 -I -m venv ../review-env
. ../review-env/bin/activate
python -I -m pip --isolated install --no-index --find-links ../wheels --only-binary=:all: --require-hashes --no-deps -r requirements-demo.lock
python -I -m pip check
unset ARGS PYTHONPATH
HOME="$(mktemp -d)" && export HOME
```

Keep that private home across the following commands. Its demo, analysis
and provenance folders under .local/state/ddos-detector hold the outputs.
Use separate fresh homes for independent repetitions.

## Results-only replay

Run `make demo-analysis` on its own. The synthetic CSV archive has three
records, two observations, one duplicate, one missing weighted F1 and one
paired effect. Historical plan coverage is unknown. This exercises analysis
without fitting or loading a model.

## Optional CPU training

Run `make demo` twice in the same home. The tiny generator supplies 48
training and 16 test rows. Expect accuracy and weighted F1 of 0.75,
zero pending tasks and first one fit, then zero. These controls say nothing
about detection performance on real traffic.

## Troubleshooting

If a hash fails, isolate the archive and verify against the trusted version.
For missing wheels recheck Python, OS and architecture and prepare the
matching wheel directory again. Preserve failed runs and use a fresh home
for a new trial. Never disable the hash checks.
