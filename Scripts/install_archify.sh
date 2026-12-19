#!/usr/bin/env bash
# Install a private copy for one review. Pass a fresh temporary directory.
set -euo pipefail
cd "${1:?expected a temporary directory}"
curl --fail --silent --show-error --location --retry 3 --proto '=https' \
  https://github.com/tt-a1i/archify/releases/download/v3.4.0/archify.zip -o archify.zip
echo '559015d0ad1e863ad381d6fe42c0b7362a966a5d3ac41b161681603213dfa799  archify.zip' | shasum -a 256 -c -
unzip -q archify.zip
test -f archify/SKILL.md
node archify/bin/archify.mjs guide --draft architecture >/dev/null
