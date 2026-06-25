#!/usr/bin/env bash
# Tag and build a release. Usage: scripts/release.sh 0.3.0
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <version>" >&2
  exit 1
fi
version="$1"

current=$(grep -oE '[0-9]+\.[0-9]+\.[0-9]+' src/resona/_version.py | head -1)
if [[ "$current" != "$version" ]]; then
  echo "version mismatch: _version.py has $current, asked for $version" >&2
  echo "update src/resona/_version.py and CHANGELOG.md first" >&2
  exit 1
fi

echo "building $version ..."
python -m build
python -m twine check dist/*

echo "tagging v$version ..."
git tag -a "v$version" -m "Release v$version"
echo "done. push with: git push origin v$version"
