#!/usr/bin/env bash
# Publish homepage/ to the gh-pages branch, which GitHub Pages builds from.
# Run from anywhere inside the repo after committing your changes on main.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

if [[ "$(git rev-parse --abbrev-ref HEAD)" != "main" ]]; then
  echo "Switch to main first (currently on $(git rev-parse --abbrev-ref HEAD))." >&2
  exit 1
fi

if [[ -n "$(git status --porcelain -- homepage)" ]]; then
  echo "homepage/ has uncommitted changes. Commit them first." >&2
  exit 1
fi

git fetch --quiet origin
if ! git merge-base --is-ancestor origin/main HEAD; then
  echo "main is behind origin/main. Run 'git pull --rebase' first." >&2
  exit 1
fi

git push origin main

# gh-pages holds homepage/ as its root. A plain push (no --force) fails
# instead of overwriting if someone else published something newer.
split="$(git subtree split --quiet --prefix homepage HEAD)"
git push origin "$split":refs/heads/gh-pages

echo "Published $(git rev-parse --short HEAD). The site updates in about a minute."
