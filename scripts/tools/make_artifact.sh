#!/usr/bin/env bash
# Builds MultiQ.zip, the artifact uploaded to Zenodo, from the last commit.
# results/ is left out (see .gitattributes), so reviewers start without any results.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "There are uncommitted changes, which would not be in the zip. Commit them first." >&2
    exit 1
fi

git archive --format=zip --prefix=MultiQ/ -o MultiQ.zip HEAD
echo "Wrote MultiQ.zip ($(du -h MultiQ.zip | cut -f1)) from commit $(git rev-parse --short HEAD)"
if unzip -l MultiQ.zip | grep -q "MultiQ/results/"; then
    echo "Error: MultiQ.zip contains results/" >&2
    exit 1
fi
