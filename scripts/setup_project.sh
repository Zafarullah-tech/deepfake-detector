#!/usr/bin/env bash
# Creates the full folder tree for the Deepfake Detection project.
# Usage: bash setup_project.sh [project_name]
set -euo pipefail

ROOT="${1:-deepfake-detector}"
mkdir -p "$ROOT" && cd "$ROOT"

DIRS=(
  .github/workflows .streamlit
  configs
  data/raw data/interim data/processed
  src/data src/models src/training src/evaluation src/explainability src/inference src/utils
  app/components app/assets
  notebooks scripts tests
  outputs/checkpoints outputs/logs outputs/figures outputs/reports
  docs docker
)
for d in "${DIRS[@]}"; do mkdir -p "$d"; done

# Python packages
for pkg in src src/data src/models src/training src/evaluation src/explainability \
           src/inference src/utils app app/components tests; do
  touch "$pkg/__init__.py"
done

# Keep empty directories in git (data/outputs contents are git-ignored)
for d in data/raw data/interim data/processed outputs/checkpoints outputs/logs \
         outputs/figures outputs/reports notebooks; do
  touch "$d/.gitkeep"
done

echo "Project tree created at: $(pwd)"
