#!/usr/bin/env bash
# Public safety gate.
#
# Fails when the repository would expose local state or credentials: a tracked
# .env, a tracked .cache/ path, a tracked virtualenv, an absolute macOS home
# path, or a string shaped like a well known API token. It also verifies that
# .gitignore still covers .env and .cache/.
#
# The secret patterns are written with regular expression syntax, so the script
# does not match itself. The home path is split for the same reason.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 2

failures=0
scanned=0

fail() { printf 'FAIL  %s\n' "$*"; failures=$((failures + 1)); }
note() { printf 'note  %s\n' "$*"; }

PRIVATE_HOME='/'"Users/"
SECRET_PATTERNS=(
  'sk-[A-Za-z0-9_-]{20,}'
  'AKIA[0-9A-Z]{16}'
  'ghp_[A-Za-z0-9]{36}'
  'github_pat_[A-Za-z0-9_]{20,}'
  'xox[baprs]-[A-Za-z0-9_-]{10,}'
  'AIza[0-9A-Za-z_-]{35}'
  '-----BEGIN [A-Z ]*PRIVATE KEY-----'
)

check_file() {
  local path="$1"
  [ -f "$path" ] || return 0
  scanned=$((scanned + 1))
  if grep -I -q -E -- "$PRIVATE_HOME" "$path" 2>/dev/null; then
    fail "private local path in $path"
  fi
  local pattern
  for pattern in "${SECRET_PATTERNS[@]}"; do
    if grep -I -q -E -- "$pattern" "$path" 2>/dev/null; then
      fail "secret-shaped string in $path"
    fi
  done
}

for required in '.env' '.cache/'; do
  if ! grep -qxF -- "$required" .gitignore 2>/dev/null; then
    fail ".gitignore is missing the $required entry"
  fi
done

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  mode="git tracked files"
  while IFS= read -r path; do
    case "$path" in
      .env|*/.env) fail "tracked .env file: $path" ;;
      .cache/*|*/.cache/*) fail "tracked cache path: $path" ;;
      .venv/*|*/.venv/*) fail "tracked virtualenv: $path" ;;
    esac
    case "$path" in
      *.png|*.jpg|*.jpeg|*.gif|*.pdf|*.zip|*.db|*.onnx|*.bin) continue ;;
    esac
    check_file "$path"
  done < <(git ls-files -z | tr '\0' '\n')
else
  mode="working tree, no git metadata"
  note "no .git directory here, so the scan covers the working tree"
  note "the untracked local .env is skipped and is never read"
  while IFS= read -r path; do
    check_file "$path"
  done < <(find . -type f \
    -not -path './.git/*' -not -path './.venv/*' -not -path './.cache/*' \
    -not -path './.pytest_cache/*' -not -path './.ruff_cache/*' \
    -not -path '*/__pycache__/*' -not -path './data/*' \
    -not -name '.env' \
    | sort)
fi

if [ "$failures" -ne 0 ]; then
  printf '\npublic safety check failed: %s finding(s) across %s files\n' "$failures" "$scanned"
  exit 1
fi
printf 'public safety check passed: %s files scanned (%s)\n' "$scanned" "$mode"
