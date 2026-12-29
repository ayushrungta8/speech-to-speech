#!/usr/bin/env bash
# Safely create or upgrade one gateway copy from src/realtime_voice.
# Usage: upgrade-gateway.sh SOURCE_DIR TARGET_DIR
#
# An existing TARGET_DIR is left untouched unless GATEWAY_UPGRADE=1 is set.
# Local config files (*.yaml, *.yml, *.json, *.toml, *.conf, *.env) already in
# TARGET_DIR are copied into the staged tree. The previous tree is kept at
# TARGET_DIR.rollback. GATEWAY_ROLLBACK=1 swaps the current tree with that
# rollback copy. GATEWAY_OWNER (for example t3-admin:t3-admin) is optional.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 SOURCE_DIR TARGET_DIR" >&2
  exit 2
fi

S="$(cd "$1" && pwd)"
T="$2"
case "$T" in
  /*) ;;
  *) T="$(pwd)/$T" ;;
esac
T="${T%/}"
B="${T}.rollback"

if [ "${GATEWAY_UPGRADE:-0}" = 1 ] && [ "${GATEWAY_ROLLBACK:-0}" = 1 ]; then
  echo "Set either GATEWAY_UPGRADE=1 or GATEWAY_ROLLBACK=1, not both." >&2
  exit 2
fi

if [ ! -f "$S/__init__.py" ]; then
  echo "Source does not look like realtime_voice: $S" >&2
  exit 1
fi

if [ "${GATEWAY_ROLLBACK:-0}" = 1 ]; then
  if [ ! -d "$B" ]; then
    echo "No rollback copy at $B" >&2
    exit 1
  fi
  parent="$(dirname "$T")"
  if [ -e "$T" ]; then
    temp="$parent/.$(basename "$T").rolledback.$$"
    rm -rf "$temp"
    mv "$T" "$temp"
    if ! mv "$B" "$T"; then
      mv "$temp" "$T"
      echo "Rollback failed; current gateway restored." >&2
      exit 1
    fi
    mv "$temp" "$B"
  else
    mv "$B" "$T"
  fi
  echo "Rolled back gateway at $T (previous code is now in $B)."
  exit 0
fi

if [ -e "$T" ] && [ "${GATEWAY_UPGRADE:-0}" != 1 ]; then
  echo "Keeping existing gateway at $T; set GATEWAY_UPGRADE=1 to replace its code." >&2
  exit 0
fi

parent="$(dirname "$T")"
base="$(basename "$T")"
stage="$parent/.$base.new.$$"
cleanup() { rm -rf "$stage"; }
trap cleanup EXIT

mkdir -p "$parent"
rm -rf "$stage"
mkdir -p "$stage"
cp -a "$S" "$stage/realtime_voice"

# Keep local YAML and other configuration files across code upgrades.
if [ -d "$T" ]; then
  while IFS= read -r -d '' old; do
    rel="${old#"$T"/}"
    mkdir -p "$stage/$(dirname "$rel")"
    cp -a "$old" "$stage/$rel"
  done < <(find "$T" -type f \( -name '*.yaml' -o -name '*.yml' -o -name '*.json' \
    -o -name '*.toml' -o -name '*.conf' -o -name '*.env' \) -print0)
fi

if [ -n "${GATEWAY_OWNER:-}" ]; then
  chown -R "$GATEWAY_OWNER" "$stage"
fi

if [ -e "$T" ]; then
  older=""
  if [ -e "$B" ]; then
    older="$parent/.$base.old-rollback.$$"
    rm -rf "$older"
    mv "$B" "$older"
  fi
  mv "$T" "$B"
  if ! mv "$stage" "$T"; then
    mv "$B" "$T"
    if [ -n "$older" ]; then
      mv "$older" "$B"
    fi
    echo "Upgrade failed; old gateway restored." >&2
    exit 1
  fi
  if [ -n "$older" ]; then
    rm -rf "$older"
  fi
  echo "Upgraded gateway at $T (previous tree in $B)."
else
  mv "$stage" "$T"
  echo "Created gateway at $T."
fi
trap - EXIT
rm -rf "$stage"
