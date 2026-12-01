#!/usr/bin/env bash
# Usage: check-new-release-version.sh [merge-version base-version [tags-file]]
# Without arguments, read HEAD and VERSION_BASE_REF (default origin/main).
set -euo pipefail

# Canonical numeric fields, with a dev flag and number. Avoid machine-integer
# overflow by comparing decimal strings rather than shell arithmetic on versions.
parse_version() {
  local value=$1 field
  value=${value#unstructured_}
  value=${value#v}
  [[ $value =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)((-dev|\.dev)([0-9]*))?$ ]] || return 1
  PARTS=("${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "${BASH_REMATCH[3]}" "${BASH_REMATCH[4]}" "${BASH_REMATCH[6]:-0}")
  if [[ -n ${PARTS[3]} ]]; then PARTS[3]=0; else PARTS[3]=1; fi
  for field in 0 1 2 4; do
    while [[ ${#PARTS[field]} -gt 1 && ${PARTS[field]} == 0* ]]; do
      PARTS[field]=${PARTS[field]#0}
    done
  done
}

# Return success for left < right. All inputs are canonical decimal strings.
version_less() {
  local left=$1 right=$2 i
  local -a a b
  parse_version "$left"
  a=("${PARTS[@]}")
  parse_version "$right"
  b=("${PARTS[@]}")
  for i in 0 1 2 3 4; do
    if [[ ${#a[i]} -lt ${#b[i]} ]]; then return 0; fi
    if [[ ${#a[i]} -gt ${#b[i]} ]]; then return 1; fi
    if [[ ${a[i]} < ${b[i]} ]]; then return 0; fi
    if [[ ${a[i]} > ${b[i]} ]]; then return 1; fi
  done
  return 1
}

read_version() {
  local source line
  source=$(git show "$1:unstructured_inference/__version__.py") || return 1
  while IFS= read -r line; do
    if [[ $line =~ ^__version__[[:space:]]*=[[:space:]]*[\"\']([^\"\']+)[\"\'] ]]; then
      printf '%s\n' "${BASH_REMATCH[1]}"
      return 0
    fi
  done <<<"$source"
  echo "Cannot read version at $1" >&2
  return 1
}

# The cutover may prepend the notice once. Its base predates the guard and
# the complete historical changelog must match byte for byte.
check_changelog() {
  local base_ref=$1 base=$2 current=$3
  if git diff --quiet "$base_ref" HEAD -- CHANGELOG.md; then
    return 0
  fi
  if [[ $base == 1.6.19 && $current == 1.6.20-dev ]] &&
    ! git cat-file -e "$base_ref:scripts/check-new-release-version.sh" 2>/dev/null &&
    cmp -s <(git show HEAD:CHANGELOG.md) <(
      printf '%s\n' \
        '> This changelog is frozen. Release notes now live in' \
        '> [GitHub Releases](https://github.com/Unstructured-IO/unstructured-inference/releases).' \
        '> The history below is preserved. Do not add entries or rename version headings.' ''
      git show "$base_ref:CHANGELOG.md"
    ); then
    return 0
  fi
  echo 'FAIL: CHANGELOG.md is frozen. Put release notes in the PR title or its "Release note" section (see CONTRIBUTING.md).' >&2
  return 1
}

main() {
  local current base base_ref normalized_current current_release base_release
  local dev base_dev tags tag latest=''
  local -a PARTS
  if [[ $# == 0 ]]; then
    current=$(read_version HEAD)
    if [[ ${VERSION_EVENT_NAME:-} == pull_request ]]; then
      # The event payload can have an obsolete base SHA. The checked-out merge
      # commit's first parent is the exact main snapshot used for this result.
      git rev-parse --verify HEAD^2 >/dev/null
      base_ref=HEAD^1
    else
      base_ref=${VERSION_BASE_REF:-origin/main}
    fi
    base=$(read_version "$base_ref")
    check_changelog "$base_ref" "$base" "$current"
  elif [[ $# == 2 || $# == 3 ]]; then
    current=$1
    base=$2
  else
    echo 'Usage: check-new-release-version.sh [merge-version base-version [tags-file]]' >&2
    return 2
  fi
  parse_version "$current" || {
    echo "Invalid merge version: $current" >&2
    return 1
  }
  normalized_current="${PARTS[*]}"
  current_release="${PARTS[0]}.${PARTS[1]}.${PARTS[2]}"
  dev=${PARTS[3]}
  parse_version "$base" || {
    echo "Invalid base version: $base" >&2
    return 1
  }
  base_release="${PARTS[0]}.${PARTS[1]}.${PARTS[2]}"
  base_dev=${PARTS[3]}
  if [[ $current == "$base" ]]; then
    if [[ $dev == 0 ]]; then
      echo "PASS: unchanged development version $current (no tag lookup)."
      return 0
    fi
    echo 'FAIL: main (or the release PR ahead in the queue) holds a release version; the next -dev bump must land first.' >&2
    return 1
  fi
  if [[ $dev == "$base_dev" ]]; then
    echo 'FAIL: version changes must alternate between a final release and a development version.' >&2
    return 1
  fi
  if [[ $dev == 0 ]]; then
    if [[ $current != "$current_release-dev" ]] || ! version_less "$base_release" "$current_release"; then
      echo 'FAIL: start development with a higher version and a bare -dev suffix.' >&2
      return 1
    fi
  elif [[ $current != "$base_release" ]]; then
    echo 'FAIL: release the current development version by removing its development suffix.' >&2
    return 1
  fi

  if [[ $# == 3 ]]; then
    tags=$(cat "$3")
  else
    # Only names are needed; avoid downloading tagged commits and history.
    tags=$(git ls-remote --tags --refs origin | cut -f2)
    tags=${tags//refs\/tags\//}
  fi
  while IFS= read -r tag; do
    parse_version "$tag" || continue
    if [[ $dev == 1 && ${PARTS[*]} == "$normalized_current" ]]; then
      echo "FAIL: release version $current is already tagged as $tag." >&2
      return 1
    fi
    [[ ${PARTS[3]} == 1 ]] || continue
    if [[ -z $latest ]] || version_less "$latest" "$tag"; then latest=$tag; fi
  done <<<"$tags"
  if [[ $dev == 0 && -n $latest ]] && version_less "$current" "$latest"; then
    echo "FAIL: development version $current is below latest release tag $latest." >&2
    return 1
  fi
  echo "PASS: version change $base -> $current."
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
