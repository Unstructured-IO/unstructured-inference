#!/usr/bin/env bash
# Plan a development bump, verify its release, or write the planned version.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# CI checks each script separately; the shared functions are checked on their own.
# shellcheck disable=SC1091
source "$script_dir/check-new-release-version.sh"

plan_bump() {
  local tag=${1#unstructured_} current=$2 patch next digit carry=1 result='' i
  local -a PARTS
  tag=${tag#v}
  if [[ ! $tag =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]]; then
    echo "Skip non-package release: $1" >&2
    echo 'action=skip'
    return 0
  fi
  patch=${BASH_REMATCH[3]}
  # Decimal increment avoids shell integer overflow on arbitrary tag inputs.
  for ((i = ${#patch} - 1; i >= 0; i--)); do
    digit=$((10#${patch:i:1} + carry))
    carry=$((digit / 10))
    result="$((digit % 10))$result"
  done
  if ((carry)); then result="1$result"; fi
  next="${tag%.*}.$result-dev"
  if [[ $current == "$tag" ]]; then
    printf 'action=bump\nreleased=%s\nnext=%s\n' "$tag" "$next"
  elif parse_version "$current" && [[ ${PARTS[3]} == 0 ]] && ! version_less "$current" "$next"; then
    echo "No-op: main already holds $current (at least $next)." >&2
    echo 'action=noop'
  else
    echo "::error::Unexpected main version $current after release $tag; expected $tag or development version >= $next. No changes made." >&2
    return 1
  fi
}

verify_release() {
  local published
  if ! published=$(gh release view "$1" --json isDraft,isPrerelease,publishedAt --jq '.isDraft == false and .isPrerelease == false and .publishedAt != null') || [[ $published != true ]]; then
    echo "::error::Tag $1 must identify a published final GitHub Release. No changes made." >&2
    return 1
  fi
}

write_version() (
  local next=$1 version_file=unstructured_inference/__version__.py updated
  local -a PARTS
  if ! parse_version "$next" || [[ $next != "${PARTS[0]}.${PARTS[1]}.${PARTS[2]}-dev" ]]; then
    echo '::error::Expected a development version with a bare -dev suffix.' >&2
    return 1
  fi
  updated=$(mktemp)
  trap 'rm -f -- "$updated"' EXIT
  sed -E "s/^(__version__ = \")[0-9]+\.[0-9]+\.[0-9]+(\")/\1$next\2/" "$version_file" >"$updated"
  if cmp -s "$version_file" "$updated"; then
    echo "::error::No final version assignment found in $version_file." >&2
    return 1
  fi
  cat "$updated" >"$version_file"
)

if [[ ${1:-} == --verify-release ]]; then
  verify_release "$2"
elif [[ ${1:-} == --write-version ]]; then
  write_version "$2"
elif [[ $# == 1 ]]; then
  plan_bump "$1" "$(read_version HEAD)"
else
  plan_bump "$@"
fi
