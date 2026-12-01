#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
guard="$script_dir/check-new-release-version.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf '%s\n' v0.27.35 unstructured_0.27.34 0.17.11-dev1 opencv-4.12.0.88 0.8.1-docs-rebuild 0.9.0-docs-build >"$tmp/tags"
: >"$tmp/empty"
count=0
check() {
  local expected=$1 name=$2 status=0
  shift 2
  bash "$guard" "$@" >"$tmp/output" 2>&1 || status=$?
  if [[ $status != "$expected" ]]; then
    echo "FAIL: $name (expected $expected, got $status)"
    cat "$tmp/output"
    exit 1
  fi
  if [[ -n ${EXPECT_MESSAGE:-} ]] && ! grep -Fq -- "$EXPECT_MESSAGE" "$tmp/output"; then
    echo "FAIL: $name (missing message: $EXPECT_MESSAGE)"
    cat "$tmp/output"
    exit 1
  fi
  count=$((count + 1))
  echo "ok $count - $name"
}
EXPECT_MESSAGE="no tag lookup" check 0 'unchanged dev skips even an unreadable tag source' 0.27.35-dev 0.27.35-dev "$tmp/missing"
EXPECT_MESSAGE="no tag lookup" check 0 'unchanged dev ignores newer final' 0.27.34-dev 0.27.34-dev "$tmp/tags"
EXPECT_MESSAGE="must alternate" check 1 'ordinary PR cannot rewrite the same dev version' 0.27.35-dev 0.27.35-dev0 "$tmp/missing"
EXPECT_MESSAGE="must alternate" check 1 'ordinary PR cannot advance a development version' 0.27.36-dev 0.27.35-dev "$tmp/missing"
EXPECT_MESSAGE="must alternate" check 1 'final must be followed by development' 0.27.36 0.27.35 "$tmp/missing"
EXPECT_MESSAGE="bare -dev suffix" check 1 'numbered development bumps are rejected' 0.27.36-dev1 0.27.35 "$tmp/missing"
EXPECT_MESSAGE="higher version" check 1 'a bump cannot reuse the final version' 0.27.35-dev 0.27.35 "$tmp/missing"
EXPECT_MESSAGE="removing its development suffix" check 1 'release must use the active development line' 0.27.37 0.27.36-dev "$tmp/missing"
check 0 'release PR with no tag' 0.27.36 0.27.36-dev "$tmp/tags"
EXPECT_MESSAGE="next -dev bump must land first" check 1 'ordinary PR on final base' 0.27.35 0.27.35 "$tmp/missing"
EXPECT_MESSAGE="next -dev bump must land first" check 1 'queue entry behind release PR' 0.27.36 0.27.36 "$tmp/missing"
EXPECT_MESSAGE="already tagged" check 1 'existing v-prefixed final tag' 0.27.35 0.27.35-dev "$tmp/tags"
EXPECT_MESSAGE="already tagged" check 1 'existing unstructured-prefixed final tag' 0.27.34 0.27.34-dev "$tmp/tags"
EXPECT_MESSAGE="below latest release tag" check 1 'changed dev below latest final' 0.27.35-dev 0.27.34 "$tmp/tags"
check 0 'next development bump' 0.27.36-dev 0.27.35 "$tmp/tags"
check 0 'numeric patch ordering' 0.27.100-dev 0.27.35 "$tmp/tags"
printf '%s\n' 1.0.0 >"$tmp/major"
EXPECT_MESSAGE="below latest release tag" check 1 'numeric major ordering' 0.99.99-dev 0.99.98 "$tmp/major"
printf '%s\n' 0.17.11-dev1 opencv-4.12.0.88 0.8.1-docs-rebuild 0.9.0-docs-build >"$tmp/ignored"
check 0 'non-version and dev tags ignored' 0.1.0-dev 0.0.1 "$tmp/ignored"
check 0 'dev tags do not reserve final release' 0.17.11 0.17.11-dev1 "$tmp/ignored"
check 0 'large numeric components avoid overflow' 999999999999999999999999.0.0-dev 0.27.35 "$tmp/tags"
check 1 'invalid merge version' broken 0.27.35 "$tmp/empty"
check 1 'invalid base version' 0.27.35-dev broken "$tmp/empty"

# Exercise the actual default invocation and Git merge semantics. The PR head
# retains the old version, while main releases and bumps after the PR branches.
export GIT_CONFIG_GLOBAL=/dev/null
export GIT_CONFIG_NOSYSTEM=1
unset VERSION_BASE_REF VERSION_EVENT_NAME
mkdir "$tmp/repo"
cd "$tmp/repo"
git init -q
git config user.name 'Version guard test'
git config user.email 'version-guard@example.invalid'
mkdir unstructured_inference
printf '__version__ = "0.27.35-dev"\n' >unstructured_inference/__version__.py
git add .
git commit -qm initial
git branch -M main
event_base=$(git rev-parse HEAD)
git checkout -qb ordinary-pr
printf 'ordinary change\n' >ordinary.txt
git add .
git commit -qm ordinary
pr_head=$(git rev-parse HEAD)
git checkout -q main
printf '__version__ = "0.27.35"\n' >unstructured_inference/__version__.py
git commit -qam release
git tag 0.27.35
printf '__version__ = "0.27.36-dev"\n' >unstructured_inference/__version__.py
git commit -qam bump
git update-ref refs/remotes/origin/main HEAD
git merge --no-ff -qm 'PR merge result' ordinary-pr
[[ $(git show "$pr_head:unstructured_inference/__version__.py") == '__version__ = "0.27.35-dev"' ]]
[[ $(git show HEAD:unstructured_inference/__version__.py) == '__version__ = "0.27.36-dev"' ]]
# No origin remote exists: any attempted tag fetch would fail this test.
EXPECT_MESSAGE="no tag lookup" check 0 'stale PR after release and bump uses merge result'
# Simulate an obsolete PR event base. The merge parent stays aligned with HEAD.
VERSION_EVENT_NAME=pull_request VERSION_BASE_REF=$event_base EXPECT_MESSAGE="no tag lookup" check 0 'PR merge parent wins over obsolete event base'
# A real queue base can be a release commit ahead of origin/main.
git checkout -qb queue-release
printf '__version__ = "0.27.36"\n' >unstructured_inference/__version__.py
git commit -qam queue-release
queue_base=$(git rev-parse HEAD)
# Rebuild an ordinary PR merge while main contains an untagged final version.
git checkout -qb final-ordinary
printf 'final ordinary change\n' >final-ordinary.txt
git add .
git commit -qm final-ordinary
git checkout -q queue-release
git merge --no-ff -qm 'ordinary merge on final main' final-ordinary
VERSION_EVENT_NAME=pull_request VERSION_BASE_REF=$event_base EXPECT_MESSAGE="next -dev bump must land first" check 1 'obsolete event base cannot allow ordinary PR on untagged final'
printf 'queued change\n' >queued.txt
git add .
git commit -qm queue-entry
VERSION_BASE_REF=$queue_base EXPECT_MESSAGE="next -dev bump must land first" check 1 'merge-group uses release commit ahead as base'
# Read remote tag names without fetching tag objects or changing local tags.
git init -q --bare "$tmp/remote"
git remote add origin "$tmp/remote"
git push -q origin HEAD:refs/heads/main
remote_commit=$(git rev-parse HEAD)
git --git-dir="$tmp/remote" tag 0.27.36 "$remote_commit"
check 0 'changed version reads remote tag names' 0.27.37-dev 0.27.36
if git show-ref --verify --quiet refs/tags/0.27.36; then
  echo 'FAIL: tag discovery must not fetch tag objects'
  exit 1
fi
EXPECT_MESSAGE="already tagged" check 1 'remote final tag prevents release' 0.27.36 0.27.36-dev
git remote remove origin
check 128 'tag lookup failure fails closed' 0.27.37-dev 0.27.36
# The frozen changelog fails a PR whatever its version does.
git checkout -q main
printf 'history\n' >CHANGELOG.md
git add CHANGELOG.md
git commit -qm changelog
changelog_base=$(git rev-parse HEAD)
git checkout -qb changelog-pr
printf 'new entry\n' >>CHANGELOG.md
git commit -qam 'edit changelog'
VERSION_BASE_REF=$changelog_base EXPECT_MESSAGE="CHANGELOG.md is frozen" check 1 'merge-group entry editing changelog fails'
git checkout -q --detach "$changelog_base"
git merge --no-ff -qm 'changelog PR merge result' changelog-pr
VERSION_EVENT_NAME=pull_request EXPECT_MESSAGE="CHANGELOG.md is frozen" check 1 'PR merge result editing changelog fails'

# Test the one-time notice against a legacy inference checkout.
git checkout -qb legacy "$changelog_base"
printf '__version__ = "1.6.19"\n' >unstructured_inference/__version__.py
git commit -qam 'legacy final'
legacy=$(git rev-parse HEAD)
git remote add origin "$tmp/remote"
mkdir scripts
cp "$guard" scripts/
printf '__version__ = "1.6.20-dev"\n' >unstructured_inference/__version__.py
{
  printf '%s\n' \
    '> This changelog is frozen. Release notes now live in' \
    '> [GitHub Releases](https://github.com/Unstructured-IO/unstructured-inference/releases).' \
    '> The history below is preserved. Do not add entries or rename version headings.' ''
  git show "$legacy:CHANGELOG.md"
} >CHANGELOG.md
git add .
git commit -qm 'freeze changelog and start development'
# Existing 0.x test tags are older than the inference line.
VERSION_BASE_REF=$legacy check 0 'cutover may prepend the exact notice'
cutover=$(git rev-parse HEAD)
printf 'change historical text\n' >>CHANGELOG.md
git commit -qam 'change history'
VERSION_BASE_REF=$legacy EXPECT_MESSAGE="CHANGELOG.md is frozen" check 1 'cutover cannot edit historical entries'
VERSION_BASE_REF=$cutover EXPECT_MESSAGE="CHANGELOG.md is frozen" check 1 'changelog edits fail after cutover'
printf 'Passed %s version guard tests.\n' "$count"
