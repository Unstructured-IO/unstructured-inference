# Contributing to Unstructured Inference

## Pull requests

Write a user-facing title with a conventional commit prefix, such as
`fix:` or `feat:`. GitHub uses this title in the generated release notes.
Apply an existing category label such as `bug` or `enhancement`, or ask a
maintainer to apply it. For a breaking change, use `!` in the title and add
a **Release note** section with the impact and migration steps.

Keep [CHANGELOG.md](CHANGELOG.md) for historical links. Ordinary pull requests,
including dependency updates, leave it and
[`unstructured_inference/__version__.py`](unstructured_inference/__version__.py)
unchanged. Multiple commits on `main` share one development version.

## Maintainer releases

1. Open a release PR that removes the `-dev` suffix from the current version.
   For example, change `1.6.20-dev` to `1.6.20`. Keep the changelog frozen.
2. Squash-merge the release PR. The required `check-version` job compares the
   PR merge result with its base. It rejects duplicate final tags and keeps
   ordinary PRs from merging while `main` holds a final version.
3. Create the GitHub Release and tag from that exact release commit. Select
   the previous package tag and generate release notes. Review the categories
   and add useful migration notes and significant dependency or security
   changes. The default filter excludes PRs labeled `dependencies`.
4. Publish the release using the existing PyPI and Azure Artifacts workflow.
5. After publication, the development-bump workflow opens a PR for the next
   patch version with a bare `-dev` suffix, such as `1.6.21-dev`. An
   independent maintainer must approve the PR. If auto-merge is unavailable,
   merge it manually after the required checks pass. Resume ordinary merges
   once the bump lands.

The development-bump workflow uses the repository's `GH_CREATE_PR_TOKEN`
secret so the bump PR triggers normal CI. If the token is unavailable, open
the same version-only PR by hand. To retry automation for a published release,
run **Post-release development bump** with its exact tag. The workflow reads
`main` after entering its queue and uses one branch per target version. A
retry after the bump has merged makes no changes.
