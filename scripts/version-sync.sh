#!/usr/bin/env bash
# Retain a clear error for callers of the retired changelog synchronizer.
echo 'CHANGELOG.md is frozen and version-sync is retired. See CONTRIBUTING.md for the release procedure.' >&2
exit 1
