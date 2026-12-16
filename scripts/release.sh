#!/usr/bin/env bash
# Build the release zip of one plugin: release/<name>-<version>.zip
#
#   scripts/release.sh <name>
#
# The zip is made from the committed tree (HEAD:plugins/<name>), so commit the plugin first.
# A version that already has a zip is refused: bump `version` in plugin.yaml.
set -euo pipefail

name="${1:-}"
if [[ -z "$name" ]]; then
  echo "usage: scripts/release.sh <plugin-name>" >&2
  exit 2
fi

root="$(git rev-parse --show-toplevel)"
cd "$root"
dir="plugins/$name"
manifest="$dir/plugin.yaml"

die() { echo "error: $*" >&2; exit 1; }

[[ -f "$manifest" ]] || die "$manifest not found"

# Top-level `key: value` from plugin.yaml, quotes stripped
field() { sed -n -E "s/^$1:[[:space:]]*['\"]?([^'\"#[:space:]]+)['\"]?.*/\1/p" "$manifest" | head -n1; }
m_name="$(field name)"
version="$(field version)"
[[ "$m_name" == "$name" ]] || die "folder is '$name' but plugin.yaml name is '${m_name:-<missing>}'"
[[ -n "$version" ]] || die "plugin.yaml has no version"

if [[ -n "$(git status --porcelain -- "$dir")" ]]; then
  git status --short -- "$dir" >&2
  die "$dir has uncommitted changes; commit them first (the zip is built from HEAD)"
fi
git cat-file -e "HEAD:$manifest" 2>/dev/null || die "$manifest is not committed yet"

out="release/$name-$version.zip"
[[ -e "$out" ]] && die "$out already exists; bump version in $manifest"

if command -v piper-plugin >/dev/null 2>&1; then
  piper-plugin check "$dir" || die "piper-plugin check failed"
else
  echo "warning: piper-plugin not found, skipping the manifest check" >&2
fi

mkdir -p release
git archive --format=zip --prefix="$name/" -o "$out" "HEAD:$dir"
echo "built $out ($(du -h "$out" | cut -f1))"
echo "next: git add $out && git commit -m \"Release $name $version\""
