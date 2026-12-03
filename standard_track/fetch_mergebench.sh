#!/usr/bin/env bash
# Fetch MergeBench at the pinned commit and apply our changes to `merging/` and `scripts/merge.sh`.
# MergeBench's repository states no license, so its code is not redistributed here.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${MERGEBENCH_DIR:-$HERE/_mergebench}"
if [ ! -d "$WORK/.git" ]; then
  git clone https://github.com/uiuctml/MergeBench.git "$WORK"
fi
git -C "$WORK" checkout --quiet dedf1b1
git -C "$WORK" apply --check "$HERE/patches/mergebench_merging.patch" 2>/dev/null \
  && git -C "$WORK" apply "$HERE/patches/mergebench_merging.patch" \
  || (cd "$WORK" && patch -p1 < "$HERE/patches/mergebench_merging.patch")
rm -rf "$HERE/merging"
cp -r "$WORK/merging" "$HERE/merging"
cp "$WORK/scripts/merge.sh" "$HERE/scripts/merge.sh"
echo "MergeBench (dedf1b1) + patch installed into $HERE/merging"
