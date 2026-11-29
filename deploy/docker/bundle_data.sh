#!/usr/bin/env bash
# Pack the server data a new host needs. usage: bundle_data.sh DATA_DIR [OUT.tar.gz]
# Includes: pathbank_index.sqlite, pathbank-mirror/, structcache/ (if present).
# Never includes jobs.sqlite, work/, or any secret.
set -eu
D=${1:?usage: bundle_data.sh DATA_DIR [OUT.tar.gz]}
OUT=${2:-t2pw-data-bundle.tar.gz}
[ -f "$D/pathbank_index.sqlite" ] || { echo "no pathbank_index.sqlite in $D" >&2; exit 1; }
items="pathbank_index.sqlite"
for x in pathbank-mirror structcache; do [ -e "$D/$x" ] && items="$items $x"; done
tar -C "$D" -czf "$OUT" $items
echo "wrote $OUT ($items)"
