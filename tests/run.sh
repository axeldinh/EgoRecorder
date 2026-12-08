#!/usr/bin/env bash
# Compiles the shared brain code (every class in app/src/main/java without Android imports) together with tests/src,
# then runs every *Test class (a test is a class with main() that exits non-zero on failure). Usage: tests/run.sh [Name...]
set -u
root="$(cd "$(dirname "$0")/.." && pwd)"
out="$(mktemp -d)"; trap 'rm -rf "$out"' EXIT
src=()
while IFS= read -r f; do grep -qE '^import android|new AndroidGpu' "$f" || src+=("$f"); done < <(find "$root/app/src/main/java" -name '*.java' | sort)
tests=()
while IFS= read -r f; do tests+=("$f"); done < <(find "$root/tests/src" -name '*.java' | sort)
javac -encoding UTF-8 -nowarn -d "$out" "${src[@]}" "${tests[@]}" || { echo "COMPILE FAILED"; exit 1; }
names=()
if [ $# -gt 0 ]; then names=("$@"); else
  for f in "${tests[@]}"; do b="$(basename "$f" .java)"; case "$b" in *Test) names+=("$b");; esac; done
fi
failed=()
for t in "${names[@]}"; do
  echo "=== $t"
  start=$(date +%s)
  if java -Xmx2g -Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 -cp "$out" "org.minibrain.egorecorder.$t"; then echo "--- $t passed ($(( $(date +%s) - start )) s)"
  else echo "--- $t FAILED"; failed+=("$t"); fi
done
echo
if [ ${#failed[@]} -gt 0 ]; then echo "FAILED: ${failed[*]}"; exit 1; fi
echo "All ${#names[@]} tests passed."
