#!/bin/sh
# Fetch the three upstream generator sources of the oss_laptop_v1 study at their pinned commits
# into third_party/ (git-ignored) and apply the study's patches (osstudy/generators/patches/).
# Idempotent: an existing checkout is reset to its pin and re-patched.
#
#   pymc-labs/mmm-param-recovery   Apache-2.0   mmm_data_generator/ (generation only)
#   google/meridian                Apache-2.0   demo/RF_Data_Simulation_for_Meridian.ipynb
#   facebookexperimental/siMMMulator  MIT       R package (installed into .r-lib-oss by this script)
set -eu
cd "$(dirname "$0")/.."
ROOT=$(pwd)
TP=third_party
mkdir -p "$TP"

fetch() {   # fetch <dir> <url> <sha>
  if [ ! -d "$TP/$1/.git" ]; then git clone -q "$2" "$TP/$1"; fi
  git -C "$TP/$1" fetch -q origin "$3" 2>/dev/null || git -C "$TP/$1" fetch -q origin
  git -C "$TP/$1" checkout -q -f "$3"
  git -C "$TP/$1" clean -q -fd
  echo "$1 $(git -C "$TP/$1" rev-parse HEAD)"
}

fetch mmm-param-recovery https://github.com/pymc-labs/mmm-param-recovery 1f84d931487486b182cad84bca246e9716922c7c
fetch meridian           https://github.com/google/meridian             9969470a4f80473196b91fb3334d6ab747618f6d
fetch siMMMulator        https://github.com/facebookexperimental/siMMMulator da44d9afdbf3012078deba7a98f4d2999dcccf93

for p in osstudy/generators/patches/mmm-param-recovery-*.patch; do
  [ -e "$p" ] && git -C "$TP/mmm-param-recovery" apply "$ROOT/$p" && echo "applied $p"
done

# siMMMulator: the unpatched pin (the reference of the equivalence tests) and the pin with the
# study's patches, both in the study-local R library; Robyn itself stays in the site library
# (recorded in the environment lock).
mkdir -p .r-lib-oss/upstream .r-lib-oss/patched
export R_LIBS="$ROOT/.r-lib-oss"
Rscript -e 'if (!requireNamespace("msm", quietly = TRUE)) install.packages("msm", lib = Sys.getenv("R_LIBS"), repos = "https://cloud.r-project.org", quiet = TRUE)'
R CMD INSTALL --no-docs --no-test-load -l .r-lib-oss/upstream "$TP/siMMMulator" >/dev/null 2>&1 || { echo "upstream siMMMulator install failed"; exit 1; }
for p in osstudy/generators/patches/siMMMulator-*.patch; do
  [ -e "$p" ] && git -C "$TP/siMMMulator" apply "$ROOT/$p" && echo "applied $p"
done
R CMD INSTALL --no-docs --no-test-load -l .r-lib-oss/patched "$TP/siMMMulator" >/dev/null 2>&1 || { echo "patched siMMMulator install failed"; exit 1; }
echo "siMMMulator installed: .r-lib-oss/upstream (pin), .r-lib-oss/patched (pin + patches)"
