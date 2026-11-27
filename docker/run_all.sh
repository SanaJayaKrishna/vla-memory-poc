#!/usr/bin/env bash
# Build, then test only if the build succeeded. Logs: build.log, test.log. Last line: PIPELINE build=<rc> test=<rc>
set -o pipefail
cd "$(dirname "$0")"
./build_image.sh 2>&1 | tee build.log; b=$?
if [ "$b" -eq 0 ]; then ./test_image.sh 2>&1 | tee test.log; t=$?; else t=skipped; fi
echo "PIPELINE build=$b test=$t" | tee -a build.log
