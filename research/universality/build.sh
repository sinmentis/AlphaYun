#!/bin/sh
# Compiles the solvers next to the scripts. The libraries (*.so) are covered by .gitignore; two_rep has no suffix, so delete it after use.
cd "$(dirname "$0")" || exit 1
CC=${CC:-cc}
for f in uni enc_cert stage stagexy; do $CC -O2 -shared -fPIC -o lib$f.so $f.c -lm || exit 1; done
$CC -O2 -o two_rep two_rep.c -lm
