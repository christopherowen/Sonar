#!/bin/sh
# Builds the recorder into the folder given (default: ./out), with CUPTI beside it.
set -eu
cuda=${CUDA_HOME:-/usr/local/cuda}
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-out}
mkdir -p "$out"
include=$cuda/include
[ -f "$include/cupti.h" ] || include="$include -I$cuda/extras/CUPTI/include"
gcc -O2 -Wall -Wextra -fPIC -shared -I$include -o "$out/libsonar_trace.so" "$here/sonar_trace.c" -ldl -lpthread
for lib in "$cuda/lib64/libcupti.so.13" "$cuda/extras/CUPTI/lib64/libcupti.so.13"; do
  if [ -f "$lib" ]; then cp -L "$lib" "$out/"; break; fi
done
ls -l "$out"
