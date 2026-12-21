#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mj=$(python -c 'import mujoco, pathlib; print(pathlib.Path(mujoco.__file__).parent)')
libs=("$mj"/libmujoco.so.*)
mkdir -p build
flags=(-std=c++17 -O3 -ffp-contract=off -pthread -shared -fPIC -I"$mj/include")
if [[ -n "${LOCAL_COMPILER:-}" ]]; then
  (cd "$LOCAL_COMPILER"; bash cc.sh "${flags[@]}" "$OLDPWD/core/parallel.cpp" "$OLDPWD/core/control.cpp" "${libs[0]}" -Wl,-rpath,"$mj" -o "$OLDPWD/build/sim.so")
else
  g++ "${flags[@]}" core/parallel.cpp core/control.cpp "${libs[0]}" -Wl,-rpath,"$mj" -o build/sim.so
fi
