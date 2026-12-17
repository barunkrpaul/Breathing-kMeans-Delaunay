#!/usr/bin/env bash
# Builds the original C++ programs through the DNAK repository's script, then builds a second
# Ball k-means binary whose timer covers the whole call. The released Ball k-means code starts
# its timer after the first full assignment of all points; in breathing k-means the solver is
# called many times for short runs, so that first assignment must be counted.
# usage: build_cpp.sh /path/to/dnak-kmeans
set -e
EXT="$1/experiments/external"
bash "$EXT/build_external.sh"
python3 - "$EXT/ballkm.cpp" "$EXT/ballkm_t.cpp" <<'PY'
import sys
s = open(sys.argv[1]).read()
a = """    VectorXi labels = ring ? ball_k_means_Ring(dataset, centroids, true)
                           : ball_k_means_noRing(dataset, centroids, true);"""
assert a in s
s = s.replace(a, "    clock_t t0_total = clock();\n" + a + '\n    std::cout << "TotalMs: ||" << (double)(clock() - t0_total) / CLOCKS_PER_SEC * 1000 << std::endl;')
open(sys.argv[2], "w").write(s)
PY
g++ -O3 -march=native -std=c++11 -I"${EIGEN_INCLUDE:-/usr/include/eigen3}" "$EXT/ballkm_t.cpp" -o "$EXT/ballkm_t"
echo "built: $EXT/ballkm_t"
