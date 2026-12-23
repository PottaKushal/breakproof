#!/bin/sh
# Builds engine/engine for the machine it runs on. -ffp-contract=fast allows fused multiply-add,
# which GCC leaves off under -std=c++17.
cd "$(dirname "$0")" && ${CXX:-g++} -std=c++17 -O3 -march=native -fno-math-errno -fno-trapping-math -ffp-contract=fast -pthread -Wall -Wextra engine.cpp -o engine
