#!/bin/sh
# Compile cpp/detect against the ONNX Runtime release unpacked in third_party/.
set -e
cd "$(dirname "$0")/.."
ORT=$(ls -d third_party/onnxruntime-* | head -1)
c++ -O2 -std=c++17 cpp/detect.cpp -I"$ORT/include" -Ithird_party -L"$ORT/lib" -lonnxruntime \
    -Wl,-rpath,"$PWD/$ORT/lib" -o cpp/detect
echo "built cpp/detect (ONNX Runtime from $ORT)"
