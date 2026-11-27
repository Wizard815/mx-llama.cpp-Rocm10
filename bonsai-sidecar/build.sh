set -e
export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
cmake -S /src -B /out/build -GNinja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DCMAKE_BUILD_TYPE=Release -DHIP_COMPILER=clang \
  -DCMAKE_CXX_FLAGS="-O3 -Wno-unused-command-line-argument" -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF
cmake --build /out/build -j48 --target llama-server llama-bench llama-completion
echo BUILD_DONE
