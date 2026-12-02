#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
command -v nvcc >/dev/null
command -v cmake >/dev/null
command -v flock >/dev/null
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
jobs="${BUILD_JOBS:-4}"
archs="${CUDA_ARCHS:-auto}"
if [[ "$archs" == auto ]]; then
  archs="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')" || true
  [[ "$archs" =~ ^[0-9]+$ ]] || archs='80 90'
fi
gencode=''
for arch in $archs; do
  [[ "$arch" =~ ^[0-9]+$ ]] || { echo 'Invalid CUDA_ARCHS' >&2;exit 2; }
  gencode+=" -gencode=arch=compute_${arch},code=sm_${arch}"
done
mkdir -p "$REPO_ROOT/build/lib" "$REPO_ROOT/build/plugins" "$REPO_ROOT/build/logs"
printf '%s\n' "$archs" > "$REPO_ROOT/build/architectures.txt"
export COCCL_CMAKE_JOBS="$jobs"
build_tree() {
  local name="$1" src="$2"
  echo "Building $name for $archs"
  make -j"$jobs" -C "$src" src.build CUDA_HOME="$CUDA_HOME" \
    BUILDDIR="$REPO_ROOT/build/$name" NVCC_GENCODE="$gencode" \
    > "$REPO_ROOT/build/logs/$name.log" 2>&1 || { tail -60 "$REPO_ROOT/build/logs/$name.log";return 1; }
}
build_tree runtime "$REPO_ROOT/runtime"
for name in coccl_baseline ncclz ucclzip zipccl; do
  build_tree "$name" "$REPO_ROOT/third_party_baselines/$name"
done
make -j"$jobs" -C "$REPO_ROOT/runtime/src/coccl-extend" coccl-plugin-libs \
  CUDA_HOME="$CUDA_HOME" BUILDDIR="$REPO_ROOT/build/runtime" NVCC_GENCODE="$gencode" \
  > "$REPO_ROOT/build/logs/plugins.log" 2>&1 || { tail -60 "$REPO_ROOT/build/logs/plugins.log";exit 1; }
cp "$REPO_ROOT/build/runtime/obj/coccl-extend/compressor_plugin/libcompress/"*.so "$REPO_ROOT/build/plugins/"
ln -sfn ../runtime/lib/libnccl.so.2 "$REPO_ROOT/build/lib/libnccl_opt.so"
ln -sfn ../coccl_baseline/lib/libnccl.so.2 "$REPO_ROOT/build/lib/libnccl_old.so"
for mapping in ncclz:ncclz uccl:ucclzip zip:zipccl; do
  name="${mapping%%:*}";tree="${mapping##*:}"
  ln -sfn "../$tree/lib/libnccl.so.2" "$REPO_ROOT/build/lib/libbackend_$name.so"
done
inc=(-I"$REPO_ROOT/build/runtime/include" -I"$REPO_ROOT/runtime/src/coccl-extend/include")
ad="$REPO_ROOT/third_party_baselines/adapters"
flags=(-std=c++17 -O2 --shared -Xcompiler=-fPIC)
read -ra gen <<< "$gencode"
nvcc "${flags[@]}" "${gen[@]}" "${inc[@]}" "$ad/native_codec_api.cu" "$ad/codec_bridge.cc" -ldl -o "$REPO_ROOT/build/lib/libminimal_codec_api.so"
ln -sfn libminimal_codec_api.so "$REPO_ROOT/build/lib/libcoccl_codec_bridge.so"
nvcc "${flags[@]}" "${gen[@]}" "${inc[@]}" "$ad/old_pack_unwrap.cu" -ldl -o "$REPO_ROOT/build/lib/libold_pack.so"
nvcc "${flags[@]}" "${gen[@]}" "${inc[@]}" "$ad/ncclz_quantized_qsgd.cu" "$ad/ncclz_core.cu" -ldl -o "$REPO_ROOT/build/lib/libncclz_quantized_qsgd.so"
nvcc "${flags[@]}" "${gen[@]}" "$ad/zip_codec.cu" "$ad/zip_tiled.cu" -o "$REPO_ROOT/build/lib/libzip_reference.so"
nvcc "${flags[@]}" "${gen[@]}" "${inc[@]}" "$ad/zip_native_collective.cu" \
  -ldl -L"$REPO_ROOT/build/lib" -lzip_reference -Xlinker -rpath -Xlinker '$ORIGIN' -o "$REPO_ROOT/build/lib/libzip_native_collective.so"
nvcc "${flags[@]}" "${gen[@]}" "${inc[@]}" "$ad/zip_native_allgather_default_20260930.cu" \
  -ldl -L"$REPO_ROOT/build/lib" -lzip_reference -Xlinker -rpath -Xlinker '$ORIGIN' -o "$REPO_ROOT/build/lib/libzip_native_allgather_default_20260930.so"
cc -O2 -fPIC -shared -std=c11 -pthread "$REPO_ROOT/probes/memhook.c" -ldl -o "$REPO_ROOT/build/lib/libmemhook.so"
cupti="${CUPTI_ROOT:-$CUDA_HOME/extras/CUPTI}"
"${CXX:-g++}" -std=c++17 -O2 -shared -fPIC -pthread \
  -I"$CUDA_HOME/include" -I"$cupti/include" "$REPO_ROOT/probes/device_trace.cc" \
  -L"$cupti/lib64" -L"$CUDA_HOME/lib64/stubs" -lcupti -lcuda \
  -Wl,-rpath,"$cupti/lib64" -o "$REPO_ROOT/build/lib/libdevice_trace.so"
"$PYTHON" "$REPO_ROOT/scripts/check_sources.py"
"$PYTHON" "$REPO_ROOT/scripts/check_libraries.py"
echo 'All compilation and symbol checks passed; GPU correctness is checked by smoke_test_h20.sh.'
