# 插件源码

本目录三个相对链接分别指向 `runtime/src/coccl-extend/extensions/compressor_plugin/` 下的 `sdp4bit`、`zfp`、`dietgpu`。源码只存一份，克隆到 Linux 后链接可直接访问。

统一执行 `bash scripts/build_all.sh`，生成 `build/plugins/libsdp4bit.so`、`libzfp.so` 和 `libdietgpu.so`。所有插件使用相同的目标架构列表。

公共微基准参数在 `configs/codecs/`：SDP4Bit 的 groupCount=32、quantBits=4、Symmetric、hadamard=true；ZFP rate=8；DietGPU probBits=10、batchFrames=16。旧版基线使用它自己的 ABI 和编译产物，不能加载新插件 ABI。
