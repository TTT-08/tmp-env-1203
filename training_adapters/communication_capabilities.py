import os
"""Auditable capability matrix for the three reproduction targets.

"supported" means the local code exposes and functionally tests the operator;
it does not mean that an unavailable author artifact or paper-internal fusion
has been reproduced.
"""
import json

CAPABILITIES = {
    "uccl_zip": {
        "implementation": "public UCCL split-send P2P plus independent collective layer",
        "compression": "DietGPU floating-point split plus ANS tail; raw fallback below threshold or when input/output/length violates the 16-byte codec contract",
        "loss_model": "bitwise-preserving codec; FP32 accumulation then BF16 rounding for reductions",
        "collectives": {
            "allgather": "direct phase exchange",
            "alltoall": "destination-sliced phase exchange",
            "reducescatter": "compressed exchange plus local FP32 reduction",
            "allreduce": "ReduceScatter then AllGather",
        },
        "point_to_point": ["compressed RDMA write"],
        "collective_dtypes_tested": ["bfloat16"],
        "codec_types_present_in_public_backend": ["float16", "bfloat16", "float32", "float8_e4m3fn", "float8_e5m2"],
        "codec_types_end_to_end_verified": ["bfloat16"],
        "configuration_values_present": ["none", "split_only", "split_encode"],
        "write_paths_end_to_end_verified": ["raw", "split_only"],
        "integrated_coccl_codecs": ["dietgpu", "sdp4bit", "zfp"],
        "integrated_codec_scope": "in-process encode -> UCCL transport -> decode; codec pool remains resident; not persistent-kernel fusion",
        "verified_topologies": ["single-node:2", "single-node:4", "single-node:8", "cross-node:1+1", "cross-node:2+2", "cross-node:4+4"],
        "paper_fused_implementation": False,
        "limits": ["phase barriers", "one incoming transfer per rank per phase", "split_encode configuration is not connected to the current write dispatch", "not NCCL persistent-kernel fusion"],
    },
    "zipccl": {
        "implementation": "independent paper-based ZipCCL implementation",
        "compression": "BF16 exponent-window static bitplanes plus variable exception payload",
        "loss_model": "bitwise-preserving codec; FP32 accumulation then BF16 rounding for reductions",
        "collectives": {
            "allgather": "compressed static/dynamic exchange",
            "alltoall": "destination-sliced compressed exchange",
            "reducescatter": "compressed AllToAll plus local FP32 reduction",
            "allreduce": "ReduceScatter then AllGather",
        },
        "point_to_point": [],
        "collective_dtypes_tested": ["bfloat16"],
        "paths": ["native", "compressed", "auto"],
        "integrated_coccl_codecs": ["dietgpu", "sdp4bit", "zfp"],
        "integrated_codec_scope": "in-process encode -> NCCL transport -> decode; codec pool remains resident; not author-kernel fusion",
        "verified_topologies": ["single-node:2", "single-node:4", "single-node:8", "cross-node:1+1", "cross-node:2+2", "cross-node:4+4"],
        "author_artifact": False,
        "limits": ["independent implementation", "optimized encoder but reference decoder", "AllReduce is composed"],
    },
    "ncclz": {
        "implementation": "independent NCCLZ component and collective implementation",
        "compression": "FP32 interface quantization followed by Raw/FixedLen/sampled cached-codebook Huffman frames in the reference collective layer",
        "loss_model": "lossy at configurable quantization step; frame transport is lossless after quantization",
        "collectives": {
            "allgather": "quantize once, framed peer exchange, dequantize once",
            "alltoall": "quantize once, destination-sliced framed exchange",
            "reducescatter": "integer-domain local reduction then dequantization",
            "allreduce": "specialized quantized AllReduce reference",
        },
        "point_to_point": [],
        "collective_dtypes_tested": ["float32"],
        "frame_modes_wired": ["Raw", "FixedLen", "Huffman in all four reference collectives"],
        "integrated_coccl_codecs": ["dietgpu", "sdp4bit", "zfp"],
        "integrated_codec_scope": "in-process encode -> NCCL transport -> decode; codec pool remains resident; not NCCL primitive fusion",
        "components_not_wired_to_collectives": ["in-NCCL primitive entropy coding"],
        "verified_topologies": ["single-node:2", "single-node:4", "single-node:8", "cross-node:1+1", "cross-node:2+2", "cross-node:4+4", "cross-node:8+8 reference Huffman functional check"],
        "primitive_fused": False,
        "limits": ["no NCCL primitive fusion", "no paper 8-slot proxy progress", "no unified device-side Raw/FixedLen/Huffman REA in NCCL"],
    },
}


def main():
    print(json.dumps(CAPABILITIES, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
