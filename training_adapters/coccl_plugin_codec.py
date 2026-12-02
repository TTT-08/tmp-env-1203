"""Python ownership wrapper for real COCCL ABI-v9 CUDA codec plugins."""
import ctypes
import os
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
BRIDGE=ctypes.CDLL(str(ROOT/'build/lib/libcoccl_codec_bridge.so'))
P=ctypes.c_void_p;Z=ctypes.c_size_t;U=ctypes.c_uint32;I=ctypes.c_int
BRIDGE.cocclBridgeLastError.restype=ctypes.c_char_p
BRIDGE.cocclBridgeCreate.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_char_p,I,I,I]
BRIDGE.cocclBridgeCreate.restype=P
BRIDGE.cocclBridgeDestroy.argtypes=[P]
BRIDGE.cocclBridgeFramed.argtypes=[P];BRIDGE.cocclBridgeFramed.restype=I
BRIDGE.cocclBridgeMemory.argtypes=[P,ctypes.POINTER(Z),ctypes.POINTER(Z),ctypes.POINTER(Z)];BRIDGE.cocclBridgeMemory.restype=I
BRIDGE.cocclBridgeBound.argtypes=[P,Z,I,ctypes.POINTER(Z)];BRIDGE.cocclBridgeBound.restype=I
BRIDGE.cocclBridgeEncode.argtypes=[P,P,Z,I,P,Z,P,I,I,I,I,ctypes.POINTER(Z),ctypes.POINTER(U),ctypes.POINTER(Z)]
BRIDGE.cocclBridgeEncode.restype=I
BRIDGE.cocclBridgeDecode.argtypes=[P,P,Z,U,Z,P,P,Z,I,I,I,I]
BRIDGE.cocclBridgeDecode.restype=I
BRIDGE.cocclBridgeDtypeBfloat16.restype=I;BRIDGE.cocclBridgeDtypeFloat32.restype=I

DEFAULT_CONFIG={
    'dietgpu':'probBits=10,batchFrames=16',
    'sdp4bit':'groupCount=32,quantBits=4,quantType=Symmetric,hadamard=true,pipelineSize=1,subAdd=false',
    'zfp':'rate=8',
}


def _error(prefix):
    detail=BRIDGE.cocclBridgeLastError()
    raise RuntimeError(prefix+(': '+detail.decode() if detail else ''))


class Codec:
    def __init__(self,name,elements,dtype,device,rank,ranks,nodes=1,devices_per_node=None,config=None):
        if name not in DEFAULT_CONFIG:raise ValueError(f'unsupported codec {name}')
        if elements<=0:raise ValueError('elements must be positive')
        if dtype not in (torch.bfloat16,torch.float32):raise ValueError('only BF16 and FP32 are integrated')
        self.name=name;self.elements=elements;self.dtype=dtype;self.device=device
        self.rank=rank;self.ranks=ranks;self.nodes=nodes
        self.devices_per_node=devices_per_node or max(1,ranks//nodes)
        plugin_dir=Path(os.environ.get('COCCL_PLUGIN_DIR',ROOT/'build/plugins'))
        path=plugin_dir/f'lib{name}.so'
        self.dtype_id=(BRIDGE.cocclBridgeDtypeBfloat16() if dtype==torch.bfloat16
                       else BRIDGE.cocclBridgeDtypeFloat32())
        cfg=DEFAULT_CONFIG[name] if config is None else config
        self.handle=BRIDGE.cocclBridgeCreate(str(path).encode(),name.encode(),cfg.encode(),
            int(device),nodes,self.devices_per_node)
        if not self.handle:_error(f'create {name}')
        self.framed=bool(BRIDGE.cocclBridgeFramed(self.handle))
        bound=Z()
        if BRIDGE.cocclBridgeBound(self.handle,elements,self.dtype_id,ctypes.byref(bound)):_error('size bound')
        raw=elements*torch.empty((),dtype=dtype).element_size()
        self.capacity=max(raw,bound.value)
        self.tx=torch.empty(self.capacity,device='cuda',dtype=torch.uint8)
        self.rx=torch.empty_like(self.tx)
        self.tx_meta=torch.empty(16,device='cuda',dtype=torch.uint8)
        self.rx_meta=torch.empty_like(self.tx_meta)
        self.closed=False

    def encode(self,x):
        if (x.dtype!=self.dtype or not x.is_cuda or not x.is_contiguous() or
                x.numel()!=self.elements):raise ValueError('codec input contract mismatch')
        wire=Z();mode=U();slot=Z()
        rc=BRIDGE.cocclBridgeEncode(self.handle,x.data_ptr(),self.elements,self.dtype_id,
            self.tx.data_ptr(),self.capacity,self.tx_meta.data_ptr(),self.rank,self.ranks,
            self.nodes,self.devices_per_node,ctypes.byref(wire),ctypes.byref(mode),ctypes.byref(slot))
        if rc:_error(f'{self.name} encode')
        return int(wire.value),int(mode.value),int(slot.value)

    def decode(self,source,wire,mode,slot,out):
        if (source.dtype!=torch.uint8 or not source.is_cuda or wire>source.numel() or
                out.dtype!=self.dtype or not out.is_cuda or not out.is_contiguous() or
                out.numel()!=self.elements):raise ValueError('codec decode contract mismatch')
        rc=BRIDGE.cocclBridgeDecode(self.handle,source.data_ptr(),wire,mode,slot,
            self.rx_meta.data_ptr(),out.data_ptr(),self.elements,self.dtype_id,
            self.rank,self.ranks,self.nodes,self.devices_per_node)
        if rc:_error(f'{self.name} decode')
        return out

    def roundtrip(self,x,out):
        wire,mode,slot=self.encode(x)
        self.rx[:wire].copy_(self.tx[:wire])
        torch.cuda.synchronize()
        return self.decode(self.rx,wire,mode,slot,out),dict(wire_bytes=wire,encoding=mode,slot_bytes=slot)

    def workspace_bytes(self):
        scratch=Z();reserved=Z();persistent=Z()
        if BRIDGE.cocclBridgeMemory(self.handle,ctypes.byref(scratch),ctypes.byref(reserved),ctypes.byref(persistent)):
            _error('memory query')
        return self.tx.numel()+self.rx.numel()+self.tx_meta.numel()+self.rx_meta.numel()+reserved.value+persistent.value

    def memory_breakdown(self):
        scratch=Z();reserved=Z();persistent=Z()
        if BRIDGE.cocclBridgeMemory(self.handle,ctypes.byref(scratch),ctypes.byref(reserved),ctypes.byref(persistent)):
            _error('memory query')
        return dict(io_bytes=self.tx.numel()+self.rx.numel()+self.tx_meta.numel()+self.rx_meta.numel(),
                    codec_scratch_peak_bytes=scratch.value,codec_scratch_reserved_bytes=reserved.value,
                    codec_persistent_bytes=persistent.value)

    def close(self):
        if not self.closed:
            BRIDGE.cocclBridgeDestroy(self.handle);self.closed=True

    def __del__(self):
        try:self.close()
        except Exception:pass
