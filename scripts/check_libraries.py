import ctypes as C,json,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
checks={'runtime/lib/libnccl.so.2':['ncclCommRegister','ncclCommWindowRegister','cocclReduceScatterCompTwoShot','cocclAllGatherComp','benchPoolAudit','benchVmmResetPeak','benchPoolReset','benchFollowupSetPrimitiveNamespace','suiteSetPoolOwner','suiteLeaseSnapshot','suiteTuningSnapshot','cocclBenchBeginCold','cocclBenchReadCold','cocclBenchReadCounters','cocclBenchResetPeak','cocclBenchSlotWait'],
        'coccl_baseline/lib/libnccl.so.2':['ncclReduceScatterCompTwoShot','ncclAllGatherComp'],
        'lib/libminimal_codec_api.so':['benchTypedCodecCreate','benchNativeCodecRun'],
        'lib/libcoccl_codec_bridge.so':['cocclBridgeCreate','cocclBridgeEncode','cocclBridgeDecode'],
        'lib/libold_pack.so':['oldPackedCreate','oldPackedRun'],
        'lib/libncclz_quantized_qsgd.so':['benchQsgdSetSeed'],
        'lib/libzip_reference.so':['zip_static_bytes','zip_encode','zip_encode_tiled','zip_decode','zip_decode_tiled'],
        'lib/libzip_native_collective.so':['zip_native_create','suiteZipBindNccl','suiteZipNcclVersion'],
        'lib/libzip_native_allgather_default_20260930.so':['zip_ag_candidate_create','suiteZipBindNccl','suiteZipNcclVersion'],
        'lib/libmemhook.so':['cudaMalloc','cudaFreeAsync','cuMemCreate']}
for tree in ['ncclz','ucclzip','zipccl']:checks[tree+'/lib/libnccl.so.2']=['ncclAllGather','ncclReduceScatter']
for codec in ['sdp4bit','zfp','dietgpu']:checks['plugins/lib'+codec+'.so']=[]
versions={}
for name,symbols in checks.items():
    lib=C.CDLL(str(root/'build'/name),mode=os.RTLD_LOCAL|os.RTLD_DEEPBIND)
    for symbol in symbols:getattr(lib,symbol)
    if name.endswith('/lib/libnccl.so.2'):
        version=C.c_int();lib.ncclGetVersion.argtypes=[C.POINTER(C.c_int)]
        assert lib.ncclGetVersion(C.byref(version))==0
        versions[name.split('/')[0]]=version.value
    print('PASS',name)
for name in ['libzip_native_collective.so','libzip_native_allgather_default_20260930.so']:
    lib=C.CDLL(str(root/'build/lib'/name));lib.suiteZipBindNccl.argtypes=[C.c_char_p]
    target=str(root/'build/zipccl/lib/libnccl.so.2').encode()
    assert lib.suiteZipBindNccl(target)==0 and lib.suiteZipBindNccl(target)==0
    version=C.c_int();lib.suiteZipNcclVersion.argtypes=[C.POINTER(C.c_int)]
    assert lib.suiteZipNcclVersion(C.byref(version))==0 and version.value==versions['zipccl']
    print('PASS explicit Zip transport binding',name,version.value)
lib=C.CDLL(str(root/'build/lib/libncclz_quantized_qsgd.so'));lib.benchNcclzBind.argtypes=[C.c_char_p]
target=str(root/'build/ncclz/lib/libnccl.so.2').encode()
assert lib.benchNcclzBind(target)==0 and lib.benchNcclzBind(target)==0
print(json.dumps({'transport_versions':versions}))
print(json.dumps({'libraries':len(checks),'status':'load-and-symbol-check-passed','gpu_validation':'not run'}))
