#pragma once
#include "nccl.h"
#include <cuda_runtime.h>
void suiteLeaseReuse();
void suiteLeaseConcurrent();
ncclResult_t suiteLeaseWait(cudaEvent_t retired, cudaStream_t stream,
                           bool finishOnHost = true);
