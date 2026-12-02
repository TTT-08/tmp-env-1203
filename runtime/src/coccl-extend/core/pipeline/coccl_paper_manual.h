#ifndef COCCL_PAPER_MANUAL_H_
#define COCCL_PAPER_MANUAL_H_
#include "nccl.h"
struct cocclPreparedCall;
ncclResult_t cocclPaperManualTwoShot(const cocclPreparedCall* prepared, bool separateWindows);
ncclResult_t cocclPaperManualCommDestroy(ncclComm_t comm);
#endif
