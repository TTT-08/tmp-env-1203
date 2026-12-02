#pragma once
#include <cstddef>
#include <cstdint>
struct cocclPipelineContext;
struct cocclCompressorFrameMetadata;
void jointVmmEvent(int kind,uint64_t handle,uint64_t address,size_t bytes);
uint64_t jointBackingId(uint64_t handle);
void jointPlanRecord(const cocclPipelineContext&,int requested,size_t target);
void jointFramesRecord(const cocclCompressorFrameMetadata*,size_t,size_t,int,int);
