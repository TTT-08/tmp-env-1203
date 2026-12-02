#include "core/pipeline/coccl_pipeline.h"
#include "bench_metrics.h"
#include "paper_memory_api.h"
#include "unified_scratch.h"
#include "stage_lifetime.h"
#include "core/pipeline/coccl_paper_manual.h"

#include "checks.h"
#include "core.h"
#include "bootstrap.h"
#include "group.h"
#include "config/collconfig.h"
#include "core/memory/coccl_buffer_management.h"
#include "core/config/coccl_config.h"
#include "core/pipeline/coccl_pipeline_internal.h"
#include "joint_diag.h"
#include "core/tuning/coccl_autotune_pipeline.h"
#include "core/tuning/coccl_pipeline_candidate.h"
#include "comm.h"
#include "core/compression/compress.h"
#include "rma/rma.h"

#include <stdlib.h>
#include <cstring>

#include <map>
#include <new>
#include <vector>
#include <chrono>
#include <cstdio>
#include <atomic>
#include <memory>
#include <string>

namespace {
thread_local bool prepareGraphOnly = false;

struct GraphWarmupScratch {
  void* input = nullptr;
  void* output = nullptr;
  ~GraphWarmupScratch() {
    if (output && output != input) (void)cudaFree(output);
    if (input) (void)cudaFree(input);
  }
};

enum cocclPipelinePhase {
  cocclPipelinePhasePack = 0,
  cocclPipelinePhaseFirstStage = 1,
  cocclPipelinePhaseUnpack = kCocclPipelinePhysicalStages - 1,
};

struct cocclPipelineResources {
  int depth;
  cudaStream_t streams[kCocclPipelinePhysicalStages];
  cudaEvent_t events[kCocclPipelinePhysicalStages]
                    [kCocclPipelineMaxDepth];
  cudaEvent_t inputReady;
  cudaEvent_t inputRawConsumed[kCocclPipelineRawRingSlots];
  cudaEvent_t outputRawConsumed[kCocclPipelineRawRingSlots];
  cocclPipelineEdge edges[kCocclPipelineMaxDepth];
  cocclPipelineStageOutput stageOutputs[kCocclPipelineMaxDepth];
  cocclPipelineFrameResources frameResources;
};

struct cocclPipelineWorkspace {
  void* registeredBase;
  void* rawBase;
  const std::vector<cocclBufferHandle>* independent = nullptr;
};

thread_local std::map<ncclComm_t, cocclPipelineResources*> resourcesByComm;

// Opt-in prototype: one fixed-layout graph per communicator/calling thread.
// Workspace leases remain InUse until communicator teardown; capture does NOT
// return them to the ordinary event-polled buffer pool.
struct PreparedPipelineBody {
  std::string name;
  std::vector<cocclPipelineStage> stages;
  cocclPipelineSpec spec;
  cocclPipelineContext context;
  cocclPipelineResources* resources = nullptr;
  PreparedPipelineBody(const PreparedPipelineBody&) = delete;
  PreparedPipelineBody& operator=(const PreparedPipelineBody&) = delete;
  PreparedPipelineBody(PreparedPipelineBody&&) = delete;
  PreparedPipelineBody& operator=(PreparedPipelineBody&&) = delete;
  explicit PreparedPipelineBody(const cocclPipelineContext& source,
                                cocclPipelineResources* executionResources)
      : name(source.spec->name),
        stages(source.spec->stages, source.spec->stages + source.spec->stageCount),
        spec(*source.spec), context(source), resources(executionResources) {
    // Never retain the primitive's stack-local spec/stage array.
    spec.name = name.c_str();
    spec.stages = stages.data();
    context.spec = &spec;
  }
};

struct PipelineGraph {
  uint64_t generation = 0;
  int device = -1;
  bool conditionalDevice = false;
  std::vector<uintptr_t> key;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaStream_t stream = nullptr;
  cocclBufferHandle core = {}, raw = {};
  cocclGraphBufferScope nested;
  std::unique_ptr<PreparedPipelineBody> prepared;
  size_t launches = 0;
};
thread_local std::map<ncclComm_t, PipelineGraph> graphsByComm;
// Process-wide generations prevent stale tokens matching a reused communicator
// address or an unrelated graph in another thread's registry.
std::atomic<uint64_t> nextGraphGeneration{1};
thread_local std::map<ncclComm_t, bool> depthLogged;

// Opt-in A/B candidate. Query the actual current device, never assume a cached
// device remains current after application calls. Preserve cross-device safety.
ncclResult_t ensureGraphDevice(const PipelineGraph& graph) {
  if (graph.conditionalDevice) {
    int current = -1;
    CUDACHECK(cudaGetDevice(&current));
    if (current == graph.device) return ncclSuccess;
  }
  CUDACHECK(cudaSetDevice(graph.device));
  return ncclSuccess;
}

std::vector<uintptr_t> graphKey(const cocclPipelineContext& c) {
  const auto& s = *c.spec;
  std::vector<uintptr_t> key = {
      (uintptr_t)s.input, (uintptr_t)s.output, (uintptr_t)s.stream,
      s.rawChunkCount, s.inputChunks, (uintptr_t)s.datatype,
      (uintptr_t)s.inPlaceLayout, (uintptr_t)s.inputLayout, s.profilerTag,
      c.plan.registeredBytes, c.plan.rawBytes, (uintptr_t)c.plan.workspaceKind};
  key.push_back(c.depth);
  for (int i = 0; i < c.depth; ++i) {
    key.push_back(c.slices[i].byteOffset);
    key.push_back(c.slices[i].elementCount);
  }
  for (int i = 0; i < s.stageCount; ++i) {
    key.push_back((uintptr_t)s.stages[i].kind);
    key.push_back((uintptr_t)s.stages[i].comm);
    key.push_back((uintptr_t)s.stages[i].compressor);
    key.push_back(s.stages[i].reduceChunks);
  }
  return key;
}

ncclResult_t destroyPipelineGraph(ncclComm_t comm) {
  auto found = graphsByComm.find(comm);
  if (found == graphsByComm.end()) return ncclSuccess;
  auto& g = found->second;
  // Device sync is teardown-only and does not require the user's stream to
  // remain alive. Graph resources must die before windows/communicator do.
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  CUDACHECK(cudaDeviceSynchronize());
  CUDACHECK(cudaGraphExecDestroy(g.executable));
  CUDACHECK(cudaGraphDestroy(g.graph));
  for (auto& lease : g.nested.leases)
    NCCLCHECK(cocclReleaseBuffer(&lease, nullptr));
  NCCLCHECK(cocclReleaseBuffer(&g.raw, nullptr));
  NCCLCHECK(cocclReleaseBuffer(&g.core, nullptr));
  INFO(COCCL_PIPELINE, "COCCL_GRAPH destroy rank=%d launches=%zu", comm->rank, g.launches);
  graphsByComm.erase(found);
  return ncclSuccess;
}

void destroyResources(cocclPipelineResources* resources) {
  for (int phase = 0; phase < kCocclPipelinePhysicalStages; ++phase) {
    for (int slice = 0; slice < resources->depth; ++slice) {
      if (resources->events[phase][slice] != nullptr) {
        (void)cudaEventDestroy(resources->events[phase][slice]);
      }
    }
    if (resources->streams[phase] != nullptr) {
      (void)cudaStreamDestroy(resources->streams[phase]);
    }
  }
  if (resources->inputReady != nullptr) {
    (void)cudaEventDestroy(resources->inputReady);
  }
  for (int slot = 0; slot < kCocclPipelineRawRingSlots; ++slot) {
    if (resources->inputRawConsumed[slot] != nullptr) {
      (void)cudaEventDestroy(resources->inputRawConsumed[slot]);
    }
    if (resources->outputRawConsumed[slot] != nullptr) {
      (void)cudaEventDestroy(resources->outputRawConsumed[slot]);
    }
  }
  if (resources->frameResources.sendMetadata != nullptr) {
    (void)cudaFreeHost(resources->frameResources.sendMetadata);
  }
  if (resources->frameResources.recvMetadata != nullptr) {
    (void)cudaFreeHost(resources->frameResources.recvMetadata);
  }
  free(resources->frameResources.exchanges);
  free(resources->frameResources.waitDescriptors);
  delete resources;
}

ncclResult_t createResources(cocclPipelineResources** output) {
  cocclPipelineResources* resources =
      new (std::nothrow) cocclPipelineResources();
  if (resources == nullptr) return ncclSystemError;
  *resources = {};
  resources->depth = kCocclPipelineMaxDepth;

  int leastPriority = 0;
  int greatestPriority = 0;
  CUDACHECK(cudaDeviceGetStreamPriorityRange(&leastPriority,
                                              &greatestPriority));
  for (int phase = 0; phase < kCocclPipelinePhysicalStages; ++phase) {
    const int priority = phase == cocclPipelinePhasePack ||
            phase == cocclPipelinePhaseUnpack
        ? leastPriority
        : greatestPriority;
    cudaError_t cudaResult = cudaStreamCreateWithPriority(
        &resources->streams[phase], cudaStreamNonBlocking, priority);
    if (cudaResult != cudaSuccess) {
      destroyResources(resources);
      return ncclUnhandledCudaError;
    }
    for (int slice = 0; slice < resources->depth; ++slice) {
      cudaResult = cudaEventCreateWithFlags(
          &resources->events[phase][slice], cudaEventDisableTiming);
      if (cudaResult != cudaSuccess) {
        destroyResources(resources);
        return ncclUnhandledCudaError;
      }
    }
  }
  if (cudaEventCreateWithFlags(&resources->inputReady,
                               cudaEventDisableTiming) != cudaSuccess) {
    destroyResources(resources);
    return ncclUnhandledCudaError;
  }
  for (int slot = 0; slot < kCocclPipelineRawRingSlots; ++slot) {
    if (cudaEventCreateWithFlags(resources->inputRawConsumed + slot,
                                 cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(resources->outputRawConsumed + slot,
                                 cudaEventDisableTiming) != cudaSuccess) {
      destroyResources(resources);
      return ncclUnhandledCudaError;
    }
  }
  *output = resources;
  return ncclSuccess;
}

ncclResult_t findOrCreateResources(ncclComm_t comm,
                                   cocclPipelineResources** output) {
  auto found = resourcesByComm.find(comm);
  if (found != resourcesByComm.end()) {
    *output = found->second;
    return ncclSuccess;
  }

  cocclPipelineResources* resources = nullptr;
  // The same communicator may alternate serial and pipelined recipes.
  bench::ColdScope measure(bench::Phase::Workspace);
  ncclResult_t result = createResources(&resources);
  if (result == ncclSuccess) {
    resourcesByComm.emplace(comm, resources);
    *output = resources;
  }
  return result;
}

void* tempPtr(const cocclPipelineContext& context,
              const cocclPipelineWorkspace& workspace,
              int slice, int tempIndex) {
  const cocclPipelineTempPlan& temp = context.plan.temps[tempIndex];
  if(workspace.independent)return static_cast<char*>((*workspace.independent)[tempIndex].ptr)+(size_t)slice*temp.alignedBytes;
  if (temp.storage == cocclPipelineRawRing) {
    return static_cast<char*>(workspace.rawBase) + temp.offset +
        (size_t)(slice % kCocclPipelineRawRingSlots) * temp.alignedBytes;
  }
  return static_cast<char*>(workspace.registeredBase) +
      (size_t)slice * context.plan.registeredSliceBytes + temp.offset;
}

cocclPipelineStageContext stageContextForSlice(
    const cocclPipelineContext& context, int slice) {
  cocclPipelineStageContext stageContext = context.stageContext;
  stageContext.rawSliceCount = context.slices[slice].elementCount;
  stageContext.rawSliceBytes = context.slices[slice].bytes;
  return stageContext;
}

cocclPipelineEdge inputEdge(const cocclPipelineContext& context,
                            int slice) {
  const cocclPipelineSliceShape& shape = context.slices[slice];
  return {
      static_cast<char*>(const_cast<void*>(context.spec->input)) +
          shape.byteOffset,
      shape.bytes * context.spec->inputChunks,
      shape.elementCount * context.spec->inputChunks,
      context.spec->datatype,
      context.spec->inputChunks,
      nullptr,
      nullptr,
      0,
  };
}

bool pipelineUsesFramedCompressor(const cocclPipelineSpec* spec) {
  for (int stage = 0; stage < spec->stageCount; ++stage) {
    if (spec->stages[stage].compressor != nullptr &&
        cocclCompressorSupports(
            spec->stages[stage].compressor,
            cocclCompressorCapabilityFramed)) {
      return true;
    }
  }
  return false;
}

struct cocclPipelineCommunicationComm {
  ncclComm_t comm;
  cocclBufferRegistrationKind registration;
  bool usesRawWorkspace;
};

bool stageOutputIsFramed(
    const cocclPipelineStage& stage, bool inputFramed) {
  switch (stage.kind) {
    case cocclPipelineStageCompress:
    case cocclPipelineStageDecompReduceComp:
      return cocclCompressorSupports(
          stage.compressor, cocclCompressorCapabilityFramed);
    case cocclPipelineStageDecompress:
    case cocclPipelineStageDecompressReduce:
    case cocclPipelineStageReduceScatter:
      return false;
    default:
      return inputFramed;
  }
}

int collectCommunicationComms(
    const cocclPipelineSpec* spec,
    const cocclPipelinePlan& plan,
    cocclPipelineCommunicationComm* comms, int onlyTemp=-1) {
  int count = 0;
  bool edgeFramed = false;
  int inputTemp = plan.inputStagingTemp;
  for (int stage = 0; stage < spec->stageCount; ++stage) {
    const cocclPipelineStage& pipelineStage = spec->stages[stage];
    const bool inputFramed = edgeFramed;
    edgeFramed = stageOutputIsFramed(pipelineStage, edgeFramed);
    const int outputTemp = plan.stageOutputTemp[stage];
    ncclComm_t comm = pipelineStage.comm;
    if (comm == nullptr) {
      inputTemp = outputTemp;
      continue;
    }
    if(onlyTemp>=0&&inputTemp!=onlyTemp&&outputTemp!=onlyTemp){inputTemp=outputTemp;continue;}

    const bool usesRawWorkspace =
        (inputTemp >= 0 &&
         plan.temps[inputTemp].storage == cocclPipelineRawRing) ||
        (outputTemp >= 0 &&
         plan.temps[outputTemp].storage == cocclPipelineRawRing);

    const int stagePolicy = cocclPipelineStageCtaPolicy(
        spec->ownerComm, pipelineStage);
    const int effectivePolicy = ncclCollConfigResolveCTAPolicy(
        stagePolicy, comm->config.CTAPolicy,
        ncclGetEnvCtaPolicy() != NCCL_CONFIG_UNDEF_INT);
    const bool zeroCta =
        (effectivePolicy & NCCL_CTA_POLICY_ZERO) != 0;
    const bool framedRma = inputFramed &&
        pipelineStage.kind == cocclPipelineStageAllToAll &&
        comm->config.rmaEagerInit && comm->hostRmaSupport &&
        comm->config.numRmaSig > 0 &&
        (comm->nNodes == 1 || ncclRmaProxyEnabled(comm));
    const bool symmetric = framedRma ||
        (!inputFramed &&
         (pipelineStage.kind == cocclPipelineStageAllGather ||
          (pipelineStage.kind == cocclPipelineStageAllToAll && zeroCta) ||
          pipelineStage.kind == cocclPipelineStageReduceScatter));
    const cocclBufferRegistrationKind registration = framedRma
        ? cocclBufferRegistrationKind::Rma
        : (symmetric ? cocclBufferRegistrationKind::Symmetric
                     : cocclBufferRegistrationKind::Ordinary);

    int existing = 0;
    while (existing < count && comms[existing].comm != comm) ++existing;
    if (existing == count) {
      comms[count++] = {comm, registration, usesRawWorkspace};
    } else if (symmetric) {
      comms[existing].registration = registration;
    }
    if (existing < count) {
      comms[existing].usesRawWorkspace |= usesRawWorkspace;
    }
    inputTemp = outputTemp;
  }
  return count;
}

cocclPipelineStageOutput stageOutput(const cocclPipelineContext& context,
                                     const cocclPipelineWorkspace& workspace,
                                     int stage, int slice) {
  const int tempIndex = context.plan.stageOutputTemp[stage];
  if (tempIndex >= 0) {
    void* payload = tempPtr(context, workspace, slice, tempIndex);
    const cocclPipelineTempPlan& temp = context.plan.temps[tempIndex];
    return {
        payload,
        context.sliceStageOutputBytes[slice][stage],
        temp.frameMetadataBytes == 0
            ? nullptr
            : reinterpret_cast<cocclCompressorFrameMetadata*>(
                  static_cast<char*>(payload) +
                  temp.frameMetadataOffset),
        context.sliceStageFrameStrideBytes[slice][stage]};
  }
  return {static_cast<char*>(context.spec->output) +
              context.slices[slice].byteOffset,
          context.sliceStageOutputBytes[slice][stage], nullptr, 0};
}

ncclResult_t runSerial(const cocclPipelineContext& context,
                       const cocclPipelineWorkspace& workspace) {
  cocclPipelineEdge edge = inputEdge(context, 0);
  const cocclPipelineStageContext stageContext =
      stageContextForSlice(context, 0);
  if (context.plan.inputStagingTemp >= 0) {
    const cocclPipelineStage pack = cocclPipelinePack();
    const cocclPipelineStageOutput output = {
        tempPtr(context, workspace, 0, context.plan.inputStagingTemp),
        edge.bytes, nullptr, 0};
    NCCLCHECK(cocclExecutePipelineStage(
        &stageContext, &pack, &edge, &output,
        context.spec->stream));
  }
  for (int stage = 0; stage < context.spec->stageCount; ++stage) {
    const cocclPipelineStageOutput output =
        stageOutput(context, workspace, stage, 0);
    CocclStageLifetime lifetime(workspace.registeredBase,context.plan.registeredBytes,
        context.spec->stream,context.depth==1 && workspace.independent==nullptr);
    lifetime.protect(edge.ptr,edge.bytes);
    lifetime.protect(output.ptr,output.capacityBytes);
    lifetime.protect(edge.frameMetadata,edge.logicalChunks*sizeof(cocclCompressorFrameMetadata));
    const int temp=context.plan.stageOutputTemp[stage];
    if(temp>=0)lifetime.protect(output.frameMetadata,context.plan.temps[temp].frameMetadataBytes);
    NCCLCHECK(cocclExecutePipelineStage(
        &stageContext, context.spec->stages + stage, &edge,
        &output, context.spec->stream));
  }
  return ncclSuccess;
}

// Fixed-layout ablation retaining the original depth and workspace.
ncclResult_t runPaperSerialSlices(const cocclPipelineContext& context,
                                const cocclPipelineWorkspace& workspace,
                                bool synchronizeEachStage) {
  for (int slice = 0; slice < context.depth; ++slice) {
    cocclPipelineEdge edge = inputEdge(context, slice);
    const cocclPipelineStageContext sc = stageContextForSlice(context, slice);
    if (context.plan.inputStagingTemp >= 0) {
      const cocclPipelineStage pack = cocclPipelinePack();
      const cocclPipelineStageOutput output = {
          tempPtr(context, workspace, slice, context.plan.inputStagingTemp),
          edge.bytes, nullptr, 0};
      NCCLCHECK(cocclExecutePipelineStage(&sc, &pack, &edge, &output, context.spec->stream));
      if (synchronizeEachStage) CUDACHECK(cudaDeviceSynchronize());
    }
    for (int stage = 0; stage < context.spec->stageCount; ++stage) {
      const cocclPipelineStageOutput output = stageOutput(context, workspace, stage, slice);
      NCCLCHECK(cocclExecutePipelineStage(&sc, context.spec->stages + stage,
                                        &edge, &output, context.spec->stream));
      if (synchronizeEachStage) CUDACHECK(cudaDeviceSynchronize());
    }
    if (context.plan.outputStagingTemp >= 0) {
      const cocclPipelineStage unpack = cocclPipelineUnpack();
      const cocclPipelineStageOutput output = {
          static_cast<char*>(context.spec->output) + context.slices[slice].byteOffset,
          edge.bytes, nullptr, 0};
      NCCLCHECK(cocclExecutePipelineStage(&sc, &unpack, &edge, &output, context.spec->stream));
      if (synchronizeEachStage) CUDACHECK(cudaDeviceSynchronize());
    }
  }
  return ncclSuccess;
}

ncclResult_t waitForPhase(cocclPipelineResources* resources, int phase,
                          int previousPhase, int slice) {
  CUDACHECK(cudaStreamWaitEvent(resources->streams[phase],
                                resources->events[previousPhase][slice], 0));
  return ncclSuccess;
}

ncclResult_t recordPhase(cocclPipelineResources* resources, int phase,
                         int slice) {
  CUDACHECK(cudaEventRecord(resources->events[phase][slice],
                            resources->streams[phase]));
  return ncclSuccess;
}

ncclResult_t runFramedOverlap(
    const cocclPipelineContext& context,
    const cocclPipelineWorkspace& workspace,
    cocclPipelineResources* resources) {
  const int finalStagePhase =
      cocclPipelinePhaseFirstStage + context.spec->stageCount - 1;
  const bool stagesInput = context.plan.inputStagingTemp >= 0;
  CUDACHECK(cudaEventRecord(resources->inputReady, context.spec->stream));
  CUDACHECK(cudaStreamWaitEvent(
      resources->streams[stagesInput ? cocclPipelinePhasePack
                                    : cocclPipelinePhaseFirstStage],
      resources->inputReady, 0));
  const bool reusesInputRaw =
      context.plan.workspaceKind == cocclPipelineWorkspaceSplit &&
      context.plan.inputStagingTemp >= 0;
  const bool reusesOutputRaw =
      context.plan.workspaceKind == cocclPipelineWorkspaceSplit &&
      context.plan.outputStagingTemp >= 0;

  for (int slice = 0; slice < context.depth; ++slice) {
    const cocclPipelineStageContext stageContext =
        stageContextForSlice(context, slice);
    const int rawSlot = slice % kCocclPipelineRawRingSlots;
    cocclPipelineEdge& edge = resources->edges[slice];
    edge = inputEdge(context, slice);
    if (stagesInput) {
      if (reusesInputRaw && slice >= kCocclPipelineRawRingSlots) {
        CUDACHECK(cudaStreamWaitEvent(
            resources->streams[cocclPipelinePhasePack],
            resources->inputRawConsumed[rawSlot], 0));
      }
      const cocclPipelineStage pack = cocclPipelinePack();
      const cocclPipelineStageOutput packOutput = {
          tempPtr(context, workspace, slice,
                  context.plan.inputStagingTemp),
          edge.bytes, nullptr, 0};
      NCCLCHECK(cocclExecutePipelineStage(
          &stageContext, &pack, &edge, &packOutput,
          resources->streams[cocclPipelinePhasePack]));
      NCCLCHECK(recordPhase(
          resources, cocclPipelinePhasePack, slice));
    }

    const int phase = cocclPipelinePhaseFirstStage;
    if (stagesInput) {
      NCCLCHECK(waitForPhase(
          resources, phase, cocclPipelinePhasePack, slice));
    }
    const cocclPipelineStageOutput output =
        stageOutput(context, workspace, 0, slice);
    NCCLCHECK(cocclExecutePipelineStage(
        &stageContext, context.spec->stages, &edge, &output,
        resources->streams[phase]));
    if (reusesInputRaw) {
      CUDACHECK(cudaEventRecord(
          resources->inputRawConsumed[rawSlot],
          resources->streams[phase]));
    }
    NCCLCHECK(recordPhase(resources, phase, slice));
  }

  for (int stage = 1; stage < context.spec->stageCount; ++stage) {
    const int phase = cocclPipelinePhaseFirstStage + stage;
    const int previousPhase = phase - 1;
    const bool variable = cocclPipelineStageUsesFrameExchange(
        context.spec->stages[stage], resources->edges[0]);
    const bool finalStage = stage + 1 == context.spec->stageCount;

    if (variable) {
      for (int slice = 0; slice < context.depth; ++slice) {
        const cocclPipelineStageContext stageContext =
            stageContextForSlice(context, slice);
        NCCLCHECK(waitForPhase(
            resources, phase, previousPhase, slice));
        resources->stageOutputs[slice] =
            stageOutput(context, workspace, stage, slice);
        NCCLCHECK(cocclPreparePipelineFrameExchange(
            &stageContext, context.spec->stages + stage,
            resources->edges + slice, resources->stageOutputs + slice,
            resources->streams[phase]));
      }
      for (int slice = 0; slice < context.depth; ++slice) {
        const cocclPipelineStageContext stageContext =
            stageContextForSlice(context, slice);
        NCCLCHECK(cocclCommitPipelineFrameExchange(
            &stageContext, context.spec->stages + stage,
            resources->edges + slice, resources->stageOutputs + slice,
            resources->streams[phase]));
        NCCLCHECK(recordPhase(resources, phase, slice));
      }
      continue;
    }

    for (int slice = 0; slice < context.depth; ++slice) {
      const cocclPipelineStageContext stageContext =
          stageContextForSlice(context, slice);
      const int rawSlot = slice % kCocclPipelineRawRingSlots;
      NCCLCHECK(waitForPhase(
          resources, phase, previousPhase, slice));
      if (reusesOutputRaw && finalStage &&
          slice >= kCocclPipelineRawRingSlots) {
        CUDACHECK(cudaStreamWaitEvent(
            resources->streams[phase],
            resources->outputRawConsumed[rawSlot], 0));
      }
      cocclPipelineEdge& edge = resources->edges[slice];
      const cocclPipelineStageOutput output =
          stageOutput(context, workspace, stage, slice);
      NCCLCHECK(cocclExecutePipelineStage(
          &stageContext, context.spec->stages + stage,
          &edge, &output, resources->streams[phase]));
      NCCLCHECK(recordPhase(resources, phase, slice));

      if (finalStage && context.plan.outputStagingTemp >= 0) {
        NCCLCHECK(waitForPhase(
            resources, cocclPipelinePhaseUnpack, phase, slice));
        const cocclPipelineStage unpack = cocclPipelineUnpack();
        const cocclPipelineStageOutput unpackOutput = {
            static_cast<char*>(context.spec->output) +
                context.slices[slice].byteOffset,
            edge.bytes, nullptr, 0};
        NCCLCHECK(cocclExecutePipelineStage(
            &stageContext, &unpack, &edge, &unpackOutput,
            resources->streams[cocclPipelinePhaseUnpack]));
        if (reusesOutputRaw) {
          CUDACHECK(cudaEventRecord(
              resources->outputRawConsumed[rawSlot],
              resources->streams[cocclPipelinePhaseUnpack]));
        }
        if (slice == context.depth - 1) {
          NCCLCHECK(recordPhase(
              resources, cocclPipelinePhaseUnpack, slice));
        }
      }
    }
  }

  const int completionPhase = context.plan.outputStagingTemp >= 0
      ? cocclPipelinePhaseUnpack : finalStagePhase;
  CUDACHECK(cudaStreamWaitEvent(
      context.spec->stream,
      resources->events[completionPhase][context.depth - 1], 0));
  return ncclSuccess;
}

ncclResult_t runOverlap(const cocclPipelineContext& context,
                        const cocclPipelineWorkspace& workspace,
                        cocclPipelineResources* resources) {
  const int finalStagePhase =
      cocclPipelinePhaseFirstStage + context.spec->stageCount - 1;
  const bool stagesInput = context.plan.inputStagingTemp >= 0;
  CUDACHECK(cudaEventRecord(resources->inputReady, context.spec->stream));
  CUDACHECK(cudaStreamWaitEvent(
      resources->streams[stagesInput ? cocclPipelinePhasePack
                                    : cocclPipelinePhaseFirstStage],
      resources->inputReady, 0));
  const bool reusesInputRaw =
      context.plan.workspaceKind == cocclPipelineWorkspaceSplit &&
      context.plan.inputStagingTemp >= 0;
  const bool reusesOutputRaw =
      context.plan.workspaceKind == cocclPipelineWorkspaceSplit &&
      context.plan.outputStagingTemp >= 0;

  for (int slice = 0; slice < context.depth; ++slice) {
    const cocclPipelineStageContext stageContext =
        stageContextForSlice(context, slice);
    const int rawSlot = slice % kCocclPipelineRawRingSlots;
    cocclPipelineEdge edge = inputEdge(context, slice);

    if (stagesInput) {
      if (reusesInputRaw && slice >= kCocclPipelineRawRingSlots) {
        CUDACHECK(cudaStreamWaitEvent(
            resources->streams[cocclPipelinePhasePack],
            resources->inputRawConsumed[rawSlot], 0));
      }
      const cocclPipelineStage pack = cocclPipelinePack();
      const cocclPipelineStageOutput packOutput = {
          tempPtr(context, workspace, slice,
                  context.plan.inputStagingTemp),
          edge.bytes, nullptr, 0};
      NCCLCHECK(cocclExecutePipelineStage(
          &stageContext, &pack, &edge, &packOutput,
          resources->streams[cocclPipelinePhasePack]));
      NCCLCHECK(recordPhase(resources, cocclPipelinePhasePack, slice));
    }

    for (int stage = 0; stage < context.spec->stageCount; ++stage) {
      const int phase = cocclPipelinePhaseFirstStage + stage;
      if (stage != 0 || stagesInput) {
        NCCLCHECK(waitForPhase(resources, phase, phase - 1, slice));
      }
      const bool finalStage = stage + 1 == context.spec->stageCount;
      if (reusesOutputRaw && finalStage &&
          slice >= kCocclPipelineRawRingSlots) {
        CUDACHECK(cudaStreamWaitEvent(
            resources->streams[phase],
            resources->outputRawConsumed[rawSlot], 0));
      }
      const cocclPipelineStageOutput output =
          stageOutput(context, workspace, stage, slice);
      NCCLCHECK(cocclExecutePipelineStage(
          &stageContext, context.spec->stages + stage, &edge,
          &output, resources->streams[phase]));
      if (reusesInputRaw && stage == 0) {
        CUDACHECK(cudaEventRecord(
            resources->inputRawConsumed[rawSlot],
            resources->streams[phase]));
      }
      NCCLCHECK(recordPhase(resources, phase, slice));
    }

    if (context.plan.outputStagingTemp >= 0) {
      NCCLCHECK(waitForPhase(resources, cocclPipelinePhaseUnpack,
                              finalStagePhase, slice));
      const cocclPipelineStage unpack = cocclPipelineUnpack();
      const cocclPipelineStageOutput unpackOutput = {
          static_cast<char*>(context.spec->output) +
              context.slices[slice].byteOffset,
          edge.bytes, nullptr, 0};
      NCCLCHECK(cocclExecutePipelineStage(
          &stageContext, &unpack, &edge, &unpackOutput,
          resources->streams[cocclPipelinePhaseUnpack]));
      if (reusesOutputRaw) {
        CUDACHECK(cudaEventRecord(
            resources->outputRawConsumed[rawSlot],
            resources->streams[cocclPipelinePhaseUnpack]));
      }
      if (slice == context.depth - 1) {
        NCCLCHECK(recordPhase(resources, cocclPipelinePhaseUnpack, slice));
      }
    }
  }

  const int completionPhase = context.plan.outputStagingTemp >= 0
      ? cocclPipelinePhaseUnpack : finalStagePhase;
  CUDACHECK(cudaStreamWaitEvent(
      context.spec->stream,
      resources->events[completionPhase][context.depth - 1], 0));
  return ncclSuccess;
}

}  // namespace

static ncclResult_t cocclRunPipelineWithLayout(
    const cocclPipelineSpec* spec, int requestedDepth,
    size_t targetSliceBytes, int maxDepth) {
  UnifiedScratchOwnerScope scratchScope(spec->ownerComm);
  cocclPipelineContext context = {};
  if (targetSliceBytes == 0) {
    NCCLCHECK(cocclPreparePipeline(spec, requestedDepth, &context));
  } else {
    NCCLCHECK(cocclPreparePipelineForSlice(
        spec, targetSliceBytes, maxDepth, &context));
  }
  CUDACHECK(cudaSetDevice(spec->ownerComm->cudaDev));
  jointPlanRecord(context,requestedDepth,targetSliceBytes);
  bench::plan(context.plan.totalBytes, context.depth);

  const bool framed = pipelineUsesFramedCompressor(spec);
  size_t workspaceBudget=0;
  if (!cocclPaperWorkspaceBudget(&workspaceBudget)) return ncclInvalidArgument;
  if (workspaceBudget && context.plan.totalBytes>workspaceBudget) {
    WARN("COCCL_PAPER_BUDGET rejected recipe=%s requested=%zu budget=%zu",spec->name,context.plan.totalBytes,workspaceBudget);
    return ncclInvalidUsage;
  }
  const char* executor = getenv("COCCL_PAPER_EXECUTOR");
  const bool paperSerial = executor && std::strcmp(executor, "serial_slices") == 0;
  const bool paperSync = executor && std::strcmp(executor, "device_sync") == 0;
  if (executor && !paperSerial && !paperSync && std::strcmp(executor, "auto") != 0)
    return ncclInvalidArgument;
  if (framed && (paperSerial || paperSync)) return ncclInvalidUsage;
  const char* graphMode = getenv("COCCL_PIPELINE_GRAPH");
  const bool useGraph = prepareGraphOnly || (graphMode && std::strcmp(graphMode, "1") == 0);
  if (graphMode && !useGraph && std::strcmp(graphMode, "0") != 0)
    return ncclInvalidArgument;
  if (getenv("COCCL_DEPTH_STATS") && !depthLogged[spec->ownerComm]) {
    std::printf("COCCL_DEPTH_PLAN rank=%d effective_depth=%d target_slice_bytes=%zu regular_slice_bytes=%zu workspace_bytes=%zu auto=%d\n",
                spec->ownerComm->rank, context.depth, targetSliceBytes,
                context.maxSliceBytes, context.plan.totalBytes,
                (int)cocclGetConfig().pipeline.autoDepth);
    depthLogged[spec->ownerComm] = true;
  }
  if (useGraph) {
    // Reject unsupported cases explicitly; all ranks must choose the same mode.
    if (framed || paperSerial || paperSync ||
        spec->ownerComm->nNodes != 1 || spec->datatype != ncclFloat32 ||
        std::strcmp(spec->name, "allreduce-twoshot") != 0 || spec->stageCount != 5)
      return ncclInvalidUsage;
    for (int i = 0; i < spec->stageCount; ++i)
      if (spec->stages[i].config != nullptr ||
          (spec->stages[i].comm && spec->stages[i].comm != spec->ownerComm))
        return ncclInvalidUsage;
    cudaStreamCaptureStatus capture;
    CUDACHECK(cudaStreamIsCapturing(spec->stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return ncclInvalidUsage;
    auto found = graphsByComm.find(spec->ownerComm);
    if (found != graphsByComm.end()) {
      if (found->second.key != graphKey(context)) {
        WARN("COCCL_GRAPH binding changed; create a new communicator for this prototype");
        return ncclInvalidUsage;
      }
      if (prepareGraphOnly) return ncclSuccess; // Idempotent prepare, never replay.
      CUDACHECK(cudaGraphLaunch(found->second.executable, spec->stream));
      ++found->second.launches;
      return ncclSuccess;
    }
  }
  INFO(COCCL_PIPELINE,
       "COCCL_PAPER_PLAN recipe=%s rank=%d bytes=%zu requested_depth=%d effective_depth=%d "
       "target_slice_bytes=%zu regular_chunk_slice_bytes=%zu last_chunk_slice_bytes=%zu "
       "pack=%d unpack=%d workspace_kind=%s registered_bytes=%zu raw_bytes=%zu total_bytes=%zu framed=%d",
       spec->name, spec->ownerComm->rank,
       spec->rawChunkCount * spec->inputChunks * (size_t)ncclTypeSize(spec->datatype),
       requestedDepth, context.depth, targetSliceBytes, context.maxSliceBytes,
       context.slices[context.depth-1].bytes, context.plan.inputStagingTemp >= 0,
       context.plan.outputStagingTemp >= 0,
       context.plan.workspaceKind == cocclPipelineWorkspaceSplit ? "split" : "unified",
       context.plan.registeredBytes, context.plan.rawBytes, context.plan.totalBytes, (int)framed);
  cocclPipelineCommunicationComm
      communicationComms[kCocclPipelineExplicitStages] = {};
  const int communicationCommCount =
      collectCommunicationComms(spec, context.plan, communicationComms);
  if(getenv("COCCL_A_INDEPENDENT_WINDOWS")){
    if(useGraph||context.plan.rawBytes!=0)return ncclInvalidUsage;
    std::vector<cocclBufferHandle> leases(context.plan.tempCount);
    ncclResult_t status=ncclSuccess;
    for(int t=0;t<context.plan.tempCount&&status==ncclSuccess;++t){
      size_t bytes=0;if(!cocclPipelineCheckedMultiply(context.plan.temps[t].alignedBytes,(size_t)context.depth,&bytes)){status=ncclInvalidArgument;break;}
      bool previous=paperSetFreshBuffers(true);
      status=cocclGetUnregisteredBuffer(spec->ownerComm,bytes,spec->stream,&leases[t]);
      paperSetFreshBuffers(previous);
      cocclPipelineCommunicationComm needed[kCocclPipelineExplicitStages]={};
      int count=collectCommunicationComms(spec,context.plan,needed,t);
      for(int i=0;i<count&&status==ncclSuccess;++i)status=cocclRegisterBufferForComm(&leases[t],needed[i].comm,needed[i].registration);
    }
    const cocclPipelineWorkspace separate={nullptr,nullptr,&leases};
    context.stageContext.registeredBase=nullptr;context.stageContext.rmaWindowCount=0;
    INFO(COCCL_MEMORY,"COCCL_A_INDEPENDENT_WINDOWS rank=%d temp_buffers=%d depth=%d",spec->ownerComm->rank,context.plan.tempCount,context.depth);
    if(status==ncclSuccess){
      if(paperSerial||paperSync)status=runPaperSerialSlices(context,separate,paperSync);
      else if(context.depth==1&&!framed)status=runSerial(context,separate);
      else {
        cocclPipelineResources* resources=nullptr;status=findOrCreateResources(spec->ownerComm,&resources);
        if(status==ncclSuccess){context.stageContext.frameResources=&resources->frameResources;
          status=context.depth==1?runSerial(context,separate):(framed?runFramedOverlap(context,separate,resources):runOverlap(context,separate,resources));}
      }
    }
    if(status!=ncclSuccess)(void)cudaDeviceSynchronize();
    for(auto& lease:leases){auto released=cocclReleaseBuffer(&lease,spec->stream);if(status==ncclSuccess)status=released;}
    return status;
  }
  cocclBufferHandle coreWorkspace = {};
  ncclResult_t result = cocclGetBufferForComm(
      spec->ownerComm, communicationComms[0].comm,
      context.plan.registeredBytes, communicationComms[0].registration,
      spec->stream, &coreWorkspace);
  if (result != ncclSuccess) return result;
  for (int i = 1; i < communicationCommCount; ++i) {
    result = cocclRegisterBufferForComm(
        &coreWorkspace, communicationComms[i].comm,
        communicationComms[i].registration);
    if (result != ncclSuccess) {
      (void)cocclReleaseBuffer(&coreWorkspace, spec->stream);
      return result;
    }
  }
  context.stageContext.registeredBase = coreWorkspace.ptr;
  for (int i = 0; framed && i < communicationCommCount; ++i) {
    cocclBufferRmaInfo info;
    if (!cocclGetBufferRmaInfo(
            coreWorkspace, communicationComms[i].comm, &info)) {
      continue;
    }
    cocclPipelineRmaWindow& window =
        context.stageContext.rmaWindows[
            context.stageContext.rmaWindowCount++];
    window = {communicationComms[i].comm, info.window,
              info.bufferOffset, info.singleSegment};
  }

  cocclBufferHandle rawWorkspace = {};
  if (context.plan.rawBytes != 0) {
    // Split boundary storage stays unregistered unless a Zero stage directly
    // consumes or produces it, as in inter-only native ReduceScatter.
    int rawRegistration = 0;
    while (rawRegistration < communicationCommCount &&
           (!communicationComms[rawRegistration].usesRawWorkspace ||
            communicationComms[rawRegistration].registration ==
                cocclBufferRegistrationKind::Ordinary)) {
      ++rawRegistration;
    }
    ncclResult_t rawResult = ncclSuccess;
    if (rawRegistration == communicationCommCount) {
      rawResult = cocclGetUnregisteredBuffer(
          spec->ownerComm, context.plan.rawBytes, spec->stream,
          &rawWorkspace);
    } else {
      rawResult = cocclGetBufferForComm(
          spec->ownerComm, communicationComms[rawRegistration].comm,
          context.plan.rawBytes,
          communicationComms[rawRegistration].registration,
          spec->stream, &rawWorkspace);
      for (int i = rawRegistration + 1;
           rawResult == ncclSuccess && i < communicationCommCount; ++i) {
        if (communicationComms[i].usesRawWorkspace &&
            communicationComms[i].registration !=
                cocclBufferRegistrationKind::Ordinary) {
          rawResult = cocclRegisterBufferForComm(
              &rawWorkspace, communicationComms[i].comm,
              communicationComms[i].registration);
        }
      }
    }
    if (rawResult != ncclSuccess) {
      (void)cocclReleaseBuffer(&coreWorkspace, spec->stream);
      return rawResult;
    }
  }
  const cocclPipelineWorkspace workspace = {
      coreWorkspace.ptr, rawWorkspace.ptr};

  if (useGraph) {
    cocclPipelineResources* graphResources = nullptr;
    if (context.depth > 1) {
      NCCLCHECK(findOrCreateResources(spec->ownerComm, &graphResources));
      context.stageContext.frameResources = &graphResources->frameResources;
    }
    auto submitGraphBody = [&]() {
      return context.depth == 1 ? runSerial(context, workspace)
          : runOverlap(context, workspace, graphResources);
    };
    const auto begin = std::chrono::steady_clock::now();
    cocclGraphBufferScope nested;
    nested.owner = spec->ownerComm; nested.stream = spec->stream;
    GraphWarmupScratch scratch;
    cocclPipelineSpec warmupSpec = *spec;
    if (prepareGraphOnly) {
      size_t bytes = spec->rawChunkCount * spec->inputChunks * sizeof(float);
      cudaError_t alloc = cudaMalloc(&scratch.input, bytes);
      if (alloc == cudaSuccess) {
        if (spec->input == spec->output) scratch.output = scratch.input;
        else alloc = cudaMalloc(&scratch.output, bytes);
      }
      if (alloc == cudaSuccess)
        alloc = cudaMemsetAsync(scratch.input, 0, bytes, spec->stream);
      std::vector<int> ready(spec->ownerComm->nRanks, 0);
      ready[spec->ownerComm->rank] = alloc == cudaSuccess;
      result = bootstrapAllGather(spec->ownerComm->bootstrap, ready.data(), sizeof(int));
      if (result == ncclSuccess)
        for (int ok : ready) if (!ok) result = ncclUnhandledCudaError;
      if (result != ncclSuccess) {
        (void)cudaStreamSynchronize(spec->stream);
        (void)cocclReleaseBuffer(&rawWorkspace, spec->stream);
        (void)cocclReleaseBuffer(&coreWorkspace, spec->stream);
        return result;
      }
      warmupSpec.input = scratch.input;
      warmupSpec.output = scratch.output;
      context.spec = &warmupSpec;
    }
    // First call executes exactly once (including in-place). The second host
    // traversal only captures commands; it does not execute on user data.
    result = cocclBeginGraphBufferScope(&nested, false);
    if (result == ncclSuccess) {
      result = submitGraphBody();
      const auto ended = cocclEndGraphBufferScope();
      if (result == ncclSuccess) result = ended;
    }
    // Capture must bind the caller's addresses, NOT the temporary warmup buffers.
    context.spec = spec;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cudaError_t cu = cudaStreamSynchronize(spec->stream);
    const auto captureBegin = std::chrono::steady_clock::now();
    if (result == ncclSuccess && cu == cudaSuccess) {
      cu = cudaStreamBeginCapture(spec->stream, cudaStreamCaptureModeThreadLocal);
      if (cu == cudaSuccess) {
        result = cocclBeginGraphBufferScope(&nested, true);
        if (result == ncclSuccess) {
          result = submitGraphBody();
          const auto ended = cocclEndGraphBufferScope();
          if (result == ncclSuccess) result = ended;
        }
        cu = cudaStreamEndCapture(spec->stream, &graph);
      }
    }
    const auto captureEnd = std::chrono::steady_clock::now();
    if (result == ncclSuccess && cu == cudaSuccess)
      cu = cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0);
    const auto instantiateEnd = std::chrono::steady_clock::now();
    const char* uploadMode = getenv("COCCL_GRAPH_UPLOAD");
    const bool upload = uploadMode && std::strcmp(uploadMode, "1") == 0;
    if (result == ncclSuccess && cu == cudaSuccess && upload) {
      cu = cudaGraphUpload(executable, spec->stream);
      if (cu == cudaSuccess) cu = cudaStreamSynchronize(spec->stream);
    }
    const auto uploadEnd = std::chrono::steady_clock::now();
    if (result == ncclSuccess && cu == cudaSuccess) {
      PipelineGraph entry;
      entry.generation = nextGraphGeneration.fetch_add(1, std::memory_order_relaxed);
      entry.device = spec->ownerComm->cudaDev;
      const char* conditional = getenv("COCCL_GRAPH_CONDITIONAL_SET_DEVICE");
      entry.conditionalDevice = conditional && std::strcmp(conditional, "1") == 0;
      entry.key = graphKey(context); entry.graph = graph;
      entry.executable = executable; entry.stream = spec->stream;
      entry.core = coreWorkspace; entry.raw = rawWorkspace;
      size_t nestedBytes = 0;
      for (auto& lease : nested.leases) nestedBytes += lease.bytes;
      entry.nested = std::move(nested);
      entry.prepared.reset(new PreparedPipelineBody(context, graphResources));
      graphsByComm.emplace(spec->ownerComm, std::move(entry));
      size_t nodes = 0;
      (void)cudaGraphGetNodes(graph, nullptr, &nodes);
      const double us = std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - begin).count();
      if (getenv("COCCL_GRAPH_STATS")) {
        auto elapsedUs = [](std::chrono::steady_clock::time_point a,
                            std::chrono::steady_clock::time_point b) {
          return std::chrono::duration<double, std::micro>(b-a).count();
        };
        std::printf("COCCL_GRAPH_PHASES rank=%d warmup_scratch_us=%.9f capture_us=%.9f instantiate_us=%.9f upload_us=%.9f upload_enabled=%d\n",
                    spec->ownerComm->rank, elapsedUs(begin, captureBegin),
                    elapsedUs(captureBegin, captureEnd),
                    elapsedUs(captureEnd, instantiateEnd),
                    elapsedUs(instantiateEnd, uploadEnd), (int)upload);
        const double captureUs = std::chrono::duration<double, std::micro>(
            instantiateEnd - captureBegin).count();
        std::printf("COCCL_GRAPH_BUILD rank=%d nodes=%zu leased_bytes=%zu capture_instantiate_us=%.9f\n",
                    spec->ownerComm->rank, nodes, context.plan.totalBytes+nestedBytes, captureUs);
      }
      INFO(COCCL_PIPELINE,
           "COCCL_GRAPH ready rank=%d nodes=%zu pinned_bytes=%zu nested_bytes=%zu prepare_wall_us=%.3f",
           spec->ownerComm->rank, nodes, context.plan.totalBytes, nestedBytes, us);
      return ncclSuccess;
    }
    if (executable) (void)cudaGraphExecDestroy(executable);
    if (graph) (void)cudaGraphDestroy(graph);
    WARN("COCCL_GRAPH capture failed cuda=%d nccl=%d", (int)cu, (int)result);
    for (auto& lease : nested.leases) (void)cocclReleaseBuffer(&lease, spec->stream);
    (void)cocclReleaseBuffer(&rawWorkspace, spec->stream);
    (void)cocclReleaseBuffer(&coreWorkspace, spec->stream);
    return result != ncclSuccess ? result : ncclUnhandledCudaError;
  }

  result = ncclSuccess;
  if (paperSerial || paperSync) {
    result = runPaperSerialSlices(context, workspace, paperSync);
  } else if (context.depth == 1 && !framed) {
    result = runSerial(context, workspace);
  } else {
    cocclPipelineResources* resources = nullptr;
    result = findOrCreateResources(spec->ownerComm, &resources);
    if (result == ncclSuccess) {
      context.stageContext.frameResources = &resources->frameResources;
      if (context.depth == 1) {
        result = runSerial(context, workspace);
      } else if (framed) {
        result = runFramedOverlap(context, workspace, resources);
      } else {
        result = runOverlap(context, workspace, resources);
      }
    }
  }

  if (result != ncclSuccess) (void)cudaDeviceSynchronize();
  const ncclResult_t rawRelease =
      cocclReleaseBuffer(&rawWorkspace, spec->stream);
  const ncclResult_t coreRelease =
      cocclReleaseBuffer(&coreWorkspace, spec->stream);
  if (result == ncclSuccess) result = rawRelease;
  return result == ncclSuccess ? coreRelease : result;
}

ncclResult_t cocclRunPipeline(const cocclPipelineSpec* spec) {
  const bool singleNode = spec->ownerComm->localRanks ==
      spec->ownerComm->nRanks;
  // Raw boundary copies cost more than slice overlap recovers on one node.
  const cocclPipelineConfig& config = cocclGetConfig().pipeline;
  const char* depthExperiment = getenv("COCCL_EXPERIMENTAL_SINGLE_NODE_DEPTH");
  const bool allowSingleNodeDepth = depthExperiment && std::strcmp(depthExperiment, "1") == 0;
  const bool serialFixedLayout =
      singleNode && !pipelineUsesFramedCompressor(spec) && !allowSingleNodeDepth;
  const char* forcedSlice = getenv("COCCL_PAPER_TARGET_SLICE_BYTES");
  if (forcedSlice && !serialFixedLayout) {
    char* end = nullptr;
    const unsigned long long bytes = strtoull(forcedSlice, &end, 10);
    if (!bytes || !end || *end || bytes > SIZE_MAX) return ncclInvalidArgument;
    return cocclRunPipelineWithLayout(spec, 1, (size_t)bytes, kCocclPipelineMaxDepth);
  }
  if (serialFixedLayout || !config.autoDepth) {
    return cocclRunPipelineWithLayout(
        spec, serialFixedLayout ? 1 : config.depth, 0,
        kCocclPipelineMaxDepth);
  }
  const cocclPipelineTuningDecision tuning =
      cocclAutotunePipelineLayout(spec);
  return cocclRunPipelineWithLayout(
      spec, 1, tuning.targetSliceBytes, tuning.maxDepth);
}

ncclResult_t cocclRunPipelineSerial(const cocclPipelineSpec* spec) {
  return cocclRunPipelineWithLayout(
      spec, 1, 0, kCocclPipelineMaxDepth);
}

ncclResult_t cocclPipelineCommDestroy(ncclComm_t comm) {
  depthLogged.erase(comm);
  NCCLCHECK(destroyPipelineGraph(comm));
  NCCLCHECK(cocclPaperManualCommDestroy(comm));
  cocclAutotunePipelineCommDestroy(comm);
  auto found = resourcesByComm.find(comm);
  if (found != resourcesByComm.end()) {
    cocclPipelineResources* resources = found->second;
    resourcesByComm.erase(found);
    destroyResources(resources);
  }
  return ncclSuccess;
}

NCCL_API(ncclResult_t, cocclGetPipelineGraphReplayToken,
         ncclComm_t, cocclPipelineGraphReplayToken*);
ncclResult_t cocclGetPipelineGraphReplayToken(
    ncclComm_t comm, cocclPipelineGraphReplayToken* token) {
  if (token == nullptr) return ncclInvalidArgument;
  *token = {};
  if (comm == nullptr) return ncclInvalidArgument;
  const auto found = graphsByComm.find(comm);
  if (found == graphsByComm.end()) return ncclInvalidUsage;
  const auto& graph = found->second;
  NCCLCHECK(ensureGraphDevice(graph));
  cudaStreamCaptureStatus capture;
  CUDACHECK(cudaStreamIsCapturing(graph.stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) return ncclInvalidUsage;
  token->comm = comm;
  token->generation = graph.generation;
  return ncclSuccess;
}

NCCL_API(ncclResult_t, cocclReplayPipelineGraph,
         const cocclPipelineGraphReplayToken*);
ncclResult_t cocclReplayPipelineGraph(
    const cocclPipelineGraphReplayToken* token) {
  if (token == nullptr || token->comm == nullptr || token->generation == 0)
    return ncclInvalidArgument;
  // Do not dereference token->comm: it may already have been destroyed.
  auto found = graphsByComm.find(token->comm);
  if (found == graphsByComm.end() || found->second.generation != token->generation)
    return ncclInvalidUsage;
  auto& graph = found->second;
  NCCLCHECK(ensureGraphDevice(graph));
  cudaStreamCaptureStatus capture;
  CUDACHECK(cudaStreamIsCapturing(graph.stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) return ncclInvalidUsage;
  CUDACHECK(cudaGraphLaunch(graph.executable, graph.stream));
  ++graph.launches;
  return ncclSuccess;
}

NCCL_API(ncclResult_t, cocclSubmitPreparedPipeline,
         const cocclPipelineGraphReplayToken*);
ncclResult_t cocclSubmitPreparedPipeline(
    const cocclPipelineGraphReplayToken* token) {
  if (token == nullptr || token->comm == nullptr || token->generation == 0)
    return ncclInvalidArgument;
  auto found = graphsByComm.find(token->comm);
  if (found == graphsByComm.end() || found->second.generation != token->generation ||
      !found->second.prepared) return ncclInvalidUsage;
  auto& graph = found->second;
  NCCLCHECK(ensureGraphDevice(graph));
  cudaStreamCaptureStatus capture;
  CUDACHECK(cudaStreamIsCapturing(graph.stream, &capture));
  if (capture == cudaStreamCaptureStatusInvalidated) return ncclInvalidUsage;
  // All allocations, registrations and nested lease discovery happened in the
  // first normal call. This traversal submits only the frozen stage sequence.
  // Under external capture, the caller owns capture/instantiate/launch and MUST
  // keep this communicator, user IO, codec state and stream alive until the
  // external graph is destroyed and all its work has completed.
  NCCLCHECK(cocclBeginGraphBufferScope(&graph.nested, true));
  auto& body = *graph.prepared;
  const cocclPipelineWorkspace workspace = {graph.core.ptr, graph.raw.ptr};
  ncclResult_t result = body.context.depth == 1
      ? runSerial(body.context, workspace)
      : runOverlap(body.context, workspace, body.resources);
  const ncclResult_t ended = cocclEndGraphBufferScope();
  return result == ncclSuccess ? ended : result;
}

bool cocclPipelineGraphPreparationActive() { return prepareGraphOnly; }

NCCL_API(ncclResult_t, cocclPrepareAllReducePipelineGraph,
         const void*, void*, size_t, ncclDataType_t, ncclRedOp_t,
         ncclComm_t, cudaStream_t, cocclPipelineGraphReplayToken*);
ncclResult_t cocclPrepareAllReducePipelineGraph(
    const void* input, void* output, size_t count, ncclDataType_t datatype,
    ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream,
    cocclPipelineGraphReplayToken* token) {
  const auto prepareBegin = std::chrono::steady_clock::now();
  if (token) *token = {};
  if (comm == nullptr) return ncclInvalidArgument;
  struct Request { uint64_t count; int datatype, op, inplace, cached, valid; };
  const char* implementation = getenv("COCCL_PAPER_IMPLEMENTATION");
  const bool sizeValid = count > 0 && count <= SIZE_MAX / sizeof(float);
  const size_t bytes = sizeValid ? count * sizeof(float) : 0;
  const uintptr_t a = (uintptr_t)input, b = (uintptr_t)output;
  const bool nonoverlap = a == b || (a < b ? bytes <= b-a : bytes <= a-b);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
  const bool cudaReady = cudaSetDevice(comm->cudaDev) == cudaSuccess &&
      cudaStreamIsCapturing(stream, &capture) == cudaSuccess;
  const bool valid = token && input && output && stream && sizeValid && nonoverlap &&
      datatype == ncclFloat32 && op == ncclSum && comm->nNodes == 1 &&
      count % (size_t)comm->nRanks == 0 && ncclGroupDepth == 0 &&
      !prepareGraphOnly && cudaReady && capture == cudaStreamCaptureStatusNone &&
      (!implementation || std::strcmp(implementation, "frontend") == 0);
  std::vector<Request> requests(comm->nRanks);
  requests[comm->rank] = {count, (int)datatype, (int)op, input == output,
                         graphsByComm.count(comm) != 0, valid};
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, requests.data(), sizeof(Request)));
  const auto& first = requests[0];
  for (const auto& r : requests)
    if (!r.valid || r.count != first.count || r.datatype != first.datatype ||
        r.op != first.op || r.inplace != first.inplace || r.cached != first.cached)
      return ncclInvalidUsage;
  struct PreparationScope {
    PreparationScope() { prepareGraphOnly = true; }
    ~PreparationScope() { prepareGraphOnly = false; }
  } scope;
  const auto preflightEnd = std::chrono::steady_clock::now();
  NCCLCHECK(cocclAllReduceCompTwoShot(input, output, count, datatype, op, comm, stream));
  const auto pipelineEnd = std::chrono::steady_clock::now();
  const ncclResult_t result = cocclGetPipelineGraphReplayToken(comm, token);
  if (getenv("COCCL_GRAPH_STATS")) {
    auto elapsedUs = [](std::chrono::steady_clock::time_point a,
                        std::chrono::steady_clock::time_point b) {
      return std::chrono::duration<double, std::micro>(b-a).count();
    };
    std::printf("COCCL_PREPARE_PHASES rank=%d cached=%d preflight_us=%.9f pipeline_us=%.9f token_us=%.9f\n",
                comm->rank, first.cached, elapsedUs(prepareBegin, preflightEnd),
                elapsedUs(preflightEnd, pipelineEnd),
                elapsedUs(pipelineEnd, std::chrono::steady_clock::now()));
  }
  return result;
}
