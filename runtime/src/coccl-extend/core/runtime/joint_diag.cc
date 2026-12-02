#include "joint_diag.h"
#include "core/pipeline/coccl_pipeline_internal.h"
#include "comm.h"
#include <chrono>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
namespace {
std::mutex mutex;
struct Backing {uint64_t id,bytes;};
std::map<uint64_t,Backing> handles;
std::map<uint64_t,uint64_t> mappings;
uint64_t counts[4]={},bytesByKind[4]={},nextId=0;
bool enabled=false;
std::vector<std::string> events,plans,frames;
std::string output;
uint64_t now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
void array(std::ostringstream& o,const std::vector<std::string>& v){o<<"[";for(size_t i=0;i<v.size();++i){if(i)o<<",";o<<v[i];}o<<"]";}
}
void jointVmmEvent(int kind,uint64_t handle,uint64_t address,size_t bytes){
 std::lock_guard<std::mutex> g(mutex);++counts[kind];bytesByKind[kind]+=bytes;
 uint64_t id=handles.count(handle)?handles[handle].id:0;
 if(kind==0){id=++nextId;handles[handle]={id,bytes};}
 if(kind==1)handles.erase(handle);
 if(kind==2)mappings[address]=bytes;
 if(kind==3)mappings.erase(address);
 if(enabled){std::ostringstream o;o<<"{\"kind\":"<<kind<<",\"backing_id\":"<<id<<",\"handle\":"<<handle<<",\"address\":"<<address<<",\"bytes\":"<<bytes<<",\"monotonic_ns\":"<<now()<<"}";events.push_back(o.str());}
}
uint64_t jointBackingId(uint64_t h){std::lock_guard<std::mutex> g(mutex);auto i=handles.find(h);return i==handles.end()?0:i->second.id;}
extern "C" __attribute__((visibility("default"))) int benchJointTraceSet(int on){std::lock_guard<std::mutex> g(mutex);enabled=on;return 0;}
extern "C" __attribute__((visibility("default"))) const char* benchJointTraceRead(){
 std::lock_guard<std::mutex> g(mutex);std::ostringstream o;
 uint64_t physical=0,mapped=0;for(auto& x:handles)physical+=x.second.bytes;for(auto& x:mappings)mapped+=x.second;
 o<<"{\"physical_bytes\":"<<physical<<",\"mapped_bytes\":"<<mapped<<",\"handle_count\":"<<handles.size()<<",\"event_counts\":[";
 for(int k=0;k<4;++k){if(k)o<<",";o<<counts[k];}o<<"],\"event_bytes\":[";for(int k=0;k<4;++k){if(k)o<<",";o<<bytesByKind[k];}
 o<<"],\"events\":";array(o,events);o<<",\"plans\":";array(o,plans);o<<",\"frames\":";array(o,frames);o<<"}";output=o.str();return output.c_str();
}
extern "C" __attribute__((visibility("default"))) int benchJointTraceClear(){std::lock_guard<std::mutex> g(mutex);events.clear();plans.clear();frames.clear();return 0;}
void jointPlanRecord(const cocclPipelineContext& c,int requested,size_t target){
 if(!enabled)return;
 const auto& s=*c.spec;std::ostringstream o;o<<"{\"name\":\""<<s.name<<"\",\"requested_depth\":"<<requested<<",\"effective_depth\":"<<c.depth<<",\"target_slice_bytes\":"<<target<<",\"raw_chunk_count\":"<<s.rawChunkCount<<",\"input_chunks\":"<<s.inputChunks<<",\"dtype\":"<<int(s.datatype)<<",\"input_layout\":"<<int(s.inputLayout)<<",\"max_slice_bytes\":"<<c.maxSliceBytes<<",\"owner_ranks\":"<<s.ownerComm->nRanks<<",\"owner_nodes\":"<<s.ownerComm->nNodes<<",\"slices\":[";
 for(int i=0;i<c.depth;++i){if(i)o<<",";auto& x=c.slices[i];o<<"{\"offset\":"<<x.byteOffset<<",\"bytes\":"<<x.bytes<<",\"element_offset\":"<<x.elementOffset<<",\"elements\":"<<x.elementCount<<",\"outputs\":[";for(int j=0;j<s.stageCount;++j){if(j)o<<",";o<<c.sliceStageOutputBytes[i][j];}o<<"],\"frame_strides\":[";for(int j=0;j<s.stageCount;++j){if(j)o<<",";o<<c.sliceStageFrameStrideBytes[i][j];}o<<"]}";}
 o<<"],\"stages\":[";for(int j=0;j<s.stageCount;++j){if(j)o<<",";auto& st=s.stages[j];o<<"{\"kind\":"<<int(st.kind)<<",\"reduce_chunks\":"<<st.reduceChunks<<",\"ranks\":"<<(st.comm?st.comm->nRanks:0)<<",\"local_ranks\":"<<(st.comm?st.comm->localRanks:0)<<",\"nodes\":"<<(st.comm?st.comm->nNodes:0)<<",\"codec\":"<<(st.compressor?1:0)<<"}";}
 o<<"]}";plans.push_back(o.str());
}
void jointFramesRecord(const cocclCompressorFrameMetadata* m,size_t n,size_t rawSlice,int kind,int ranks){
 if(!enabled)return;
 uint64_t encoded=0,raw=0,encodedFrames=0,rawFrames=0;for(size_t i=0;i<n;++i){if(m[i].encoding==cocclCompressorFrameRaw){raw+=m[i].payloadBytes;++rawFrames;}else{encoded+=m[i].payloadBytes;++encodedFrames;}}
 std::ostringstream o;o<<"{\"stage_kind\":"<<kind<<",\"comm_ranks\":"<<ranks<<",\"frames\":"<<n<<",\"original_bytes\":"<<rawSlice*n<<",\"payload_bytes\":"<<encoded+raw<<",\"encoded_payload_bytes\":"<<encoded<<",\"raw_payload_bytes\":"<<raw<<",\"encoded_frames\":"<<encodedFrames<<",\"raw_frames\":"<<rawFrames<<"}";frames.push_back(o.str());
}
