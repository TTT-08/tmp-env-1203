#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>
extern "C" size_t zip_static_bytes(size_t);
extern "C" int zip_encode(const void*,void*,void*,void*,const void*,size_t,int,void*);
extern "C" int zip_decode(const void*,const void*,void*,const void*,size_t,int,size_t,void*);
#define CU(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA %s\n",cudaGetErrorString(e));MPI_Abort(MPI_COMM_WORLD,2);}}while(0)
#define NC(x) do{auto e=(x);if(e!=ncclSuccess){fprintf(stderr,"NCCL %s\n",ncclGetErrorString(e));MPI_Abort(MPI_COMM_WORLD,3);}}while(0)
static uint16_t expected(int rank,size_t i){return uint16_t(0x3e00+rank*1024+(i%768));}
int main(int argc,char**argv){
 MPI_Init(&argc,&argv);int rank,nranks;MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&nranks);
 size_t n=argc>1?strtoull(argv[1],0,10):65536;int local=0;const char*lr=getenv("OMPI_COMM_WORLD_LOCAL_RANK");if(lr)local=atoi(lr);CU(cudaSetDevice(local));
 ncclUniqueId id;if(rank==0)NC(ncclGetUniqueId(&id));MPI_Bcast(&id,sizeof(id),MPI_BYTE,0,MPI_COMM_WORLD);ncclComm_t comm;NC(ncclCommInitRank(&comm,nranks,id,rank));
 cudaStream_t stream;CU(cudaStreamCreate(&stream));size_t padded=(n+1023)/1024*1024,statBytes=zip_static_bytes(n);
 uint16_t *in,*out;uint8_t *stat,*dyn,*rstat,*rdyn;uint32_t*count;int*base;
 CU(cudaMalloc(&in,n*2));CU(cudaMalloc(&out,n*nranks*2));CU(cudaMalloc(&stat,statBytes));CU(cudaMalloc(&dyn,padded));CU(cudaMalloc(&rstat,statBytes*nranks));CU(cudaMalloc(&rdyn,padded*nranks));CU(cudaMalloc(&count,4));CU(cudaMalloc(&base,4));
 std::vector<uint16_t> host(n);for(size_t i=0;i<n;i++)host[i]=expected(rank,i);CU(cudaMemcpy(in,host.data(),n*2,cudaMemcpyHostToDevice));int hbase=122;CU(cudaMemcpy(base,&hbase,4,cudaMemcpyHostToDevice));
 CU((cudaError_t)zip_encode(in,stat,dyn,count,base,n,1,stream));uint32_t hcount;CU(cudaMemcpyAsync(&hcount,count,4,cudaMemcpyDeviceToHost,stream));CU(cudaStreamSynchronize(stream));
 std::vector<uint32_t> counts(nranks);std::vector<int>bases(nranks);MPI_Allgather(&hcount,1,MPI_UNSIGNED,counts.data(),1,MPI_UNSIGNED,MPI_COMM_WORLD);MPI_Allgather(&hbase,1,MPI_INT,bases.data(),1,MPI_INT,MPI_COMM_WORLD);
 NC(ncclGroupStart());for(int p=0;p<nranks;p++){NC(ncclSend(stat,statBytes,ncclUint8,p,comm,stream));NC(ncclRecv(rstat+(size_t)p*statBytes,statBytes,ncclUint8,p,comm,stream));NC(ncclSend(dyn,hcount,ncclUint8,p,comm,stream));NC(ncclRecv(rdyn+(size_t)p*padded,counts[p],ncclUint8,p,comm,stream));}NC(ncclGroupEnd());
 int*bdev;CU(cudaMalloc(&bdev,nranks*4));CU(cudaMemcpyAsync(bdev,bases.data(),nranks*4,cudaMemcpyHostToDevice,stream));CU((cudaError_t)zip_decode(rstat,rdyn,out,bdev,n,nranks,padded,stream));CU(cudaStreamSynchronize(stream));
 std::vector<uint16_t> got(n*nranks);CU(cudaMemcpy(got.data(),out,got.size()*2,cudaMemcpyDeviceToHost));size_t bad=0;for(int p=0;p<nranks;p++)for(size_t i=0;i<n;i++)if(got[(size_t)p*n+i]!=expected(p,i)){bad++;break;}
 unsigned long long payload=statBytes+hcount,maxPayload;MPI_Allreduce(&payload,&maxPayload,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,MPI_COMM_WORLD);int totalBad;int ibad=bad?1:0;MPI_Allreduce(&ibad,&totalBad,1,MPI_INT,MPI_SUM,MPI_COMM_WORLD);
 if(rank==0)printf("{\"test\":\"zipccl_cross_node_allgather\",\"ranks\":%d,\"elements_per_rank\":%zu,\"max_payload_bytes\":%llu,\"raw_bytes\":%zu,\"bitwise_pass\":%s,\"formal_performance\":false}\n",nranks,n,maxPayload,n*2,totalBad?"false":"true");
 ncclCommDestroy(comm);cudaStreamDestroy(stream);MPI_Finalize();return totalBad?1:0;
}
