/* Observed allocation accounting. This is not a complete CUDA driver tracer.
 * CUDA pools, imported IPC backing, function-pointer dispatch and deep binding
 * can bypass ELF interposition. Never label this sum an exact device peak.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef void* stream_t;
typedef int (*event_create_t)(void**,unsigned);
typedef int (*event_record_t)(void*,stream_t);
typedef int (*event_query_t)(void*);
typedef int (*event_destroy_t)(void*);
struct item {uint64_t key;size_t bytes;int kind,pending;void* event;struct item* next;};
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static struct item* items;
static uint64_t live[2],peak[2],combined_peak,untracked_frees,failed_hooks;
static _Thread_local int inside;
static void* resolve(const char* name){return dlsym(RTLD_NEXT,name);}
static void reap(void){
  event_query_t query=(event_query_t)resolve("cudaEventQuery");
  event_destroy_t destroy=(event_destroy_t)resolve("cudaEventDestroy");
  struct item** p=&items;
  while(*p){struct item* v=*p;
    if(v->event && query && destroy && query(v->event)==0){
      destroy(v->event);live[v->kind]-=v->bytes;*p=v->next;free(v);
    } else p=&v->next;
  }
}
static void add(uint64_t key,size_t bytes,int kind){
  pthread_mutex_lock(&lock);reap();
  struct item* p=calloc(1,sizeof(*p));
  if(!p){++failed_hooks;pthread_mutex_unlock(&lock);return;}
  p->key=key;p->bytes=bytes;p->kind=kind;p->next=items;items=p;
  live[kind]+=bytes;if(live[kind]>peak[kind])peak[kind]=live[kind];
  if(live[0]+live[1]>combined_peak)combined_peak=live[0]+live[1];
  pthread_mutex_unlock(&lock);
}
static void drop(uint64_t key,int kind,stream_t stream,int async){
  if(!key)return;
  pthread_mutex_lock(&lock);reap();struct item** p=&items;
  while(*p && ((*p)->key!=key || (*p)->kind!=kind || (*p)->pending))p=&(*p)->next;
  if(!*p){++untracked_frees;pthread_mutex_unlock(&lock);return;}
  struct item* v=*p;
  if(async){
    v->pending=1;
    event_create_t create=(event_create_t)resolve("cudaEventCreateWithFlags");
    event_record_t record=(event_record_t)resolve("cudaEventRecord");
    if(create && record && create(&v->event,2)==0 && record(v->event,stream)==0){pthread_mutex_unlock(&lock);return;}
    event_destroy_t destroy=(event_destroy_t)resolve("cudaEventDestroy");
    if(v->event && destroy)destroy(v->event);
    v->event=NULL;
    ++failed_hooks; /* Retain charge conservatively if completion cannot be seen. */
    pthread_mutex_unlock(&lock);return;
  }
  live[kind]-=v->bytes;*p=v->next;free(v);pthread_mutex_unlock(&lock);
}
int cudaMalloc(void** p,size_t n){
  int (*real)(void**,size_t)=resolve("cudaMalloc");if(!real)return 999;
  int nested=inside++;int rc=real(p,n);--inside;if(!rc&&!nested)add((uintptr_t)*p,n,0);return rc;
}
int cudaFree(void* p){
  int (*real)(void*)=resolve("cudaFree");if(!real)return 999;
  int nested=inside++;int rc=real(p);--inside;if(!rc&&!nested)drop((uintptr_t)p,0,0,0);return rc;
}
int cudaMallocAsync(void** p,size_t n,stream_t s){
  int (*real)(void**,size_t,stream_t)=resolve("cudaMallocAsync");if(!real)return 999;
  int nested=inside++;int rc=real(p,n,s);--inside;if(!rc&&!nested)add((uintptr_t)*p,n,0);return rc;
}
int cudaFreeAsync(void* p,stream_t s){
  int (*real)(void*,stream_t)=resolve("cudaFreeAsync");if(!real)return 999;
  int nested=inside++;int rc=real(p,s);--inside;if(!rc&&!nested)drop((uintptr_t)p,0,s,1);return rc;
}
int cuMemCreate(uint64_t* h,size_t n,const void* prop,uint64_t flags){
  int (*real)(uint64_t*,size_t,const void*,uint64_t)=resolve("cuMemCreate");if(!real)return 999;
  int rc=real(h,n,prop,flags);if(!rc&&!inside)add(*h,n,1);return rc;
}
int cuMemRelease(uint64_t h){
  int (*real)(uint64_t)=resolve("cuMemRelease");if(!real)return 999;
  int rc=real(h);if(!rc&&!inside)drop(h,1,0,0);return rc;
}
__attribute__((destructor)) static void report(void){
  const char* dir=getenv("MEMHOOK_OUTPUT_DIR");if(!dir)return;
  const char* rank=getenv("RANK");if(!rank)rank="local";
  char path[4096];int n=snprintf(path,sizeof(path),"%s/memhook-rank-%s-pid-%ld.json",dir,rank,(long)getpid());
  if(n<0 || (size_t)n>=sizeof(path))return;
  pthread_mutex_lock(&lock);FILE* f=fopen(path,"w");
  if(f){fprintf(f,"{\"rank\":\"%s\",\"runtime_live_bytes\":%llu,\"runtime_peak_bytes\":%llu,\"vmm_live_bytes\":%llu,\"vmm_peak_bytes\":%llu,\"observed_alloc_peak_bytes\":%llu,\"exact_driver_peak_bytes\":null,\"coverage\":\"ELF-interposed runtime allocations plus direct VMM handles; partial, asynchronous logical allocations are not reserved physical memory\",\"untracked_frees\":%llu,\"failed_hooks\":%llu}\n",rank,(unsigned long long)live[0],(unsigned long long)peak[0],(unsigned long long)live[1],(unsigned long long)peak[1],(unsigned long long)combined_peak,(unsigned long long)untracked_frees,(unsigned long long)failed_hooks);fclose(f);}
  pthread_mutex_unlock(&lock);
}
