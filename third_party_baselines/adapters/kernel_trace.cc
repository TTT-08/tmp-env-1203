#include <cupti.h>
#include <cstdio>
#include <cstring>
#include <unistd.h>

static CUpti_SubscriberHandle subscriber;
static bool active = false;
static void CUPTIAPI callback(void*, CUpti_CallbackDomain domain,
                             CUpti_CallbackId, const void* data) {
  if (domain != CUPTI_CB_DOMAIN_RUNTIME_API || !data) return;
  const auto* cb = static_cast<const CUpti_CallbackData*>(data);
  // symbolName is only defined for kernel-launch callbacks. Reading it for
  // e.g. cudaSetDevice can dereference an undefined pointer under CUPTI 12.
  if (cb->callbackSite != CUPTI_API_ENTER || !cb->functionName ||
      std::strncmp(cb->functionName, "cudaLaunch", 10) != 0) return;
  if (std::strstr(cb->functionName, "HostFunc")) return;
  if (cb->symbolName) {
    std::fprintf(stderr, "GPU_KERNEL_TRACE pid=%d function=%s symbol=%s\n",
                 getpid(), cb->functionName, cb->symbolName);
  }
}
__attribute__((constructor)) static void init() {
  auto result = cuptiSubscribe(&subscriber, callback, nullptr);
  if (result == CUPTI_SUCCESS) {
    result = cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
    active = result == CUPTI_SUCCESS;
  }
  std::fprintf(stderr, "GPU_KERNEL_TRACE_INIT pid=%d result=%d enabled=%d\n",
               getpid(), int(result), active);
}
__attribute__((destructor)) static void done() {
  if (active) cuptiUnsubscribe(subscriber);
}
