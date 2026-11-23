#include <cuda_runtime.h>
#include <cstdio>
__global__ void add_one(int* x) { int i=threadIdx.x; if(i<64) x[i]+=1; }
static bool check(cudaError_t e,const char* call) {
  if(e!=cudaSuccess) { std::printf("FAIL %s: %s (%d)\n",call,cudaGetErrorString(e),(int)e); return false; }
  return true;
}
int main() {
  int count=0; if(!check(cudaGetDeviceCount(&count),"cudaGetDeviceCount")) return 1;
  std::printf("CUDA_VISIBLE_DEVICE_COUNT=%d\n",count);
  if(count==0) return 2;
  for(int d=0;d<count;++d) {
    if(!check(cudaSetDevice(d),"cudaSetDevice")) return 3;
    cudaDeviceProp prop; if(!check(cudaGetDeviceProperties(&prop,d),"cudaGetDeviceProperties")) return 4;
    std::printf("DEVICE=%d NAME=%s\n",d,prop.name);
    int input[64],output[64]; for(int i=0;i<64;++i) input[i]=i;
    int* memory=nullptr; if(!check(cudaMalloc((void**)&memory,sizeof(input)),"cudaMalloc_256bytes")) return 5;
    if(!check(cudaMemcpy(memory,input,sizeof(input),cudaMemcpyHostToDevice),"copy_to_device")) return 6;
    add_one<<<1,64>>>(memory);
    if(!check(cudaGetLastError(),"kernel_launch")) return 7;
    if(!check(cudaDeviceSynchronize(),"kernel_synchronize")) return 8;
    if(!check(cudaMemcpy(output,memory,sizeof(output),cudaMemcpyDeviceToHost),"copy_to_host")) return 9;
    if(!check(cudaFree(memory),"cudaFree")) return 10;
    for(int i=0;i<64;++i) if(output[i]!=i+1) return 11;
    std::printf("DEVICE=%d COMPUTE_CHECK=PASS\n",d);
  }
  return 0;
}
