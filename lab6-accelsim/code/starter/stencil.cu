// 5-point stencil, zero extension, 32x8 tiles, eight successive row tiles/CTA.
// Three matched variants: conventional copies, immediate-wait cp.async, pipelined cp.async.
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#define CK(x) do{cudaError_t e_=(x);if(e_!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e_));return 2;}}while(0)
constexpr int TX=32,TY=8,STEPS=8,PITCH=34,TILE=340;
__device__ __forceinline__ void copy_tile(float* s,const float* a,int n,int ox,int oy,bool async){
 for(int i=threadIdx.x;i<TILE;i+=blockDim.x){int x=ox+i%PITCH-1,y=oy+i/PITCH-1;bool valid=x>=0&&x<n&&y>=0&&y<n;
  const float* src=valid?a+size_t(y)*n+x:a;
  if(async){unsigned addr=__cvta_generic_to_shared(s+i);int bytes=valid?4:0;
   asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"::"r"(addr),"l"(src),"r"(bytes):"memory");
  }else{s[i]=valid?*src:0.f;}
 }
}
__device__ __forceinline__ void commit(){asm volatile("cp.async.commit_group;":::"memory");}
__device__ __forceinline__ void wait(){asm volatile("cp.async.wait_group 0;":::"memory");}
__device__ __forceinline__ void compute_tile(const float* s,float* out,int n,int ox,int oy){
 int x=ox+threadIdx.x%TX,y=oy+threadIdx.x/TX;int i=(threadIdx.x/TX+1)*PITCH+threadIdx.x%TX+1;
 if(x<n&&y<n)out[size_t(y)*n+x]=0.5f*s[i]+0.125f*((s[i-PITCH]+s[i+PITCH])+(s[i-1]+s[i+1]));
}
template<int MODE> __global__ void stencil(const float* a,float* out,int n){
 extern __shared__ float s[];int ox=blockIdx.x*TX,base=blockIdx.y*TY*STEPS;
 if constexpr(MODE==2){
  copy_tile(s,a,n,ox,base,true);commit();wait();__syncthreads();
  for(int step=0;step<STEPS;step++){
   int current=step%2,next=(step+1)%2;
   if(step+1<STEPS){copy_tile(s+next*TILE,a,n,ox,base+(step+1)*TY,true);commit();}
   compute_tile(s+current*TILE,out,n,ox,base+step*TY);
   // Async completion makes next buffer visible; block barrier also protects
   // the old buffer from overwrite while another thread still reads it.
   if(step+1<STEPS)wait();__syncthreads();
  }
 }else{
  for(int step=0;step<STEPS;step++){
   copy_tile(s,a,n,ox,base+step*TY,MODE==1);
   if constexpr(MODE==1){commit();wait();}
   __syncthreads();compute_tile(s,out,n,ox,base+step*TY);__syncthreads();
  }
 }
}
int main(int argc,char**argv){
 int n=argc>1?atoi(argv[1]):2048,mode=argc>2?atoi(argv[2]):0;bool trace=argc>3&&std::string(argv[3])=="trace";
 if(n<64||n>4096||mode<0||mode>2)return 4;
 std::vector<float>input(size_t(n)*n),output(input.size());
 for(int y=0;y<n;y++)for(int x=0;x<n;x++)input[size_t(y)*n+x]=float((x*13+y*37+(x*y)%97)%251-125)/128.f;
 float *a,*b;CK(cudaMalloc(&a,input.size()*4));CK(cudaMalloc(&b,input.size()*4));CK(cudaMemcpy(a,input.data(),input.size()*4,cudaMemcpyHostToDevice));
 dim3 grid((n+TX-1)/TX,(n+TY*STEPS-1)/(TY*STEPS));int shmem=(mode==2?2:1)*TILE*4;
 auto launch=[&](){if(mode==0)stencil<0><<<grid,256,shmem>>>(a,b,n);else if(mode==1)stencil<1><<<grid,256,shmem>>>(a,b,n);else stencil<2><<<grid,256,shmem>>>(a,b,n);};
 float first=0;std::vector<float>times;
 if(trace){launch();CK(cudaGetLastError());CK(cudaDeviceSynchronize());}
 else{cudaEvent_t s,e;CK(cudaEventCreate(&s));CK(cudaEventCreate(&e));CK(cudaEventRecord(s));launch();CK(cudaEventRecord(e));CK(cudaEventSynchronize(e));CK(cudaEventElapsedTime(&first,s,e));for(int k=0;k<20;k++)launch();CK(cudaDeviceSynchronize());for(int t=0;t<7;t++){CK(cudaEventRecord(s));for(int k=0;k<100;k++)launch();CK(cudaEventRecord(e));CK(cudaEventSynchronize(e));float ms;CK(cudaEventElapsedTime(&ms,s,e));times.push_back(ms/100);}std::sort(times.begin(),times.end());}
 CK(cudaMemcpy(output.data(),b,output.size()*4,cudaMemcpyDeviceToHost));double maxerr=0;bool valid=true;
 auto at=[&](int x,int y)->double{return x>=0&&x<n&&y>=0&&y<n?input[size_t(y)*n+x]:0.;};
 for(int y=0;y<n;y++)for(int x=0;x<n;x++){double ref=.5*at(x,y)+.125*((at(x,y-1)+at(x,y+1))+(at(x-1,y)+at(x+1,y)));double err=fabs(output[size_t(y)*n+x]-ref);maxerr=std::max(maxerr,err);if(!std::isfinite(output[size_t(y)*n+x])||err>1e-6)valid=false;}
 printf("{\"N\":%d,\"mode\":%d,\"validated_all_outputs\":%s,\"max_abs_error\":%.9g,\"grid_x\":%u,\"grid_y\":%u,\"threads\":256,\"shared_bytes\":%d,\"steps_per_cta\":8,\"first_ms\":%.8f,\"median_ms\":%.8f}\n",n,mode,valid?"true":"false",maxerr,grid.x,grid.y,shmem,first,trace?0:times[3]);return valid?0:3;
}
