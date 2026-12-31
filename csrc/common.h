#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#ifdef USE_HIP
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpyToSymbol hipMemcpyToSymbol
#define CUDA_BACKEND_NAME "HIP"
#else
#include <cuda_runtime.h>
#define CUDA_BACKEND_NAME "CUDA"
#endif
#define CK(x)                                                                                                          \
  do {                                                                                                                 \
    cudaError_t e_ = (x);                                                                                              \
    if (e_ != cudaSuccess) {                                                                                           \
      fprintf(stderr, "%s error %s at %s:%d\n", CUDA_BACKEND_NAME, cudaGetErrorString(e_), __FILE__, __LINE__);       \
      abort();                                                                                                         \
    }                                                                                                                  \
  } while (0)
#define API extern "C" __attribute__((visibility("default")))
#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__
