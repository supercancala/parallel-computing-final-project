# Compilers and Flags
CC       := gcc
NVCC     := nvcc
CFLAGS   := -O3 -fopenmp -Wall -Wextra -Iinclude
LDFLAGS  := -lm
NVCCFLAGS := -O3 -arch=native -Iinclude

# Handle Windows (.exe) vs Linux/WSL automatically
ifeq ($(OS),Windows_NT)
    EXT := .exe
    RM  := del /Q /F
else
    EXT :=
    RM  := rm -f
endif

CPU_BIN := bench_cpu$(EXT)
GPU_BIN := bench_gpu$(EXT)

# Source Files
COMMON_SRCS := src/common/main.c src/common/image.c
SEQ_SRCS    := src/seq/gaussian_seq.c src/seq/nearest_seq.c
OMP_SRCS    := src/omp/gaussian_omp.c src/omp/nearest_omp.c
CUDA_SRCS   := src/cuda/main_gpu.cu src/cuda/gaussian_cuda.cu src/cuda/nearest_cuda.cu

.PHONY: all cpu gpu clean

all: $(CPU_BIN) $(GPU_BIN)

cpu: $(CPU_BIN)

gpu: $(GPU_BIN)

$(CPU_BIN): $(COMMON_SRCS) $(SEQ_SRCS) $(OMP_SRCS) include/image.h include/kernels.h
	$(CC) $(CFLAGS) $(COMMON_SRCS) $(SEQ_SRCS) $(OMP_SRCS) -o $(CPU_BIN) $(LDFLAGS)

$(GPU_BIN): $(CUDA_SRCS) src/common/image.c $(SEQ_SRCS) include/image.h include/kernels.h
	$(NVCC) $(NVCCFLAGS) $(CUDA_SRCS) src/common/image.c $(SEQ_SRCS) -o $(GPU_BIN) $(LDFLAGS)

clean:
	$(RM) $(CPU_BIN) $(GPU_BIN)