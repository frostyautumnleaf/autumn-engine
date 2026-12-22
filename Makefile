# autumn-engine: built for the RTX 3060 (sm_86) only.
NVCC ?= /usr/local/cuda-13.5/bin/nvcc
FLAGS = -O3 -std=c++17 -arch=sm_86 -lineinfo -Xcompiler -O3,-march=native,-mavx2,-mfma,-mf16c,-Wall

autumn-engine: src/main.cu src/kernels.cuh src/gguf.cpp src/gguf.h
	$(NVCC) $(FLAGS) -o $@ src/main.cu src/gguf.cpp

clean:
	rm -f autumn-engine
