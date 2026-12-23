# autumn-engine: built for the RTX 3060 (sm_86) only.
NVCC ?= /usr/local/cuda-13.5/bin/nvcc
FLAGS = -O3 -std=c++17 -arch=sm_86 -lineinfo -Xcompiler -O3,-march=native,-mavx2,-mfma,-mf16c,-Wall

autumn-engine: src/main.cu src/kernels.cuh src/layer.cuh src/engine.cuh src/tc.cuh src/lp.cuh src/gguf.cpp src/gguf.h src/tokenizer.cpp src/tokenizer.h src/unicode_tables.h
	$(NVCC) $(FLAGS) -o $@ src/main.cu src/gguf.cpp src/tokenizer.cpp

clean:
	rm -f autumn-engine
