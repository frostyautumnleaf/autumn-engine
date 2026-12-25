# autumn-engine: tuned for the RTX 3060 (sm_86). ARCH builds for another card (its kernels are not tuned for it),
# OUT puts the binary elsewhere: Autumn Natter builds `make NVCC=... ARCH=sm_XY OUT=<its engines folder>/...`.
NVCC ?= /usr/local/cuda-13.5/bin/nvcc
ARCH ?= sm_86
OUT ?= autumn-engine
FLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler -O3,-march=native,-mavx2,-mfma,-mf16c,-Wall
# libjpeg: the system's libjpeg.so.8 (libjpeg-turbo); its headers from third_party/ when the system has none
JPEG_INC = $(if $(wildcard /usr/include/jpeglib.h),,-Ithird_party/libjpeg)
JPEG_LIB = $(if $(wildcard /usr/lib/x86_64-linux-gnu/libjpeg.so /usr/lib/libjpeg.so),-ljpeg,-l:libjpeg.so.8)

# the units are compiled side by side; their objects stay in build/, a folder for each ARCH
MAKEFLAGS += -j5
OBJ = build/$(ARCH)
UNITS = main.cu q35.cu gguf.cpp tokenizer.cpp
OBJS = $(UNITS:%=$(OBJ)/%.o)

$(OUT): $(OBJS)
	$(NVCC) $(FLAGS) -o $@ $(OBJS) -lpng -lnvjpeg -lcuda $(JPEG_LIB) -lpthread

$(OBJ)/%.o: src/% $(wildcard src/*.cuh src/*.h) Makefile
	@mkdir -p $(OBJ)
	$(NVCC) $(FLAGS) $(JPEG_INC) -c -o $@ $<

clean:
	rm -f $(OUT)
