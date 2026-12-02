CC         ?= gcc
NVCC       ?= nvcc
AR         ?= ar

USE_OPENMP ?= 1
USE_CUDA   ?= 0
# Optional CLI override: PRECISION=float or PRECISION=double.
# When omitted, precision is controlled solely by EM_USE_FLOAT in
# include/em_ls_precision.h (default: 0 -> double).

# Auto-detect LAPACK/BLAS unless overridden with USE_LAPACK=0
ifndef USE_LAPACK
  HAS_LAPACK_STD := $(shell echo 'int main(void){return 0;}' | $(CC) -x c - -llapack -lblas -o /dev/null 2>/dev/null && echo 1 || echo 0)
  HAS_LAPACK_SO3 := $(shell echo 'int main(void){return 0;}' | $(CC) -x c - -l:liblapack.so.3 -l:libblas.so.3 -o /dev/null 2>/dev/null && echo 1 || echo 0)
  ifeq ($(HAS_LAPACK_STD),1)
    USE_LAPACK := 1
    LAPACK_LIBS := -llapack -lblas
  else ifeq ($(HAS_LAPACK_SO3),1)
    USE_LAPACK := 1
    LAPACK_LIBS := -l:liblapack.so.3 -l:libblas.so.3
  else
    USE_LAPACK := 0
    LAPACK_LIBS :=
  endif
else ifeq ($(USE_LAPACK),1)
  HAS_LAPACK_STD := $(shell echo 'int main(void){return 0;}' | $(CC) -x c - -llapack -lblas -o /dev/null 2>/dev/null && echo 1 || echo 0)
  ifeq ($(HAS_LAPACK_STD),1)
    LAPACK_LIBS := -llapack -lblas
  else
    LAPACK_LIBS := -l:liblapack.so.3 -l:libblas.so.3
  endif
else
  LAPACK_LIBS :=
endif

CFLAGS  ?= -std=c11 -O3 -Wall -Wextra -Wpedantic
override CFLAGS += -Iinclude
LDFLAGS ?=
LDLIBS  := -lm

PREC_FLAGS :=
ifdef PRECISION
  ifeq ($(PRECISION),float)
    PREC_FLAGS := -DEM_USE_FLOAT=1
  else ifeq ($(PRECISION),double)
    PREC_FLAGS := -DEM_USE_FLOAT=0
  else
    $(error Unsupported PRECISION='$(PRECISION)'; use 'float' or 'double')
  endif
endif
override CFLAGS += $(PREC_FLAGS)

ifeq ($(USE_OPENMP),1)
  override CFLAGS  += -fopenmp
  override LDFLAGS += -fopenmp
else
  override CFLAGS  += -Wno-unknown-pragmas
endif

BUILD_DIR := build
LIB       := $(BUILD_DIR)/libem_linsolve.a
OBJS      := $(BUILD_DIR)/linsolve.o $(BUILD_DIR)/backend_cpu.o

ifeq ($(USE_LAPACK),1)
  override CFLAGS += -DEM_LS_ENABLE_LAPACK
  OBJS   += $(BUILD_DIR)/backend_lapack.o
  LDLIBS += $(LAPACK_LIBS)
endif

ifeq ($(USE_CUDA),1)
  CUDA_HOME ?= /usr/local/cuda
  override CFLAGS  += -DEM_LS_ENABLE_CUDA
  override LDFLAGS += -L$(CUDA_HOME)/lib64
  NVCCFLAGS := -O3 -Iinclude $(PREC_FLAGS) -DEM_LS_ENABLE_CUDA
  OBJS      += $(BUILD_DIR)/backend_cuda.o
  LDLIBS    += -lcusolver -lcublas -lcudart -lstdc++
endif

.PHONY: all test clean print-libs

all: $(LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c include/em_linsolve.h include/em_ls_precision.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/backend_cuda.o: src/backend_cuda.cu include/em_linsolve.h include/em_ls_precision.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

$(BUILD_DIR)/test_linsolve: tests/test_linsolve.c $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

test: $(BUILD_DIR)/test_linsolve
	./$(BUILD_DIR)/test_linsolve

print-libs:
	@echo "$(LDFLAGS) $(LDLIBS)"

clean:
	rm -rf $(BUILD_DIR)
