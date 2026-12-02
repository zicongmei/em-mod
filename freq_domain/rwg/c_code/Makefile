CC         ?= gcc
MPICC      ?= mpicc
NVCC       ?= nvcc
AR         ?= ar
USE_OPENMP ?= 1
USE_CUDA   ?= 0
USE_MPI    ?= 0
USE_NATIVE ?= 1

ifeq ($(USE_MPI),1)
  ifneq ($(USE_CUDA),1)
    $(error USE_MPI=1 requires USE_CUDA=1 (MPI + NCCL + cuSOLVERMp))
  endif
  override CC := $(MPICC)
endif

# Auto-detect LAPACK/BLAS for single-node zgetrf_/cgetrf_ unless USE_LAPACK=0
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

CFLAGS   ?= -std=c11 -O3 -Wall -Wextra -Wpedantic
ifeq ($(USE_NATIVE),1)
  override CFLAGS += -march=native
endif
override CFLAGS += -Iinclude
LDFLAGS  ?=
LDLIBS   := -lm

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

ifeq ($(USE_LAPACK),1)
  override CFLAGS += -DEM_FD_ENABLE_LAPACK
  LDLIBS += $(LAPACK_LIBS)
endif

CUDA_HOME       ?= /usr/local/cuda
CUSOLVERMP_HOME ?= /usr
NCCL_HOME       ?= /usr
ifeq ($(USE_CUDA),1)
  override CFLAGS += -DEM_ENABLE_CUDA
  override LDFLAGS += -L$(CUDA_HOME)/lib64
  NVCCFLAGS := -O3 -Iinclude $(PREC_FLAGS) -DEM_ENABLE_CUDA
  LDLIBS += -lcudart -lstdc++
endif

ifeq ($(USE_MPI),1)
  MPI_INC := $(shell $(MPICC) --showme:incdirs 2>/dev/null | sed 's/[^ ]*/-I&/g')
  override CFLAGS += -DEM_ENABLE_MPI
  override LDFLAGS += -L$(CUSOLVERMP_HOME)/lib -L$(CUSOLVERMP_HOME)/lib64 -L$(NCCL_HOME)/lib -L$(NCCL_HOME)/lib64
  NVCCFLAGS += -DEM_ENABLE_MPI $(MPI_INC) -I$(CUSOLVERMP_HOME)/include -I$(NCCL_HOME)/include
  LDLIBS := -lcusolverMp -lnccl $(LDLIBS)
endif

ifeq ($(USE_OPENMP),1)
  override CFLAGS  += -fopenmp
  override LDFLAGS += -fopenmp
else
  override CFLAGS  += -Wno-unknown-pragmas
endif

BUILD_DIR := build
LIB_FD    := $(BUILD_DIR)/libemfd.a
BIN_FD    := $(BUILD_DIR)/em_fd

HEADERS   := $(wildcard include/*.h)

CORE_SRCS := \
	src/quadrature.c \
	src/singularity.c \
	src/geom.c \
	src/basis.c \
	src/fd_solver.c \
	src/fd_io.c

CORE_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(CORE_SRCS))
ifeq ($(USE_CUDA),1)
  CORE_OBJS += $(BUILD_DIR)/fd_assemble_cuda.o
endif
ifeq ($(USE_MPI),1)
  CORE_OBJS += $(BUILD_DIR)/fd_dist_solver_cusolvermp.o
endif

.PHONY: all test clean

all: $(BIN_FD)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c $(HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/fd_assemble_cuda.o: src/fd_assemble_cuda.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/fd_dist_solver_cusolvermp.o: src/fd_dist_solver_cusolvermp.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(LIB_FD): $(CORE_OBJS)
	$(AR) rcs $@ $^

$(BIN_FD): $(BUILD_DIR)/main.o $(LIB_FD)
	$(CC) $(CFLAGS) $< $(LIB_FD) $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/test_%: tests/test_%.c $(LIB_FD) $(HEADERS)
	$(CC) $(CFLAGS) $< $(LIB_FD) $(LDFLAGS) $(LDLIBS) -o $@

test: $(BUILD_DIR)/test_fd_solver
	./$(BUILD_DIR)/test_fd_solver

clean:
	rm -rf $(BUILD_DIR)
