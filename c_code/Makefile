CC         ?= gcc
NVCC       ?= nvcc
AR         ?= ar
USE_OPENMP ?= 1
USE_CUDA   ?= 0
USE_NATIVE ?= 1

# Optional CLI override: PRECISION=float or PRECISION=double.
# When omitted, precision is controlled solely by EM_USE_FLOAT in
# packages/linsolve/include/em_ls_precision.h (default: 0 -> double).

LINSOLVE_DIR := packages/linsolve
LINSOLVE_LIB := $(LINSOLVE_DIR)/build/libem_linsolve.a

LS_MAKE_FLAGS := USE_OPENMP=$(USE_OPENMP) USE_CUDA=$(USE_CUDA)
ifdef USE_LAPACK
  LS_MAKE_FLAGS += USE_LAPACK=$(USE_LAPACK)
endif
ifdef PRECISION
  LS_MAKE_FLAGS += PRECISION=$(PRECISION)
endif

CFLAGS   ?= -std=c11 -O3 -Wall -Wextra -Wpedantic
ifeq ($(USE_NATIVE),1)
  override CFLAGS += -march=native
endif
override CFLAGS += -Iinclude -I$(LINSOLVE_DIR)/include
LDFLAGS  ?=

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

CUDA_HOME  ?= /usr/local/cuda
ifeq ($(USE_CUDA),1)
  override CFLAGS += -DEM_ENABLE_CUDA
  override LDFLAGS += -L$(CUDA_HOME)/lib64
  NVCCFLAGS := -O3 -Iinclude -I$(LINSOLVE_DIR)/include $(PREC_FLAGS) -DEM_ENABLE_CUDA
endif

ifeq ($(USE_OPENMP),1)
  override CFLAGS  += -fopenmp
  override LDFLAGS += -fopenmp
else
  override CFLAGS  += -Wno-unknown-pragmas
endif

BUILD_DIR := build
LIB_EM    := $(BUILD_DIR)/libemmod.a
BIN_EM    := $(BUILD_DIR)/em_mod

HEADERS   := $(wildcard include/*.h) $(wildcard $(LINSOLVE_DIR)/include/*.h)

CORE_SRCS := \
	src/quadrature.c \
	src/singularity.c \
	src/laguerre.c \
	src/geom.c \
	src/basis.c \
	src/excitation.c \
	src/mod_solver.c \
	src/io_weights.c

CORE_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(CORE_SRCS))
ifeq ($(USE_CUDA),1)
  CORE_OBJS += $(BUILD_DIR)/march_cuda.o
endif

TEST_BINS := \
	$(BUILD_DIR)/test_math \
	$(BUILD_DIR)/test_basis \
	$(BUILD_DIR)/test_solver \
	$(BUILD_DIR)/test_physics

.PHONY: all linsolve test sanitize clean

all: $(BIN_EM)

linsolve:
	$(MAKE) -C $(LINSOLVE_DIR) $(LS_MAKE_FLAGS) all

$(LINSOLVE_LIB): linsolve

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c $(HEADERS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/march_cuda.o: src/march_cuda.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(LIB_EM): $(CORE_OBJS)
	$(AR) rcs $@ $^

$(BIN_EM): $(BUILD_DIR)/main.o $(LIB_EM) $(LINSOLVE_LIB)
	$(CC) $(CFLAGS) $< $(LIB_EM) $(LINSOLVE_LIB) $(LDFLAGS) \
		$(shell $(MAKE) -s -C $(LINSOLVE_DIR) $(LS_MAKE_FLAGS) print-libs) -o $@

$(BUILD_DIR)/test_%: tests/test_%.c $(LIB_EM) $(LINSOLVE_LIB) $(HEADERS)
	$(CC) $(CFLAGS) $< $(LIB_EM) $(LINSOLVE_LIB) $(LDFLAGS) \
		$(shell $(MAKE) -s -C $(LINSOLVE_DIR) $(LS_MAKE_FLAGS) print-libs) -o $@

test: linsolve $(TEST_BINS)
	$(MAKE) -C $(LINSOLVE_DIR) $(LS_MAKE_FLAGS) test
	./$(BUILD_DIR)/test_math
	./$(BUILD_DIR)/test_basis
	./$(BUILD_DIR)/test_solver
	./$(BUILD_DIR)/test_physics

sanitize:
	$(MAKE) clean
	$(MAKE) CFLAGS="-std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic" \
		LDFLAGS="-fsanitize=address,undefined" \
		USE_OPENMP=0 $(BUILD_DIR)/test_math $(BUILD_DIR)/test_basis $(BUILD_DIR)/test_solver
	./$(BUILD_DIR)/test_math
	./$(BUILD_DIR)/test_basis
	./$(BUILD_DIR)/test_solver

clean:
	rm -rf $(BUILD_DIR)
	$(MAKE) -C $(LINSOLVE_DIR) clean
