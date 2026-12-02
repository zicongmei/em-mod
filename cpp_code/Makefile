CXX ?= g++
NVCC ?= nvcc

USE_OPENMP ?= 1
USE_LAPACK ?= 1
USE_CUDA ?= 0
USE_NATIVE ?= 1

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj

BASE_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Wpedantic -Iinclude -Ilinalg/include
ifeq ($(USE_NATIVE),1)
  BASE_CXXFLAGS += -march=native
endif
LDFLAGS :=
LDLIBS := -lm

# Precision override: only inject -DLINALG_USE_FLOAT when PRECISION is explicitly passed on CLI,
# so editing linalg/include/linalg/precision.hpp directly works out-of-the-box.
PREC_FLAGS :=
ifdef PRECISION
  ifeq ($(PRECISION),float)
    PREC_FLAGS := -DLINALG_USE_FLOAT=1
  else ifeq ($(PRECISION),double)
    PREC_FLAGS := -DLINALG_USE_FLOAT=0
  else
    $(error Invalid PRECISION='$(PRECISION)'; expected 'double' or 'float')
  endif
endif
BASE_CXXFLAGS += $(PREC_FLAGS)

ifeq ($(USE_OPENMP),1)
  BASE_CXXFLAGS += -fopenmp
  LDFLAGS += -fopenmp
endif

LINALG_SRCS := linalg/src/cpu_solver.cpp linalg/src/solver_factory.cpp
LINALG_CU_OBJS :=

ifeq ($(USE_LAPACK),1)
  BASE_CXXFLAGS += -DLINALG_HAVE_LAPACK
  LINALG_SRCS += linalg/src/lapack_solver.cpp
  LDLIBS += -l:liblapack.so.3 -l:libblas.so.3
endif

CUDA_HOME ?= /usr/local/cuda
CORE_CU_OBJS :=
ifeq ($(USE_CUDA),1)
  BASE_CXXFLAGS += -DLINALG_HAVE_CUDA
  LDFLAGS += -L$(CUDA_HOME)/lib64
  LINALG_CU_OBJS += $(OBJ_DIR)/linalg/src/cuda_solver.cu.o
  CORE_CU_OBJS += $(OBJ_DIR)/src/march_cuda.cu.o
  LDLIBS += -lcusolver -lcublas -lcudart
endif

override CXXFLAGS := $(BASE_CXXFLAGS) $(CXXFLAGS)

CORE_SRCS := \
	src/quadrature.cpp \
	src/geometry.cpp \
	src/spatial_basis.cpp \
	src/laguerre.cpp \
	src/excitation.cpp \
	src/integrals.cpp \
	src/mod_solver.cpp \
	src/io.cpp

LINALG_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(LINALG_SRCS)) $(LINALG_CU_OBJS)
CORE_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(CORE_SRCS)) $(CORE_CU_OBJS)
MAIN_OBJ := $(OBJ_DIR)/src/main.o

LIB_LINALG := $(BUILD_DIR)/liblinalg.a
LIB_MOD := $(BUILD_DIR)/libmod_em.a
BIN_APP := $(BUILD_DIR)/em_mod_cpp

TEST_BINS := \
	$(BUILD_DIR)/test_linalg \
	$(BUILD_DIR)/test_math \
	$(BUILD_DIR)/test_basis \
	$(BUILD_DIR)/test_solver \
	$(BUILD_DIR)/test_physics

.PHONY: all clean test sanitize

all: $(BIN_APP)

$(OBJ_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/%.cu.o: %.cu
	@mkdir -p $(dir $@)
	$(NVCC) -std=c++17 -O3 -Iinclude -Ilinalg/include -DLINALG_HAVE_CUDA $(PREC_FLAGS) -c $< -o $@

$(LIB_LINALG): $(LINALG_OBJS)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

$(LIB_MOD): $(CORE_OBJS)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

$(BIN_APP): $(MAIN_OBJ) $(LIB_MOD) $(LIB_LINALG)
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/test_linalg: linalg/tests/test_linalg.cpp $(LIB_LINALG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(LIB_LINALG) $(LDLIBS) -o $@

$(BUILD_DIR)/test_math: tests/test_math.cpp $(LIB_MOD) $(LIB_LINALG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(LIB_MOD) $(LIB_LINALG) $(LDLIBS) -o $@

$(BUILD_DIR)/test_basis: tests/test_basis.cpp $(LIB_MOD) $(LIB_LINALG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(LIB_MOD) $(LIB_LINALG) $(LDLIBS) -o $@

$(BUILD_DIR)/test_solver: tests/test_solver.cpp $(LIB_MOD) $(LIB_LINALG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(LIB_MOD) $(LIB_LINALG) $(LDLIBS) -o $@

$(BUILD_DIR)/test_physics: tests/test_physics.cpp $(LIB_MOD) $(LIB_LINALG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $< $(LIB_MOD) $(LIB_LINALG) $(LDLIBS) -o $@

test: $(BIN_APP) $(TEST_BINS)
	./$(BUILD_DIR)/test_linalg
	./$(BUILD_DIR)/test_math
	./$(BUILD_DIR)/test_basis
	./$(BUILD_DIR)/test_solver
	./$(BUILD_DIR)/test_physics

sanitize:
	$(MAKE) clean
	$(MAKE) USE_OPENMP=0 CXXFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" LDFLAGS="-fsanitize=address,undefined" \
		$(BUILD_DIR)/test_linalg $(BUILD_DIR)/test_math $(BUILD_DIR)/test_basis $(BUILD_DIR)/test_solver
	./$(BUILD_DIR)/test_linalg
	./$(BUILD_DIR)/test_math
	./$(BUILD_DIR)/test_basis
	./$(BUILD_DIR)/test_solver

clean:
	rm -rf $(BUILD_DIR)
