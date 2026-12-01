#include "linalg/cpu_solver.hpp"
#include "linalg/cuda_solver.hpp"
#include "linalg/lapack_solver.hpp"
#include "linalg/linear_solver.hpp"

#include <stdexcept>

namespace linalg {

BackendRegistry& BackendRegistry::instance() {
    static BackendRegistry registry;
    return registry;
}

BackendRegistry::BackendRegistry() {
    register_backend(
        "cpu",
        []() { return std::make_unique<CpuLinearSolver>(); },
        []() { return std::make_unique<CpuMatrixOperator>(); });

#ifdef LINALG_HAVE_LAPACK
    register_backend(
        "lapack",
        []() { return std::make_unique<LapackLinearSolver>(); },
        []() { return std::make_unique<BlasMatrixOperator>(); });
#endif

#ifdef LINALG_HAVE_CUDA
    register_backend(
        "cuda",
        []() { return std::make_unique<CudaLinearSolver>(); },
        []() { return std::make_unique<CudaMatrixOperator>(); });
#endif
}

void BackendRegistry::register_backend(const std::string& name,
                                       SolverCreator solver_creator,
                                       OperatorCreator operator_creator) {
    if (name.empty() || name == "auto") {
        throw std::invalid_argument("BackendRegistry: invalid backend name '" + name + "'");
    }
    for (auto& entry : entries_) {
        if (entry.name == name) {
            entry.make_solver = std::move(solver_creator);
            entry.make_operator = std::move(operator_creator);
            return;
        }
    }
    entries_.push_back(Entry{name, std::move(solver_creator), std::move(operator_creator)});
}

bool BackendRegistry::has_backend(const std::string& name) const {
    if (name == "auto") {
        return !entries_.empty();
    }
    for (const auto& entry : entries_) {
        if (entry.name == name) {
            return true;
        }
    }
    return false;
}

std::vector<std::string> BackendRegistry::available_backends() const {
    std::vector<std::string> names;
    names.reserve(entries_.size());
    for (const auto& entry : entries_) {
        names.push_back(entry.name);
    }
    return names;
}

std::string BackendRegistry::resolve_auto() const {
    if (has_backend("cuda")) return "cuda";
    if (has_backend("lapack")) return "lapack";
    return "cpu";
}

std::unique_ptr<LinearSolver> BackendRegistry::create_solver(const std::string& name) const {
    const std::string target = (name == "auto") ? resolve_auto() : name;
    for (const auto& entry : entries_) {
        if (entry.name == target) {
            return entry.make_solver();
        }
    }
    throw std::invalid_argument("BackendRegistry: unknown solver backend '" + name + "'");
}

std::unique_ptr<MatrixOperator> BackendRegistry::create_operator(const std::string& name) const {
    const std::string target = (name == "auto") ? resolve_auto() : name;
    for (const auto& entry : entries_) {
        if (entry.name == target) {
            return entry.make_operator();
        }
    }
    throw std::invalid_argument("BackendRegistry: unknown operator backend '" + name + "'");
}

}  // namespace linalg
