"""Object-oriented PEC TD-EFIE Improved Marching-on-in-Degree solver package."""

from __future__ import annotations

from td_efie_mod.basis import (
    BasisKind,
    BasisSpace,
    RwgEdgeBasis,
    SpatialBasis,
    WireSurfaceJunctionBasis,
    WireTriangularBasis,
)
from td_efie_mod.excitation import (
    ExcitationSource,
    GaussianDerivativePulse,
    GaussianPulse,
    LightMeterGaussianPulse,
    ModulatedGaussianPulse,
    PlaneWaveSource,
    TabulatedSplinePulse,
    TemporalPulse,
    TriangularPulse,
    WireDeltaGapSource,
)
from td_efie_mod.geometry import ConductorMesh, Triangle, Vec3, WireSegment
from td_efie_mod.io import JobConfig, WeightsExporter
from td_efie_mod.kernels import (
    GalerkinAssembler,
    JunctionRayPotential,
    QuadratureOptions,
    ThinWirePotential,
    WiltonTrianglePotential,
)
from td_efie_mod.laguerre import ThreeTermLaguerreBasis
from td_efie_mod.solver import BasisWeights, ModOptions, TdEfieModSolver

__all__ = [
    "Vec3",
    "Triangle",
    "WireSegment",
    "ConductorMesh",
    "BasisKind",
    "SpatialBasis",
    "RwgEdgeBasis",
    "WireTriangularBasis",
    "WireSurfaceJunctionBasis",
    "BasisSpace",
    "ThreeTermLaguerreBasis",
    "TemporalPulse",
    "GaussianPulse",
    "LightMeterGaussianPulse",
    "GaussianDerivativePulse",
    "ModulatedGaussianPulse",
    "TriangularPulse",
    "TabulatedSplinePulse",
    "ExcitationSource",
    "PlaneWaveSource",
    "WireDeltaGapSource",
    "QuadratureOptions",
    "WiltonTrianglePotential",
    "ThinWirePotential",
    "JunctionRayPotential",
    "GalerkinAssembler",
    "ModOptions",
    "BasisWeights",
    "TdEfieModSolver",
    "JobConfig",
    "WeightsExporter",
]
