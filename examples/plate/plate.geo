// Gmsh CAD geometry script for a 0.6 m x 0.6 m PEC square plate.
// Generate an ASCII Gmsh .msh mesh (v2.2 or v4.1) for em-mod with:
//   gmsh -2 -format msh41 examples/plate/plate.geo -o examples/plate/plate.msh

SetFactory("Built-in");

L = 0.6;
N = 4;    // 4x4 structured grid -> 32 triangles
lc = L / N;

Point(1) = {-L/2, -L/2, 0, lc};
Point(2) = { L/2, -L/2, 0, lc};
Point(3) = { L/2,  L/2, 0, lc};
Point(4) = {-L/2,  L/2, 0, lc};

Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};

Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

Transfinite Curve {1, 2, 3, 4} = N + 1;
Transfinite Surface {1};

Physical Surface("PEC_plate") = {1};

Mesh.Binary = 0;
Mesh.MshFileVersion = 4.1;
