// Gmsh CAD geometry script for a 0.5 m thin-wire monopole (radius 2 mm)
// conformally attached to the center of a 1.0 m x 1.0 m PEC ground plate.
// Generate an ASCII Gmsh .msh mesh (v2.2 or v4.1) for em-mod with:
//   gmsh -2 -format msh41 examples/monopole_plate/monopole_plate.geo -o examples/monopole_plate/monopole_plate.msh

SetFactory("Built-in");

L = 1.0;        // Plate width [m]
H = 0.5;        // Monopole height [m]
N_half = 2;     // 2x2 cells per quadrant => 4x4 grid (32 triangles)
N_wire = 8;     // Wire segments along monopole
lc = L / (2 * N_half);

// 3x3 control points for 4 quadrants meeting conformally at (0, 0, 0)
Point(1) = {-L/2, -L/2, 0, lc};
Point(2) = {   0, -L/2, 0, lc};
Point(3) = { L/2, -L/2, 0, lc};
Point(4) = {-L/2,    0, 0, lc};
Point(5) = {   0,    0, 0, lc};  // Wire-to-surface attachment vertex
Point(6) = { L/2,    0, 0, lc};
Point(7) = {-L/2,  L/2, 0, lc};
Point(8) = {   0,  L/2, 0, lc};
Point(9) = { L/2,  L/2, 0, lc};

// Top tip of the monopole wire
Point(10) = {0, 0, H, H / N_wire};

// Plate quadrant edges
Line(1)  = {1, 2};  Line(2)  = {2, 3};
Line(3)  = {4, 5};  Line(4)  = {5, 6};
Line(5)  = {7, 8};  Line(6)  = {8, 9};
Line(7)  = {1, 4};  Line(8)  = {2, 5};  Line(9)  = {3, 6};
Line(10) = {4, 7};  Line(11) = {5, 8};  Line(12) = {6, 9};

// Monopole wire sharing vertex Point(5) with the 4 ground-plane quadrants
Line(13) = {5, 10};

Curve Loop(1) = {1,  8, -3, -7};  Plane Surface(1) = {1};
Curve Loop(2) = {2,  9, -4, -8};  Plane Surface(2) = {2};
Curve Loop(3) = {3, 11, -5, -10}; Plane Surface(3) = {3};
Curve Loop(4) = {4, 12, -6, -11}; Plane Surface(4) = {4};

Transfinite Curve {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12} = N_half + 1;
Transfinite Surface {1, 2, 3, 4};
Transfinite Curve {13} = N_wire + 1;

// Physical group names convey wire radius (r=0.002 m) directly to em-mod
Physical Curve("wire_r=0.002") = {13};
Physical Surface("PEC_plate") = {1, 2, 3, 4};

Mesh.Binary = 0;
Mesh.MshFileVersion = 4.1;
