// 1m x 1m PEC square plate meshed as 4x4 = 16 exact rectangles (bilinear quads)
// Generate with: gmsh -2 -format msh41 plate_quad.geo -o plate_quad.msh
Point(1) = {-0.5, -0.5, 0.0};
Point(2) = { 0.5, -0.5, 0.0};
Point(3) = { 0.5,  0.5, 0.0};
Point(4) = {-0.5,  0.5, 0.0};

Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};

Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

Transfinite Curve {1, 2, 3, 4} = 5; // 4 quads per side -> 16 quads total
Transfinite Surface {1};
Recombine Surface {1};

Physical Surface("PEC_Plate_Quad") = {1};
Mesh.Binary = 0;
