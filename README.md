## CUDA Path Tracer

### University of Pennsylvania, CIS 565: GPU Programming and Architecture, Project 3

* Jimin Choi
  * [LinkedIn](https://linkedin.com/in/jiminchoi4) | [Personal Website](https://jiminchoi.com/) | [X](https://x.com/saordoe)
* Tested on: Windows 11 Education, i9-12900F @ 2.40 GHz 64GB, NVIDIA GeForce RTX 3090 24GB (Lab Computer)
* GPU Compute Compatibility: 8.6

## Overview

This project showcases a path tracer written in CUDA and C++. Each bounce depth runs as a series of GPU kernels that individually handle ray generation, intersection, shading, and stream compaction to remove early terminated paths. This keeps thousands of paths in flight at once. The sections below cover the base and extra features implemented, the performance effect of optimizations like material sorting and stream compaction, and sample renders.

Base features:
* BSDF shading for ideal diffuse surfaces using cosine-weighted hemisphere sampling (based on PBRT)
* Material sorting path segments and intersections by material type so they sit next to each other in memory before shading (can be toggled through `CONTIGUOUS` parameter in `pathtrace.cu`)
* Stochastic sampled antialiasing each pixel's ray origin is randomly jittered every iteration, which smooths jagged edges over time.

Extra features: 
* GLTF model loading via the [tinygltf](https://github.com/syoyo/tinygltf) library (v3)
* Tonemapping (not for grading)
* BVH acceleration (unfinished)

![scene](img/scene.png)

## Material Sort, Stream Compaction, Stochastic Anti-Aliasing

The below images demonstrate the performance differences of the program before stream compaction, after stream compaction.

<p float="left">
  <img src="img/before-sc.png" alt="before stream compaction" width="49%" />
  <img src="img/after-sc.png" alt="after stream compaction" width="49%" />
</p>

On GLTF based scenes, before sorting by material type, the program observedly performs at a significantly lower frames per second. However, with an ideal diffuse scenario such as the default cornell box scene, the material sorting makes operations more expensive than it was before. This is because the benefit of material sorting shows when there is divergence, but without variety in material type the benefit is invisible. Below is an comparative analysis of performance between the path tracer before and after material sort, varying on the maximum depth (default setting at 8). 

![chart](\img\chart.png)

The following image demonstrates the visual difference in the scene with anti-alasing implemented using a stochastic anti-aliasing method.

![after anti aliasing](img\after-aa.png)

## GLTF Loading

An additional intersection test, `triangleIntersectionTest` in `intersections.cu`, handles glTF models, which are made up of triangle meshes. The ray is first intersected with the triangle's plane. The hit point is then tested against the triangle using barycentric coordinates. The triangle is split into three sub-triangles around the point, and the point is inside only if all three have non-negative area relative to the face normal. This is the same edge-function test rasterizers use to decide whether a pixel lies inside a triangle. The barycentric weights are also reused to interpolate the vertex normals, which gives smooth shading across the mesh.

Instead of creating a separate pipeline, my GLTF loading approach uses the given JSON format parsing and treats `GLTF` as a type of geometry handled in `scene.cpp`. I referenced example implementations online (though most used tinygltf v2) as well as The Khronos Group's [glTF 2.0 API Reference Guide](https://www.khronos.org/files/gltf20-reference-guide.pdf) pamphlet.

Performance notably halved with scenes that included glTF mesh loading, due to the fact that handling individual triangles with models that easily comprise of several tens of thousands of triangles would result in expensive calculations. An optimization like BVH traversal would have brought up performance, but I was unable to finish the implementation in time.