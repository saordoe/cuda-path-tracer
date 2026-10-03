#pragma once

#include "sceneStructs.h"
#include <vector>

class Scene
{
private:
    void loadFromJSON(const std::string& jsonName);
public:
    Scene(std::string filename);

    std::vector<Geom> geoms;
    // for tinygltf models
    std::vector<Triangles> triangles;
    std::vector<Material> materials;
    RenderState state;
};
