#pragma once
#include "sceneStructs.h"
#include <string>
#include <vector>

class Loader {
  public:
    Loader();
    ~Loader();

    void load(
      const std::string& path,
      const glm::mat4& rootTransform,
      int backupMaterial,
      std::vector<Triangle>& triangles,
      std::vector<Material>& materials
    );
};