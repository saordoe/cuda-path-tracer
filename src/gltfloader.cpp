#include "gltfloader.h"

#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <cstdio>

#define TINYGLTF3_IMPLEMENTATION
#define TINYGLTF3_ENABLE_FS
#include "tinygltf/tiny_gltf_v3.h"

Loader::Loader() {};

Loader::~Loader() {};

static int findAttribute(const tg3_primitive& prim, const char* name)
{
    for (uint32_t i=0; i < prim.attributes_count; ++i) {
        if (tg3_str_equals_cstr(prim.attributes[i].key, name)) {
            return prim.attributes[i].value;
        }
    }
    return -1;
}

static const uint8_t* accessorData
(
    const tg3_model& m,
    const tg3_accessor& accessor,
    int& stride
)
{
    const tg3_buffer_view& bufferView = m.buffer_views[accessor.buffer_view];
    stride = tg3_accessor_byte_stride(&accessor, &bufferView);
    return m.buffers[bufferView.buffer].data.data + bufferView.byte_offset + accessor.byte_offset;
}

static std::vector<glm::vec3> readVec3(const tg3_model& m, int accessorIndex)
{
    const tg3_accessor& accessor = m.accessors[accessorIndex];
    int stride;
    const uint8_t* base = accessorData(m, accessor, stride);

    std::vector<glm::vec3> out;
    for (uint64_t i = 0; i < accessor.count; ++i) {
        const float* f = (const float*)(base + i * stride);
        out.push_back(glm::vec3(f[0], f[1], f[2]));
    }
    return out;
}

static std::vector<uint32_t> readIndices(const tg3_model& m, int accessorIndex)
{
    const tg3_accessor& accessor = m.accessors[accessorIndex];
    int stride; 
    const uint8_t* base = accessorData(m, accessor, stride);

    std::vector<uint32_t> out;
    for (uint64_t i = 0; i < accessor.count; ++i) {
        const uint8_t* p = base + i * stride;
        uint32_t index = 0;

        switch (accessor.component_type) {
            case TG3_COMPONENT_TYPE_UNSIGNED_BYTE:
            {
                index = *p;
                break;
            }
            case TG3_COMPONENT_TYPE_UNSIGNED_SHORT:
            {
                index = *(const uint16_t*)p;
                break;
            }
            case TG3_COMPONENT_TYPE_UNSIGNED_INT:
            {
                index = *(const uint32_t*)p;
                break;
            }
        }
        out.push_back(index);
    }
    return out;
}

static glm::mat4 localMatrix(const tg3_node& node)
{
    if (node.has_matrix) {
        glm::mat4 mat;
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                mat[col][row] = (float)node.matrix[col * 4 + row];
            }
        }
        return mat;
    }

    glm::vec3 translation;
    translation.x = (float)node.translation[0];
    translation.y = (float)node.translation[1];
    translation.z = (float)node.translation[2];

    glm::vec3 scale;
    scale.x = (float)node.scale[0];
    scale.y = (float)node.scale[1];
    scale.z = (float)node.scale[2];

    glm::quat rotation;
    rotation.x = (float)node.rotation[0];
    rotation.y = (float)node.rotation[1];
    rotation.z = (float)node.rotation[2];
    rotation.w = (float)node.rotation[3];

    glm::mat4 identity = glm::mat4(1.0f);
    glm::mat4 transMat = glm::translate(identity, translation);
    glm::mat4 rotMat = glm::mat4_cast(rotation);
    glm::mat4 scaleMat = glm::scale(identity, scale);

    return transMat * rotMat * scaleMat;
}

static void addMesh
(
    const tg3_model& m,
    const tg3_mesh& mesh,
    const glm::mat4& world,
    int materialId,
    std::vector<Triangle>& triangles
)
{
    glm::mat3 normalMat = glm::mat3(glm::inverseTranspose(world));

    for (uint32_t primIndex = 0; primIndex < mesh.primitives_count; ++primIndex) {
        const tg3_primitive& prim = mesh.primitives[primIndex];
        if (prim.mode != TG3_MODE_TRIANGLES && prim.mode != -1) {
            continue;
        }

        int posAccessor = findAttribute(prim, "POSITION");
        if (posAccessor < 0) continue;
        std::vector<glm::vec3> positions = readVec3(m, posAccessor);

        std::vector<glm::vec3> normals;
        int norAccessor = findAttribute(prim, "NORMAL");
        if (norAccessor >= 0) {
            normals = readVec3(m, norAccessor);
        }

        std::vector<uint32_t> indices;
        if (prim.indices >= 0) {
            indices = readIndices(m, prim.indices);
        } else {
            indices.resize(positions.size());
            for (uint32_t i = 0; i < indices.size(); ++i) {
                indices[i] = i;
            }
        }

        for (size_t i = 0; i + 2 < indices.size(); i += 3) {
            Triangle tri;
            // three verts per triangle
            for (int v = 0; v < 3; ++v) {
                uint32_t index = indices[i + v];
                tri.vertices[v] = glm::vec3(world * glm::vec4(positions[index], 1.0f));
                if (!normals.empty()) {
                    tri.normals[v] = glm::normalize(normalMat * normals[index]);
                }
            }

            if (normals.empty()) {
                glm::vec3 faceNormal = glm::normalize(glm::cross(tri.vertices[1] - tri.vertices[0], tri.vertices[2] - tri.vertices[0]));
                tri.normals[0] = faceNormal;
                tri.normals[1] = faceNormal;
                tri.normals[2] = faceNormal;
            }
            tri.materialId = materialId;
            triangles.push_back(tri);
        }
    }
}

static void visitNode
(
    const tg3_model& m,
    int nodeIndex,
    const glm::mat4& parent,
    int materialId,
    std::vector<Triangle>& triangles
)
{
    const tg3_node& node = m.nodes[nodeIndex];
    glm::mat4 world = parent * localMatrix(node);

    if (node.mesh >= 0) {
        addMesh(m, m.meshes[node.mesh], world, materialId, triangles);
    }

    for (uint32_t i = 0; i < node.children_count; ++i) {
        visitNode(m, node.children[i], world, materialId, triangles);
    }
}

void Loader::load
(
    const std::string& path,
    const glm::mat4& rootTransform,
    int backupMaterial,
    std::vector<Triangle>& triangles,
    std::vector<Material>& materials
)
{
    tg3_parse_options opts;
    tg3_error_stack errors;
    tg3_model model = {};

    tg3_parse_options_init(&opts);
    tg3_error_stack_init(&errors);

    // populates model (from tinygltf github)
    tg3_error_code err = tg3_parse_file(&model, &errors, path.c_str(), (uint32_t)path.size(), &opts);
    if (err != TG3_OK) {
        for (uint32_t i = 0; i < errors.count; i++) {
            fprintf(stderr, "[%d] %s\n", (int)errors.entries[i].severity,
                    errors.entries[i].message ? errors.entries[i].message
                                            : "(null)");
        }
        tg3_model_free(&model);
        tg3_error_stack_free(&errors);
        return;
    }
    // copy triangels into thing
    size_t before = triangles.size();

    if (model.scenes_count > 0) {
        int sceneIndex = model.default_scene >= 0 ? model.default_scene : 0;
        const tg3_scene& scene = model.scenes[sceneIndex];
        for (uint32_t i = 0; i < scene.nodes_count; ++i) {
            visitNode(model, scene.nodes[i], rootTransform, backupMaterial, triangles);
        }
    }

    printf("Loaded %zu triangles from %s\n", triangles.size() - before, path.c_str());

    tg3_model_free(&model);
    tg3_error_stack_free(&errors);
}

