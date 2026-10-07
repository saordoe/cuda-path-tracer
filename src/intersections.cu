#include "intersections.h"

__host__ __device__ float boxIntersectionTest(
    Geom box,
    Ray r,
    glm::vec3 &intersectionPoint,
    glm::vec3 &normal,
    bool &outside)
{
    Ray q;
    q.origin    =                multiplyMV(box.inverseTransform, glm::vec4(r.origin   , 1.0f));
    q.direction = glm::normalize(multiplyMV(box.inverseTransform, glm::vec4(r.direction, 0.0f)));

    float tmin = -1e38f;
    float tmax = 1e38f;
    glm::vec3 tmin_n;
    glm::vec3 tmax_n;
    for (int xyz = 0; xyz < 3; ++xyz)
    {
        float qdxyz = q.direction[xyz];
        /*if (glm::abs(qdxyz) > 0.00001f)*/
        {
            float t1 = (-0.5f - q.origin[xyz]) / qdxyz;
            float t2 = (+0.5f - q.origin[xyz]) / qdxyz;
            float ta = glm::min(t1, t2);
            float tb = glm::max(t1, t2);
            glm::vec3 n;
            n[xyz] = t2 < t1 ? +1 : -1;
            if (ta > 0 && ta > tmin)
            {
                tmin = ta;
                tmin_n = n;
            }
            if (tb < tmax)
            {
                tmax = tb;
                tmax_n = n;
            }
        }
    }

    if (tmax >= tmin && tmax > 0)
    {
        outside = true;
        if (tmin <= 0)
        {
            tmin = tmax;
            tmin_n = tmax_n;
            outside = false;
        }
        intersectionPoint = multiplyMV(box.transform, glm::vec4(getPointOnRay(q, tmin), 1.0f));
        normal = glm::normalize(multiplyMV(box.invTranspose, glm::vec4(tmin_n, 0.0f)));
        return glm::length(r.origin - intersectionPoint);
    }

    return -1;
}

__host__ __device__ float sphereIntersectionTest(
    Geom sphere,
    Ray r,
    glm::vec3 &intersectionPoint,
    glm::vec3 &normal,
    bool &outside)
{
    float radius = .5;

    glm::vec3 ro = multiplyMV(sphere.inverseTransform, glm::vec4(r.origin, 1.0f));
    glm::vec3 rd = glm::normalize(multiplyMV(sphere.inverseTransform, glm::vec4(r.direction, 0.0f)));

    Ray rt;
    rt.origin = ro;
    rt.direction = rd;

    float vDotDirection = glm::dot(rt.origin, rt.direction);
    float radicand = vDotDirection * vDotDirection - (glm::dot(rt.origin, rt.origin) - powf(radius, 2));
    if (radicand < 0)
    {
        return -1;
    }

    float squareRoot = sqrt(radicand);
    float firstTerm = -vDotDirection;
    float t1 = firstTerm + squareRoot;
    float t2 = firstTerm - squareRoot;

    float t = 0;
    if (t1 < 0 && t2 < 0)
    {
        return -1;
    }
    else if (t1 > 0 && t2 > 0)
    {
        t = min(t1, t2);
        outside = true;
    }
    else
    {
        t = max(t1, t2);
        outside = false;
    }

    glm::vec3 objspaceIntersection = getPointOnRay(rt, t);

    intersectionPoint = multiplyMV(sphere.transform, glm::vec4(objspaceIntersection, 1.f));
    normal = glm::normalize(multiplyMV(sphere.invTranspose, glm::vec4(objspaceIntersection, 0.f)));
    if (!outside)
    {
        normal = -normal;
    }

    return glm::length(r.origin - intersectionPoint);
}

__host__ __device__ float triangleIntersectionTest(
    Triangle tri,
    Ray r, 
    glm::vec3& intersectionPoint,
    glm::vec3 &normal,
    bool &outside)
{
    glm::vec3 v0 = tri.vertices[0];
    glm::vec3 v1 = tri.vertices[1];
    glm::vec3 v2 = tri.vertices[2];

    glm::vec3 faceNormal = glm::cross(v1 - v0, v2 - v0);
    
    float denom = glm::dot(faceNormal, r.direction);
    if (fabsf(denom) < 1e-8f) {
        return -1.0f;
    }
    float t = glm::dot(faceNormal, v0 - r.origin) / denom;
    if (t < 0.0001f) {
        return -1.0f;
    }

    glm::vec3 p = r.origin + t * r.direction;

    float ogArea = glm::dot(faceNormal, faceNormal);
    float w1 = glm::dot(glm::cross(v2 - v1, p - v1), faceNormal);
    float w2 = glm::dot(glm::cross(v0 - v2, p - v2), faceNormal);
    float w3 = glm::dot(glm::cross(v1 - v0, p - v0), faceNormal);

    if (w1 < 0.0f || w2 < 0.0f || w3 < 0.0f) {
        return -1.0f;
    }

    float b0 = w1 / ogArea;
    float b1 = w2 / ogArea;
    float b2 = w3 / ogArea;

    intersectionPoint = p;
    normal = glm::normalize(b0 * tri.normals[0] + b1 * tri.normals[1] + b2 * tri.normals[2]);

    outside = glm::dot(normal, r.direction) < 0.0f;
    if (!outside) {
        normal = -normal;
    }

    return glm::length(intersectionPoint - r.origin);
}