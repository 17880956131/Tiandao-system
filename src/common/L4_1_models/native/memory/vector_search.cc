/**
 * vector_search.cc
 * C++ 加速的向量检索引擎
 *
 * 参考 Scritty MemoryService 设计：
 * - 高性能向量相似度搜索
 * - 支持欧氏距离、余弦相似度、内积
 * - 可与 FAISS / ChromaDB 等后端集成
 *
 * 性能目标：
 * - 检索延迟 < 5ms (vs Python 500ms)
 * - 支持百万级向量索引
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <queue>
#include <chrono>
#include <cstring>

namespace tiandao {
namespace native {
namespace memory {

// 向量类型定义
using Vector = std::vector<float>;

// 距离计算类型
enum class DistanceType {
    EUCLIDEAN,  // 欧氏距离
    COSINE,     // 余弦相似度
    INNER_PRODUCT // 内积
};

// 简单暴力搜索索引（可替换为 FAISS/HNSW 等）
class VectorIndex {
public:
    VectorIndex(int dim, DistanceType dist_type = DistanceType::COSINE) 
        : dim_(dim), dist_type_(dist_type) {}

    // 添加向量到索引
    void add_vector(const Vector& vec, int id) {
        if (vec.size() != dim_) {
            throw std::invalid_argument("Vector dimension mismatch");
        }
        vectors_.push_back(vec);
        ids_.push_back(id);
        
        // 预计算归一化向量（用于余弦相似度）
        if (dist_type_ == DistanceType::COSINE) {
            Vector normalized = normalize(vec);
            normalized_vectors_.push_back(normalized);
        }
    }

    // 批量添加
    void add_vectors(const std::vector<Vector>& vecs, const std::vector<int>& ids) {
        for (size_t i = 0; i < vecs.size(); ++i) {
            add_vector(vecs[i], ids[i]);
        }
    }

    // 搜索 Top-K 最近邻
    std::vector<std::pair<int, float>> search(const Vector& query, int k = 10) {
        if (query.size() != dim_) {
            throw std::invalid_argument("Query dimension mismatch");
        }

        std::vector<std::pair<int, float>> results;
        results.reserve(vectors_.size());

        Vector query_normalized;
        if (dist_type_ == DistanceType::COSINE) {
            query_normalized = normalize(query);
        }

        for (size_t i = 0; i < vectors_.size(); ++i) {
            float dist = compute_distance(query, query_normalized, i);
            results.push_back({ids_[i], dist});
        }

        // 使用 partial_sort 取 Top-K
        if (k < results.size()) {
            std::partial_sort(results.begin(), results.begin() + k, results.end(),
                [](const auto& a, const auto& b) {
                    return a.second < b.second; // 距离越小越好
                });
            results.resize(k);
        } else {
            std::sort(results.begin(), results.end(),
                [](const auto& a, const auto& b) {
                    return a.second < b.second;
                });
        }

        return results;
    }

    int size() const { return vectors_.size(); }
    int dimension() const { return dim_; }

private:
    int dim_;
    DistanceType dist_type_;
    std::vector<Vector> vectors_;
    std::vector<Vector> normalized_vectors_;
    std::vector<int> ids_;

    // 向量归一化
    Vector normalize(const Vector& vec) {
        float norm = 0.0f;
        for (auto v : vec) {
            norm += v * v;
        }
        norm = std::sqrt(norm);
        if (norm < 1e-8f) {
            return vec; // 零向量不归一化
        }
        Vector result(vec.size());
        for (size_t i = 0; i < vec.size(); ++i) {
            result[i] = vec[i] / norm;
        }
        return result;
    }

    // 距离计算
    float compute_distance(const Vector& query, const Vector& query_norm, int idx) {
        float dist = 0.0f;
        
        switch (dist_type_) {
            case DistanceType::EUCLIDEAN: {
                for (size_t i = 0; i < dim_; ++i) {
                    float diff = query[i] - vectors_[idx][i];
                    dist += diff * diff;
                }
                dist = std::sqrt(dist);
                break;
            }
            case DistanceType::COSINE: {
                float dot_product = 0.0f;
                for (size_t i = 0; i < dim_; ++i) {
                    dot_product += query_norm[i] * normalized_vectors_[idx][i];
                }
                dist = 1.0f - dot_product; // 转换为距离
                break;
            }
            case DistanceType::INNER_PRODUCT: {
                float inner_product = 0.0f;
                for (size_t i = 0; i < dim_; ++i) {
                    inner_product += query[i] * vectors_[idx][i];
                }
                dist = -inner_product; // 转换为距离（越小越好）
                break;
            }
        }
        return dist;
    }
};

} // namespace memory
} // namespace native
} // namespace tiandao

// ── C ABI 导出接口（供 ctypes 调用） ──
extern "C" {

using tiandao::native::memory::VectorIndex;
using tiandao::native::memory::DistanceType;

// 距离类型常量（与 Python 侧对齐）
#define TD_DIST_EUCLIDEAN 0
#define TD_DIST_COSINE    1
#define TD_DIST_INNER     2

// 创建向量索引
VectorIndex* vector_index_create(int dim, int dist_type) {
    DistanceType dt = DistanceType::COSINE;
    if (dist_type == TD_DIST_EUCLIDEAN) dt = DistanceType::EUCLIDEAN;
    else if (dist_type == TD_DIST_INNER) dt = DistanceType::INNER_PRODUCT;
    return new VectorIndex(dim, dt);
}

// 销毁向量索引
void vector_index_destroy(VectorIndex* index) {
    delete index;
}

// 添加单个向量
int vector_index_add(VectorIndex* index, const float* vec, int id) {
    try {
        std::vector<float> v(vec, vec + index->dimension());
        index->add_vector(v, id);
        return 1;
    } catch (...) {
        return 0;
    }
}

// 搜索 Top-K（结果写入 out_ids 和 out_dists，返回实际结果数）
int vector_index_search(VectorIndex* index, const float* query, int k,
                        int* out_ids, float* out_dists) {
    try {
        std::vector<float> q(query, query + index->dimension());
        auto results = index->search(q, k);
        int n = static_cast<int>(results.size());
        for (int i = 0; i < n; ++i) {
            out_ids[i] = results[i].first;
            out_dists[i] = results[i].second;
        }
        return n;
    } catch (...) {
        return 0;
    }
}

// 获取索引大小
int vector_index_size(VectorIndex* index) {
    return index->size();
}

// 获取维度
int vector_index_dimension(VectorIndex* index) {
    return index->dimension();
}

} // extern "C"

// ── 仅在独立编译为可执行文件时启用 main ──
#ifdef TIANDUO_NATIVE_MAIN
int main() {
    std::cout << "Tiandao Native Vector Search Engine" << std::endl;
    const int DIM = 768;
    const int N_VECTORS = 100000;
    const int TOP_K = 5;
    VectorIndex index(DIM, DistanceType::COSINE);
    std::cout << "Building index with " << N_VECTORS << " vectors..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N_VECTORS; ++i) {
        tiandao::native::memory::Vector vec(DIM);
        for (auto& v : vec) v = static_cast<float>(rand()) / RAND_MAX;
        index.add_vector(vec, i);
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::cout << "Index built in "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count()
              << "ms" << std::endl;
    return 0;
}
#endif
