#include "Agglomerative.h"
#include <numeric>
#include <algorithm>
#include <cmath>
#include <iostream>

Agglomerative::Agglomerative(const Eigen::MatrixXd& x, const Eigen::MatrixXi& knn_indices, int num_clusters,
                             double w_dist, double w_normal, double w_curv, double w_compact)
    : X(x), KNN_Indices(knn_indices), target_k(num_clusters), 
      W_dist(w_dist), W_normal(w_normal), W_curv(w_curv), W_compact(w_compact) {
    
    n_samples = static_cast<int>(x.rows());
    parent.resize(n_samples);
    std::iota(parent.begin(), parent.end(), 0);
    stats.resize(n_samples);

    int K = KNN_Indices.cols();
    Eigen::MatrixXd neighborhood(K, 3); // 提出来，复用内存

    
    for (int i = 0; i < n_samples; ++i) {
        // 1. 填充邻域矩阵用于计算
        stats[i].neighbors.reserve(K); 
        for (int j = 0; j < K; ++j) {
            int nb_idx = KNN_Indices(i, j);
            if (nb_idx != i) {
                stats[i].neighbors.insert(nb_idx);
            }
            neighborhood.row(j) = X.row(nb_idx);
        }

        auto [normal, curvature] = compute_normal_curvature(neighborhood);
        Eigen::Vector3d p = X.row(i);

        // 2. 直接赋值基础变量
        stats[i].sum_pos = p;
        stats[i].sum_outer_product = p * p.transpose();
        stats[i].sum_normal = normal;
        stats[i].current_curvature = curvature;
        stats[i].count = 1;
    }
}

double Agglomerative::compute_composite_dist(int r1, int r2) {
    int n1 = stats[r1].count, n2 = stats[r2].count;
    int n_total = n1 + n2;

    // 1. 计算合并后的质心与协方差矩阵 (数值稳定版)
    Eigen::Vector3d mu_total = (stats[r1].sum_pos + stats[r2].sum_pos) / n_total;
    Eigen::Matrix3d combined_outer = stats[r1].sum_outer_product + stats[r2].sum_outer_product;
    Eigen::Matrix3d cov = (combined_outer / n_total) - (mu_total * mu_total.transpose());

    // 2. 特征值分解获取形状特征 [l3, l2, l1] 升序
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov, Eigen::EigenvaluesOnly);
    Eigen::Vector3d ev = es.eigenvalues(); 
    double l1 = std::max(1e-9, ev[2]);
    double l2 = std::max(1e-9, ev[1]);
    double l3 = std::max(1e-9, ev[0]);

    // --- 3D 紧凑度优化：方差法 (变异系数) ---
    // 目标：让 l1, l2, l3 趋于相等（完美球体时方差为 0）
    double l_avg = (l1 + l2 + l3) / 3.0;
    
    // 计算特征值的样本方差
    double sum_sq_diff = std::pow(l1 - l_avg, 2) + 
                         std::pow(l2 - l_avg, 2) + 
                         std::pow(l3 - l_avg, 2);
    double l_std = std::sqrt(sum_sq_diff / 3.0);
    
    // 归一化：变异系数 (Coefficient of Variation)
    // 这样惩罚项是无量纲的，不会因为簇的绝对尺寸增大而导致权重失衡
    double cv_anisotropy = l_std / (l_avg + 1e-9); 

    // 3. 基础物理项计算
    Eigen::Vector3d p1 = stats[r1].sum_pos / n1;
    Eigen::Vector3d p2 = stats[r2].sum_pos / n2;

    double d_sq = (p1 - p2).squaredNorm();

    double scale = std::max(l1 + l2 + l3, 1e-8);
    double d_norm = d_sq / scale;

    Eigen::Vector3d norm1 = stats[r1].sum_normal.normalized();
    Eigen::Vector3d norm2 = stats[r2].sum_normal.normalized();
    double norm_diff = 1.0 - std::abs(std::clamp(norm1.dot(norm2), -1.0, 1.0));
    
    double curv_diff = std::abs(stats[r1].current_curvature - stats[r2].current_curvature);

    // 4. 最终代价函数
    return W_dist * d_norm + 
           W_normal * norm_diff + 
           W_curv * curv_diff + 
           W_compact * cv_anisotropy;
}

void Agglomerative::unite(int root_u, int root_v) {
    if (stats[root_u].count < stats[root_v].count) std::swap(root_u, root_v);
    stats[root_u].sum_pos += stats[root_v].sum_pos;
    stats[root_u].sum_outer_product += stats[root_v].sum_outer_product;
    stats[root_u].sum_normal += stats[root_v].sum_normal;
    stats[root_u].count += stats[root_v].count;
    stats[root_u].current_curvature = update_cluster_curvature(stats[root_u]);

    stats[root_u].neighbors.insert(stats[root_v].neighbors.begin(), stats[root_v].neighbors.end());
    stats[root_u].neighbors.erase(root_u);
    stats[root_u].neighbors.erase(root_v);

    stats[root_v].neighbors.clear();
    parent[root_v] = root_u;
}

void Agglomerative::run() {
    using PQ = std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>>;

    int current_clusters = n_samples;
    int current_level = 0;

    std::vector<bool> active_this_level(n_samples, true);


    while (current_clusters > target_k) {
        PQ pq;
        
        std::vector<int> roots;
        for (int i = 0; i < n_samples; ++i) {
            if (parent[i] == i) roots.push_back(i);
        }

        for (int r : roots) {
            std::unordered_set<int> updated_neighbors;
            for (int nb_idx : stats[r].neighbors) {
                int nb_root = find(nb_idx);

                if (nb_root != r) {
                    if (updated_neighbors.insert(nb_root).second) {
                        if (r < nb_root) {
                            pq.push({r, nb_root, compute_composite_dist(r, nb_root)});
                        }
                    }
                }
            }
            stats[r].neighbors = std::move(updated_neighbors);
        }


        int min_sz = std::pow(2, current_level);
        int next_min_sz = std::pow(2, current_level + 1);
        PQ retry_pq;

        active_this_level.assign(n_samples, true);

        while (!pq.empty() && current_clusters > target_k) {
            Edge edge = pq.top();
            pq.pop();
            int r_u = find(edge.u), r_v = find(edge.v);
            if (r_u == r_v) continue;

            if (stats[r_u].count >= min_sz && stats[r_u].count < next_min_sz &&
                stats[r_v].count >= min_sz && stats[r_v].count < next_min_sz &&
                active_this_level[r_u] && active_this_level[r_v]) {
                
                unite(r_u, r_v);
                current_clusters--;
                active_this_level[r_u] = false; 
                active_this_level[r_v] = false;
            } else {
                retry_pq.push(edge);
            }
        }

        while (!retry_pq.empty() && current_clusters > target_k) {
            Edge edge = retry_pq.top();
            retry_pq.pop();
            int r_u = find(edge.u), r_v = find(edge.v);
            if (r_u == r_v) continue;

            if (stats[r_u].count < next_min_sz || stats[r_v].count < next_min_sz) {
                if (active_this_level[r_u] || active_this_level[r_v]) {
                    unite(r_u, r_v);
                    current_clusters--;
                    active_this_level[r_u] = false;
                    active_this_level[r_v] = false;
                }
            }
        }
        current_level++;
        if (current_level > 50) break; 
    }

    labels.assign(n_samples, -1);
    std::vector<int> root_map(n_samples, -1);
    int next_label = 0;
    for (int i = 0; i < n_samples; ++i) {
        int r = find(i);
        if (root_map[r] == -1) root_map[r] = next_label++;
        labels[i] = root_map[r];
    }
}

int Agglomerative::find(int i) {
    while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
    return i;
}

std::pair<Eigen::Vector3d, double> Agglomerative::compute_normal_curvature(const Eigen::MatrixXd& points) {
    Eigen::Vector3d centroid = points.colwise().mean();
    Eigen::MatrixXd diffs = points.rowwise() - centroid.transpose();
    Eigen::Matrix3d covariance = diffs.transpose() * diffs;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
    double l_sum = solver.eigenvalues().sum();
    return {solver.eigenvectors().col(0), solver.eigenvalues()(0) / (l_sum + 1e-9)};
}

double Agglomerative::update_cluster_curvature(const ClusterStats& s) {
    if (s.count < 3) return 0.0;
    Eigen::Vector3d mean = s.sum_pos / s.count;
    Eigen::Matrix3d covariance = (s.sum_outer_product / s.count) - (mean * mean.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance, Eigen::EigenvaluesOnly);
    Eigen::Vector3d ev = solver.eigenvalues();
    return std::max(0.0, ev[0]) / (std::max(1e-9, ev.sum()));
}

const std::vector<int>& Agglomerative::get_labels() const { return labels; }