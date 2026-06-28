#ifndef AGGLOMERATIVE_H
#define AGGLOMERATIVE_H

#include <vector>
#include <Eigen/Dense>
#include <queue>
#include <unordered_set>

struct Edge {
    int u, v;
    double dist;
    bool operator>(const Edge& other) const { return dist > other.dist; }
};

struct ClusterStats {
    Eigen::Vector3d sum_pos;
    Eigen::Matrix3d sum_outer_product; 
    Eigen::Vector3d sum_normal;        
    double current_curvature;          
    int count;
    std::unordered_set<int> neighbors;                         
};

class Agglomerative {
public:
    Agglomerative(const Eigen::MatrixXd& x, const Eigen::MatrixXi& knn_indices, int num_clusters,
                  double w_dist = 1.0, double w_normal = 10.0, double w_curv = 5.0, double w_compact = 10.0);

    void run();
    const std::vector<int>& get_labels() const;

private:
    int n_samples;
    int target_k;
    double W_dist, W_normal, W_curv, W_compact;
    
    Eigen::MatrixXd X;
    Eigen::MatrixXi KNN_Indices; 
    
    std::vector<int> labels;
    std::vector<int> parent;
    std::vector<ClusterStats> stats;

    int find(int i);
    void unite(int root_u, int root_v);
    double compute_composite_dist(int r1, int r2);
    
    std::pair<Eigen::Vector3d, double> compute_normal_curvature(const Eigen::MatrixXd& points);
    double update_cluster_curvature(const ClusterStats& s);
};

#endif