#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "Agglomerative.h"

namespace py = pybind11;

PYBIND11_MODULE(agglom_cpp, m) {
    m.doc() = "Agglomerative clustering plugin with size, shape and topology constraints";

    py::class_<Agglomerative>(m, "Agglomerative")
        // 更新构造函数签名，增加第 8 个参数 (double w_topology)
        .def(py::init<const Eigen::MatrixXd&, const Eigen::MatrixXi&, int, double, double, double, double>(),
             py::arg("x"), 
             py::arg("knn_indices"), 
             py::arg("num_clusters"),
             py::arg("w_dist") = 1.0, 
             py::arg("w_normal") = 10.0, 
             py::arg("w_curv") = 5.0,
             py::arg("w_compact") = 1.0)
        .def("run", &Agglomerative::run)
        .def("get_labels", &Agglomerative::get_labels);
}