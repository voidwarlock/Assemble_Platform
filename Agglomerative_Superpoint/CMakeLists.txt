cmake_minimum_required(VERSION 3.12)
project(agglom_cpp)

# 自动查找 pybind11
find_package(pybind11 REQUIRED)
find_package(Eigen3 REQUIRED)

pybind11_add_module(agglom_cpp py_wrapper.cpp Agglomerative.cpp)

# 确保包含 Eigen 头文件
target_include_directories(agglom_cpp PRIVATE ${EIGEN3_INCLUDE_DIRS})