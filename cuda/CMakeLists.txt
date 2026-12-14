cmake_minimum_required(VERSION 3.18)
project(cuda_examples LANGUAGES C CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit 12 REQUIRED)

add_executable(cuda_graph graphs/graph.c graphs/kernels.cu)
target_compile_features(cuda_graph PRIVATE c_std_11 cuda_std_11)
set_target_properties(cuda_graph PROPERTIES CUDA_RUNTIME_LIBRARY None)
target_link_libraries(cuda_graph PRIVATE CUDA::cudart)
