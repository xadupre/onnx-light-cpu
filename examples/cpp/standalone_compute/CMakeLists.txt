cmake_minimum_required(VERSION 3.15)
project(ml_cpu_compute_standalone_example LANGUAGES CXX)

find_package(ml_cpu_compute CONFIG REQUIRED)

add_executable(ml_cpu_compute_example main.cc)
target_link_libraries(ml_cpu_compute_example PRIVATE ml_cpu_compute::ml_cpu_compute)

enable_testing()
add_test(NAME standalone_compute_example COMMAND ml_cpu_compute_example)
