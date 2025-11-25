cmake_minimum_required(VERSION 3.15)
project(SimpleNeuralNet CXX)

# 设置 C++ 标准 (C++17 能够更好支持 Eigen 的新特性)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- 针对 Mac M3 (Apple Silicon) 的关键配置 ---

# 1. 告诉 CMake 查找 Homebrew 的安装路径 (/opt/homebrew)
# M系列芯片的 Homebrew 路径不同于 Intel 芯片
list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew")

# 2. 查找 Eigen3 库
# REQUIRED 表示如果找不到会报错停止
find_package(Eigen3 5.0 REQUIRED NO_MODULE)

# --- 编译目标设置 ---

# 添加可执行文件
add_executable(neural_net main.cpp)

# 链接 Eigen 库
# Eigen3::Eigen 是现代 CMake 的写法，它会自动处理头文件包含路径
target_link_libraries(neural_net Eigen3::Eigen)

# --- 性能优化选项 ---

# 检测编译器并开启优化
# -O3: 最高级别优化
# -ffast-math: 允许编译器进行浮点运算激进优化 (神经网络训练通常需要)
# -march=native: 告诉编译器针对当前 CPU (M3) 指令集进行优化 (利用 NEON 指令加速矩阵运算)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "AppleClang" OR CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    target_compile_options(neural_net PRIVATE -O3 -ffast-math -march=native)
endif()

# 打印一条成功配置的消息
message(STATUS "Build system configured for: ${CMAKE_SYSTEM_NAME} (Apple Silicon optimized)")