cmake_minimum_required(VERSION 3.16)
project(f1tenth_mppi_stack LANGUAGES C)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

add_library(${PROJECT_NAME}_detour SHARED native/detour_dp.c native/obstacle_grid.c)
target_compile_features(${PROJECT_NAME}_detour PRIVATE c_std_99)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(${PROJECT_NAME}_detour PRIVATE -O3 -ffp-contract=off -Wall -Wextra)
endif()
target_link_libraries(${PROJECT_NAME}_detour PRIVATE m)

install(TARGETS ${PROJECT_NAME}_detour LIBRARY DESTINATION lib)
install(PROGRAMS node/f1tenth_mppi_controller node/pose_fusion_node node/latency_node
  node/opponent_node node/scan_box_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config maps waypoints DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE)

ament_package()
