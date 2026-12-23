cmake_minimum_required(VERSION 3.16)
project(usb_camera)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)

add_library(usb_camera_core STATIC src/capture.cpp)
set_target_properties(usb_camera_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(usb_camera_core PUBLIC cxx_std_17)
target_compile_options(usb_camera_core PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(usb_camera_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(usb_camera_core PUBLIC ${OpenCV_LIBS})
install(TARGETS usb_camera_core EXPORT export_usb_camera ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(export_usb_camera)
ament_export_dependencies(OpenCV)

ament_python_install_package(${PROJECT_NAME})
pybind11_add_module(_core src/pybind_module.cpp)
target_link_libraries(_core PRIVATE usb_camera_core)
install(TARGETS _core LIBRARY DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}")
install(PROGRAMS scripts/preview scripts/serve DESTINATION lib/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})
ament_package()
