cmake_minimum_required(VERSION 3.12)
project(calib_pads CXX C)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Mac : libomp de Homebrew n'est pas dans un chemin standard
if(APPLE AND NOT OpenMP_ROOT)
  execute_process(COMMAND brew --prefix libomp OUTPUT_VARIABLE OMP_PREFIX
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(OMP_PREFIX)
    set(OpenMP_ROOT ${OMP_PREFIX})
  endif()
endif()

find_package(HDF5 REQUIRED COMPONENTS C)
find_package(OpenMP)

add_executable(calib_pads src/main.cpp src/config.cpp src/lecture.cpp src/modele.cpp src/ajustement.cpp)
target_include_directories(calib_pads PRIVATE inc ${HDF5_INCLUDE_DIRS})
target_link_libraries(calib_pads PRIVATE ${HDF5_LIBRARIES})
if(OpenMP_CXX_FOUND)
  target_link_libraries(calib_pads PRIVATE OpenMP::OpenMP_CXX)
else()
  message(WARNING "OpenMP non trouve : le programme tournera sur un seul coeur")
endif()
