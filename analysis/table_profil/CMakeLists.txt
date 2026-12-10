cmake_minimum_required(VERSION 3.16)

# table_profil : exploitation des profils dE/dx reconstruits par reco_profil.
# La lecture HDF5 (H5Reader) et le lecteur de configuration (ConfigFile) sont pris dans drift,
# sans copie. Dossier de drift : option DRIFT_DIR (defaut : ../drift, c'est-a-dire analysis/drift).

# --- macOS : meme bloc que drift et reco_profil (avant project()) ---
if(APPLE)
    set(CMAKE_CXX_COMPILER /usr/bin/clang++ CACHE STRING "" FORCE)
    set(CMAKE_C_COMPILER   /usr/bin/clang   CACHE STRING "" FORCE)
    execute_process(COMMAND xcrun --show-sdk-path
                    OUTPUT_VARIABLE CMAKE_OSX_SYSROOT
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(CMAKE_OSX_SYSROOT ${CMAKE_OSX_SYSROOT} CACHE STRING "" FORCE)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "26.0")
endif()

project(table_profil CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Type de build" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)          # impose par h5reader.hpp de drift
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- HDF5 ---
find_package(HDF5 REQUIRED COMPONENTS C)

# --- Sources de drift ---
set(DRIFT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../drift" CACHE PATH "Dossier du simulateur drift (contient src/ et inc/)")
if(NOT EXISTS "${DRIFT_DIR}/src/h5reader.cpp" OR NOT EXISTS "${DRIFT_DIR}/inc/config_file.hpp")
    message(FATAL_ERROR "DRIFT_DIR invalide : ${DRIFT_DIR} (src/h5reader.cpp ou inc/config_file.hpp introuvable). "
                        "Relancer avec -DDRIFT_DIR=/chemin/vers/analysis/drift")
endif()
file(READ "${DRIFT_DIR}/inc/h5reader.hpp" H5READER_HPP)
if(NOT H5READER_HPP MATCHES "read_array")
    message(FATAL_ERROR "${DRIFT_DIR}/inc/h5reader.hpp ne contient pas H5Reader::read_array : version de drift trop ancienne.")
endif()

include_directories(inc ${DRIFT_DIR}/inc ${HDF5_INCLUDE_DIRS})

# --- Bibliotheque : une ligne par fichier .cpp ---
add_library(table_lib STATIC
    ${DRIFT_DIR}/src/h5reader.cpp
    src/reco_file.cpp
    src/stats.cpp
    src/energy_check.cpp
    src/build_table.cpp
    src/profiles.cpp
    src/noise_check.cpp
    src/table_local.cpp
    src/complete_tables.cpp
    src/commun.cpp
)
target_link_libraries(table_lib ${HDF5_LIBRARIES})
target_compile_options(table_lib PRIVATE -Wall -Wextra)

# --- Executable ---
add_executable(table_profil src/main.cpp)
target_link_libraries(table_profil table_lib)
target_compile_options(table_profil PRIVATE -Wall -Wextra)

# --- etude_residu : etude TEMPORAIRE des residus (a supprimer avec les fichiers etude_*) ---
add_executable(etude_residu src/etude_main.cpp src/etude_select.cpp src/etude_residus.cpp src/etude_gardefou.cpp src/etude_etape1.cpp src/etude_etape2.cpp src/etude_etape3.cpp src/etude_decalage.cpp src/etude_recomb.cpp src/etude_fin.cpp)
target_link_libraries(etude_residu table_lib)
target_compile_options(etude_residu PRIVATE -Wall -Wextra)
