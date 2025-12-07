cmake_minimum_required(VERSION 3.15...3.26)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(mac_op_core mac_op/python/bindings.cpp mac_op/src/mac_op.cpp)

add_custom_command(TARGET mac_op_core POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo "Copying with full name..."
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:mac_op_core>
        ${CMAKE_SOURCE_DIR}/mac_op/python/
    COMMENT "Copying .so library to mac_op/python/"
)

install(TARGETS mac_op_core LIBRARY DESTINATION .)