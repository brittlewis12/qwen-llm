cmake_minimum_required(VERSION 3.20)
project(qwen4_oracle LANGUAGES C CXX)

# Pinned llama.cpp revision with Qwen4 (qwen4exp) support.
set(QWEN4_REFERENCE_REVISION "191f9b78f177789a6c1daaac02fcf1603c0b4479")
if(NOT LLAMA_CPP_DIR)
    message(FATAL_ERROR "Set LLAMA_CPP_DIR to the pinned llama.cpp checkout")
endif()
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE reference_head OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_DIR}" status --porcelain --untracked-files=no
    OUTPUT_VARIABLE reference_dirty OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT reference_head STREQUAL QWEN4_REFERENCE_REVISION OR NOT reference_dirty STREQUAL "")
    message(FATAL_ERROR "Oracle requires the clean pinned llama.cpp revision ${QWEN4_REFERENCE_REVISION}")
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_METAL ON CACHE BOOL "" FORCE)
set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_BINARY_DIR}/llama")
add_executable(qwen4_oracle main.cpp)
target_compile_features(qwen4_oracle PRIVATE cxx_std_17)
set(ORACLE_COMMON_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/../llama_oracle.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
    "${ORACLE_COMMON_HEADER}")
file(READ "${ORACLE_COMMON_HEADER}" _oracle_common_src)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp" _oracle_main_src)
string(SHA256 QWEN4_WRAPPER_SHA256 "${_oracle_common_src}${_oracle_main_src}")
file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt" QWEN4_CMAKE_SHA256)
target_compile_definitions(qwen4_oracle PRIVATE
    QWEN4_REFERENCE_REVISION="${QWEN4_REFERENCE_REVISION}"
    QWEN4_WRAPPER_SHA256="${QWEN4_WRAPPER_SHA256}"
    QWEN4_CMAKE_SHA256="${QWEN4_CMAKE_SHA256}")
target_link_libraries(qwen4_oracle PRIVATE llama)
set_target_properties(qwen4_oracle PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
