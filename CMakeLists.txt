cmake_minimum_required(VERSION 3.20)
project(AUA1 LANGUAGES CXX)

if(NOT WIN32)
  message(FATAL_ERROR "AUA1 é um aplicativo Windows/Direct3D 11. Configure este projeto em Windows.")
endif()
if(NOT MSVC)
  message(FATAL_ERROR "AUA1 requer MSVC e o Windows SDK para compilar o executável e os shaders FXC.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)

set(FXC_HINTS)
if(CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION)
  list(APPEND FXC_HINTS
    "C:/Program Files (x86)/Windows Kits/10/bin/${CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION}/x64")
endif()
if(DEFINED ENV{WindowsSdkDir})
  list(APPEND FXC_HINTS "$ENV{WindowsSdkDir}bin")
endif()
find_program(FXC NAMES fxc.exe fxc HINTS ${FXC_HINTS})
if(NOT FXC)
  file(GLOB FXC_CANDIDATES
    "C:/Program Files (x86)/Windows Kits/10/bin/*/x64/fxc.exe")
  list(SORT FXC_CANDIDATES)
  if(FXC_CANDIDATES)
    list(GET FXC_CANDIDATES -1 FXC)
  endif()
endif()
if(NOT FXC)
  message(FATAL_ERROR "FXC não encontrado. Instale o Windows SDK com o compilador HLSL fxc.exe.")
endif()

set(SHADER_ENTRIES
  cs_motion cs_conv1 cs_conv2 cs_temporal cs_learn cs_h1 cs_h2 cs_h3
  vs_main ps_sharp ps_cursor)
set(HEADERS)
foreach(shader IN LISTS SHADER_ENTRIES)
  string(SUBSTRING ${shader} 0 2 shader_type)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/${shader}.h")
  add_custom_command(
    OUTPUT "${output}"
    COMMAND "${FXC}" /nologo /O3 /I "${CMAKE_SOURCE_DIR}/src"
            /T ${shader_type}_5_0 /E ${shader}
            /Vn g_${shader} /Fh "${output}" "${CMAKE_SOURCE_DIR}/src/shaders.hlsl"
    DEPENDS
      "${CMAKE_SOURCE_DIR}/src/shaders.hlsl"
      "${CMAKE_SOURCE_DIR}/src/weights.hlsli"
      "${CMAKE_SOURCE_DIR}/src/weights_hq.hlsli"
    VERBATIM)
  list(APPEND HEADERS "${output}")
endforeach()

add_executable(AUA1 WIN32 src/main.cpp ${HEADERS})
target_include_directories(AUA1 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(AUA1 PRIVATE /utf-8 /O2 /EHsc)
target_compile_definitions(AUA1 PRIVATE UNICODE _UNICODE WINVER=0x0A00 _WIN32_WINNT=0x0A00)
target_link_libraries(AUA1 PRIVATE d3d11 dxgi dwmapi magnification windowsapp winmm)
