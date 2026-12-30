# Author: UnusMundusWave
cmake_minimum_required(VERSION 3.31)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES ON)
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")   # static runtime, as the Rust build: the same mathematical functions
endif()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
project(HaloMistral VERSION 0.1.0 LANGUAGES CXX)
if(WIN32 AND NOT MSVC)
    message(FATAL_ERROR "halo-mistral is built with MSVC 14.44 on Windows.")
elseif(NOT WIN32 AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "halo-mistral is built with Clang on Linux.")
endif()
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Shaders)
option(HALO_UI "Build the WebFront interface" ON)
option(HALO_TESTS "Build the tests" ON)
if(HALO_UI AND NOT WIN32)
    message(FATAL_ERROR "The interface is built on Windows only for now: configure with -DHALO_UI=OFF to build the core and the tests.")
endif()

# vulkan/vulkan.h: the SDK on Windows, the system headers on Linux. The loader itself is opened at run time (Strix.cppm).
find_path(HALO_VULKAN_INCLUDE_DIR vulkan/vulkan.h HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VULKAN_SDK}/include")
if(NOT HALO_VULKAN_INCLUDE_DIR)
    message(FATAL_ERROR "vulkan/vulkan.h not found: install the Vulkan SDK, or libvulkan-dev.")
endif()
if(NOT MSVC)
    find_package(Threads REQUIRED)
endif()

add_library(halo_core STATIC)
target_sources(halo_core PUBLIC FILE_SET CXX_MODULES BASE_DIRS src/core FILES
    src/core/Util.cppm src/core/Quant.cppm src/core/Blocks.cppm src/core/Gguf.cppm src/core/Json.cppm src/core/Jinja.cppm src/core/Tokenizer.cppm src/core/Chat.cppm src/core/Spirv.cppm src/core/Strix.cppm src/core/Probe.cppm src/core/Picture.cppm src/core/Sight.cppm src/core/Model.cppm src/core/Gpt2.cppm src/core/Qwen.cppm src/core/Muse.cppm src/core/Nano.cppm src/core/Models.cppm
    src/core/Session.cppm src/core/Match.cppm src/core/Reference.cppm src/core/Parity.cppm src/core/Bench.cppm src/core/Crowd.cppm src/core/Host.cppm src/core/Ask.cppm src/core/Server.cppm src/core/Pca.cppm src/core/Roads.cppm src/core/Sense.cppm src/core/Galaxy.cppm src/core/Districts.cppm src/core/Study.cppm src/core/Lab.cppm src/core/Source.cppm src/core/Demo.cppm src/core/Watch.cppm)
target_include_directories(halo_core PRIVATE src/core "${HALO_VULKAN_INCLUDE_DIR}")
if(MSVC)
    target_compile_options(halo_core PUBLIC /utf-8 /arch:AVX2 /EHsc PRIVATE /W4 /wd4456 /wd4702 /wd4505 /O2)
    target_compile_definitions(halo_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    # -ffp-contract=off: no contraction of a * b + c into fma, as with the MSVC build.
    target_compile_options(halo_core PUBLIC -mavx2 -mfma -mbmi2 -ffp-contract=off PRIVATE -O2)
    target_link_libraries(halo_core PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)
endif()
if(WIN32)
    target_link_libraries(halo_core PUBLIC ole32 windowscodecs) # reads the images
endif()
halo_add_shaders(halo_core
    nano/matmul|matmul nano/expert_up|expert nano/stream|stream nano/gdp_conv|gdp_conv nano/gdp_delta|gdp_delta nano/gdp_out|gdp_out nano/route|route nano/tiles|tiles nano/expert_sum|expert_sum nano/matmul|rows|-DROWS
    nano/sieve_level|sieve_level nano/sieve_sort|sieve_sort nano/mqa_batch|mqa_batch nano/mqa_part|mqa_part nano/mqa_comb|mqa_comb nano/idx_score|idx_score nano/colmul|colmul
    nano/moetiles|moetiles tohalf|tohalf nano/expert_down|expert_col nano/kv_write|kv_write nano/layernorm|layernorm nano/idx_topk|idx_topk
    nano/gemmreg|gemm_reg nano/gemmreg|gemm_real|-DREAL|-DRB=1 nano/gdp_batch|gdp_batch nano/gdp_ring|gdp_ring nano/mqa_wave|mqa_wave nano/layernorm|layernorm_h|-DYH=1
    nano/moereg|moe_up_reg nano/moereg|moe_down_reg|-DDOWN
    nano/embed|embed nano/argmax|argmax nano/cat|cat nano/mix|mix copy|copy nano/sign_head|sign_head nano/sign_best|sign_best
    probe/norm|probe_norm probe/units|probe_units probe/state|probe_state probe/best|probe_best probe/attention|probe_attention steer|steer
    qwen/mat|mat1 qwen/mat|mat2|-DNT=2 qwen/mat|mat3|-DNT=3 qwen/mat|mat4|-DNT=4 qwen/mat|mat5|-DNT=5 qwen/mat|mat6|-DNT=6 qwen/mat|mat7|-DNT=7 qwen/mat|mat8|-DNT=8 qwen/expert_up|expert_up qwen/expert_down|expert_down qwen/expert_sum|experts_sum qwen/glu|glu qwen/route|qwen_route qwen/start|start qwen/streams|streams qwen/read|read
    qwen/memory_in|memory_in qwen/memory|memory qwen/memory_few|memory_few qwen/memory_out|memory_out qwen/attention_in|attention_in qwen/attention|attention qwen/index_in|index_in qwen/index_key|index_key qwen/index_score|index_score qwen/index_best|index_best qwen/table|table qwen/table_conv|table_conv
    qwen/gemm|qwen_gemm qwen/join|qwen_join qwen/lists|qwen_lists qwen/experts|experts_up qwen/experts|experts_down|-DDOWN qwen/experts_mix|experts_mix qwen/memory_past|memory_past qwen/attention_batch|attention_batch
    qwen/attention_part|attention_part qwen/attention_join|attention_join qwen/draft_in|draft_in qwen/draft_start|draft_start qwen/draft_best|draft_best
    muse/mul|muse_mul muse/mul_few|muse_mul_few muse/add|muse_add muse/attention_in|muse_attention_in muse/attention|muse_attention muse/attention|muse_attention_draft|-DDRAFT muse/attention_join|muse_attention_join
    muse/scores|muse_scores muse/logits|muse_logits muse/top|muse_top muse/tap|muse_tap muse/conv|muse_conv_in muse/conv|muse_conv_out|-DSIDE=1
    sight/norm|sight_norm sight/sum|sight_sum sight/gelu|sight_gelu sight/turn|sight_turn sight/attention|sight_attention sight/turn|sight_turn_nano|-DHEAD=128|-DPAIRS sight/attention|sight_attention_nano|-DHEAD=128 sight/norm|sight_norm_near|-DNEAR sight/gelu|sight_gelu_near|-DNEAR sight/turn|sight_turn_muse|-DHEAD=96|-DPAIRS sight/attention|sight_attention_muse|-DHEAD=96|-DWINDOWS)

add_executable(halo-mistral src/Main.cpp)
if(MSVC)
    target_sources(halo-mistral PRIVATE src/utf8.manifest)
endif()
target_link_libraries(halo-mistral PRIVATE halo_core)
if(WIN32)
    target_link_libraries(halo-mistral PRIVATE ws2_32)
endif()

# --- interface and tests ----------------------------------------------------------------------------------------------------
# The interface is Windows-only for now. The tests need neither the model nor the GPU, and also run without the interface.
if(NOT HALO_UI AND NOT HALO_TESTS)
    target_sources(halo-mistral PRIVATE src/app/Stub.cpp)
    return()
endif()

# WebFront (https://github.com/ambroise-leclerc/WebFront), header-only: the checkout given by HALO_WEBFRONT_DIR, else a download.
set(HALO_WEBFRONT_DIR "" CACHE PATH "Path of a WebFront checkout (empty: a download)")
if(WIN32)
    set(WEBFRONT_EMBED_WEBVIEW2 ON CACHE BOOL "The window is WebView2")
endif()
set(HALO_WEBFRONT_TAG "7b68a126559188e3666d3f7c2207d3d1c3df5f7d" CACHE STRING "Revision of WebFront when it is downloaded")
if(HALO_WEBFRONT_DIR)
    file(TO_CMAKE_PATH "${HALO_WEBFRONT_DIR}" HALO_WEBFRONT_DIR)
    cmake_path(GET HALO_WEBFRONT_DIR PARENT_PATH beside)   # the dependencies of WebFront, when they were already fetched beside it
    foreach(name stdexec stdnet webview2sdk)
        string(TOUPPER "${name}" upper)
        if(EXISTS "${beside}/${name}-src" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_${upper})
            set(FETCHCONTENT_SOURCE_DIR_${upper} "${beside}/${name}-src")
        endif()
    endforeach()
    add_subdirectory("${HALO_WEBFRONT_DIR}" "${CMAKE_BINARY_DIR}/_webfront" EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    FetchContent_Declare(WebFront GIT_REPOSITORY https://github.com/ambroise-leclerc/WebFront.git GIT_TAG ${HALO_WEBFRONT_TAG} EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(WebFront)
endif()

add_library(halo_feed STATIC)
target_sources(halo_feed PUBLIC FILE_SET CXX_MODULES BASE_DIRS src/app FILES src/app/Feed.cppm)
target_include_directories(halo_feed PUBLIC src/app)
target_link_libraries(halo_feed PUBLIC halo_core)

# The window is compiled for each program: the test build of the page carries the hooks of its test runner.
function(halo_add_interface target)
    target_sources(${target} PRIVATE src/app/App.cpp src/app/Window.cpp)
    target_link_libraries(${target} PRIVATE halo_core halo_feed WebFront::WebFront)
    if(WIN32)
        target_link_libraries(${target} PRIVATE ws2_32)
    endif()
    webfront_use_native_window(${target})
    webfront_embed_directory(${target} ui CLASS Files NAMESPACE halo_ui EXCLUDE "(^|/)[.]")
    set_source_files_properties(src/app/Window.cpp PROPERTIES CXX_SCAN_FOR_MODULES OFF)
endfunction()
if(HALO_UI)
    halo_add_interface(halo-mistral)
else()
    target_sources(halo-mistral PRIVATE src/app/Stub.cpp)
endif()

# --- tests: scenarios without the model, and (with the interface) the page itself on simulated data ------------------------
if(HALO_TESTS)
    enable_testing()
    add_executable(halo_tests tests/Main.cpp tests/CoreTests.cpp)
    target_link_libraries(halo_tests PRIVATE halo_core halo_feed WebFront::Bdd)
    if(WIN32)
        target_link_libraries(halo_tests PRIVATE ws2_32)
    endif()
    if(MSVC)
        target_sources(halo_tests PRIVATE src/utf8.manifest)
    endif()
    set_source_files_properties(tests/Main.cpp PROPERTIES CXX_SCAN_FOR_MODULES OFF)
    webfront_bdd_discover_tests(halo_tests TEST_PREFIX "Halo." PROPERTIES TIMEOUT 60)
    if(HALO_UI)
        add_executable(halo_page tests/ui/Main.cpp)
        if(MSVC)
            target_sources(halo_page PRIVATE src/utf8.manifest)
        endif()
        halo_add_interface(halo_page)
        webfront_add_jasmine_test(NAME HaloPage TARGET halo_page SPECS tests/ui/help.js tests/ui/page.spec.js FRONTEND WebView2 TIMEOUT 120)
        webfront_add_jasmine_test(NAME HaloViews TARGET halo_page SPECS tests/ui/help.js tests/ui/views.spec.js FRONTEND WebView2 TIMEOUT 120)
        webfront_add_jasmine_test(NAME HaloLinks TARGET halo_page SPECS tests/ui/help.js tests/ui/links.spec.js FRONTEND WebView2 TIMEOUT 120)
        foreach(shape gpt2 qwen4exp)
            webfront_add_jasmine_test(NAME HaloShape-${shape} TARGET halo_page SPECS tests/ui/help.js tests/ui/shapes.spec.js ARGS ${shape} FRONTEND WebView2 TIMEOUT 120)
        endforeach()
    endif()
endif()
