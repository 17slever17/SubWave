if(NOT TARGET transcribe)
    message(FATAL_ERROR "The transcribe.cpp target must exist before adding rt_asr_transcribe")
endif()
if(NOT RT_ASR_RUNTIME_OUTPUT_DIR)
    message(FATAL_ERROR "Set RT_ASR_RUNTIME_OUTPUT_DIR to runtime/native_asr/transcribe")
endif()

target_include_directories(transcribe PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../")

add_library(rt_asr_transcribe SHARED "${CMAKE_CURRENT_LIST_DIR}/../transcribe_bridge.cpp")
target_include_directories(rt_asr_transcribe PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../")
target_link_libraries(rt_asr_transcribe PRIVATE transcribe)
target_compile_features(rt_asr_transcribe PRIVATE cxx_std_17)
target_compile_definitions(rt_asr_transcribe PRIVATE
    "RT_ASR_ENGINE_VERSION=\"transcribe.cpp-${RT_ASR_UPSTREAM_COMMIT}-rt_asr-abi-1\"")
set_target_properties(rt_asr_transcribe PROPERTIES
    PREFIX ""
    OUTPUT_NAME "rt_asr_transcribe"
    RUNTIME_OUTPUT_DIRECTORY "${RT_ASR_RUNTIME_OUTPUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${RT_ASR_RUNTIME_OUTPUT_DIR}"
)

if(MINGW)
    target_link_options(rt_asr_transcribe PRIVATE -static-libgcc -static-libstdc++ -Wl,--no-insert-timestamp)
endif()

if(RT_ASR_PROBE_OUTPUT_DIR)
    add_library(rt_asr_cpu_probe SHARED "${CMAKE_CURRENT_LIST_DIR}/../cpu_probe.cpp")
    target_compile_features(rt_asr_cpu_probe PRIVATE cxx_std_17)
    separate_arguments(RT_ASR_PROBE_FLAGS NATIVE_COMMAND "${RT_ASR_BASELINE_FLAGS}")
    target_compile_options(rt_asr_cpu_probe PRIVATE ${RT_ASR_PROBE_FLAGS})
    set_target_properties(rt_asr_cpu_probe PROPERTIES
        PREFIX ""
        OUTPUT_NAME "rt_asr_cpu_probe"
        RUNTIME_OUTPUT_DIRECTORY "${RT_ASR_PROBE_OUTPUT_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${RT_ASR_PROBE_OUTPUT_DIR}"
    )
    if(MINGW)
        target_link_options(rt_asr_cpu_probe PRIVATE -static-libgcc -static-libstdc++ -Wl,--no-insert-timestamp)
    endif()
endif()
