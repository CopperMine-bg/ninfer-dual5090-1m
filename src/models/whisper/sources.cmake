target_sources(ninfer_model_loading PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cpu_weights.cpp")
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/encoder.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/encoder_cpu.cpp"
)
