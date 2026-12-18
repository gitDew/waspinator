idf_component_register(
    SRCS "model_data.cpp"
    INCLUDE_DIRS "."
)

# Place model data in PSRAM to save internal RAM
target_compile_options(${COMPONENT_LIB} PRIVATE -DMODEL_IN_PSRAM)
