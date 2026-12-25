// autumn-engine: the dense Qwen3.5 models' commands (q35.cu).
#pragma once
#include "gguf.h"

#include <string>

int q35_main(const std::string& cmd, const ae::Model& m, int argc, char** argv);
