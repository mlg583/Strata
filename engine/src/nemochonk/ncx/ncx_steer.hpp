// Control vector (directional ablation): what a sub-layer writes loses its component along a direction, before it is added to the wide streams.
// The file is a "controlvector" GGUF (direction.<block>, F32 [hidden]); its use follows Legion (Apache-2.0): out -= c * a * (out . u) u, u the unit
// direction, a the norm stored in the file.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>
namespace ncx {
constexpr int STEER_SALT = 1 << 30;  // on the first token id of a steered request: its saved prefixes never match those of an unsteered one
// rows of sqrt(a) * u, [blocks][H]; has[b]: block b has a direction. False with err when the file does not fit.
bool steer_read(const std::string& path, int blocks, int H, std::vector<float>& rows, std::vector<char>& has, std::string& err);
// FILE:SCALE -> path and scale (a drive letter is not a scale)
bool steer_arg(const std::string& arg, std::string& path, float& scale);
// a + b [T][H] is the output of the sub-layer (b may be null); a takes the change
void launch_steer(__nv_bfloat16* a, const __nv_bfloat16* b, const float* v, float c, int T, int H, cudaStream_t st);
int steer_test();
}  // namespace ncx
