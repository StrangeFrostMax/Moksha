#pragma once
#include <cstddef>
#include <cstdint>
namespace moksha {
void quantize_row_iq2_xxs_ref(const float* src, void* dst, size_t n);
void quantize_row_iq2_xs_ref(const float* src, void* dst, size_t n);
void quantize_row_iq2_s_ref(const float* src, void* dst, size_t n);
void quantize_row_iq3_xxs_ref(const float* src, void* dst, size_t n);
void quantize_row_iq1_s_ref(const float* src, void* dst, size_t n);
void quantize_row_iq1_m_ref(const float* src, void* dst, size_t n);
void quantize_row_iq3_s_ref(const float* src, void* dst, size_t n);
}
