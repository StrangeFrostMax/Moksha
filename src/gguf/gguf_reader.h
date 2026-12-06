#ifndef MOKSHA_GGUF_READER_H
#define MOKSHA_GGUF_READER_H

#include "src/core/types.h"
#include "src/pal/pal.h"

namespace moksha {

enum class GgufValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12
};

struct GgufStrView {
    const char* ptr;
    uint64_t    len;
};

struct GgufKvEntry {
    uint64_t    key_hash;
    GgufStrView key;
    GgufValType type;
    GgufValType arr_elem_type;
    uint64_t    arr_count;
    const uint8_t* val_ptr; // Points directly into immutable header buffer
};

struct GgufTensorInfo {
    uint64_t    name_hash;
    char        name[96];
    uint32_t    n_dims;
    uint64_t    ne[4];        // ne[0] is innermost contiguous dimension
    GgmlType    type;
    uint64_t    rel_offset;   // Offset relative to data_section_offset
    uint64_t    abs_offset;   // Absolute byte offset in GGUF file
    uint64_t    byte_size;    // Exact byte footprint of tensor
};

class GgufReader {
public:
    GgufReader() noexcept = default;
    ~GgufReader() noexcept { close(); }

    GgufReader(const GgufReader&) = delete;
    GgufReader& operator=(const GgufReader&) = delete;

    bool open(const char* path, bool enable_mmap, bool try_direct_io) noexcept;
    bool enable_mmap() noexcept;
    void close() noexcept;

    uint32_t version() const noexcept { return version_; }
    uint64_t alignment() const noexcept { return alignment_; }
    uint64_t data_offset() const noexcept { return data_offset_; }
    uint32_t n_kv() const noexcept { return n_kv_; }
    uint32_t n_tensors() const noexcept { return n_tensors_; }
    uint64_t model_hash() const noexcept { return model_hash_; }
    uint64_t quant_hash() const noexcept { return quant_hash_; }

    const pal::FileHandle& file() const noexcept { return fh_; }
    const GgufTensorInfo*  tensors() const noexcept { return tensors_; }

    const GgufKvEntry*    find_kv(const char* key) const noexcept;

    // Indexed access to the metadata table. find_kv() is hash-ordered, and a
    // round trip that re-emits metadata needs to walk every pair, including keys
    // it does not recognise.
    const GgufKvEntry&    kv_at(uint32_t i) const noexcept { return kvs_[i]; }
    const GgufTensorInfo* find_tensor(const char* name) const noexcept;

    // Did anything ask the index for tensor i? find_tensor() sets this on every hit.
    //
    // This is the honest form of "is this tensor used": it records what the LOADER did,
    // so it cannot drift from the loader. A tensor that is present and never asked for
    // is one the forward pass will not read, whatever its name looks like -- including
    // the fused/split aliases and the tensors a converter renamed underneath us.
    bool tensor_was_asked(uint32_t i) const noexcept {
        return tensor_used_ != nullptr && i < n_tensors_ && tensor_used_[i] != 0u;
    }

    bool get_u32(const char* key, uint32_t* out) const noexcept;
    bool get_i32(const char* key, int32_t* out) const noexcept;
    bool get_f32(const char* key, float* out) const noexcept;
    bool get_bool(const char* key, bool* out) const noexcept;
    bool get_str(const char* key, GgufStrView* out) const noexcept;
    bool get_arr_i32(const char* key, const int32_t** out_ptr, uint64_t* out_cnt) const noexcept;
    bool str_array_contains(const GgufKvEntry* e, const char* target) const noexcept;

    // Load a tensor's raw bytes into dst (uses 128 KiB sequential chunks or mapped copy)
    bool read_tensor_bytes(const GgufTensorInfo* ti, void* dst) const noexcept;

private:
    pal::FileHandle fh_{-1, -1, nullptr, 0, false};
    uint8_t*        meta_buf_      = nullptr;
    size_t          meta_buf_cap_  = 0;

    uint32_t        version_       = 0;
    uint64_t        alignment_     = 32;
    uint64_t        data_offset_   = 0;
    uint32_t        n_kv_          = 0;
    uint32_t        n_tensors_     = 0;
    uint64_t        model_hash_    = 0;
    uint64_t        quant_hash_    = 0;

    GgufKvEntry*    kvs_           = nullptr;
    GgufTensorInfo* tensors_       = nullptr;
    uint32_t*       tensor_ht_     = nullptr; // Open-addressed hash table (0xFFFFFFFF = empty)
    uint32_t        tensor_ht_cap_ = 0;
    uint8_t*        tensor_used_       = nullptr; // 1 byte per tensor: asked for by name
    size_t          tensor_used_bytes_ = 0;
};

} // namespace moksha

#endif // MOKSHA_GGUF_READER_H
