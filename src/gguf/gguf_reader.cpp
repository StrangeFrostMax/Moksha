#include "src/gguf/gguf_reader.h"

namespace moksha {

namespace {

struct Cursor {
    const uint8_t* base;
    size_t         len;
    size_t         pos;

    bool read_bytes(void* dst, size_t n) noexcept {
        if (n > len - pos) return false;
        std::memcpy(dst, base + pos, n);
        pos += n;
        return true;
    }

    template <typename T>
    bool read_pod(T* out) noexcept {
        return read_bytes(out, sizeof(T));
    }

    bool skip(size_t n) noexcept {
        if (n > len - pos) return false;
        pos += n;
        return true;
    }

    bool read_str(GgufStrView* out) noexcept {
        uint64_t slen = 0;
        if (!read_pod(&slen)) return false;
        if (slen > static_cast<uint64_t>(len - pos)) return false;
        out->ptr = reinterpret_cast<const char*>(base + pos);
        out->len = slen;
        pos += static_cast<size_t>(slen);
        return true;
    }
};

size_t scalar_val_size(GgufValType t) noexcept {
    switch (t) {
        case GgufValType::UINT8:
        case GgufValType::INT8:
        case GgufValType::BOOL:    return 1;
        case GgufValType::UINT16:
        case GgufValType::INT16:   return 2;
        case GgufValType::UINT32:
        case GgufValType::INT32:
        case GgufValType::FLOAT32: return 4;
        case GgufValType::UINT64:
        case GgufValType::INT64:
        case GgufValType::FLOAT64: return 8;
        default:                   return 0;
    }
}

bool skip_gguf_value(Cursor& c, GgufValType t, GgufValType* out_arr_type, uint64_t* out_arr_cnt,
                     const uint8_t** out_val_ptr, uint32_t depth = 0) noexcept {
    if (depth > 4) return false;
    if (out_arr_type) *out_arr_type = GgufValType::UINT8;
    if (out_arr_cnt) *out_arr_cnt = 0;
    if (out_val_ptr) *out_val_ptr = c.base + c.pos;

    if (t == GgufValType::STRING) {
        GgufStrView sv{};
        return c.read_str(&sv);
    }
    if (t == GgufValType::ARRAY) {
        uint32_t et_raw = 0;
        uint64_t cnt    = 0;
        if (!c.read_pod(&et_raw) || !c.read_pod(&cnt)) return false;
        const auto et = static_cast<GgufValType>(et_raw);
        if (out_arr_type) *out_arr_type = et;
        if (out_arr_cnt) *out_arr_cnt = cnt;
        if (out_val_ptr) *out_val_ptr = c.base + c.pos;

        const size_t esz = scalar_val_size(et);
        if (esz > 0) {
            if (cnt > static_cast<uint64_t>(c.len - c.pos) / esz) return false;
            return c.skip(static_cast<size_t>(cnt) * esz);
        }
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_gguf_value(c, et, nullptr, nullptr, nullptr, depth + 1)) return false;
        }
        return true;
    }
    const size_t sz = scalar_val_size(t);
    return (sz > 0) && c.skip(sz);
}

uint32_t next_pow2(uint32_t v) noexcept {
    uint32_t p = 16;
    while (p < v) p <<= 1;
    return p;
}

} // namespace

bool GgufReader::open(const char* path, bool enable_mmap, bool try_direct_io) noexcept {
    close();
    if (!pal::file_open(path, enable_mmap, try_direct_io, &fh_)) {
        return false;
    }
    if (fh_.file_size < 24) {
        close();
        return false;
    }

    // Read GGUF header + vocabulary + tensor table (starts at 64 MiB, auto-expands up to 512 MiB
    // if a massive 256k-vocab multilingual GGUF header exceeds 64 MiB!)
    size_t hdr_try = (64ULL << 20);
    Cursor c{nullptr, 0, 0};
    size_t max_hdr = 0;

    // Dry-scan exact metadata byte length so we can trim meta_buf_ down from 64-512 MiB to exact header size!
    size_t exact_meta_bytes = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        max_hdr       = (fh_.file_size < hdr_try) ? static_cast<size_t>(fh_.file_size) : hdr_try;
        meta_buf_cap_ = align_up(max_hdr, kSectorSize);
        meta_buf_     = static_cast<uint8_t*>(pal::vm_alloc(meta_buf_cap_));
        if (!meta_buf_) {
            close();
            return false;
        }
        if (!pal::file_pread_sync(&fh_, meta_buf_, max_hdr, 0, false)) {
            close();
            return false;
        }

        c = Cursor{meta_buf_, max_hdr, 0};
        uint8_t magic[4];
        if (!c.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            close();
            return false;
        }
        if (!c.read_pod(&version_) || (version_ != 2 && version_ != 3)) {
            close();
            return false;
        }

        uint64_t tensor_cnt = 0;
        uint64_t kv_cnt     = 0;
        if (!c.read_pod(&tensor_cnt) || !c.read_pod(&kv_cnt) ||
            tensor_cnt > (1ULL << 20) || kv_cnt > (1ULL << 20)) {
            close();
            return false;
        }
        n_tensors_ = static_cast<uint32_t>(tensor_cnt);
        n_kv_      = static_cast<uint32_t>(kv_cnt);

        Cursor probe = c;
        bool fits    = true;
        size_t probe_aligned_arr_bytes = 0;
        for (uint32_t i = 0; i < n_kv_ && fits; ++i) {
            GgufStrView k{};
            uint32_t vt = 0;
            if (!probe.read_str(&k) || !probe.read_pod(&vt)) {
                fits = false;
                break;
            }
            GgufValType arr_t{};
            uint64_t    arr_n = 0;
            const uint8_t* vptr = nullptr;
            if (!skip_gguf_value(probe, static_cast<GgufValType>(vt), &arr_t, &arr_n, &vptr)) {
                fits = false;
                break;
            }
            if (static_cast<GgufValType>(vt) == GgufValType::ARRAY && arr_n > 0) {
                const size_t esz = scalar_val_size(arr_t);
                if ((esz == 4 && (reinterpret_cast<uintptr_t>(vptr) & 3u) != 0) ||
                    (esz == 8 && (reinterpret_cast<uintptr_t>(vptr) & 7u) != 0)) {
                    probe_aligned_arr_bytes += align_up(static_cast<size_t>(arr_n) * esz, 64);
                }
            }
        }
        for (uint32_t i = 0; i < n_tensors_ && fits; ++i) {
            GgufStrView tn{};
            uint32_t nd = 0;
            if (!probe.read_str(&tn) || !probe.read_pod(&nd) || nd == 0 || nd > 4 ||
                !probe.skip(nd * sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t))) {
                fits = false;
            }
        }
        if (!fits) {
            if (fh_.file_size > hdr_try && attempt == 0) {
                pal::vm_free(meta_buf_, meta_buf_cap_);
                meta_buf_     = nullptr;
                meta_buf_cap_ = 0;
                hdr_try       = (512ULL << 20);
                continue;
            }
            close();
            return false;
        }
        exact_meta_bytes = probe.pos;
        max_hdr          = probe_aligned_arr_bytes; // Reuse to carry aligned numeric array slab size
        break;
    }

    // Allocate compact VM block sized to exact_meta_bytes + descriptor tables + aligned array slab
    const size_t aligned_arr_slab_bytes = max_hdr;
    tensor_ht_cap_ = next_pow2(n_tensors_ * 2 + 16);
    // One byte per tensor records whether anything in the forward pass asked the index
    // for that name. The alternative -- a second parser walking the tensor list and
    // re-deriving which names "should" be bound -- drifts from the binder the moment a
    // spelling changes, and the whole point of the accounting is to be right about the
    // file in front of it. See src/vm/tensor_accounting.h.
    tensor_used_bytes_ = align_up(n_tensors_, 64);
    const size_t meta_aligned = align_up(exact_meta_bytes, kSectorSize);
    const size_t tables_bytes = align_up(n_kv_ * sizeof(GgufKvEntry), 64) +
                                align_up(n_tensors_ * sizeof(GgufTensorInfo), 64) +
                                align_up(tensor_ht_cap_ * sizeof(uint32_t), 64) +
                                tensor_used_bytes_ +
                                aligned_arr_slab_bytes;

    uint8_t* combined = static_cast<uint8_t*>(pal::vm_alloc(meta_aligned + tables_bytes));
    if (!combined) {
        close();
        return false;
    }
    std::memcpy(combined, meta_buf_, exact_meta_bytes);
    pal::vm_free(meta_buf_, meta_buf_cap_);
    meta_buf_     = combined;
    meta_buf_cap_ = meta_aligned + tables_bytes;
    c.base        = meta_buf_;
    c.len         = exact_meta_bytes;

    uint8_t* tbl_base = meta_buf_ + meta_aligned;
    kvs_ = reinterpret_cast<GgufKvEntry*>(tbl_base);
    tbl_base += align_up(n_kv_ * sizeof(GgufKvEntry), 64);
    tensors_ = reinterpret_cast<GgufTensorInfo*>(tbl_base);
    tbl_base += align_up(n_tensors_ * sizeof(GgufTensorInfo), 64);
    tensor_ht_ = reinterpret_cast<uint32_t*>(tbl_base);
    tbl_base += align_up(tensor_ht_cap_ * sizeof(uint32_t), 64);
    tensor_used_ = tbl_base;
    tbl_base += tensor_used_bytes_;
    uint8_t* arr_slab = tbl_base;
    std::memset(tensor_ht_, 0xFF, tensor_ht_cap_ * sizeof(uint32_t));
    std::memset(tensor_used_, 0, tensor_used_bytes_);

    alignment_ = 32;
    uint64_t mhash = 0xCBF29CE484222325ULL;
    uint64_t qhash = 0xCBF29CE484222325ULL;

    for (uint32_t i = 0; i < n_kv_; ++i) {
        GgufStrView key{};
        uint32_t vtype_raw = 0;
        if (!c.read_str(&key) || !c.read_pod(&vtype_raw)) {
            close();
            return false;
        }
        const auto vtype      = static_cast<GgufValType>(vtype_raw);
        const size_t val_pos0 = c.pos;
        GgufValType arr_t{};
        uint64_t    arr_n = 0;
        const uint8_t* vptr = nullptr;
        if (!skip_gguf_value(c, vtype, &arr_t, &arr_n, &vptr)) {
            close();
            return false;
        }
        const size_t val_raw_bytes = c.pos - val_pos0;

        if (vtype == GgufValType::ARRAY && arr_n > 0) {
            const size_t esz = scalar_val_size(arr_t);
            if ((esz == 4 && (reinterpret_cast<uintptr_t>(vptr) & 3u) != 0) ||
                (esz == 8 && (reinterpret_cast<uintptr_t>(vptr) & 7u) != 0)) {
                const size_t copy_bytes = static_cast<size_t>(arr_n) * esz;
                std::memcpy(arr_slab, vptr, copy_bytes);
                vptr = arr_slab;
                arr_slab += align_up(copy_bytes, 64);
            }
        }

        kvs_[i].key_hash      = fnv1a_64(key.ptr, static_cast<size_t>(key.len));
        kvs_[i].key           = key;
        kvs_[i].type          = vtype;
        kvs_[i].arr_elem_type = arr_t;
        kvs_[i].arr_count     = arr_n;
        kvs_[i].val_ptr       = vptr;

        if (key.len == 17 && std::memcmp(key.ptr, "general.alignment", 17) == 0 &&
            vtype == GgufValType::UINT32) {
            uint32_t al = 32;
            std::memcpy(&al, vptr, sizeof(uint32_t));
            if (al >= 1 && (al & (al - 1)) == 0) alignment_ = al;
        }

        const bool is_quant_kv =
            (key.len == 17 && std::memcmp(key.ptr, "general.file_type", 17) == 0) ||
            (key.len == 28 && std::memcmp(key.ptr, "general.quantization_version", 28) == 0);
        if (is_quant_kv) {
            qhash = fnv1a_64(key.ptr, static_cast<size_t>(key.len), qhash);
            qhash = fnv1a_64(&vtype_raw, sizeof(vtype_raw), qhash);
            qhash = fnv1a_64(c.base + val_pos0, val_raw_bytes, qhash);
        } else {
            mhash = fnv1a_64(key.ptr, static_cast<size_t>(key.len), mhash);
            mhash = fnv1a_64(&vtype_raw, sizeof(vtype_raw), mhash);
            mhash = fnv1a_64(c.base + val_pos0, val_raw_bytes, mhash);
        }
    }

    const uint32_t ht_mask = tensor_ht_cap_ - 1;
    for (uint32_t i = 0; i < n_tensors_; ++i) {
        GgufStrView tname{};
        uint32_t ndims = 0;
        if (!c.read_str(&tname) || !c.read_pod(&ndims) || ndims == 0 || ndims > 4) {
            close();
            return false;
        }
        GgufTensorInfo& ti = tensors_[i];
        const size_t copy_len = (tname.len < sizeof(ti.name) - 1) ? static_cast<size_t>(tname.len)
                                                                  : (sizeof(ti.name) - 1);
        std::memcpy(ti.name, tname.ptr, copy_len);
        ti.name[copy_len] = '\0';
        ti.name_hash      = fnv1a_64(ti.name, copy_len);
        ti.n_dims         = ndims;
        ti.ne[0] = ti.ne[1] = ti.ne[2] = ti.ne[3] = 1;

        uint64_t n_rows = 1;
        for (uint32_t d = 0; d < ndims; ++d) {
            if (!c.read_pod(&ti.ne[d]) || ti.ne[d] == 0) {
                close();
                return false;
            }
            if (d >= 1) {
                if (ti.ne[d] > UINT64_MAX / n_rows) {
                    close();
                    return false;
                }
                n_rows *= ti.ne[d];
            }
        }

        uint32_t ttype_raw = 0;
        uint64_t rel_off   = 0;
        if (!c.read_pod(&ttype_raw) || !c.read_pod(&rel_off)) {
            close();
            return false;
        }
        ti.type       = static_cast<GgmlType>(ttype_raw);
        ti.rel_offset = rel_off;
        const size_t blck = ggml_blck_size(ti.type);
        if (blck == 0 || (ti.ne[0] % blck) != 0 || ti.ne[0] > (1ULL << 32)) {
            close();
            return false;
        }
        const size_t row_b = ggml_row_bytes(ti.type, static_cast<size_t>(ti.ne[0]));
        if (row_b == 0 || n_rows > UINT64_MAX / static_cast<uint64_t>(row_b)) {
            close();
            return false;
        }
        ti.byte_size = static_cast<uint64_t>(row_b) * n_rows;

        // Insert into open-addressed hash table
        uint32_t slot = static_cast<uint32_t>(ti.name_hash) & ht_mask;
        while (tensor_ht_[slot] != 0xFFFFFFFFu) {
            slot = (slot + 1) & ht_mask;
        }
        tensor_ht_[slot] = i;

        mhash = fnv1a_64(ti.name, copy_len, mhash);
        mhash = fnv1a_64(&ti.n_dims, sizeof(ti.n_dims), mhash);
        mhash = fnv1a_64(&ti.ne[0], sizeof(ti.ne), mhash);
        qhash = fnv1a_64(ti.name, copy_len, qhash);
        qhash = fnv1a_64(&ttype_raw, sizeof(ttype_raw), qhash);
        qhash = fnv1a_64(&ti.byte_size, sizeof(ti.byte_size), qhash);
        qhash = fnv1a_64(&ti.rel_offset, sizeof(ti.rel_offset), qhash);
    }

    if (alignment_ == 0 || c.pos > UINT64_MAX - alignment_) {
        close();
        return false;
    }
    data_offset_ = align_up_u64(c.pos, alignment_);
    for (uint32_t i = 0; i < n_tensors_; ++i) {
        if (tensors_[i].rel_offset > fh_.file_size ||
            data_offset_ > fh_.file_size - tensors_[i].rel_offset) {
            close();
            return false;
        }
        tensors_[i].abs_offset = data_offset_ + tensors_[i].rel_offset;
        if (tensors_[i].byte_size > fh_.file_size - tensors_[i].abs_offset) {
            close();
            return false;
        }
    }

    // Hash deterministic strided payload samples so weight edits / fine-tunes never collide
    qhash = fnv1a_64(&fh_.file_size, sizeof(fh_.file_size), qhash);
    if (fh_.file_size > data_offset_) {
        const uint64_t payload_len = fh_.file_size - data_offset_;
        uint8_t sample_buf[256];
        constexpr uint32_t kNumStrides = 64;
        for (uint32_t s = 0; s < kNumStrides; ++s) {
            const uint64_t rel = (payload_len <= sizeof(sample_buf))
                                     ? 0ULL
                                     : ((payload_len - sizeof(sample_buf)) * s) / (kNumStrides - 1);
            const size_t chunk = (payload_len - rel < sizeof(sample_buf))
                                     ? static_cast<size_t>(payload_len - rel)
                                     : sizeof(sample_buf);
            const uint64_t abs_off = data_offset_ + rel;
            if (fh_.mapped_base) {
                const auto* p = static_cast<const uint8_t*>(fh_.mapped_base) + abs_off;
                mhash = fnv1a_64(p, chunk, mhash);
                qhash = fnv1a_64(p, chunk, qhash);
            } else if (pal::file_pread_sync(&fh_, sample_buf, chunk, abs_off, false)) {
                mhash = fnv1a_64(sample_buf, chunk, mhash);
                qhash = fnv1a_64(sample_buf, chunk, qhash);
            } else {
                close();
                return false;
            }
            if (payload_len <= sizeof(sample_buf)) break;
        }
        if (n_tensors_ > 0) {
            const uint32_t step = (n_tensors_ > 32) ? (n_tensors_ / 32) : 1u;
            for (uint32_t ti_idx = 0; ti_idx < n_tensors_; ti_idx += step) {
                const GgufTensorInfo& ti = tensors_[ti_idx];
                if (ti.byte_size == 0) continue;
                const size_t chunk = (ti.byte_size < 64) ? static_cast<size_t>(ti.byte_size) : 64u;
                if (fh_.mapped_base) {
                    const auto* p = static_cast<const uint8_t*>(fh_.mapped_base) + ti.abs_offset;
                    mhash = fnv1a_64(p, chunk, mhash);
                    qhash = fnv1a_64(p, chunk, qhash);
                } else if (pal::file_pread_sync(&fh_, sample_buf, chunk, ti.abs_offset, false)) {
                    mhash = fnv1a_64(sample_buf, chunk, mhash);
                    qhash = fnv1a_64(sample_buf, chunk, qhash);
                }
            }
        }
    }

    model_hash_ = mhash;
    quant_hash_ = qhash;
    return true;
}

bool GgufReader::enable_mmap() noexcept {
    return pal::file_enable_mmap(&fh_);
}

void GgufReader::close() noexcept {
    if (meta_buf_) {
        pal::vm_free(meta_buf_, meta_buf_cap_);
        meta_buf_     = nullptr;
        meta_buf_cap_ = 0;
    }
    kvs_               = nullptr;
    tensors_           = nullptr;
    tensor_ht_         = nullptr;
    tensor_ht_cap_     = 0;
    tensor_used_       = nullptr;
    tensor_used_bytes_ = 0;
    pal::file_close(&fh_);
}

const GgufKvEntry* GgufReader::find_kv(const char* key) const noexcept {
    if (!key || !kvs_) return nullptr;
    const size_t klen = std::strlen(key);
    const uint64_t kh = fnv1a_64(key, klen);
    for (uint32_t i = 0; i < n_kv_; ++i) {
        if (kvs_[i].key_hash == kh && kvs_[i].key.len == klen &&
            std::memcmp(kvs_[i].key.ptr, key, klen) == 0) {
            return &kvs_[i];
        }
    }
    return nullptr;
}

const GgufTensorInfo* GgufReader::find_tensor(const char* name) const noexcept {
    if (!name || !tensor_ht_ || tensor_ht_cap_ == 0) return nullptr;
    const size_t nlen = std::strlen(name);
    const uint64_t nh = fnv1a_64(name, nlen);
    const uint32_t mask = tensor_ht_cap_ - 1;
    uint32_t slot = static_cast<uint32_t>(nh) & mask;
    for (;;) {
        const uint32_t idx = tensor_ht_[slot];
        if (idx == 0xFFFFFFFFu) return nullptr;
        if (tensors_[idx].name_hash == nh && std::strcmp(tensors_[idx].name, name) == 0) {
            // Record the question, not the answer: a name that is probed and absent was
            // still "wanted", and an accounting that counted it as unread would report a
            // requirement failure as an unaccounted tensor.
            if (tensor_used_) tensor_used_[idx] = 1u;
            return &tensors_[idx];
        }
        slot = (slot + 1) & mask;
    }
}

bool GgufReader::get_u32(const char* key, uint32_t* out) const noexcept {
    const GgufKvEntry* e = find_kv(key);
    if (!e || !out) return false;
    if (e->type == GgufValType::UINT32 || e->type == GgufValType::INT32) {
        std::memcpy(out, e->val_ptr, sizeof(uint32_t));
        return true;
    }
    if (e->type == GgufValType::UINT64) {
        uint64_t v = 0;
        std::memcpy(&v, e->val_ptr, sizeof(uint64_t));
        *out = static_cast<uint32_t>(v);
        return true;
    }
    return false;
}

bool GgufReader::get_i32(const char* key, int32_t* out) const noexcept {
    const GgufKvEntry* e = find_kv(key);
    if (!e || !out) return false;
    if (e->type == GgufValType::INT32 || e->type == GgufValType::UINT32) {
        std::memcpy(out, e->val_ptr, sizeof(int32_t));
        return true;
    }
    return false;
}

bool GgufReader::get_f32(const char* key, float* out) const noexcept {
    const GgufKvEntry* e = find_kv(key);
    if (!e || !out) return false;
    if (e->type == GgufValType::FLOAT32) {
        std::memcpy(out, e->val_ptr, sizeof(float));
        return true;
    }
    if (e->type == GgufValType::FLOAT64) {
        double d = 0.0;
        std::memcpy(&d, e->val_ptr, sizeof(double));
        *out = static_cast<float>(d);
        return true;
    }
    return false;
}

bool GgufReader::get_bool(const char* key, bool* out) const noexcept {
    const GgufKvEntry* e = find_kv(key);
    if (!e || !out || e->type != GgufValType::BOOL) return false;
    *out = (*e->val_ptr != 0);
    return true;
}

bool GgufReader::get_str(const char* key, GgufStrView* out) const noexcept {
    const GgufKvEntry* e = find_kv(key);
    if (!e || !out || e->type != GgufValType::STRING) return false;
    uint64_t slen = 0;
    std::memcpy(&slen, e->val_ptr, sizeof(uint64_t));
    out->ptr = reinterpret_cast<const char*>(e->val_ptr + sizeof(uint64_t));
    out->len = slen;
    return true;
}

bool GgufReader::get_arr_i32(const char* key, const int32_t** out_ptr, uint64_t* out_cnt) const noexcept {
    const GgufKvEntry* e = find_kv(key);
    if (!e || !out_ptr || !out_cnt || e->type != GgufValType::ARRAY) return false;
    if (e->arr_elem_type != GgufValType::INT32 && e->arr_elem_type != GgufValType::UINT32) {
        return false;
    }
    *out_ptr = reinterpret_cast<const int32_t*>(e->val_ptr);
    *out_cnt = e->arr_count;
    return true;
}

bool GgufReader::str_array_contains(const GgufKvEntry* e, const char* target) const noexcept {
    if (!e || !target || e->type != GgufValType::ARRAY || e->arr_elem_type != GgufValType::STRING) {
        return false;
    }
    const size_t tlen = std::strlen(target);
    const uint8_t* p  = e->val_ptr;
    for (uint64_t i = 0; i < e->arr_count; ++i) {
        uint64_t slen = 0;
        std::memcpy(&slen, p, sizeof(uint64_t));
        p += sizeof(uint64_t);
        if (slen == tlen && std::memcmp(p, target, tlen) == 0) {
            return true;
        }
        p += static_cast<size_t>(slen);
    }
    return false;
}

bool GgufReader::read_tensor_bytes(const GgufTensorInfo* ti, void* dst) const noexcept {
    if (!ti || !dst) return false;
    if (fh_.mapped_base) {
        const auto* src = static_cast<const uint8_t*>(fh_.mapped_base) + ti->abs_offset;
        pal::vm_prefetch_willneed(src, static_cast<size_t>(ti->byte_size));
        std::memcpy(dst, src, static_cast<size_t>(ti->byte_size));
        return true;
    }
    return pal::file_pread_sync(&fh_, dst, static_cast<size_t>(ti->byte_size), ti->abs_offset, false);
}

} // namespace moksha
