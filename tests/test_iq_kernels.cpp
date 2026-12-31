#include "src/core/topology.h"
#include "src/kernels/dispatch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static float frand(uint32_t& s){ s = s*1664525u+1013904223u; return ((s>>8)&0xFFFFu)/65535.0f*2.0f-1.0f; }

int main(){
    const auto& scalar = moksha::get_scalar_kernels();
    const auto& opt = moksha::get_optimal_kernels();
    struct C{ moksha::GgmlType t; const char* n; } cases[] = {
        {moksha::GgmlType::IQ2_XXS,"IQ2_XXS"}, {moksha::GgmlType::IQ2_XS,"IQ2_XS"},
        {moksha::GgmlType::IQ2_S,"IQ2_S"}, {moksha::GgmlType::IQ3_XXS,"IQ3_XXS"},
        {moksha::GgmlType::IQ3_S,"IQ3_S"}, {moksha::GgmlType::IQ1_S,"IQ1_S"},
        {moksha::GgmlType::IQ1_M,"IQ1_M"},
    };
    const uint32_t k=256, n_rows=8; uint32_t seed=0xC0FFEEu; bool all=true;
    std::vector<float> x(k); for(uint32_t i=0;i<k;++i) x[i]=frand(seed);
    for(auto &c: cases){
        const size_t rb = moksha::ggml_row_bytes(c.t,k); if(!rb){ std::printf("%s: no row bytes\n",c.n); all=false; continue; }
        std::vector<uint8_t> w(rb*n_rows);
        uint32_t s2=seed ^ (uint32_t)c.t;
        for(size_t i=0;i<w.size();++i){ s2=s2*1664525u+1013904223u; w[i]=(uint8_t)(s2>>24); }
        for(uint32_t r=0;r<n_rows;++r){ uint16_t* d=reinterpret_cast<uint16_t*>(w.data()+ (size_t)r*rb); *d=0x3C00; /*fp16 1.0*/ }
        std::vector<float> y_s(n_rows,0), y_o(n_rows,0), y_ref(n_rows,0);
        scalar.gemv_rows(c.t,w.data(),x.data(),nullptr,nullptr,y_s.data(),n_rows,k,0,false);
        opt.gemv_rows(c.t,w.data(),x.data(),nullptr,nullptr,y_o.data(),n_rows,k,0,false);
        for(uint32_t r=0;r<n_rows;++r){ std::vector<float> tmp(k,0); scalar.dequant_row(c.t,w.data()+(size_t)r*rb,tmp.data(),k); double acc=0; for(uint32_t i=0;i<k;++i) acc+=(double)tmp[i]*(double)x[i]; y_ref[r]=(float)acc; }
        double md_so=0, md_sr=0; for(uint32_t r=0;r<n_rows;++r){ double a=std::fabs((double)y_s[r]-y_o[r]); double b=std::fabs((double)y_s[r]-y_ref[r]); if(a>md_so) md_so=a; if(b>md_sr) md_sr=b; }
        bool ok = (md_so < 1e-3) && (md_sr < 1e-3);
        std::printf("%-8s max|scalar-opt|=%g max|scalar-dequantdot|=%g %s\n", c.n, md_so, md_sr, ok?"PASS":"FAIL");
        if(!ok) all=false;
    }
    // Roundtrip quantize tests for IQ types with quantize wired
    for (auto t : {moksha::GgmlType::IQ2_XXS, moksha::GgmlType::IQ2_XS, moksha::GgmlType::IQ2_S, moksha::GgmlType::IQ3_XXS, moksha::GgmlType::IQ3_S, moksha::GgmlType::IQ1_S, moksha::GgmlType::IQ1_M}) {
        const char* nm = (t==moksha::GgmlType::IQ2_XXS)?"IQ2_XXS":(t==moksha::GgmlType::IQ2_XS)?"IQ2_XS":(t==moksha::GgmlType::IQ2_S)?"IQ2_S":(t==moksha::GgmlType::IQ3_XXS)?"IQ3_XXS":(t==moksha::GgmlType::IQ3_S)?"IQ3_S":(t==moksha::GgmlType::IQ1_S)?"IQ1_S":"IQ1_M";
        const uint32_t k2=256, n_rows2=4; uint32_t s=42;
        std::vector<float> src(k2*n_rows2); for(size_t i=0;i<src.size();++i){ s=s*1664525u+1013904223u; src[i]=((s>>8)&0xFFFFu)/65535.0f*2.0f-1.0f; }
        const size_t rb = moksha::ggml_row_bytes(t,k2);
        std::vector<uint8_t> w(rb*n_rows2);
        for(uint32_t r=0;r<n_rows2;++r) moksha::quantize_f32_to_ggml_row(t, src.data()+r*k2, w.data()+r*rb, k2);
        std::vector<float> deq(k2*n_rows2);
        for(uint32_t r=0;r<n_rows2;++r) scalar.dequant_row(t, w.data()+r*rb, deq.data()+r*k2, k2);
        std::vector<float> x2(k2); for(uint32_t i=0;i<k2;++i){ s=s*1664525u+1013904223u; x2[i]=((s>>8)&0xFFFFu)/65535.0f*2.0f-1.0f; }
        std::vector<float> yq(n_rows2,0), yd(n_rows2,0);
        scalar.gemv_rows(t,w.data(),x2.data(),nullptr,nullptr,yq.data(),n_rows2,k2,0,false);
        for(uint32_t r=0;r<n_rows2;++r){ double acc=0; for(uint32_t i=0;i<k2;++i) acc+=(double)deq[r*k2+i]*(double)x2[i]; yd[r]=(float)acc; }
        double md=0; for(uint32_t r=0;r<n_rows2;++r){ double d=std::fabs((double)yq[r]-(double)yd[r]); if(d>md) md=d; }
        double mse=0, mx=0; for(size_t i=0;i<src.size();++i){ double d=(double)src[i]-(double)deq[i]; mse+=d*d; mx+=(double)src[i]*(double)src[i]; }
        double rel = std::sqrt(mse/(mx+1e-12));
        bool ok = (md < 1e-3) && (rel < 1.0);
        std::printf("%-8s quantize roundtrip max|gemv-dequantdot|=%g rel_rmse=%g %s\n", nm, md, rel, ok?"PASS":"FAIL");
        if(!ok) all=false;
    }
    std::printf("%s\n", all?"ALL PASS":"FAIL");
    return all?0:1;
}
