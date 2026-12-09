#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
int main(int argc, char **argv) {
    const int cols=2560, rows=argc>1?std::atoi(argv[1]):1;
    auto backend=ggml_backend_cuda_init(0);
    if (!backend) return 2;
    auto ctx=ggml_init({2*1024*1024,nullptr,true});
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,cols,rows);
    auto r=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,cols,rows);
    auto w=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,cols);
    auto sum=ggml_add(ctx,x,r);
    auto norm=ggml_rms_norm(ctx,sum,1e-5f);
    auto y=ggml_mul(ctx,norm,w);
    ggml_set_output(sum); ggml_set_output(y);
    auto graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    if(!buffer) return 3;
    std::vector<float> a(cols*rows,0.25f), b(cols*rows,0.5f), weight(cols,0.75f), actual(cols*rows), sums(cols*rows);
    ggml_backend_tensor_set(x,a.data(),0,a.size()*4);
    ggml_backend_tensor_set(r,b.data(),0,b.size()*4);
    ggml_backend_tensor_set(w,weight.data(),0,weight.size()*4);
    for(int i=0;i<100;++i) if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) return 4;
    ggml_backend_tensor_get(y,actual.data(),0,actual.size()*4);
    ggml_backend_tensor_get(sum,sums.data(),0,sums.size()*4);
    double max_error=0;
    const double expected=0.75/std::sqrt(0.75*0.75+1e-5)*0.75;
    for(size_t i=0;i<actual.size();++i) {
        max_error=std::max(max_error,std::abs(actual[i]-expected));
        if(sums[i]!=0.75f || !std::isfinite(actual[i]) || std::abs(actual[i]-expected)>1e-5) return 5;
    }
    ggml_backend_synchronize(backend);
    cudaProfilerStart();
    for(int j=0;j<10;++j) {
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<100;++i) if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) return 4;
        ggml_backend_synchronize(backend);
        double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/100;
        std::printf("{\"rows\":%d,\"cols\":%d,\"sample\":%d,\"graph_wall_us\":%.6f,\"max_error\":%.9g}\n",rows,cols,j,us,max_error);
    }
    cudaProfilerStop();
    ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_free(backend);
}
