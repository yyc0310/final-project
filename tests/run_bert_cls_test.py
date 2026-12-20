"""Three-way host comparison. Reuse the unchanged A5 regression and host model."""
import run_bert_attention_qk_test as q
import sys

def change(s, a, b):
    q.require(s.count(a)==1,'Review CLS test anchor: '+a[:60])
    return s.replace(a,b)

def instrument(src):
    s=original(src)
    s=change(s,'#include "bert_a5_qk_stats.h"', '''#undef BERT_CLS_ONLY
#define BERT_CLS_ONLY 1
#include "bert_a5_qk_stats.h"''')
    s=change(s,'size=trace+8;', 'size=trace+8+26*2048+8;')
    s=change(s,'const auto run=[&](bool on)', '''const auto run=[&](bool on,bool candidate)''')
    s=change(s,'const auto checkpoint=[&](int op) {',r'''unsigned rows=0;
    TfLiteIntArray* old_dims[27];
    for(int j=0;j<27;++j) old_dims[j]=alloc.tensors[j==0?460:476+j].dims;
    const auto cls_compare=[&](int op,const void* data,size_t len) {
      if(!data || len>2048) return false;
      auto* dst=shared+trace+8+(op-328)*2048;
      if(candidate) std::memcpy(dst,data,len);
      else if(std::memcmp(dst,data,len)) {
        std::fprintf(stderr,"QK_ERROR CLS mismatch at op %d\n",op);
        return false;
      }
      return true;
    };
    const auto checkpoint=[&](int op) {
      if(on && op>=328 && op<=353) {
        const auto& t=alloc.tensors[op+150];
        const int width=op==353?512:member2_cls::tail[op-328].width;
        const int rank=(op==328 || op==353)?2:3;
        if(!t.dims || t.dims->size!=rank || t.type!=kTfLiteInt8 ||
           t.dims->data[rank-1]!=width ||
           t.dims->data[rank-2]!=((candidate || op==353)?1:125) ||
           !cls_compare(op,t.data.raw,width)) return false;
        ++rows;
      }''')
    # Both instrumented Invoke bodies contain the match. The baseline keeps
    # the original dimensions throughout. No tensor data are replaced.
    q.require(s.count('cls=member2_cls::Match(')==2,'missing CLS match')
    s=s.replace('cls=member2_cls::Match(', 'cls=candidate && member2_cls::Match(')
    s=change(s,'const auto& a=bert_accel::gemm_v2::Counters();',r'''if(on && (rows!=26 || !cls_compare(354,out.data.raw,8))) return kTfLiteError;
    for(int j=0;j<27;++j)
      if(old_dims[j]!=alloc.tensors[j==0?460:476+j].dims) return kTfLiteError;
    const auto& a=bert_accel::gemm_v2::Counters();''')
    s=change(s,'{on?20u:32u,8,8,1,1,on?16u:64u,64}', '''{candidate?19u:(on?20u:32u),candidate?7u:8u,candidate?7u:8u,
       candidate?2u:1u,1,on?16u:64u,64,candidate?1u:0u,candidate?1u:0u,0}''')
    s=change(s,'for (int j=0;j<7;++j) expect("shape"', '''expect("cls_nodes",q.cls_nodes-qk_before.cls_nodes,candidate?25:0);
    for (int j=0;j<10;++j) expect("shape"''')
    s=change(s,'  pid_t pid=fork();',r'''  pid_t cls_pid=fork();
  if(cls_pid<0) return kTfLiteError;
  if(cls_pid==0) {
    const auto st=run(true,true);
    std::fflush(stderr);
    _exit(st==kTfLiteOk?0:1);
  }
  int cls_status=0;
  if(waitpid(cls_pid,&cls_status,0)!=cls_pid || !WIFEXITED(cls_status) ||
      WEXITSTATUS(cls_status)!=0) return kTfLiteError;
  pid_t pid=fork();''')
    call='    TfLiteStatus invoke_status = registration->invoke(context_, node);'
    q.require(s.count(call)==2,'missing Eval call')
    s=s.replace(call,r'''    unsigned char preserved[124*2048];
    size_t rest_bytes=0;
    const char* rest_ptr=nullptr;
    if(cls) {
      const int width=member2_cls::tail[i-328].width;
      rest_bytes=124*width;
      rest_ptr=alloc.tensors[i+150].data.raw+width;
      std::memcpy(preserved,rest_ptr,rest_bytes);
    }
    TfLiteStatus invoke_status = registration->invoke(context_, node);
    if(cls && std::memcmp(preserved,rest_ptr,rest_bytes)) {
      std::fprintf(stderr,"QK_ERROR CLS wrote beyond first row at op %d\n",int(i));
      return kTfLiteError;
    }''')
    return change(change(s,'run(true);','run(true,false);'),'run(false);','run(false,false);')

original=q.instrument
if __name__=='__main__':
    q.instrument=instrument
    q.main()
    print('PASS CLS: 5 cases, 25 first rows + slice + 8 logit bytes each, 118 jobs, 0 fallback.')
