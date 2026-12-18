#!/usr/bin/env python3
"""Run from the repository root on Linux/WSL using the single-threaded host model.

In a temporary copy only, compile both modes of the checked-out InvokeSubgraph
body. Fork after input setup. The child runs ON. The parent runs OFF and retains
the full test-public-v2 acceptance checks. No replacement skip implementation.
"""
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

MODEL = Path('Platform/sw/models/bert_medium_int8.tflite')
MODEL_SHA = '8cf3d6968b5d58fb2cef9fc25cbcfbf30cf7bbd950e1e7ceb0860980d204d07a'
GRAPH = Path('Platform/sw/tflm_patches/tensorflow/lite/micro/micro_graph.cc')
SWITCH = 'BERT_ATTENTION_QK_SKIP'
SIGNATURE = 'TfLiteStatus MicroGraph::InvokeSubgraph(int subgraph_idx) {'
HEADERS = r"""
#if !defined(__linux__) || !defined(BERT_NPU_HOST_TEST) || defined(__riscv)
#error Requires the single-threaded Linux host NPU command model
#endif
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include "bert_gemm_v2.h"
#include "bert_elemwise.h"
#undef BERT_ATTENTION_QK_SKIP
#define BERT_ATTENTION_QK_SKIP 1
"""

# The operator IDs below select comparison points in this exact fixture only.
# They do not participate in choosing which operators are bypassed.
BEGIN = r"""
  if (subgraph_idx!=0 || subgraphs_->size()!=1) return kTfLiteError;
  const auto* g=subgraphs_->Get(0);
  auto& alloc=subgraph_allocations_[0];
  if (!g || !g->outputs() || g->outputs()->size()!=1 || !g->tensors())
    return kTfLiteError;
  const size_t bytes=8*125*125, trace=32*bytes, size=trace+8;
  auto* shared=static_cast<unsigned char*>(mmap(nullptr,size,
      PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0));
  if (shared==MAP_FAILED) { std::perror("mmap"); return kTfLiteError; }

  const auto run=[&](bool on)->TfLiteStatus {
    const auto before=bert_accel::gemm_v2::Counters();
    const auto elem=bert_accel::elemwise::Counters();
    const auto qk_before=bert_qk::Counters();
    unsigned points=0, expected_fills=0;
    const auto compare=[&](size_t offset,const void* ptr,size_t n,int op) {
      if (!ptr || offset+n>size) return false;
      const auto* src=static_cast<const unsigned char*>(ptr);
      if (on) { std::memcpy(shared+offset,src,n); return true; }
      for (size_t j=0;j<n;++j) if (shared[offset+j]!=src[j]) {
        std::fprintf(stderr,"QK_ERROR op=%d byte=%zu OFF=%u ON=%u\n",
                     op,j,unsigned(src[j]),unsigned(shared[offset+j]));
        return false;
      }
      return true;
    };
    // Observe a finished tensor before the next kernel can reuse the arena.
    const auto checkpoint=[&](int op) {
      const int mul[]={24,66,108,150,192,234,276,318};
      const int code[]={BuiltinOperator_MUL,BuiltinOperator_ADD,
                        BuiltinOperator_ADD,BuiltinOperator_SOFTMAX};
      if (points>=32 || op!=mul[points/4]+int(points%4)) return true;
      if (points%4==0) {
        const unsigned layer=points/4;
        if (on && layer!=1 && layer!=4) ++expected_fills;
        const auto& stats=bert_qk::Counters();
        if (stats.matched-qk_before.matched!=(on?layer+1:0) ||
            stats.filled-qk_before.filled!=expected_fills ||
            stats.skipped-qk_before.skipped!=8*expected_fills) {
          std::fprintf(stderr,"QK_ERROR on=%d layer=%u unexpected bypass decision\n",
                       int(on),layer);
          return false;
        }
      }
      const auto& nr=alloc.node_and_registrations[op];
      if (!nr.registration || nr.registration->builtin_code!=code[points%4] ||
          !nr.node.outputs || nr.node.outputs->size!=1) return false;
      const int id=nr.node.outputs->data[0];
      if (id<0 || unsigned(id)>=g->tensors()->size()) return false;
      const auto& t=alloc.tensors[id];
      const int dims[]={1,8,125,125};
      if (t.type!=kTfLiteInt8 || !t.dims || t.dims->size!=4) return false;
      for (int j=0;j<4;++j) if (t.dims->data[j]!=dims[j]) return false;
      if (!compare(points*bytes,t.data.raw,bytes,op)) return false;
      ++points;
      return true;
    };
"""

END = r"""
    const auto result=on ? invoke_on() : invoke_off();
    if (result!=kTfLiteOk || points!=32) {
      std::fprintf(stderr,"QK_ERROR on=%d status=%d points=%u\n",
                   int(on),int(result),points);
      return kTfLiteError;
    }
    const int idx=g->outputs()->Get(0);
    if (idx<0 || unsigned(idx)>=g->tensors()->size()) return kTfLiteError;
    const auto& out=alloc.tensors[idx];
    if (out.type!=kTfLiteFloat32 || !out.dims) return kTfLiteError;
    int count=1;
    for (int i=0;i<out.dims->size;++i) {
      int d=out.dims->data[i];
      if (d<1 || d>2 || count*d>2) return kTfLiteError;
      count*=d;
    }
    if (count!=2 || !compare(trace,out.data.raw,8,-1)) return kTfLiteError;

    const auto& a=bert_accel::gemm_v2::Counters();
    const auto& e=bert_accel::elemwise::Counters();
    const auto& q=bert_qk::Counters();
    const unsigned jobs=on?118:178;
    const unsigned shapes[]={on?20u:32u,8,8,1,1,on?16u:64u,64};
    bool ok=true;
    const auto expect=[&](const char* key,unsigned got,unsigned want) {
      if (got!=want) {
        std::fprintf(stderr,"QK_ERROR on=%d %s=%u expected=%u\n",
                     int(on),key,got,want);
        ok=false;
      }
    };
    expect("matched",q.matched-qk_before.matched,on?8:0);
    expect("filled",q.filled-qk_before.filled,on?6:0);
    expect("skipped",q.skipped-qk_before.skipped,on?48:0);
    expect("FC",a.by_operator[1]-before.by_operator[1],on?38:50);
    expect("BMM",a.by_operator[2]-before.by_operator[2],on?80:128);
    expect("eligible",a.eligible-before.eligible,jobs);
    expect("attempted",a.attempted-before.attempted,jobs);
    expect("success",a.successful-before.successful,jobs);
    expect("RUN30",a.commands30-before.commands30,jobs);
    expect("config_fail",a.configuration_failed-before.configuration_failed,0);
    expect("run_fail",a.run_failed-before.run_failed,0);
    expect("legacy",a.legacy-before.legacy,0);
    expect("reference",a.reference-before.reference,0);
    for (int j=0;j<7;++j) expect("shape",a.shapes[j]-before.shapes[j],shapes[j]);
    expect("ADD",e.add_ok-elem.add_ok,67);
    expect("MUL",e.mul_ok-elem.mul_ok,on?54:60);
    expect("SUB",e.sub_ok-elem.sub_ok,18);
    expect("SQDIFF",e.sqdiff_ok-elem.sqdiff_ok,17);
    expect("fallback",e.fallback-elem.fallback,0);
    return ok ? kTfLiteOk : kTfLiteError;
  };
  std::fflush(nullptr);
  pid_t pid=fork();
  if (pid==0) {
    const auto result=run(true);
    std::fflush(stderr);
    _exit(result==kTfLiteOk?0:1);
  }
  TfLiteStatus result=kTfLiteError;
  if (pid<0) std::perror("fork");
  else {
    int status=0;
    pid_t done;
    do { done=waitpid(pid,&status,0); } while (done<0 && errno==EINTR);
    if (done==pid && WIFEXITED(status) && WEXITSTATUS(status)==0) {
      result=run(false);
      if (result==kTfLiteOk)
        std::printf("QK_PAIR OFF=178 ON=118 matched=8 filled=6 skipped=48 bytes=%zu logits=8\n",trace);
    } else std::fprintf(stderr,"QK_ERROR child wait status=%d\n",status);
  }
  munmap(shared,size);
  return result;
}
"""

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def instrument(src):
    end='TfLiteStatus MicroGraph::ResetVariableTensors()'
    loop='  for (size_t i = 0; i < operators_size; ++i) {'
    include='#include "bert_a5_qk_stats.h"'
    for token in (SIGNATURE,end,include):
        require(src.count(token)==1,'Unexpected or missing A5 overlay anchor: '+token)
    prefix,tail=src.split(SIGNATURE)
    body,rest=tail.split(end)
    body=body.rstrip()
    require(body.endswith('}') and body.count(loop)==1 and '#if '+SWITCH in body,
            'Review InvokeSubgraph loop and skip guards')
    body=body[:-1].replace(loop,loop+'\n    if (i && !checkpoint(int(i)-1)) return kTfLiteError;')
    prefix=prefix.replace(include,HEADERS+include)
    def variant(name,mode):
        return (f'\n#undef {SWITCH}\n#define {SWITCH} {mode}\n'
                f'    const auto invoke_{name}=[&]()->TfLiteStatus {{'+body+'    };\n')
    return prefix+SIGNATURE+BEGIN+variant('off',0)+variant('on',1)+END+'\n'+end+rest

def validate(log):
    pair='QK_PAIR OFF=178 ON=118 matched=8 filled=6 skipped=48 bytes=4000000 logits=8'
    route='V2 routes: FC=50 BMM=128 success=178 RUN30=178 legacy=0 reference=0 shapes=32,8,8,1,1,64,64'
    summary='PASS 5/5 public cases through host NPU command model (FC v2 / BMM v2)'
    rows=[s.strip() for s in log.splitlines() if s.strip().startswith(
        ('QK_PAIR','PASS public_test_', 'V2 routes:', 'PASS 5/5','FAIL'))]
    require('QK_ERROR' not in log and len(rows)==16 and rows[-1]==summary,
            'Expected five complete pairs and the original host summary')
    for i in range(5):
        p,c,r=rows[i*3:i*3+3]
        require(p==pair and r==route and
                re.fullmatch(rf'PASS public_test_{i} \([1-9]\d* NPU dot products\)',c),
                'Incorrect route or out-of-order case '+str(i))

def main():
    root=Path.cwd()
    require(sys.platform.startswith('linux'),'Run under Linux or WSL')
    require(GRAPH.is_file() and MODEL.is_file(),'Run at final-project root after importing A5')
    require(hashlib.sha256(MODEL.read_bytes()).hexdigest()==MODEL_SHA,'Unexpected BERT model')
    source=GRAPH.read_bytes()
    print('A5 overlay SHA256',hashlib.sha256(source).hexdigest())
    print('Building the OFF/ON pair in a disposable host tree ...',flush=True)
    with tempfile.TemporaryDirectory(prefix='qk-pair-',dir=root.parent) as tmp:
        dest=Path(tmp)
        for name in ('tests','Platform/sw','tflite-micro'):
            shutil.copytree(root/name,dest/name,ignore=shutil.ignore_patterns('.git','__pycache__'))
        for name in ('Makefile','Platform/Makefile'):
            shutil.copy2(root/name,dest/name)
        (dest/'Platform/build').mkdir(exist_ok=True)
        (dest/GRAPH).write_text(instrument(source.decode('utf-8')))
        result=subprocess.run(['make','test-public-v2'],cwd=dest,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,errors='replace')
        lines=result.stdout.splitlines()
        for s in lines:
            if s.startswith(('QK_', 'PASS public_test_', 'V2 routes:', 'PASS 5/5','FAIL')):
                print(s)
        if result.returncode:
            print('\n'.join([s[:500] for s in lines if 'error:' in s][:10]+lines[-15:]))
            raise RuntimeError('Host build or test failed')
        validate(result.stdout)
    require(GRAPH.read_bytes()==source,'Source changed during test')
    print('PASS A5 host: 5/5 OFF vs ON, 20000000 intermediate bytes and 40 output bytes matched.')
    print('PASS per case: 178 -> 118 GEMM jobs, 48 bypassed nodes, no fallback.')

if __name__=='__main__':
    try:
        main()
    except (OSError,RuntimeError,ValueError) as e:
        sys.exit('STOP: '+str(e))
