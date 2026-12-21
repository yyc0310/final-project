"""Compare compact PV and projection against the full graph on Linux."""
import run_bert_softmax_rows_test as a11
q=a11.add.q
change=a11.add.cls.change

def instrument(src):
    src=change(src,'#include "bert_a5_qk_stats.h"',
               '#undef BERT_ATTENTION_PV_ROWS\n#define BERT_ATTENTION_PV_ROWS 1\n'
               '#include "bert_a5_qk_stats.h"')
    s=a11.instrument(src)
    s=change(s,'size=trace+8+26*2048+8;', 'pv_base=trace+8+26*2048+8, size=pv_base+32*64000;')
    s=change(s,'unsigned rows=0;', 'unsigned rows=0, pv_points=0;')
    s=change(s,'const int mul[]={24,',r'''// Pack the candidate trace into a logical full-size buffer. Compare
      // all rows of each independent control, including the residual input.
      if(op>=31 && op<=328 && (op-31)%42<4) {
        const int layer=(op-31)/42, step=(op-31)%42;
        const bool compact=candidate && layer!=1 && layer!=4;
        const auto& nr=alloc.node_and_registrations[op];
        const auto& v=alloc.tensors[nr.node.outputs->data[0]];
        if(!v.data.raw || !v.dims || v.type!=kTfLiteInt8) return false;
        const auto* ptr=v.data.raw;
        const size_t offset=pv_base+(layer*4+step)*64000;
        if (step==3 && layer==7) {
          if(!compare(offset,ptr,512,op)) return false;
        } else if(compact && step<3) {
          const int heads=step==0?8:1, width=512/heads;
          for(int h=0;h<heads;++h)
            for(int r=0;r<125;++r)
              if(!compare(offset+(h*125+r)*width,ptr+h*width,width,op)) return false;
        } else if(!compare(offset,ptr,64000,op)) return false;
        ++pv_points;
      }
      const int mul[]={24,''')
    s=change(s,'if (!compare(points*bytes,t.data.raw,bytes,op)) return false;',r'''if(candidate && points%4==3 && points/4!=1 && points/4!=4) {
        for(int h=0;h<8;++h)
          for(int r=0;r<125;++r)
            if(!compare(points*bytes+(h*125+r)*125,t.data.raw+h*125,125,op)) return false;
      } else if(!compare(points*bytes,t.data.raw,bytes,op)) return false;''')
    s=change(s,'candidate?19u:', 'candidate?14u:')
    s=change(s,'candidate?2u:1u,1,on?16u:64u,64,candidate?1u:0u,candidate?1u:0u,0}',
               'candidate?7u:1u,1,on?16u:64u,candidate?16u:64u,candidate?1u:0u,candidate?1u:0u,candidate?48u:0u}')
    return change(s,'expect("softmax_reused",', '''expect("pv_points",pv_points,32);
    expect("pv",q.pv_rows-qk_before.pv_rows,candidate?6:0);
    expect("expanded",q.projected_rows-qk_before.projected_rows,candidate?5:0);
    expect("softmax_reused",''')

if __name__=='__main__':
    q.instrument=instrument
    q.main()
    print('PASS A12: 6 compact PV groups, 5 expanded projections, 32 path checkpoints per case. Compact tensors compared as logical rows.')
