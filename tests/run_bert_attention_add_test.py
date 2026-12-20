"""Compare full graph, A5, and A5 + CLS + attention ADD skip on Linux."""
import run_bert_cls_test as cls

q = cls.q


def instrument(src):
    # Enable the actual graph guard in the combined candidate only.
    src = cls.change(src, '#include "bert_a5_qk_stats.h"',
                     '#undef BERT_ATTENTION_ADD_SKIP\n#define BERT_ATTENTION_ADD_SKIP 1\n'
                     '#include "bert_a5_qk_stats.h"')
    src = cls.change(src, 'if (member2_a10::Match(',
                     'if (candidate && member2_a10::Match(')
    # The first ADD is virtual. Record the identity result before any copy.
    # The normal checkpoint checks ADD2 from the actual Softmax input.
    src = cls.change(src, '        auto& stats=bert_qk::Counters();', r'''        if (points>=32 || points%4!=1 ||
            !compare(points*bytes,x,bytes,int(i))) return kTfLiteError;
        ++points;
        const auto* op=subgraphs_->Get(0)->operators()->Get(i);
        const auto* ts=subgraphs_->Get(0)->tensors();
        const int mask=op->inputs()->Get(1);
        int8_t bad[125];
        std::memcpy(bad,a.tensors[mask].data.raw,sizeof bad);
        bad[124]=bad[124]==127 ? 126 : int8_t(bad[124]+1);
        if (member2_a10::Identity(ts->Get(p.x),ts->Get(mask),
              ts->Get(op->outputs()->Get(0)),bad,125)) return kTfLiteError;
        auto& stats=bert_qk::Counters();''')
    s = cls.instrument(src)
    # The CLS child runs first. Both remaining runs must compare its trace.
    s = cls.change(s, 'if (on) { std::memcpy(shared+',
                   'if (candidate) { std::memcpy(shared+')
    return cls.change(s, 'expect("ADD",e.add_ok-elem.add_ok,67);', r'''
    expect("ADD",e.add_ok-elem.add_ok,candidate?51:67);
    expect("pairs",q.add_pairs-qk_before.add_pairs,candidate?8:0);
    expect("copies",q.add_copies-qk_before.add_copies,0);''')


if __name__ == '__main__':
    q.instrument = instrument
    q.main()
    print('PASS A5 + CLS + A10: 5 cases, 8 pairs, 0 copies, 51 ADD, '
          '25 CLS nodes, 118 GEMM, no fallback per case.')
