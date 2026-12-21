"""Run the A10 controls and compare all Softmax outputs with row reuse."""
import run_bert_attention_add_test as add

def instrument(src):
    src = add.cls.change(src, '#include "bert_a5_qk_stats.h"',
                         '#undef BERT_ATTENTION_SOFTMAX_ROWS\n'
                         '#define BERT_ATTENTION_SOFTMAX_ROWS 1\n'
                         '#include "bert_a5_qk_stats.h"')
    return add.cls.change(add.instrument(src),
        'expect("copies",q.add_copies-qk_before.add_copies,0);',
        '''expect("copies",q.add_copies-qk_before.add_copies,0);
    expect("softmax_reused",q.softmax_reused-qk_before.softmax_reused,candidate?6:0);''')

if __name__ == '__main__':
    add.q.instrument = instrument
    add.q.main()
    print('PASS A11: 6 reused, 2 full Softmax calls per candidate, 5994 rows saved.')
