
#ifndef BERT_A5_QK_STATS_H_
#define BERT_A5_QK_STATS_H_
#ifndef BERT_ATTENTION_QK_SKIP
#define BERT_ATTENTION_QK_SKIP 0
#endif
#ifndef BERT_CLS_ONLY
#define BERT_CLS_ONLY 0
#endif
#ifndef BERT_ATTENTION_ADD_SKIP
#define BERT_ATTENTION_ADD_SKIP 0
#endif
#ifndef BERT_ATTENTION_SOFTMAX_ROWS
#define BERT_ATTENTION_SOFTMAX_ROWS 0
#endif
#ifndef BERT_ATTENTION_PV_ROWS
#define BERT_ATTENTION_PV_ROWS 0
#endif
namespace bert_qk {
struct Stats {
  unsigned cls_nodes = 0;
  unsigned matched = 0;
  unsigned filled = 0;
  unsigned add_pairs = 0;
  unsigned add_copies = 0;
  unsigned softmax_reused = 0;
  unsigned pv_rows = 0;
  unsigned projected_rows = 0;
  unsigned skipped = 0;
};
inline Stats& Counters() {
  static Stats s;
  return s;
}
}  // namespace bert_qk
#endif
