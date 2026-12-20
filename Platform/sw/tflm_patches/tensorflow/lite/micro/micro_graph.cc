/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/lite/micro/micro_graph.h"

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/compatibility.h"
#include "tensorflow/lite/micro/flatbuffer_utils.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/schema/schema_generated.h"


#include <cstdint>
#include "tensorflow/lite/c/builtin_op_data.h"
#include "bert_a5_qk_stats.h"
#if BERT_ATTENTION_ADD_SKIP
#if !BERT_ATTENTION_QK_SKIP
#error Attention ADD skip requires the A5 graph helpers
#endif
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#endif
#if BERT_CLS_ONLY
#include <cstring>
#endif
#if BERT_ATTENTION_QK_SKIP
#include <cfloat>
#include <cstring>
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#if TFLITE_SINGLE_ROUNDING || defined(TFLITE_EMULATE_FLOAT)
#error A5 expects the verified A2 double-rounding configuration
#endif
#endif

namespace tflite {

#if BERT_ATTENTION_QK_SKIP

// Runtime Q/K detector. Reject graphs outside this narrow pattern.
namespace member2_qk {
struct Decision {
  int tensor = -1;
  int value = 0;
  bool constant = false;
};

static bool Int8Shape(const Tensor* spec, const TfLiteEvalTensor& t,
                      const int* dims, int rank) {
  if (!spec || spec->is_variable() || spec->type()!=TensorType_INT8 ||
      !spec->shape() || int(spec->shape()->size())!=rank ||
      t.type!=kTfLiteInt8 || !t.dims || t.dims->size!=rank || !t.data.raw)
    return false;
  for(int j=0;j<rank;++j)
    if(spec->shape()->Get(j)!=dims[j] || t.dims->data[j]!=dims[j]) return false;
  return true;
}

static bool Quant(const Tensor* t, double& scale, int& zero) {
  const auto* q=t->quantization();
  if(!q || !q->scale() || !q->zero_point() ||
     q->scale()->size()!=1 || q->zero_point()->size()!=1) return false;
  scale=q->scale()->Get(0);
  const auto z=q->zero_point()->Get(0);
  if(!(scale>0 && scale<=FLT_MAX) || z<-128 || z>127) return false;
  zero=int(z);
  return true;
}

static bool Match(const Model* m, const SubGraph* g, SubgraphAllocations& alloc,
                  unsigned start, Decision& d) {
  const auto* ops=g->operators();
  const auto* ts=g->tensors();
  if(!ops || !ts || !m->buffers() || !g->outputs() || !g->inputs() ||
     start>=ops->size() || ops->size()-start<8) return false;
  const int kinds[]={BuiltinOperator_FULLY_CONNECTED,BuiltinOperator_RESHAPE,
    BuiltinOperator_TRANSPOSE,BuiltinOperator_FULLY_CONNECTED,
    BuiltinOperator_RESHAPE,BuiltinOperator_TRANSPOSE,
    BuiltinOperator_BATCH_MATMUL,BuiltinOperator_MUL};
  const int fc[]={1,125,512}, resh[]={1,125,8,64}, tr[]={1,8,125,64},
            score[]={1,8,125,125};
  int y[8];
  const auto valid=[&](int x){return x>=0 && unsigned(x)<ts->size();};
  for(int j=0;j<8;++j){
    const auto& nr=alloc.node_and_registrations[start+j];
    if(!nr.registration || nr.registration->builtin_code!=kinds[j]) return false;
    const auto* op=ops->Get(start+j);
    const auto* in=op->inputs();
    const auto* out=op->outputs();
    const unsigned ni=(j==0 || j==3)?3:2;
    if(!in || !out || in->size()!=ni || out->size()!=1 ||
       !nr.node.inputs || !nr.node.outputs || nr.node.inputs->size!=int(ni) ||
       nr.node.outputs->size!=1) return false;
    for(unsigned k=0;k<ni;++k){
      int x=in->Get(k);
      if(!valid(x) || nr.node.inputs->data[k]!=x || ts->Get(x)->is_variable())
        return false;
    }
    y[j]=out->Get(0);
    if(!valid(y[j]) || nr.node.outputs->data[0]!=y[j]) return false;
    // Never write to a tensor backed by a read-only model buffer.
    const unsigned buf=ts->Get(y[j])->buffer();
    if(buf>=m->buffers()->size()) return false;
    const auto* stored=m->buffers()->Get(buf)->data();
    if(stored && stored->size()!=0) return false;
    for(int k=0;k<j;++k) if(y[k]==y[j]) return false;
    const int* shape=j>=6?score:(j%3==0?fc:(j%3==1?resh:tr));
    if(!Int8Shape(ts->Get(y[j]),alloc.tensors[y[j]],shape,shape==fc?3:4))
      return false;
    if((j==1 || j==2 || j==4 || j==5 || j==7) && in->Get(0)!=y[j-1])
      return false;
    if(j==3 && in->Get(0)!=ops->Get(start)->inputs()->Get(0)) return false;
    if(j==6 && !((in->Get(0)==y[5] && in->Get(1)==y[2]) ||
                 (in->Get(0)==y[2] && in->Get(1)==y[5]))) return false;
  }
  const auto* mul=ops->Get(start+7);
  const auto* opt=mul->builtin_options_as_MulOptions();
  if(!opt || opt->fused_activation_function()!=ActivationFunctionType_NONE)
    return false;
  int c=mul->inputs()->Get(1);
  const auto* scalar=ts->Get(c);
  if(!Int8Shape(scalar,alloc.tensors[c],nullptr,0) ||
     scalar->buffer()>=m->buffers()->size()) return false;
  const auto* bytes=m->buffers()->Get(scalar->buffer())->data();
  if(!bytes || bytes->size()!=1 ||
     reinterpret_cast<const void*>(alloc.tensors[c].data.raw)!=
     reinterpret_cast<const void*>(bytes->data())) return false;
  // Every internal result must have exactly its one expected consumer.
  // Reject shared edges, graph outputs, graph inputs, or non-constant RHS.
  int uses[7]={},defs[8]={};
  for(unsigned j=0;j<g->inputs()->size();++j){
    int x=g->inputs()->Get(j);
    if(x==c) return false;
    for(int k=0;k<8;++k) if(x==y[k]) return false;
  }
  for(unsigned j=0;j<g->outputs()->size();++j)
    for(int k=0;k<7;++k) if(g->outputs()->Get(j)==y[k]) return false;
  for(unsigned j=0;j<ops->size();++j){
    const auto* op=ops->Get(j);
    if(!op->inputs() || !op->outputs()) return false;
    for(unsigned b=0;b<op->inputs()->size();++b){
      int x=op->inputs()->Get(b);
      for(int k=0;k<7;++k) if(x==y[k]) ++uses[k];
      if(x==y[7] && j<=start+7) return false;
    }
    for(unsigned b=0;b<op->outputs()->size();++b){
      int x=op->outputs()->Get(b);
      if(x==c) return false;
      for(int k=0;k<8;++k) if(x==y[k]) ++defs[k];
    }
  }
  for(int k=0;k<7;++k) if(uses[k]!=1) return false;
  for(int k=0;k<8;++k) if(defs[k]!=1) return false;
  double sa,sb,sy; int za,zb,zy;
  if(!Quant(ts->Get(y[6]),sa,za) || !Quant(scalar,sb,zb) ||
     !Quant(ts->Get(y[7]),sy,zy)) return false;
  const double scale=sa*sb/sy;
  if(!(scale>0 && scale<0.5)) return false;
  int32_t factor; int shift;
  QuantizeMultiplier(scale,&factor,&shift);
  if(factor<=0 || shift>=0 || shift< -31) return false;
  const int rhs=int(*reinterpret_cast<const int8_t*>(bytes->data()))-zb;
  d.tensor=y[7];
  d.constant=true;
  for(int x=-128;x<=127;++x){
    const int32_t product=(x-za)*rhs;
    int value=zy+MultiplyByQuantizedMultiplier(product,factor,shift);
    value=value < -128 ? -128 : (value>127 ? 127 : value);
    if(x==-128) d.value=value;
    else if(value!=d.value) d.constant=false;
  }
  return true;
}
}  // namespace member2_qk
#endif

#if BERT_CLS_ONLY
namespace member2_cls {
// Exact tail of the supported graph. IDs only identify candidates. Check the
// registered kernels, edges, live shapes, reduction axes and slice below.
struct Entry { int code, a, b, c, width; };
static const Entry tail[] = {
  {BuiltinOperator_FULLY_CONNECTED,477,22,21,512},
  {BuiltinOperator_ADD,478,460,-1,512},
  {BuiltinOperator_MEAN,479,3,-1,1},
  {BuiltinOperator_SQUARED_DIFFERENCE,479,480,-1,512},
  {BuiltinOperator_MEAN,481,3,-1,1},
  {BuiltinOperator_ADD,482,145,-1,1},
  {BuiltinOperator_RSQRT,483,-1,-1,1},
  {BuiltinOperator_MUL,484,20,-1,512},
  {BuiltinOperator_MUL,479,485,-1,512},
  {BuiltinOperator_MUL,480,485,-1,512},
  {BuiltinOperator_SUB,19,487,-1,512},
  {BuiltinOperator_ADD,486,488,-1,512},
  {BuiltinOperator_FULLY_CONNECTED,489,18,17,2048},
  {BuiltinOperator_FULLY_CONNECTED,490,16,15,512},
  {BuiltinOperator_ADD,491,489,-1,512},
  {BuiltinOperator_MEAN,492,3,-1,1},
  {BuiltinOperator_SQUARED_DIFFERENCE,492,493,-1,512},
  {BuiltinOperator_MEAN,494,3,-1,1},
  {BuiltinOperator_ADD,495,145,-1,1},
  {BuiltinOperator_RSQRT,496,-1,-1,1},
  {BuiltinOperator_MUL,497,14,-1,512},
  {BuiltinOperator_MUL,492,498,-1,512},
  {BuiltinOperator_MUL,493,498,-1,512},
  {BuiltinOperator_SUB,13,500,-1,512},
  {BuiltinOperator_ADD,499,501,-1,512}
};

// Older TFLM schemas predate the offset field.
template<class T> static auto Offset(const T* p,int) -> decltype(p->offset()) {
  return p->offset();
}
template<class T> static bool Offset(const T*,long){ return false; }

static bool Match(const Model* m, const SubGraph* g, SubgraphAllocations& a) {
  const auto* ops=g->operators();
  const auto* ts=g->tensors();
  if (!ops || ops->size()!=358 || !ts || ts->size()<508 || !m->buffers() ||
      !g->outputs() || g->outputs()->size()!=1 || g->outputs()->Get(0)!=507 ||
      !g->inputs()) return false;
  const auto internal=[](int id){ return id>=478 && id<=502; };
  for(unsigned j=0;j<g->inputs()->size();++j)
    if(internal(g->inputs()->Get(j))) return false;
  const auto shape=[&](int id,int rank,int width,int rows) {
    const auto* t=ts->Get(id);
    const auto& v=a.tensors[id];
    if(t->is_variable() || t->type()!=TensorType_INT8 || !t->shape() ||
       int(t->shape()->size())!=rank || !v.dims || v.dims->size!=rank ||
       v.type!=kTfLiteInt8 || !v.data.raw) return false;
    for(int j=0;j<rank;++j) {
      int want=j==rank-1?width:(j==rank-2?rows:1);
      if(t->shape()->Get(j)!=want || v.dims->data[j]!=want) return false;
    }
    return true;
  };
  const auto constant=[&](int id,const int32_t* want,int count) {
    const auto* t=ts->Get(id);
    const auto& v=a.tensors[id];
    if(t->is_variable() || t->type()!=TensorType_INT32 ||
       t->buffer()>=m->buffers()->size() || v.type!=kTfLiteInt32 ||
       !v.dims || v.dims->size!=1 || v.dims->data[0]!=count ||
       !v.data.raw) return false;
    const auto* b=m->buffers()->Get(t->buffer())->data();
    return b && b->size()==sizeof(int32_t)*count &&
      static_cast<const void*>(v.data.raw)==static_cast<const void*>(b->data()) &&
      std::memcmp(want,b->data(),b->size())==0;
  };
  const int32_t axis[]={2}, begin[]={0,0,0}, end[]={0,1,512}, stride[]={1,1,1};
  if(!constant(3,axis,1) || !constant(7,begin,3) || !constant(8,end,3) ||
     !constant(9,stride,3) || !shape(477,2,512,125) || !shape(460,3,512,125) ||
     !shape(503,2,512,1) || !shape(145,0,1,1)) return false;
  const int vectors[]={20,19,14,13};
  for(int id:vectors)
    if(!shape(id,1,512,1) && !shape(id,2,512,1) && !shape(id,3,512,1))
      return false;

  for(int i=328;i<=353;++i) {
    const auto* op=ops->Get(i);
    const auto& nr=a.node_and_registrations[i];
    const auto* in=op->inputs();
    const auto* out=op->outputs();
    if(!nr.registration || !nr.registration->invoke || !in || !out ||
       out->size()!=1 || out->Get(0)!=i+150 || !nr.node.inputs ||
       !nr.node.outputs || nr.node.outputs->size!=1 ||
       nr.node.outputs->data[0]!=i+150 || nr.node.inputs->size!=int(in->size()))
      return false;
    for(unsigned k=0;k<in->size();++k)
      if(nr.node.inputs->data[k]!=in->Get(k)) return false;
    if(i==353) {
      const auto* s=op->builtin_options_as_StridedSliceOptions();
      if(nr.registration->builtin_code!=BuiltinOperator_STRIDED_SLICE ||
         in->size()!=4 || in->Get(0)!=502 || in->Get(1)!=7 ||
         in->Get(2)!=8 || in->Get(3)!=9 || !s || Offset(s,0) || s->begin_mask()!=5 ||
         s->end_mask()!=5 || s->shrink_axis_mask()!=2 ||
         s->new_axis_mask()!=0 || s->ellipsis_mask()!=0) return false;
      continue;
    }
    const Entry& e=tail[i-328];
    const unsigned n=e.c>=0?3:(e.b>=0?2:1);
    if(nr.registration->builtin_code!=e.code || in->size()!=n ||
       in->Get(0)!=e.a || (n>1 && in->Get(1)!=e.b) ||
       (n>2 && in->Get(2)!=e.c) || !shape(i+150,i==328?2:3,e.width,125))
      return false;
    const unsigned buf=ts->Get(i+150)->buffer();
    if(buf>=m->buffers()->size()) return false;
    const auto* stored=m->buffers()->Get(buf)->data();
    if(stored && stored->size()) return false;
    if(e.code==BuiltinOperator_MEAN) {
      const auto* opt=op->builtin_options_as_ReducerOptions();
      if(!opt || !opt->keep_dims()) return false;
    }
    if(e.code==BuiltinOperator_FULLY_CONNECTED) {
      const int depth=i==341?2048:512;
      if(!shape(e.b,2,depth,e.width)) return false;
    }
  }
  // No consumers outside the certified suffix, no other definitions.
  for(unsigned i=0;i<ops->size();++i) {
    const auto* op=ops->Get(i);
    if(!op->inputs() || !op->outputs()) return false;
    for(unsigned j=0;j<op->outputs()->size();++j) {
      const int x=op->outputs()->Get(j);
      if((internal(x) && (i<328 || i>352)) || x==3 || x==7 || x==8 || x==9 ||
         (i>=328 && (x==460 || x==477))) return false;
    }
    if(i>=328 && i<=353) continue;
    for(unsigned j=0;j<op->inputs()->size();++j)
      if(internal(op->inputs()->Get(j))) return false;
  }
  return true;
}

// Redirect only Eval metadata. Do not modify FlatBuffer dimensions, data
// pointers, allocation sizes, quantization or the prepared kernel state.
class RowViews {
 public:
  void Begin(TfLiteEvalTensor* tensors) {
    tensors_=tensors;
    if(!tensors_) return;
    for(int j=0;j<27;++j) {
      auto& t=tensors_[Id(j)];
      saved_[j]=t.dims;
      const int rank=t.dims->size;
      for(int k=0;k<=rank;++k) dims_[j][k]=k?t.dims->data[k-1]:rank;
      dims_[j][rank-1]=1;
      t.dims=reinterpret_cast<TfLiteIntArray*>(dims_[j]);
    }
  }
  void Restore() {
    if(!tensors_) return;
    for(int j=0;j<27;++j) tensors_[Id(j)].dims=saved_[j];
    tensors_=nullptr;
  }
  ~RowViews(){ Restore(); }
 private:
  static int Id(int j){ return j==0?460:476+j; }
  TfLiteEvalTensor* tensors_=nullptr;
  TfLiteIntArray* saved_[27];
  alignas(TfLiteIntArray) int dims_[27][4];
};
}  // namespace member2_cls
#endif

namespace {

const char* OpNameFromRegistration(const TfLiteRegistration* registration) {
  if (registration->builtin_code == BuiltinOperator_CUSTOM) {
    return registration->custom_name;
  } else {
    return EnumNameBuiltinOperator(BuiltinOperator(registration->builtin_code));
  }
}

}  // namespace

MicroGraph::MicroGraph(TfLiteContext* context, const Model* model,
                       MicroAllocator* allocator,
                       MicroResourceVariables* resource_variables)
    : context_(context),
      model_(model),
      allocator_(allocator),
      current_subgraph_index_(0),
      resource_variables_(resource_variables) {
  if (model != nullptr) {
    subgraphs_ = model->subgraphs();
  }
}

MicroGraph::~MicroGraph() {}

TfLiteStatus MicroGraph::InitSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      size_t init_data_size;
      const char* init_data;
      if (registration->builtin_code == BuiltinOperator_CUSTOM) {
        init_data = reinterpret_cast<const char*>(node->custom_initial_data);
        init_data_size = node->custom_initial_data_size;
      } else {
        init_data = reinterpret_cast<const char*>(node->builtin_data);
        init_data_size = 0;
      }
      if (registration->init) {
        node->user_data =
            registration->init(context_, init_data, init_data_size);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::PrepareSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      if (registration->prepare != nullptr) {
        TfLiteStatus prepare_status = registration->prepare(context_, node);
        if (prepare_status != kTfLiteOk) {
          MicroPrintf("Node %s (number %df) failed to prepare with status %d",
                      OpNameFromRegistration(registration), i, prepare_status);
          return kTfLiteError;
        }
      }
      allocator_->FinishPrepareNodeAllocations(/*node_id=*/i);
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

TfLiteStatus MicroGraph::FreeSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (size_t i = 0; i < operators_size; ++i) {
      TfLiteNode* node =
          &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
      const TfLiteRegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[i]
              .registration;
      // registration is allocated outside the interpreter, so double check to
      // make sure it's not nullptr;
      if (registration != nullptr && registration->free != nullptr) {
        registration->free(context_, node->user_data);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;

  return kTfLiteOk;
}

#if BERT_ATTENTION_ADD_SKIP

namespace member2_a10 {
using member2_qk::Int8Shape;
using member2_qk::Quant;
struct Plan { int x, z; };

// A zero RHS alone does not guarantee an identity after requantization.
// Use the INT8 ADD kernel's parameters and check all possible score bytes.
static bool Identity(const Tensor* x,const Tensor* rhs,const Tensor* out,
                     const int8_t* data,int n) {
  double a,b,c;
  int zx,zr,zo;
  if(!data || !Quant(x,a,zx) || !Quant(rhs,b,zr) || !Quant(out,c,zo)) return false;
  for(int i=0;i<n;++i) if(int(data[i])!=zr) return false;
  ArithmeticParams p{};
  p.left_shift=20;
  p.input1_offset=-zx; p.input2_offset=-zr; p.output_offset=zo;
  p.quantized_activation_min=-128; p.quantized_activation_max=127;
  const double twice=2.0*std::max(a,b), scale=twice/((1<<20)*c);
  if(!(scale>0 && scale<0.999999)) return false;
  QuantizeMultiplierSmallerThanOneExp(a/twice,&p.input1_multiplier,&p.input1_shift);
  QuantizeMultiplierSmallerThanOneExp(b/twice,&p.input2_multiplier,&p.input2_shift);
  QuantizeMultiplierSmallerThanOneExp(scale,&p.output_multiplier,&p.output_shift);
  for(int k=-128;k<=127;++k)
    if(reference_integer_ops::AddFunc(int8_t(k),int8_t(zr),p)!=k) return false;
  return true;
}

static bool Match(const Model* m,const SubGraph* g,SubgraphAllocations& a,
                  unsigned i,Plan& result) {
  const auto* ops=g->operators();
  const auto* ts=g->tensors();
  if(!ops || !ts || !m->buffers() || !g->inputs() || !g->outputs() ||
     i==0 || i>=ops->size() || ops->size()-i<3) return false;
  const int kinds[]={BuiltinOperator_MUL,BuiltinOperator_ADD,
                     BuiltinOperator_ADD,BuiltinOperator_SOFTMAX};
  int edge[3]={},rhs[2]={};
  const auto valid=[&](int v){return v>=0 && unsigned(v)<ts->size();};
  for(int j=0;j<4;++j) {
    const auto* op=ops->Get(i-1+j);
    const auto& nr=a.node_and_registrations[i-1+j];
    const auto* in=op->inputs();
    const auto* out=op->outputs();
    unsigned count=j==3?1:2;
    if(!nr.registration || !nr.registration->invoke ||
       nr.registration->builtin_code!=kinds[j] || !in || in->size()!=count ||
       !out || out->size()!=1 || !valid(out->Get(0)) || !nr.node.inputs ||
       !nr.node.outputs || nr.node.inputs->size!=int(count) ||
       nr.node.outputs->size!=1 || nr.node.outputs->data[0]!=out->Get(0)) return false;
    for(unsigned k=0;k<count;++k)
      if(!valid(in->Get(k)) || nr.node.inputs->data[k]!=in->Get(k)) return false;
    if(j && in->Get(0)!=edge[j-1]) return false;
    if(j==3) break;
    edge[j]=out->Get(0);
    if(j) {
      const auto* opt=op->builtin_options_as_AddOptions();
      if(!opt || opt->fused_activation_function()!=ActivationFunctionType_NONE) return false;
      rhs[j-1]=in->Get(1);
    }
  }
  const int dense[]={1,8,125,125}, mask[]={1,1,1,125};
  for(int j=0;j<3;++j) {
    int v=edge[j];
    const auto* s=ts->Get(v);
    if(v==rhs[0] || v==rhs[1] || !Int8Shape(s,a.tensors[v],dense,4) ||
       s->buffer()>=m->buffers()->size()) return false;
    const auto* stored=m->buffers()->Get(s->buffer())->data();
    if(stored && stored->size()) return false;
    for(int k=0;k<j;++k) if(v==edge[k]) return false;
    for(unsigned k=0;k<g->inputs()->size();++k) if(g->inputs()->Get(k)==v) return false;
    for(unsigned k=0;k<g->outputs()->size();++k) if(g->outputs()->Get(k)==v) return false;
  }
  const int r=rhs[0],s=rhs[1];
  if(!Int8Shape(ts->Get(r),a.tensors[r],mask,4) ||
     !Int8Shape(ts->Get(s),a.tensors[s],nullptr,0) ||
     ts->Get(s)->buffer()>=m->buffers()->size()) return false;
  const auto* bytes=m->buffers()->Get(ts->Get(s)->buffer())->data();
  if(!bytes || bytes->size()!=1 ||
     static_cast<const void*>(a.tensors[s].data.raw)!=static_cast<const void*>(bytes->data()))
    return false;
  for(unsigned k=0;k<g->inputs()->size();++k) if(g->inputs()->Get(k)==s) return false;
  // All three internal edges must have a single producer and consumer.
  int uses[3]={},defs[3]={};
  for(unsigned n=0;n<ops->size();++n) {
    const auto* op=ops->Get(n);
    if(!op->inputs() || !op->outputs()) return false;
    for(unsigned j=0;j<op->inputs()->size();++j)
      for(int k=0;k<3;++k) if(op->inputs()->Get(j)==edge[k]) ++uses[k];
    for(unsigned j=0;j<op->outputs()->size();++j) {
      int v=op->outputs()->Get(j);
      if(v==s) return false;
      for(int k=0;k<3;++k) if(v==edge[k]) ++defs[k];
    }
  }
  for(int k=0;k<3;++k) if(uses[k]!=1 || defs[k]!=1) return false;
  for(int j=0;j<2;++j) {
    if(!Identity(ts->Get(edge[j]),ts->Get(rhs[j]),ts->Get(edge[j+1]),
                 reinterpret_cast<const int8_t*>(a.tensors[rhs[j]].data.raw),j?1:125))
      return false;
  }
  result.x=edge[0]; result.z=edge[2];
  return true;
}
}  // namespace member2_a10

#endif
#if BERT_ATTENTION_SOFTMAX_ROWS
#if !BERT_ATTENTION_QK_SKIP || !BERT_ATTENTION_ADD_SKIP
#error A11 requires QK and ADD skipping
#endif
namespace member2_a11 {
// A5 filled all scores with one byte and A10 proved both ADDs are
// identities. Carry that proof only across these adjacent graph edges.
struct Proof {
  int mul = -1;
  int input = -1;
  size_t next = 0;

  void Filled(size_t i, int id) {
    mul = id;
    input = -1;
    next = i + 1;
  }
  void IdentityPair(size_t i, int x, int z) {
    input = (next == i && x == mul && mul >= 0) ? z : -1;
    mul = -1;
    next = i + 2;
  }
};

// Softmax reduces only the last axis. Keep the original kernel and
// quantization, then replicate its first row at the original output lifetime.
class SingleRow {
 public:
  void Begin(const Proof& proof, size_t i, const TfLiteNode& node,
             const SubGraph* g, SubgraphAllocations& a) {
    if (proof.input < 0 || i != proof.next || !node.inputs || !node.outputs ||
        node.inputs->size != 1 || node.outputs->size != 1 ||
        node.inputs->data[0] != proof.input) return;
    const int x = proof.input, y = node.outputs->data[0];
    const auto* ts = g->tensors();
    if (!ts || y < 0 || unsigned(x) >= ts->size() || unsigned(y) >= ts->size() ||
        x == y) return;
    auto& in = a.tensors[x];
    auto& out = a.tensors[y];
    const int dims[] = {1, 8, 125, 125};
    if (!member2_qk::Int8Shape(ts->Get(x), in, dims, 4) ||
        !member2_qk::Int8Shape(ts->Get(y), out, dims, 4)) return;
    const uintptr_t src = reinterpret_cast<uintptr_t>(in.data.raw);
    const uintptr_t dst = reinterpret_cast<uintptr_t>(out.data.raw);
    if ((src < dst ? dst - src : src - dst) < 125000u) return;
    in_ = &in;
    out_ = &out;
    in_dims_ = in.dims;
    out_dims_ = out.dims;
    in.dims = reinterpret_cast<TfLiteIntArray*>(row_);
    out.dims = reinterpret_cast<TfLiteIntArray*>(row_);
  }
  bool RestoreForMatch() {
    if (!in_) return false;
    in_->dims = in_dims_;
    out_->dims = out_dims_;
    return true;
  }
  void Finish(TfLiteStatus status, unsigned bytes=125000u) {
    if (!in_) return;
    in_->dims = in_dims_;
    out_->dims = out_dims_;
    in_ = nullptr;
    if (status != kTfLiteOk) return;
    char* p = out_->data.raw;
    // A uniform row is expected. Preserve exact kernel bytes even if
    // the kernel distributes the rounding residual across columns.
    int k = 1;
    while (k < 125 && p[k] == p[0]) ++k;
    if (k == 125) {
      std::memset(p + 125, static_cast<unsigned char>(p[0]), bytes - 125u);
    } else {
      for (unsigned n = 125; n < bytes; n *= 2) {
        const unsigned remaining = bytes - n;
        std::memcpy(p + n, p, n < remaining ? n : remaining);
      }
    }
    ++bert_qk::Counters().softmax_reused;
  }
  ~SingleRow() { Finish(kTfLiteError); }
 private:
  TfLiteEvalTensor* in_ = nullptr;
  TfLiteEvalTensor* out_ = nullptr;
  TfLiteIntArray* in_dims_ = nullptr;
  TfLiteIntArray* out_dims_ = nullptr;
  alignas(TfLiteIntArray) int row_[5] = {4, 1, 1, 1, 125};
};
}  // namespace member2_a11
#endif

#if BERT_ATTENTION_PV_ROWS
#if !BERT_ATTENTION_SOFTMAX_ROWS || !BERT_CLS_ONLY
#error PV row experiment requires A11 and CLS
#endif
namespace member2_pv {
// A11 has proved that every head and query has the same probability row.
// Validate the full path before reducing the first materialized tensor.
struct Plan {
  unsigned bmm = 0;
  int edge[5] = {};
  bool Match(const Model* m, const SubGraph* g, SubgraphAllocations& a,
             unsigned s) {
    const auto* ops=g->operators();
    const auto* ts=g->tensors();
    if (!ops || !ts || !m->buffers() || !g->inputs() || !g->outputs() ||
        s>=ops->size() || ops->size()-s<9) return false;
    const int codes[]={BuiltinOperator_SOFTMAX,BuiltinOperator_BATCH_MATMUL,
      BuiltinOperator_TRANSPOSE,BuiltinOperator_RESHAPE,BuiltinOperator_FULLY_CONNECTED};
    const int shape[][4]={{1,8,125,125},{1,8,125,64},{1,125,8,64},
                          {125,512},{125,512}};
    const int arity[]={1,2,2,2,3};
    const auto valid=[&](int v){return v>=0 && unsigned(v)<ts->size();};
    int aux[5]={};
    for (int j=0;j<5;++j) {
      const unsigned n=j?s+3+j:s;
      const auto* op=ops->Get(n);
      const auto& nr=a.node_and_registrations[n];
      const auto* in=op->inputs();
      const auto* out=op->outputs();
      if (!nr.registration || !nr.registration->invoke ||
          nr.registration->builtin_code!=codes[j] || !in || !out ||
          int(in->size())!=arity[j] || out->size()!=1 ||
          !nr.node.inputs || !nr.node.outputs ||
          nr.node.inputs->size!=arity[j] || nr.node.outputs->size!=1) return false;
      for (int k=0;k<arity[j];++k)
        if (!valid(in->Get(k)) || nr.node.inputs->data[k]!=in->Get(k)) return false;
      if (j && in->Get(0)!=edge[j-1]) return false;
      if (j) aux[j]=in->Get(1);
      const int v=edge[j]=out->Get(0);
      if (!valid(v) || nr.node.outputs->data[0]!=v ||
          !member2_qk::Int8Shape(ts->Get(v),a.tensors[v],shape[j],j<3?4:2))
        return false;
      for (int k=0;k<j;++k) if (edge[k]==v) return false;
      const unsigned buf=ts->Get(v)->buffer();
      if (buf>=m->buffers()->size()) return false;
      const auto* bytes=m->buffers()->Get(buf)->data();
      if (bytes && bytes->size()) return false;
      if (j==1) {
        const auto* opt=static_cast<const TfLiteBatchMatMulParams*>(nr.node.builtin_data);
        if (!opt || opt->adj_x || opt->adj_y ||
            !member2_qk::Int8Shape(ts->Get(aux[1]),a.tensors[aux[1]],shape[1],4))
          return false;
      }
    }
    const int filter[]={512,512};
    if (!member2_qk::Int8Shape(ts->Get(aux[4]),a.tensors[aux[4]],filter,2)) return false;
    const auto constant=[&](int id,const int32_t* expected,int count) {
      const auto* spec=ts->Get(id);
      const auto& t=a.tensors[id];
      if (spec->is_variable() || spec->type()!=TensorType_INT32 ||
          t.type!=kTfLiteInt32 || !t.dims || t.dims->size!=1 ||
          t.dims->data[0]!=count || spec->buffer()>=m->buffers()->size()) return false;
      const auto* b=m->buffers()->Get(spec->buffer())->data();
      return b && b->size()==sizeof(int32_t)*count &&
             static_cast<const void*>(b->data())==static_cast<const void*>(t.data.raw) &&
             std::memcmp(b->data(),expected,b->size())==0;
    };
    const int32_t perm[]={0,2,1,3}, flat[]={125,512}, inferred[]={-1,512};
    if (!constant(aux[2],perm,4) || (!constant(aux[3],flat,2) && !constant(aux[3],inferred,2))) return false;
    // Reject any extra use or redefinition of the four internal tensors.
    for (unsigned n=0;n<g->inputs()->size();++n) {
      const int v=g->inputs()->Get(n);
      if (v==aux[2] || v==aux[3]) return false;
      for (int k=0;k<5;++k) if (v==edge[k]) return false;
    }
    for (unsigned n=0;n<g->outputs()->size();++n)
      for (int k=0;k<4;++k) if (g->outputs()->Get(n)==edge[k]) return false;
    for (unsigned n=0;n<ops->size();++n) {
      const auto* op=ops->Get(n);
      if (!op->inputs() || !op->outputs()) return false;
      for (unsigned j=0;j<op->inputs()->size();++j) {
        const int v=op->inputs()->Get(j);
        for (unsigned k=0;k<4;++k)
          if (v==edge[k] && (j || n!=s+4+k)) return false;
      }
      for (unsigned j=0;j<op->outputs()->size();++j) {
        const int v=op->outputs()->Get(j);
        if (v==aux[2] || v==aux[3]) return false;
        for (unsigned k=0;k<5;++k)
          if (v==edge[k] && n!=(k?s+3+k:s)) return false;
      }
    }
    bmm=s+4;
    return true;
  }
};

// Borrow dimensions for one Eval only. The V tensor keeps all 125 keys.
// The full CLS matcher must see the original dimensions before its own Eval.
class Views {
 public:
  void Begin(Plan& p,TfLiteEvalTensor* t,unsigned i,bool cls) {
    if (!p.bmm || i<p.bmm || i>p.bmm+3) return;
    step_=i-p.bmm;
    if (step_==3 && cls) return;
    for(int j=0;j<2;++j) {
      auto& v=t[p.edge[step_+j]];
      saved_[j]=v.dims;
      tensor_[j]=&v;
      dims_[j][0]=v.dims->size;
      for(int k=0;k<v.dims->size;++k) dims_[j][k+1]=v.dims->data[k];
      const int edge=step_+j;
      dims_[j][edge<2?3:(edge==2?2:1)]=1;
      v.dims=reinterpret_cast<TfLiteIntArray*>(dims_[j]);
    }
  }
  void Finish(TfLiteStatus status) {
    if (!tensor_[0]) return;
    for (int j=0;j<2;++j) tensor_[j]->dims=saved_[j];
    tensor_[0]=nullptr;
    if (status!=kTfLiteOk) return;
    if (step_==0) ++bert_qk::Counters().pv_rows;
    if (step_!=3) return;
    // Residual ADD needs all 125 rows. Expand only after requantization.
    char* dst=tensor_[1]->data.raw;
    for (unsigned n=512;n<64000;n*=2)
      std::memcpy(dst+n,dst,n<64000-n?n:64000-n);
    ++bert_qk::Counters().projected_rows;
  }
  ~Views() { Finish(kTfLiteError); }
 private:
  int step_=0;
  TfLiteEvalTensor* tensor_[2]={};
  TfLiteIntArray* saved_[2]={};
  alignas(TfLiteIntArray) int dims_[2][5];
};
}  // namespace member2_pv
#endif

TfLiteStatus MicroGraph::InvokeSubgraph(int subgraph_idx) {
#if BERT_ATTENTION_PV_ROWS && BERT_ATTENTION_QK_SKIP
  member2_pv::Plan pv;
#endif
#if BERT_ATTENTION_SOFTMAX_ROWS && BERT_ATTENTION_QK_SKIP && BERT_ATTENTION_ADD_SKIP
  member2_a11::Proof proof;
#endif
#if BERT_CLS_ONLY
  member2_cls::RowViews views;
  bool cls=false;
#endif
#if BERT_ATTENTION_QK_SKIP
  int qk_mul=-1;
  member2_qk::Decision qk;
#endif

  int previous_subgraph_idx = current_subgraph_index_;
  current_subgraph_index_ = subgraph_idx;

  if (static_cast<size_t>(subgraph_idx) >= subgraphs_->size()) {
    MicroPrintf("Accessing subgraph %d but only %d subgraphs found",
                subgraph_idx, subgraphs_->size());
    return kTfLiteError;
  }
  uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
  for (size_t i = 0; i < operators_size; ++i) {
    TfLiteNode* node =
        &(subgraph_allocations_[subgraph_idx].node_and_registrations[i].node);
    const TfLiteRegistration* registration = subgraph_allocations_[subgraph_idx]
                                                 .node_and_registrations[i]
                                                 .registration;


#if BERT_ATTENTION_QK_SKIP
    if (qk_mul < 0 && subgraph_idx == 0 && subgraphs_->size() == 1 &&
        registration->builtin_code == BuiltinOperator_FULLY_CONNECTED) {
      member2_qk::Decision d;
      if (member2_qk::Match(model_,subgraphs_->Get(0),
                           subgraph_allocations_[0],unsigned(i),d)) {
        ++bert_qk::Counters().matched;
        if (d.constant) {
          qk=d;
          qk_mul=int(i)+7;
        }
      }
    }
    if (qk_mul >= 0) {
      ++bert_qk::Counters().skipped;
      if (int(i) < qk_mul) continue;
      // All seven producer outputs have exclusively internal consumers.
      // Write at the original MUL lifetime, preserving arena reuse.
      auto& out=subgraph_allocations_[0].tensors[qk.tensor];
      const int dims[]={1,8,125,125};
      if (int(i)!=qk_mul || registration->builtin_code!=BuiltinOperator_MUL ||
          !member2_qk::Int8Shape(subgraphs_->Get(0)->tensors()->Get(qk.tensor),
                                out,dims,4)) return kTfLiteError;
      std::memset(out.data.raw,qk.value,125000);
      allocator_->ResetTempAllocations();
      ++bert_qk::Counters().filled;
#if BERT_ATTENTION_SOFTMAX_ROWS && BERT_ATTENTION_ADD_SKIP
      proof.Filled(i, qk.tensor);
#endif
      qk_mul=-1;
      continue;
    }
#endif
#if BERT_CLS_ONLY
    if (i==328 && subgraph_idx==0 && subgraphs_->size()==1) {
      cls=member2_cls::Match(model_,subgraphs_->Get(0),subgraph_allocations_[0]);
      if(cls) views.Begin(subgraph_allocations_[0].tensors);
    }
    if(cls && i==353) {
      views.Restore();
      cls=false;
    }
    if(cls) ++bert_qk::Counters().cls_nodes;
#endif

#if BERT_ATTENTION_ADD_SKIP
    if (subgraph_idx==0 && subgraphs_->size()==1 &&
        registration->builtin_code==BuiltinOperator_ADD) {
      auto& a=subgraph_allocations_[0];
      member2_a10::Plan p{};
      if (member2_a10::Match(model_,subgraphs_->Get(0),a,unsigned(i),p)) {
        const auto* x=a.tensors[p.x].data.raw;
        auto* z=a.tensors[p.z].data.raw;
        auto& stats=bert_qk::Counters();
        // Preserve the planned Softmax input without rebinding arena pointers.
        if (x!=z) {
          std::memmove(z,x,125000u);
          ++stats.add_copies;
        }
        ++stats.add_pairs;
#if BERT_ATTENTION_SOFTMAX_ROWS && BERT_ATTENTION_QK_SKIP
        proof.IdentityPair(i, p.x, p.z);
#endif
        ++i;
        allocator_->ResetTempAllocations();
        continue;
      }
    }
#endif
// This ifdef is needed (even though ScopedMicroProfiler itself is a no-op with
// -DTF_LITE_STRIP_ERROR_STRINGS) because the function OpNameFromRegistration is
// only defined for builds with the error strings.
#if !defined(TF_LITE_STRIP_ERROR_STRINGS)
    ScopedMicroProfiler scoped_profiler(
        OpNameFromRegistration(registration),
        reinterpret_cast<MicroProfilerInterface*>(context_->profiler));
#endif

    TFLITE_DCHECK(registration->invoke);
#if BERT_ATTENTION_SOFTMAX_ROWS && BERT_ATTENTION_QK_SKIP && BERT_ATTENTION_ADD_SKIP
    member2_a11::SingleRow row;
    if (registration->builtin_code == BuiltinOperator_SOFTMAX &&
        proof.input >= 0 && i == proof.next) {
      row.Begin(proof, i, *node, subgraphs_->Get(0), subgraph_allocations_[0]);
    }
#endif
#if BERT_ATTENTION_PV_ROWS && BERT_ATTENTION_QK_SKIP
    member2_pv::Views pv_views;
    pv_views.Begin(pv,subgraph_allocations_[subgraph_idx].tensors,unsigned(i),cls);
#endif
    TfLiteStatus invoke_status = registration->invoke(context_, node);
#if BERT_ATTENTION_PV_ROWS && BERT_ATTENTION_QK_SKIP
    pv_views.Finish(invoke_status);
#endif
#if BERT_ATTENTION_SOFTMAX_ROWS && BERT_ATTENTION_QK_SKIP && BERT_ATTENTION_ADD_SKIP
#if BERT_ATTENTION_PV_ROWS
    // Eight consecutive 125-byte rows are now the packed head inputs.
    const bool compact=row.RestoreForMatch() && invoke_status==kTfLiteOk &&
        pv.Match(model_,subgraphs_->Get(0),subgraph_allocations_[0],unsigned(i));
    row.Finish(invoke_status,compact?1000u:125000u);
#else
    row.Finish(invoke_status);
#endif
#endif

    // All TfLiteTensor structs used in the kernel are allocated from temp
    // memory in the allocator. This creates a chain of allocations in the
    // temp section. The call below resets the chain of allocations to
    // prepare for the next call.
    allocator_->ResetTempAllocations();

    if (invoke_status == kTfLiteError) {
      MicroPrintf("Node %s (number %d) failed to invoke with status %d",
                  OpNameFromRegistration(registration), i, invoke_status);
      return kTfLiteError;
    } else if (invoke_status != kTfLiteOk) {
      return invoke_status;
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;
  return kTfLiteOk;
}

TfLiteStatus MicroGraph::ResetVariableTensors() {
  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    const SubGraph* subgraph = (*subgraphs_)[subgraph_idx];
    for (size_t i = 0; i < subgraph->tensors()->size(); ++i) {
      auto* tensor = subgraph->tensors()->Get(i);
      if (tensor->is_variable()) {
        size_t buffer_size;
        TF_LITE_ENSURE_STATUS(TfLiteEvalTensorByteLength(
            &subgraph_allocations_[subgraph_idx].tensors[i], &buffer_size));

        int value = 0;
        if (tensor->type() == tflite::TensorType_INT8) {
          value = tensor->quantization()->zero_point()->Get(0);
        }
        memset(subgraph_allocations_[subgraph_idx].tensors[i].data.raw, value,
               buffer_size);
      }
    }
  }
  if (resource_variables_ != nullptr) {
    resource_variables_->ResetAll();
  }

  return kTfLiteOk;
}

int MicroGraph::NumSubgraphs() { return model_->subgraphs()->size(); }

void MicroGraph::SetSubgraphAllocations(
    SubgraphAllocations* subgraph_allocations) {
  subgraph_allocations_ = subgraph_allocations;
}

size_t MicroGraph::NumSubgraphInputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->inputs()->size();
}

TfLiteEvalTensor* MicroGraph::GetSubgraphInput(int subgraph_idx,
                                               int input_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->inputs()->Get(input_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

size_t MicroGraph::NumSubgraphOutputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->outputs()->size();
}

TfLiteEvalTensor* MicroGraph::GetSubgraphOutput(int subgraph_idx,
                                                int output_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->outputs()->Get(output_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

}  // namespace tflite
