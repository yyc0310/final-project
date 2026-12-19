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


#include "bert_a5_qk_stats.h"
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

TfLiteStatus MicroGraph::InvokeSubgraph(int subgraph_idx) {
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
      qk_mul=-1;
      continue;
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
    TfLiteStatus invoke_status = registration->invoke(context_, node);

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
