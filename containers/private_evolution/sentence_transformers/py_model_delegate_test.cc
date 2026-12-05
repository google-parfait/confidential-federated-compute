// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "py_model_delegate.h"

#include <pybind11/embed.h>

#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace confidential_federated_compute::sentence_transformers {
namespace {

namespace py = ::pybind11;
using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::IsNan;
using ::testing::Not;
using ::testing::SizeIs;

// The embedding dimension of the model that SaveTinyModel() creates.
constexpr int kEmbeddingDimension = 8;

// The result of PyRuntimeManager::ImportLib() in the test environment.
absl::Status import_status = absl::UnknownError("ImportLib() didn't run");

// A process can initialize Python only once, so all tests share one
// PyRuntimeManager.
class PyRuntimeEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    manager_.emplace();
    // Imports the sentence-transformers stack (torch, transformers, ...) with
    // the Python environment that ships in the container (:py_env). main.cc
    // imports on the main thread; this checks that a gRPC worker thread can
    // still be the first thread to acquire the GIL, which crashed when the GIL
    // was released with PyEval_SaveThread().
    std::thread worker([this] { import_status = manager_->ImportLib(); });
    worker.join();
  }

  void TearDown() override { manager_.reset(); }

 private:
  std::optional<PyRuntimeManager> manager_;
};

const ::testing::Environment* const kEnvironment =
    ::testing::AddGlobalTestEnvironment(new PyRuntimeEnvironment);

// Saves a small BERT model with random weights in the sentence-transformers
// format to `directory`/model, so that the test doesn't need to download one.
void SaveTinyModel(const std::string& directory) {
  py::gil_scoped_acquire gil;
  py::dict scope;
  scope["directory"] = directory;
  scope["hidden_size"] = kEmbeddingDimension;
  py::exec(R"py(
import os

from sentence_transformers import SentenceTransformer, models
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

hf_directory = os.path.join(directory, "hf")
os.makedirs(hf_directory)
vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world",
         "query", ":"]
vocab_file = os.path.join(hf_directory, "vocab.txt")
with open(vocab_file, "w") as f:
  f.write("\n".join(vocab) + "\n")
BertTokenizerFast(vocab_file).save_pretrained(hf_directory)
torch.manual_seed(0)
config = BertConfig(vocab_size=len(vocab), hidden_size=hidden_size,
                    num_hidden_layers=1, num_attention_heads=2,
                    intermediate_size=16, max_position_embeddings=32)
BertModel(config).save_pretrained(hf_directory)
transformer = models.Transformer(hf_directory, max_seq_length=16)
pooling = models.Pooling(transformer.get_word_embedding_dimension())
SentenceTransformer(modules=[transformer, pooling], device="cpu").save(
    os.path.join(directory, "model"))
)py",
           scope);
}

TEST(PyRuntimeManagerTest, ImportsLibOnWorkerThread) {
  EXPECT_THAT(import_status, IsOk());
}

// Loads a model and generates embeddings with it on a thread other than the
// one that initialized the interpreter, as the gRPC server does.
TEST(PyModelDelegateTest, GeneratesEmbeddings) {
  ASSERT_THAT(import_status, IsOk());
  const std::string directory =
      absl::StrCat(::testing::TempDir(), "tiny_model");
  SaveTinyModel(directory);

  PyModelDelegate delegate;
  bool initialized_from_missing_path = true;
  bool initialized = false;
  absl::StatusOr<std::vector<std::vector<float>>> before_initialization;
  absl::StatusOr<std::vector<std::vector<float>>> embeddings;
  absl::StatusOr<std::vector<std::vector<float>>> embeddings_with_prompt;
  std::thread worker([&] {
    initialized_from_missing_path =
        delegate.InitializeModel(absl::StrCat(directory, "/missing"));
    before_initialization =
        delegate.GenerateEmbeddings({"hello"}, std::nullopt);
    initialized = delegate.InitializeModel(absl::StrCat(directory, "/model"));
    embeddings =
        delegate.GenerateEmbeddings({"hello world", "world"}, std::nullopt);
    embeddings_with_prompt =
        delegate.GenerateEmbeddings({"hello world"}, "query: ");
  });
  worker.join();

  // Python errors are reported to the caller rather than crashing.
  EXPECT_FALSE(initialized_from_missing_path);
  EXPECT_THAT(before_initialization,
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_TRUE(initialized);
  ASSERT_THAT(embeddings, IsOk());
  ASSERT_THAT(*embeddings, SizeIs(2));
  EXPECT_THAT(*embeddings, Each(SizeIs(kEmbeddingDimension)));
  EXPECT_THAT(*embeddings, Each(Each(Not(IsNan()))));
  EXPECT_NE((*embeddings)[0], (*embeddings)[1]);

  // The prompt is prepended to the input, so the embedding changes.
  ASSERT_THAT(embeddings_with_prompt, IsOk());
  ASSERT_THAT(*embeddings_with_prompt, SizeIs(1));
  EXPECT_THAT((*embeddings_with_prompt)[0], SizeIs(kEmbeddingDimension));
  EXPECT_NE((*embeddings_with_prompt)[0], (*embeddings)[0]);
}

// Decodes audio files on a thread other than the one that initialized the
// interpreter, and passes the samples to the model. The model is replaced with
// a stub that records its inputs, because the tiny model above embeds text
// only.
TEST(PyModelDelegateTest, GeneratesAudioEmbeddings) {
  ASSERT_THAT(import_status, IsOk());
  py::gil_scoped_acquire gil;
  py::dict scope;
  py::exec(R"py(
import io

import numpy as np
import soundfile

import generate_embedding


def encode_file(samples, sample_rate, file_format, subtype):
  buffer = io.BytesIO()
  soundfile.write(buffer, samples, sample_rate, format=file_format,
                  subtype=subtype)
  return buffer.getvalue()


class StubModel:
  """Records the inputs of encode() and describes each of them."""

  def __init__(self):
    self.inputs = None

  def encode(self, inputs):
    self.inputs = inputs
    return [[float(i["audio"].size), float(i["audio"].ndim)] for i in inputs]


# One second of a 440 Hz tone.
tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(
    np.float32)
opus_mono = encode_file(tone, 16000, "OGG", "OPUS")
opus_stereo = encode_file(np.stack([tone, tone], axis=1), 16000, "OGG", "OPUS")
opus_48khz = encode_file(tone, 48000, "OGG", "OPUS")
wav = encode_file(tone, 16000, "WAV", "PCM_16")
original_model = generate_embedding.model
stub_model = StubModel()
generate_embedding.model = stub_model
)py",
           scope);
  const std::string opus_mono = scope["opus_mono"].cast<std::string>();
  const std::string opus_stereo = scope["opus_stereo"].cast<std::string>();
  const std::string opus_48khz = scope["opus_48khz"].cast<std::string>();
  const std::string wav = scope["wav"].cast<std::string>();

  PyModelDelegate delegate;
  absl::StatusOr<std::vector<std::vector<float>>> embeddings;
  absl::StatusOr<std::vector<std::vector<float>>> not_audio;
  absl::StatusOr<std::vector<std::vector<float>>> wrong_sample_rate;
  {
    py::gil_scoped_release release;
    std::thread worker([&] {
      embeddings =
          delegate.GenerateAudioEmbeddings({opus_mono, opus_stereo, wav});
      not_audio = delegate.GenerateAudioEmbeddings({"not audio \xff"});
      wrong_sample_rate = delegate.GenerateAudioEmbeddings({opus_48khz});
    });
    worker.join();
  }
  // Restore the model before any assertion can end the test.
  py::exec(R"py(
generate_embedding.model = original_model
keys_are_audio_only = all(list(i.keys()) == ["audio"] for i in stub_model.inputs)
samples_are_float32 = all(
    i["audio"].dtype == np.float32 for i in stub_model.inputs)
opus_correlation = float(np.corrcoef(stub_model.inputs[0]["audio"], tone)[0, 1])
wav_correlation = float(np.corrcoef(stub_model.inputs[2]["audio"], tone)[0, 1])
)py",
           scope);

  // All three files are decoded to one second of 16 kHz mono samples.
  ASSERT_THAT(embeddings, IsOk());
  EXPECT_THAT(*embeddings,
              ElementsAre(ElementsAre(16000, 1), ElementsAre(16000, 1),
                          ElementsAre(16000, 1)));
  EXPECT_TRUE(scope["keys_are_audio_only"].cast<bool>());
  EXPECT_TRUE(scope["samples_are_float32"].cast<bool>());
  EXPECT_GT(scope["opus_correlation"].cast<double>(), 0.99);
  EXPECT_GT(scope["wav_correlation"].cast<double>(), 0.99);

  // Files that can't be used are reported to the caller.
  EXPECT_THAT(not_audio, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(wrong_sample_rate, StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace confidential_federated_compute::sentence_transformers
