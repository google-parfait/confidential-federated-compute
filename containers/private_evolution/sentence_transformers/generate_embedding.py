# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io

from sentence_transformers import SentenceTransformer
import soundfile

# The sample rate that audio inputs must have.
_AUDIO_SAMPLE_RATE_HZ = 16000

# Bind the model lifecycle to the interpreter so we don't manage this on the C++ side.
model = None

def initialize_model(artifacts_path: str) -> bool:
  """Initialize the sentence transformer model

  Args:
    artifacts_path: Absolute path to the model artifact directory. It's expected to have multiple
    files inside the directory including the configs and weights for both the model and the tokenizer.

  Returns:
    Whether the model initialization succeeded.

  """
  global model
  if model is None:
    model =  SentenceTransformer(artifacts_path, device="cpu")
  return model is not None


def encode(input:list[str], prompt:str|None = None) -> list[list[float]]:
  """Generate embeddings for a batch of samples

  Args:
    input: a list of strings to encode.
    prompt: an optional string used to guide the embedding generation.

  Returns:
    A list of embeddings for the input strings. Each embedding is a list of float.
  """
  global model
  return model.encode(input, prompt=prompt)


def _decode_audio(audio_bytes: bytes) -> dict:
  """Decodes one 16 kHz audio clip into an audio input for SentenceTransformer.

  Args:
    audio_bytes: raw bytes of a 16 kHz audio file in any format supported by
      soundfile (e.g. Ogg/Opus, WAV, FLAC, MP3).

  Returns:
    A dict `{"audio": <1D float32 mono waveform>}` matching the multimodal
    input format of SentenceTransformer.encode().

  Raises:
    ValueError: if the audio isn't 16 kHz or has no samples.
  """
  with soundfile.SoundFile(io.BytesIO(audio_bytes)) as f:
    if f.samplerate != _AUDIO_SAMPLE_RATE_HZ:
      raise ValueError(
          f"Expected {_AUDIO_SAMPLE_RATE_HZ} Hz audio, got {f.samplerate} Hz."
      )
    samples = f.read(dtype="float32", always_2d=True)
  if samples.shape[0] == 0:
    raise ValueError("The audio has no samples.")
  # Downmix to mono.
  return {"audio": samples.mean(axis=1)}


def encode_audio(input: list[bytes]) -> list[list[float]]:
  """Generate embeddings for a batch of audio files.

  Args:
    input: a list of 16 kHz audio files to encode, each as bytes.

  Returns:
    A list of embeddings for the audio files. Each embedding is a list of float.
  """
  global model
  return model.encode([_decode_audio(f) for f in input])
