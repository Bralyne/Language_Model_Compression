# Copyright 2024 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Implements a lossless compressor with FLAC."""

import io
import pydub


def compress(data: bytes) -> bytes:
  """Returns data compressed with the FLAC codec.

  Args:
    data: Assumes 1 byte per sample (8-bit), 1 channel, 16kHz.
  """
  sample = pydub.AudioSegment(
      data=data,
      channels=1,
      sample_width=1,
      frame_rate=16000,
  )
  # Level 12 is the maximum compression for FLAC.
  return sample.export(
      format='flac',
      parameters=['-compression_level', '12'],
  ).read()


def decompress(data: bytes) -> bytes:
  """Decompresses `data` losslessly using the FLAC codec."""
  # Use pydub to read the FLAC file from memory
  sample = pydub.AudioSegment.from_file(io.BytesIO(data), format='flac')
  
  # Convert the 16-bit FLAC internal representation back to 8-bit 
  # to match the original input exactly.
  original_sample = sample.set_sample_width(1)
  
  return original_sample.raw_data