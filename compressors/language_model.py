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
#Modifications Copyright 2026 
# This file has been modified from its original version to allow flexible runtime
# routing of parameter checkpoints for High Energy Physics data validation.
#
# Key Modifications:
# 1. Implemented set_params_path() to dynamically configure the targeted weights 
#    checkpoint file during multi-tier benchmarking cycles.
# 2. Updated parameter retrieval methods (_retrieve_model_params) and compression
#    pipelines to systematically accept custom positional parameters paths.
# 3. Enhanced exception logging formats to ensure missing evaluation parameter structures 
#    report exact system tracking errors during batch grid processing routines.
# ==============================================================================

"""Implements a lossless compressor with language models (arithmetic coding)."""

from collections.abc import Iterator
import functools
import os
from typing import Callable

import haiku as hk
import numpy as np

import arithmetic_coder
import constants
import transformer
import utils


_PARAMS_PATH = 'params.npz'


def set_params_path(path: str):
    """Sets the global path for the model parameters."""
    global _PARAMS_PATH
    _PARAMS_PATH = path


def _retrieve_model_params(params_path: str = None) -> hk.Params:
    """Returns the trained model parameters.

    Args:
        params_path: Path to the .npz file. If None, uses the global _PARAMS_PATH.

    Raises:
        FileNotFoundError if the file does not exist.
    """
    path = params_path or _PARAMS_PATH
    try:
        with np.load(path, allow_pickle=True) as data:
            return {key: data[key].item() for key in data.files}
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f'You must train a model first, the parameters file {path} does not'
            ' exist yet.'
        ) from exc


def _retrieve_predict_fn(
    params: hk.Params,
) -> Callable[[np.ndarray], np.ndarray]:
    """Returns the prediction function for the trained model."""
    config = transformer.TransformerConfig(vocab_size=constants.ALPHABET_SIZE)
    model = hk.transform(
        functools.partial(transformer.transformer_decoder, config=config)
    )
    return lambda x: model.apply(params, None, x)


def compress(
    data: bytes,
    return_num_padded_bits: bool = False,
    use_slow_lossless_compression: bool = False,
    params_path: str = None,
) -> bytes | tuple[bytes, int]:
    """Compresses the `data` using arithmetic coding and a pretrained model.

    Args:
        data: The data to be compressed.
        return_num_padded_bits: Whether to return the number of zeros added to the
            encoded bitstream in order to make it byte-decodeable (i.e., divisible by
            8). Usually, this is used when the encoded data has to be decoded again.
        use_slow_lossless_compression: Whether to compute the `pdf`s for all tokens
            in the data stream in one go or separately for every proper subsequence.
        params_path: Path to the .npz parameters.

    Returns:
        The compressed data.
    """
    params = _retrieve_model_params(params_path)
    predict_fn = _retrieve_predict_fn(params)

    # Convert the data into an array of integers (representing the bytes).
    sequence_array = np.frombuffer(data, dtype=np.uint8)

    if use_slow_lossless_compression:
        log_probs = list()
        for subsequence_length in range(len(sequence_array)):
            subsequence_probs = predict_fn(
                sequence_array[None, : subsequence_length + 1]
            )
            log_probs.append(subsequence_probs[0, -1])
        log_probs = np.vstack(log_probs)
    else:
        log_probs = predict_fn(sequence_array[None])[0, ...]
    probs = np.exp(log_probs)

    output = list()
    encoder = arithmetic_coder.Encoder(
        base=constants.ARITHMETIC_CODER_BASE,
        precision=constants.ARITHMETIC_CODER_PRECISION,
        output_fn=output.append,
    )
    for pdf, symbol in zip(probs, sequence_array):
        encoder.encode(utils.normalize_pdf_for_arithmetic_coding(pdf), symbol)
    encoder.terminate()

    compressed_bits = ''.join(map(str, output))
    compressed_bytes, num_padded_bits = utils.bits_to_bytes(compressed_bits)

    if return_num_padded_bits:
        return compressed_bytes, num_padded_bits

    return compressed_bytes


def decompress(
    data: bytes,
    num_padded_bits: int = 0,
    uncompressed_length: int = constants.CHUNK_SIZE_BYTES,
    params_path: str = None,
) -> bytes:
    """Decompresses the `data` using arithmetic coding and a pretrained model.

    Args:
        data: The data to be decompressed.
        num_padded_bits: The number of zeros added to the encoded bitstream.
        uncompressed_length: The length of the original data stream (in bytes).
        params_path: Path to the .npz parameters.

    Returns:
        The decompressed data.
    """
    params = _retrieve_model_params(params_path)
    predict_fn = _retrieve_predict_fn(params)

    data_iter = iter(utils.bytes_to_bits(data, num_padded_bits=num_padded_bits))

    def _input_fn(bit_sequence: Iterator[str] = data_iter) -> int | None:
        try:
            return int(next(bit_sequence))
        except StopIteration:
            return None

    decoder = arithmetic_coder.Decoder(
        base=constants.ARITHMETIC_CODER_BASE,
        precision=constants.ARITHMETIC_CODER_PRECISION,
        input_fn=_input_fn,
    )

    sequence_array = np.empty((1,), dtype=np.uint8)
    probs = np.exp(predict_fn(sequence_array[None])[0, ...])

    for idx in range(uncompressed_length):
        token = decoder.decode(
            utils.normalize_pdf_for_arithmetic_coding(probs[idx])
        )
        sequence_array = np.insert(sequence_array, -1, token)
        probs = np.exp(predict_fn(sequence_array[None])[0, ...])

    return sequence_array[:-1].tobytes()