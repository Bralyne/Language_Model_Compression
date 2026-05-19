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
#
# Modifications Copyright 2026 Your Name
# This file has been modified from its original version to support custom High 
# Energy Physics text dataset streams.
#
# Key Modifications:
# 1. Include _DATASET, _DATASET_PATH _OUTPUT_PARAMS.
# 2. Updated train_transformer_decoder to selectively pass local/EOS file target paths
#    into the core dictionary iterators depending on the selected dataset scheme.
# 3. Modified weight export step via np.savez
# ==============================================================================

"""Trains a language model on general sequential data and physics event dataset."""

import functools
import random
import os
from typing import Any

from absl import app
from absl import flags
from absl import logging
import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm
import tree

import constants
import data_loaders
import transformer

# FLAGS (Strictly Required) 
_DATASET = flags.DEFINE_enum(
    'dataset',
    None,  # No default allowed
    data_loaders.GET_DATA_GENERATOR_FN_DICT.keys(),
    'Dataset type to use (e.g., hepmc, enwik9).',
    required=True
)
_DATASET_PATH = flags.DEFINE_string(
    'dataset_path',
    None,  # No default allowed
    'Path to the training dataset file on your disk.',
    required=True
)
_OUTPUT_PARAMS = flags.DEFINE_string(
    'output_params',
    None,  # No default allowed
    'Filename (path) where the trained .npz weights should be saved.',
    required=True
)


_TRAINING_STEPS = flags.DEFINE_integer(
    'training_steps', 20000, 'Number of batches to train on.'
)
_BATCH_SIZE = flags.DEFINE_integer(
    'batch_size', 128, 'The number of sequences in a batch.'
)


def _to_marginals(
    predictions: jax.Array,
    sequences: jax.Array,
) -> jax.Array:
  """Converts a conditional array to a marginals array."""
  true_predictions = jnp.take_along_axis(
      predictions, sequences[..., None], axis=-1
  )
  true_predictions = true_predictions[..., 0]  # Shape (B, T).
  return jnp.sum(true_predictions, axis=1)  # Shape (B,).


def _make_loss_fn(model: hk.Transformed) -> Any:
  """Returns the loss function for update_parameters."""

  def loss_fn(
      params: hk.Params,
      sequences: jax.Array,
  ) -> jnp.float32:
    """Returns the loss for the model and the last state."""
    conditionals = model.apply(
        params=params,
        targets=sequences,
        rng=None,
    )
    marginals = _to_marginals(conditionals, sequences)
    return -jnp.mean(marginals)

  return loss_fn


@functools.partial(
    jax.jit, static_argnames=('optimizer', 'grad_fn', 'normalize_gradients')
)
def _update_parameters(
    params: hk.Params,
    opt_state: optax.OptState,
    sequences: jax.Array,
    grad_fn: Any,
    optimizer: optax.GradientTransformation,
    normalize_gradients: bool = True,
) -> tuple[hk.Params, optax.OptState, dict[str, Any]]:
  """Returns updated params and extra logs."""
  loss, grad = grad_fn(params, sequences)
  if normalize_gradients:
    length_sequence = float(sequences.shape[1])
    grad = tree.map_structure(lambda x: x / length_sequence, grad)
  updates, new_opt_state = optimizer.update(grad, opt_state)
  new_params = optax.apply_updates(params, updates)

  log_dict = {
      'loss': loss,
      'grad_norm_unclipped': optax.global_norm(grad),
  }

  return new_params, new_opt_state, log_dict


def train_transformer_decoder(
    training_steps: int,
    log_every: int,
    batch_size: int,
    dataset_name: str,
    dataset_path: str,
    sequence_length: int = constants.CHUNK_SIZE_BYTES,
    use_tqdm: bool = True,
) -> tuple[hk.Params, float]:
  """Trains a language model on specified data."""
  config = transformer.TransformerConfig(vocab_size=constants.ALPHABET_SIZE)
  model = hk.transform(
      functools.partial(transformer.transformer_decoder, config=config)
  )

  # Fetch data using the generalized iterator
  logging.info(f'Loading data from {dataset_path}...')
  
  iterator_fn = data_loaders.GET_DATA_GENERATOR_FN_DICT[dataset_name]
  
  # Check if the iterator needs a file_path 
  if dataset_name == 'hepmc':
      data_generator = iterator_fn(
          num_chunks=constants.NUM_CHUNKS,
          sequence_length=sequence_length,
          file_path=dataset_path
      )
  else:
      data_generator = iterator_fn(
          num_chunks=constants.NUM_CHUNKS,
          sequence_length=sequence_length
      )
      
  dataset = list(data_generator)

  def fetch_random_batch() -> np.ndarray:
    batch_list = random.choices(dataset, k=batch_size)
    batch_list = [np.frombuffer(seq, dtype=np.uint8) for seq in batch_list]
    return np.array(batch_list, dtype=np.uint8)

  # Initialize parameters.
  dummy_batch = fetch_random_batch()
  rng = jax.random.PRNGKey(0)

  # Initial weights setup
  logging.info('Initializing model from scratch.')
  params = model.init(rng, dummy_batch)

  # Make gradient function.
  loss_fn = _make_loss_fn(model)
  grad_fn = jax.value_and_grad(loss_fn, has_aux=False)

  # Make optimizer.
  optimizer = optax.adam(learning_rate=1e-4)
  opt_state = optimizer.init(params)

  logging.info('Initialization done, starting training...')
  last_loss = 0.0
  for step in tqdm.trange(training_steps, disable=not use_tqdm):
    batch = fetch_random_batch()

    params, opt_state, logs = _update_parameters(
        params=params,
        opt_state=opt_state,
        sequences=batch,
        grad_fn=grad_fn,
        optimizer=optimizer,
    )
    if log_every > 0 and step % log_every == 0:
      logging.info(
          'Step %d, Loss %f, Grad norm %f',
          step,
          logs['loss'],
          logs['grad_norm_unclipped'],
      )
    last_loss = logs['loss']

  return params, last_loss


def main(_) -> None:
  """Trains a language model and saves the parameters."""
  
  # Extra manual safety check for file existence
  if not os.path.exists(_DATASET_PATH.value):
      raise FileNotFoundError(f"CRITICAL: The dataset file at '{_DATASET_PATH.value}' was not found.")

  params, loss = train_transformer_decoder(
      training_steps=_TRAINING_STEPS.value,
      log_every=10,
      batch_size=_BATCH_SIZE.value,
      dataset_name=_DATASET.value,
      dataset_path=_DATASET_PATH.value,
      sequence_length=constants.CHUNK_SIZE_BYTES,
  )
  logging.info('Final loss: %f', loss)

  np.savez(_OUTPUT_PARAMS.value, **params)
  logging.info(f'SUCCESS: Parameters saved in file {_OUTPUT_PARAMS.value}')


if __name__ == '__main__':
  app.run(main)