from glob import glob
import numpy as np
import torch
from utils.constants import (
    ARGS_F,
    BASE_INT_FIELD,
    CPU,
    EPOCH_LOSS_F,
    EXTRA_VARS_F,
    INPUT_MAX_MIN_DIFF,
    INPUT_MIN_X,
    INPUTS_ARCSINH,
    INPUTS_LOG10,
    INPUTS_RSS,
    INPUTS_SUM_TO_ONE,
    INPUTS_Z_SCORE_MEAN,
    INPUTS_Z_SCORE_STD,
    NORM_RANGE_ONES,
    NORM_RANGE_ONES_INPUT,
    NORM_RANGE_ONES_OUTPUT,
    NORM_STABILITY_VALUE,
    OUTPUTS_ARCSINH,
    OUTPUTS_Z_SCORE_MEAN,
    OUTPUTS_Z_SCORE_STD,
    OUTPUT_MAX_MIN_DIFF,
    OUTPUT_MIN_X,
    TRAINED_MODELS_P,
)
from utils.hdf_read_and_write import read_hdf
from utils.json import json_load
from utils.load_network import load_network
from utils.norm import (
    min_max_denorm,
    min_max_norm,
    modified_log_transform,
    sum_to_one,
    z_score_denormalize,
    z_score_normalize,
)
from utils.path import path_exists
from utils.printing_and_logging import dec_print_indent, step
from utils.stats_and_error import rss
from utils.terminate_with_message import terminate_with_message
from utils.torch_grab_device import torch_grab_device


class Model:
    def __init__(
        self,
        tag,
        epoch,
        suppress_logs=False,
        force_cpu=False,
        max_rows_per_model_call=None,
    ):

        def _step(text):
            if suppress_logs:
                return
            step(text)

        def _print(text):
            if suppress_logs:
                return
            print(text)

        _step('Loading in the trained model')

        dir_path = f'{TRAINED_MODELS_P}/{tag}'
        _print(f'Model directory path: {dir_path}')
        if not path_exists(dir_path):
            terminate_with_message(f'Directory not found: {dir_path}')

        # The epoch must be a string
        if isinstance(epoch, int):
            epoch = str(epoch)

        if epoch.lower() == 'last':
            _step('Epoch set to `last` mode, so finding last epoch')
            # The base path of the model to find the epochs within
            epoch_path_part = f'{dir_path}/epoch_'
            epoch_path_part_len = len(epoch_path_part)
            # Grab the highest epoch found
            epoch = max(
                [
                    # Chop off all the path except for the number and make it an int
                    int(path[epoch_path_part_len:])
                    # Get a glob of all epochs found
                    for path in glob(f'{epoch_path_part}[0-9]*')
                ]
            )
            _print(f'Using epoch {epoch}')
            if not suppress_logs:
                dec_print_indent()
            print()

        # Set the instance variables
        self.tag = tag
        self.epoch = epoch

        self.model_path = f'{dir_path}/epoch_{epoch}'
        _print(f'Model directory path with epoch: {self.model_path}')
        if not path_exists(self.model_path):
            terminate_with_message(f'Model not found at {self.model_path}')

        _print('Loading in the training args')
        self.training_args = json_load(f'{dir_path}/{ARGS_F}')

        _print('Loading in the extra variables')
        self.extra_vars = read_hdf(f'{dir_path}/{EXTRA_VARS_F}')

        _print('Loading in the training loss values')
        self.training_loss = np.loadtxt(
            f'{dir_path}/{EPOCH_LOSS_F}',
            skiprows=1,
            delimiter=',',
        )

        def _grab_ev_bool(arg):
            if arg in self.extra_vars:
                return bool(self.extra_vars[arg][()])
            return False

        # If either the input or output data was normalized between
        # [-1, 1] instead of [0, 1].
        self.norm_range_ones_input = _grab_ev_bool(NORM_RANGE_ONES_INPUT)
        self.norm_range_ones_output = _grab_ev_bool(NORM_RANGE_ONES_OUTPUT)
        # This is a deprecated variable.
        if _grab_ev_bool(NORM_RANGE_ONES) is True:
            self.norm_range_ones_input = True
            self.norm_range_ones_output = True
        # True if the inputs should sum to one.
        self.inputs_sum_to_one = _grab_ev_bool(INPUTS_SUM_TO_ONE)
        # The arcsinh is taken for the input values
        self.inputs_archsinh = _grab_ev_bool(INPUTS_ARCSINH)
        # The modified log10 is taken for the input values
        self.inputs_log10 = self.extra_vars.get(INPUTS_LOG10)
        # Divide by the root sum of squares
        self.inputs_rss = self.extra_vars.get(INPUTS_RSS)
        # True if any input normalization is done (other than summing to one).
        self.input_norm_done = INPUT_MIN_X in self.extra_vars
        # The arcsinh is taken for the output values
        self.outputs_arcsinh = 0
        if OUTPUTS_ARCSINH in self.extra_vars:
            self.outputs_arcsinh = self.extra_vars[OUTPUTS_ARCSINH][()]
        # The base field that will need to be subtracted off. If the field does
        # not exist, then this will just be set to None.
        self.base_field = self.extra_vars.get(BASE_INT_FIELD)
        # Values needed for z-score normalization
        self.inputs_z_score_mean = self.extra_vars.get(INPUTS_Z_SCORE_MEAN)
        self.inputs_z_score_std = self.extra_vars.get(INPUTS_Z_SCORE_STD)
        self.outputs_z_score_mean = self.extra_vars.get(OUTPUTS_Z_SCORE_MEAN)
        self.outputs_z_score_std = self.extra_vars.get(OUTPUTS_Z_SCORE_STD)

        self.network_name = self.training_args['network_name']
        _print(f'Loading in the network (`{self.network_name}`) and setting weights')
        self.device = torch_grab_device(force_cpu, suppress_logs)
        # Need to first load in the network
        self.network = load_network(self.network_name)
        self._load_model()
        # Set to evaluation mode
        self.model.eval()
        if not suppress_logs:
            dec_print_indent()
        # Max number of rows that can fit in memory at a time for a model call.
        # A value of None means there have been no memory issues so far, so as
        # many rows as needed can be passed. Sometimes, this needs to be set
        # right at the start because the process will get killed because the
        # memory consumption is too high when using the CPU.
        self.max_rows_per_model_call = max_rows_per_model_call

    def _load_model(self):
        # Init the network
        self.model = self.network().to(self.device)
        # Now, the weights can be set
        self.model.load_state_dict(
            torch.load(
                self.model_path,
                weights_only=False,
                map_location=torch.device(self.device),
            )
        )

    def change_base_field(self, base_field):
        self.base_field = base_field

    def preprocess_data(
        self,
        input_data,
        sub_basefield=False,
        sum_dims=None,
        norm_stability_constant=NORM_STABILITY_VALUE,
    ):
        if self.inputs_archsinh:
            input_data = self.arcsinh_inputs(input_data)
        if self.inputs_log10:
            input_data = self.log10_inputs(input_data)
        if self.inputs_rss:
            input_data = self.rss_norm_inputs(input_data)
        if self.inputs_z_score_std is not None:
            input_data = self.z_score_norm(input_data)
        if self.inputs_sum_to_one:
            input_data = self.sum_inputs_to_one(input_data, sum_dims)
        if sub_basefield:
            input_data = self.subtract_basefield(input_data)
        if self.input_norm_done:
            input_data = self.norm_data(input_data, norm_stability_constant)
        return input_data

    def arcsinh_inputs(self, input_data):
        return np.arcsinh(input_data)

    def log10_inputs(self, input_data):
        return modified_log_transform(input_data, alpha=self.inputs_log10[()])

    def rss_norm_inputs(self, input_data):
        return input_data / rss(input_data, -1)

    def z_score_norm(self, input_data):
        return z_score_normalize(
            input_data, self.inputs_z_score_mean, self.inputs_z_score_std
        )

    def sum_inputs_to_one(self, input_data, sum_dims=None):
        return sum_to_one(input_data, sum_dims)

    def subtract_basefield(self, input_data):
        if self.base_field is None:
            terminate_with_message('Base field not present in extra variables')
        return input_data - self.base_field

    def _grab_norm_values(self, max_min_diff_key, min_x_key):
        max_min_diff = self.extra_vars[max_min_diff_key]
        min_x = self.extra_vars[min_x_key]
        # Return scalars if global
        if len(max_min_diff.shape) == 0:
            return max_min_diff[()], min_x[()]
        return max_min_diff[:], min_x[:]

    def norm_data(
        self,
        input_data,
        norm_stability_constant=NORM_STABILITY_VALUE,
    ):
        input_max_min_diff, input_min_x = self._grab_norm_values(
            INPUT_MAX_MIN_DIFF, INPUT_MIN_X
        )
        return min_max_norm(
            input_data,
            input_max_min_diff,
            input_min_x,
            self.norm_range_ones_input,
            numerical_stability_constant=norm_stability_constant,
        )

    def denorm_data(
        self,
        output_data,
        norm_stability_constant=NORM_STABILITY_VALUE,
    ):
        if self.outputs_z_score_std is not None:
            # Each DM is normalized globally
            if len(self.outputs_z_score_std) == 2:
                outputs_1, outputs_2 = np.split(output_data, 2, axis=1)
                denorm_values = np.hstack(
                    (
                        z_score_denormalize(
                            outputs_1,
                            self.outputs_z_score_mean[0],
                            self.outputs_z_score_std[0],
                        ),
                        z_score_denormalize(
                            outputs_2,
                            self.outputs_z_score_mean[1],
                            self.outputs_z_score_std[1],
                        ),
                    )
                )
            # Each output is normalized individually
            denorm_values = z_score_denormalize(
                output_data,
                self.outputs_z_score_mean,
                self.outputs_z_score_std,
            )
        else:
            output_max_min_diff, output_min_x = self._grab_norm_values(
                OUTPUT_MAX_MIN_DIFF, OUTPUT_MIN_X
            )
            denorm_values = min_max_denorm(
                output_data,
                output_max_min_diff,
                output_min_x,
                self.norm_range_ones_output,
                numerical_stability_constant=norm_stability_constant,
            )
        if self.outputs_arcsinh != 0:
            return np.sinh(denorm_values) * self.outputs_arcsinh
        return denorm_values

    def call_model(self, data):
        # Convert from NumPy to Torch if needed
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data)

        # Data is 1D (a single row), so make it 2D
        if len(data.shape) == 1:
            data = data[None, :]

        # Split the data in to chunks
        def _split_data():
            if self.max_rows_per_model_call is None:
                return [data]
            return torch.split(data, self.max_rows_per_model_call)

        # Run a given chunk of data on the model
        def _run_model(data_chunk):
            with torch.no_grad():
                # Put the data on the correct device before calling the model
                result = self.model(data_chunk.to(self.device))
                # Concat a multi-headed output
                if isinstance(result, tuple):
                    result = torch.cat(result, axis=-1)
                return result.cpu()

        # Memory may be an issue, especially if a GPU is being used. Therefore,
        # the data may need to be split in to chunks before calling the model.
        def _inference():
            try:
                result_chunks = [_run_model(chunk) for chunk in _split_data()]
                return torch.cat(result_chunks).numpy()
            except torch.OutOfMemoryError:
                # If a memory error occurs, keep cutting the number of rows in
                # half until the model can be run in memory. If even one row
                # cannot run, then the script will terminate.
                if self.max_rows_per_model_call is None:
                    self.max_rows_per_model_call = data.shape[0] // 2
                elif self.max_rows_per_model_call <= 1:
                    if self.device != CPU:
                        print('Switching to use the CPU instead.')
                        self.max_rows_per_model_call = None
                        self.device = CPU
                        self._load_model()
                    else:
                        terminate_with_message(
                            'Model cannot fit in memory, even when using only one row'
                        )
                else:
                    self.max_rows_per_model_call //= 2
                print(
                    'Received `torch.OutOfMemoryError`, decreasing max '
                    f'number of rows to {self.max_rows_per_model_call}'
                )
                return _inference()

        return _inference()

    def __call__(self, *args, **kwargs):
        return self.call_model(*args, **kwargs)
