"""
This script trains a neural network model.

Portions of the code from this file are adapted from:
    https://pytorch.org/tutorials/beginner/introyt/trainingyt.html

The training and validation dataset must have their inputs pre-normalized.
"""

from time import time

import numpy as np
import torch
from loss_functions.jacobian_ef import JacobianEF
from loss_functions.landman_rms import LandmanRMS
from loss_functions.weighted_mae import WeightedMAE
from loss_functions.weighted_two_dms import WeightedTwoDMs
from utils.cli_args import save_cli_args
from utils.constants import (
    CHOLESKY_L,
    EPOCH_LOSS_F,
    EXTRA_VARS_F,
    INPUTS_Z_SCORE_MEAN,
    INPUTS_Z_SCORE_STD,
    LEARNING_RATES_F,
    MEAN,
    OPTIMIZERS,
    OUTPUT_MASK,
    OUTPUT_P,
    OUTPUTS_Z_SCORE_MEAN,
    OUTPUTS_Z_SCORE_STD,
    PROC_DATA_P,
    STD,
    TAG_LOOKUP_F,
    TRAINED_MODELS_P,
)
from utils.group_data_from_list import group_data_from_list
from utils.hdf_read_and_write import read_hdf
from utils.json import json_load, json_write
from utils.load_network import load_network
from utils.load_raw_sim_data import raw_sim_data_chunk_paths
from utils.model import Model
from utils.path import copy_files, delete_dir, delete_file, make_dir, path_exists
from utils.printing_and_logging import (
    dec_print_indent,
    inc_print_indent,
    step,
    step_ri,
    title,
)
from utils.response_matrix import ResponseMatrix
from utils.shared_argparser_args import shared_argparser_args
from utils.terminate_with_message import terminate_with_message
from utils.torch_grab_device import torch_grab_device
from utils.torch_hdf_ds_loader import DSLoaderHDF


def model_train_parser(subparsers):
    subparser = subparsers.add_parser(
        'model_train',
        help='train a new model',
    )
    subparser.set_defaults(main=model_train)
    subparser.add_argument(
        'tag',
        help='unique tag given to this model under which epochs will be saved',
    )
    subparser.add_argument(
        'training_ds',
        help='name of the training dataset',
    )
    subparser.add_argument(
        'validation_ds',
        help='name of the validation dataset',
    )
    shared_argparser_args(subparser, ['network_name'])
    subparser.add_argument(
        'loss',
        type=str.lower,
        help='loss function to use',
    )
    subparser.add_argument(
        'optimizer',
        type=str.lower,
        choices=OPTIMIZERS.keys(),
        help='optimizer function to use',
    )
    subparser.add_argument(
        'learning_rate',
        type=float,
        help='learning rate of the optimizer',
    )
    subparser.add_argument(
        'epochs',
        type=int,
        help='total number of epochs to train for',
    )
    subparser.add_argument(
        '--batch-size',
        type=int,
        default=128,
        help='number of samples per batch',
    )
    subparser.add_argument(
        '--disable-shuffle',
        action='store_true',
        help='do not shuffle data at the start of each epoch',
    )
    subparser.add_argument(
        '--drop-last',
        action='store_true',
        help='drop the last incomplete batch for each epoch if there is one',
    )
    subparser.add_argument(
        '--overwrite-existing',
        action='store_true',
        help='if existing model with tag, delete before training',
    )
    subparser.add_argument(
        '--network-params',
        nargs='+',
        help=(
            'pass params to the network; two values expected for each '
            'group: name, value'
        ),
    )
    subparser.add_argument(
        '--optimizer-params',
        nargs='+',
        help=(
            'pass params to the optimizer; three values expected for each '
            'group: name, value, type (0 - str, 1 - float, 2 - int, '
            '3 - bool); these values are only applied to the '
            'first optimizer group'
        ),
    )
    subparser.add_argument(
        '--optimizer-params-all-groups',
        nargs='+',
        help=(
            'pass params to the optimizer; three values expected for each '
            'group: name, value, type (0 - str, 1 - float, 2 - int, '
            '3 - bool); these values are applied to each optimizer group'
        ),
    )
    subparser.add_argument(
        '--optimizer-one-d-group-weight-decay',
        type=float,
        help=(
            'apply a separate weight decay to all 1D parameters; the value '
            'passed should specify the weight decay'
        ),
    )
    subparser.add_argument(
        '--optimizer-manual-group-weight-decay',
        nargs='+',
        help=(
            'apply a separate weight decay to all parameters which have a '
            'partial substring match to one of the passed values; values '
            'expected: weight decay, *partial parameter names; this '
            'argument will override any shared parameters from the '
            '`--optimizer-one-d-group-weight-decay` argument'
        ),
    )
    subparser.add_argument(
        '--loss-params',
        nargs='+',
        help=(
            'pass params to the loss function; two values expected for each '
            'group: name, value; types determined by loss function'
        ),
    )
    subparser.add_argument(
        '--multi-headed-output',
        type=int,
        help=(
            'the architecture has multiple output heads; the value passed '
            'should specify the number of output heads; each output head '
            'must be equal in size; this affects the loss function'
        ),
    )
    subparser.add_argument(
        '--treat-multiheaded-as-single',
        action='store_true',
        help=(
            'should be used with the `--multi-headed-output`; the loss '
            'function will be called with output heads concat together'
        ),
    )
    subparser.add_argument(
        '--multi-headed-scaled-loss',
        type=float,
        nargs='+',
        help='scale the loss of each head in a multi-headed output',
    )
    subparser.add_argument(
        '--divide-by-std-before-loss',
        action='store_true',
        help='divide the values by the std before calling the loss function',
    )
    subparser.add_argument(
        '--add-secondary-loss-function',
        nargs='+',
        help=(
            'call a secondary loss function; if there are multiple output '
            'heads, then the outputs will be concatenated before calling '
            'the secondary loss function; the secondary loss will be added '
            'to the first loss; values expected: name of the custom loss '
            'function, *[arg name, arg value]; arg types determined by the '
            'loss function'
        ),
    )
    subparser.add_argument(
        '--early-stopping',
        type=int,
        metavar='n',
        help=(
            'stop training if performance does not improve after n epochs, '
            'this is based on the validation loss'
        ),
    )
    subparser.add_argument(
        '--lr-auto-annealing',
        nargs='+',
        type=float,
        help=(
            'auto change the learning rate when progress begins to plateau; '
            'the initial learning rate is taken from the '
            '`learning_rate` arg; the learning rate is reduced each time '
            'the `early_stopping` arg is met; variables that should be '
            'passed: final learning rate, learning rate divide factors that '
            'should be iterated through'
        ),
    )
    subparser.add_argument(
        '--lr-warmup',
        nargs='+',
        type=float,
        help=(
            'each passed value specifies the learning rate for the '
            'corresponding training epoch (starting from epoch 0); '
            'if the first value is a zero, then four argument should be '
            'passed: 0, starting lr, ending lr, number of epochs'
        ),
    )
    subparser.add_argument(
        '--loss-improvement-threshold',
        type=float,
        help='threshold to determine if loss has improved',
    )
    subparser.add_argument(
        '--use-cosine-annealing-lr-scheduler',
        nargs=3,
        type=float,
        help=(
            'use the Cosine Annealing learning rate scheduler - this starts '
            'with a linear warm up (same as the `--lr-warmup` argument); '
            'three parameters expected: warmup epoch count, starting '
            'learning rate for warmup, final learning rate after annealing; '
            'the `learning_rate` parameter specifies the max, peak learning '
            'rate; the `epochs` parameter specifies the number of epochs'
        ),
    )
    subparser.add_argument(
        '--use-cosine-annealing-wr-lr-scheduler',
        nargs=3,
        type=float,
        help=(
            'use the Cosine Annealing with warm restarts learning rate '
            'scheduler - no warm up is used; three parameters expected: '
            'the length of the first cycle, the length multiplier per cycle, '
            'and the final learning rate after annealing in each cycle; '
            'the `learning_rate` parameter specifies the max, peak learning '
            'rate; the `epochs` parameter specifies the number of epochs'
        ),
    )
    subparser.add_argument(
        '--use-cosine-annealing-tail',
        nargs=2,
        type=float,
        help=(
            'for use with the `--use-cosine-annealing-lr-schedule` argument '
            '(will not work with the warm restarts version); adds a tail '
            'to the learning rate scheduler; two arguments expected: '
            'number of Cosine Annealing epochs, final learning rate'
        ),
    )
    subparser.add_argument(
        '--use-modified-cosine-annealing-lr-scheduler',
        nargs=5,
        type=float,
        help=(
            'use a modified Cosine Annealing learning rate scheduler which '
            'is basically two separate curves stuck together, the idea is '
            'to allow for a longer decay at the end; this curve starts with '
            'a linear warmup (same as the `--lr-warmup` argument); '
            'five parameters expected: warmup epoch count, starting '
            'learning rate for warmup, final learning rate after annealing'
            '(at the end of the second curve), total number of epochs in '
            'the first curve, transition epoch from the first curve; '
            'the `learning_rate` parameter specifies the max, peak learning '
            'rate; the `epochs` parameter specifies the number of epochs'
        ),
    )
    subparser.add_argument(
        '--use-one-cycle-lr-scheduler',
        action='store_true',
        help=(
            'use the One Cycle learning rate scheduler; all defaults used; '
            'the `learning_rate` parameter specifies the max, peak learning '
            'rate; the `epochs` parameter specifies the number of epochs'
        ),
    )
    subparser.add_argument(
        '--use-one-cycle-lr-scheduler-pct-start',
        type=float,
        help=(
            'for use with the `--use-one-cycle-lr-scheduler` argument; '
            'value for the `pct_start` param'
        ),
    )
    subparser.add_argument(
        '--set-fixed-epoch-for-val-loss',
        type=int,
        help=(
            'before calculating the validation loss, set the epoch inside '
            'the loss function to the specified epoch'
        ),
    )
    subparser.add_argument(
        '--inject-input-noise',
        nargs=3,
        help=(
            'inject noise randomly into the inputs; three arguments '
            'expected: tag of raw dataset containing `mean` and `std` '
            'tables, probablity of adding noise to a given row, '
            'sigma clipping value; currently, the input noise is only '
            'added to the training data, NOT the validation data'
        ),
    )
    subparser.add_argument(
        '--inject-input-noise-corr',
        action='store_true',
        help=(
            'must still be called with the `--inject-input-noise-corr` '
            'argument; inject correlated noise instead of individual '
            'noise on each input'
        ),
    )
    subparser.add_argument(
        '--clip-gradient-norm',
        type=float,
        help=('clip the gradient norm to the specified value; defaults to no clipping'),
    )
    subparser.add_argument(
        '--max-threads',
        type=int,
        help='limit the number of threads PyTorch can use',
    )
    subparser.add_argument(
        '--init-weights',
        nargs=2,
        metavar=('[pretrained model tag]', '[pretrained model epoch]'),
        help=(
            'init the weights from a pretrained model, the network '
            'structure must be the same'
        ),
    )
    subparser.add_argument(
        '--init-weights-pad',
        nargs='*',
        help=(
            'should be used with the `--init-weights` argument; groups of '
            'two params expected: layer name, desired padded shape; the '
            'desired shape will be padded with zeros'
        ),
    )

    subparser.add_argument(
        '--init-weights-pad-kaiming',
        nargs='*',
        help=(
            'should be used with the `--init-weights` argument; groups of '
            'three params expected: layer name, desired padded shape, '
            'slope; the desired shape will be padded with kaiming uniform'
        ),
    )
    subparser.add_argument(
        '--init-layer-value-zero',
        nargs='+',
        help=(
            'should be used with the `--init-weights` argument; groups of '
            'two params expected: layer name, desired shape; the desired '
            'shape will be created with zeros'
        ),
    )
    subparser.add_argument(
        '--init-layer-value-constant',
        nargs='+',
        help=(
            'should be used with the `--init-weights` argument; groups of '
            'three params expected: layer name, desired shape, fill value; '
            'the desired shape will be created with the fill value'
        ),
    )
    subparser.add_argument(
        '--init-layer-value-scaled-kaiming',
        nargs='+',
        help=(
            'should be used with the `--init-weights` argument; groups of '
            'two params expected: layer name, scale; the layer will be '
            'overwritten with (scale * kaiming uniform)'
        ),
    )
    subparser.add_argument(
        '--init-weights-select',
        nargs='+',
        metavar=('[pretrained model tag], [pretrained model epoch], *[layer name]'),
        help=(
            'init the weights from a pretrained model; each layer name '
            'listed will be checked if it is contained within a layer from '
            'the models state dict, if it is, then the layer will be used'
        ),
    )
    subparser.add_argument(
        '--init-weights-kaiming-normal',
        nargs='+',
        metavar='[slope], *[layer names]',
        help=(
            'init the weights in the given layer names with the Kaiming '
            'normal distribution; params expected: slope, *layer names; '
            'this is to use LeakyRelu activations with different slopes; '
            'the layers being specified must be `Linear` layers'
        ),
    )
    subparser.add_argument(
        '--init-weights-kaiming-normal-simple',
        nargs='+',
        metavar='[slope], *[base layer names]',
        help=(
            'the same as the `--init-weights-kaiming-normal` argument, '
            'except with simplified functionality; params expected: slope, '
            '*base layer names; all `Linear` layers in a given base layer '
            'will be set to init with the kaiming distribution'
        ),
    )
    subparser.add_argument(
        '--use-kaiming-fan-in',
        action='store_true',
        help='use fan in for kaiming weight initalization instead of fan out',
    )
    subparser.add_argument(
        '--init-weights-kaiming-uniform',
        nargs='+',
        metavar='[slope], *[base layer names]',
        help=(
            'the same as the `--init-weights-kaiming-normal-simple` '
            'argument, except with a uniform instead of normal distribution '
            'and fan in; params expected: slope, *base layer names; all '
            '`Linear` layers in a given base layer will be set to init '
            'with the kaiming distribution'
        ),
    )
    subparser.add_argument(
        '--init-weights-bn-zero',
        nargs='+',
        help=(
            'inits a BatchNorm layer to have a weight of 0; only layer '
            'names that contain the subtrings passed will be effected'
        ),
    )
    subparser.add_argument(
        '--transfer-learning-train-layers',
        nargs='+',
        help='freeze all layers, except passed layers, during training',
    )
    subparser.add_argument(
        '--transfer-learning-batchnorm',
        action='store_true',
        help=(
            'can be used with the `--transfer-learning-train-layers` arg '
            'to unfreeze all `BatchNorm2d` layers'
        ),
    )
    subparser.add_argument(
        '--use-output-mask',
        action='store_true',
        help=(
            'use an output mask to only take the loss of the selected '
            'output pixels; this mask must be in the extra variables from '
            'the training data (created during preprocessing); this is '
            'currently only supported for MAE and MSE loss'
        ),
    )
    subparser.add_argument(
        '--use-rm-weights-for-layer',
        nargs=3,
        help=(
            'init the weights in a layer to the values of an RM; '
            'three params expected: RM name, layer name, scaling factor'
        ),
    )
    subparser.add_argument(
        '--use-norm-values-for-layers',
        nargs='*',
        help=(
            'init the values in one or more layers to norm values; '
            'two params expected for each layer: table name and layer name'
        ),
    )
    subparser.add_argument(
        '--quit-after-loading-rm',
        action='store_true',
        help=(
            'will quit after setting the weights in a layer with RM values; '
            'must be used with the `--use-rm-weights-for-layer` arg'
        ),
    )
    subparser.add_argument(
        '--disable-tag-lookup',
        action='store_true',
        help='do not write to the tag lookup file',
    )
    subparser.add_argument(
        '--save-learning-rates',
        action='store_true',
        help='write the learning rate at every epoch to a file',
    )
    subparser.add_argument(
        '--fix-seed',
        type=int,
        help='fix the seed value for reproducible results',
    )
    shared_argparser_args(subparser, ['force_cpu'])
    epoch_save_group = subparser.add_mutually_exclusive_group()
    epoch_save_group.add_argument(
        '--epoch-save-steps',
        type=int,
        metavar='n',
        help='every n epochs and the most recent epoch will be saved',
    )
    epoch_save_group.add_argument(
        '--only-best-epoch',
        action='store_true',
        help=('only the best epoch as based on the validation dataset will be saved'),
    )


def model_train(cli_args):
    title('Model train script')

    fix_seed = cli_args['fix_seed']
    if fix_seed:
        step_ri('Fixing the seed')
        print(f'Seed value: {fix_seed}')
        np.random.seed(fix_seed)
        torch.manual_seed(fix_seed)
        torch.cuda.manual_seed(fix_seed)

    INF_VAL = float('inf')

    max_threads = cli_args['max_threads']
    if max_threads:
        step_ri('Limiting available PyTorch threads')
        torch.set_num_threads(max_threads)
        print(f'Set to {max_threads} threads')

    step_ri('Creating the new model directory')
    tag = cli_args['tag']
    print(f'Tag: {tag}')
    output_model_path = f'{TRAINED_MODELS_P}/{tag}'
    if cli_args['overwrite_existing']:
        print('Deleting old model if one exists')
        delete_dir(output_model_path)
    make_dir(output_model_path)

    step_ri('Loading in the training and validation datasets')

    def _fetch_loader(arg):
        return DSLoaderHDF(cli_args[arg])

    train_dataset = _fetch_loader('training_ds')
    validation_dataset = _fetch_loader('validation_ds')

    step_ri('Copying over the extra variables from the training dataset')
    train_ds_tag = cli_args['training_ds']
    output_extra_vars_path = f'{output_model_path}/{EXTRA_VARS_F}'
    copy_files(f'{PROC_DATA_P}/{train_ds_tag}/{EXTRA_VARS_F}', output_extra_vars_path)

    step_ri('Loading in the extra variables')
    extra_variables = read_hdf(output_extra_vars_path)

    step_ri('Saving all CLI args')
    save_cli_args(output_model_path, cli_args, 'model_train')

    step_ri('Creating the torch `DataLoader` for training and validation')
    batch_size = cli_args['batch_size']
    drop_last = cli_args.get('drop_last', False)
    shuffle = not cli_args.get('disable_shuffle', False)
    print(f'Batch size: {batch_size}')
    print(f'Drop last: {drop_last}')
    print(f'Shuffle: {shuffle}')
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        shuffle=shuffle,
    )
    print('Validation dataset will not shuffle')
    validation_loader = torch.utils.data.DataLoader(
        validation_dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        shuffle=False,
    )

    step_ri('Grabbing the device')
    device = torch_grab_device(cli_args.get('force_cpu'))

    step_ri('Loading the network')
    network_params_dict = {}
    network_params = cli_args.get('network_params')
    if network_params is not None:
        print('Setting network params:')
        network_params_dict = {
            key: val for key, val in group_data_from_list(network_params, 2)
        }
        print(network_params_dict)
    network_name = cli_args['network_name']
    model = load_network(network_name)(**network_params_dict).to(device)
    print(model)

    init_weights = cli_args.get('init_weights')
    if init_weights is not None:
        step_ri('Initializing weights from trained model')
        print(f'Trained model: {init_weights[0]}, Epoch: {init_weights[1]}')
        pt_model = Model(*init_weights, suppress_logs=True).model
        state_dict = pt_model.state_dict()

        def _str_to_target_shape(val):
            return [int(v) for v in val.split(',')]

        init_weights_pad = cli_args.get('init_weights_pad')
        if init_weights_pad is not None:
            print('Padding certain layers with zeros')
            for layer_name, target_shape in group_data_from_list(init_weights_pad, 2):
                layer_data = state_dict[layer_name]
                orig_shape = layer_data.shape
                target_shape = _str_to_target_shape(target_shape)
                print(f'{layer_name}: {orig_shape} -> {target_shape}')
                padding = []
                # The padding works from the last dimension backwards
                for pad in zip(reversed(orig_shape), reversed(target_shape)):
                    padding.extend([0, pad[1] - pad[0]])
                state_dict[layer_name] = torch.nn.functional.pad(layer_data, padding)
        init_weights_pad_kaiming = cli_args.get('init_weights_pad_kaiming')
        if init_weights_pad_kaiming is not None:
            print('Padding certain layers with kaiming uniform')
            for layer_name, target_shape, slope in group_data_from_list(
                init_weights_pad_kaiming, 3
            ):
                orig_layer_data = state_dict[layer_name]
                orig_shape = orig_layer_data.shape
                target_shape = _str_to_target_shape(target_shape)
                print(f'{layer_name}: {orig_shape} -> {target_shape}, slope {slope}')
                new_layer_data = torch.empty(
                    target_shape,
                    dtype=orig_layer_data.dtype,
                )
                torch.nn.init.kaiming_uniform_(
                    new_layer_data,
                    a=float(slope),
                    nonlinearity='leaky_relu',
                )
                slices = tuple(slice(0, dim) for dim in orig_shape)
                new_layer_data[slices] = orig_layer_data
                state_dict[layer_name] = new_layer_data
        init_layer_value_zero = cli_args.get('init_layer_value_zero')
        if init_layer_value_zero is not None:
            print('Adding new layers set to zero')
            for layer_name, target_shape in group_data_from_list(
                init_layer_value_zero, 2
            ):
                target_shape = _str_to_target_shape(target_shape)
                target_shape = list(reversed(target_shape))
                print(f'{layer_name}: {target_shape}')
                state_dict[layer_name] = torch.zeros(target_shape)
        init_layer_value_constant = cli_args.get('init_layer_value_constant')
        if init_layer_value_constant is not None:
            print('Adding new layers set to constant value')
            for layer_name, target_shape, fill_value in group_data_from_list(
                init_layer_value_constant, 3
            ):
                target_shape = _str_to_target_shape(target_shape)
                target_shape = list(reversed(target_shape))
                print(f'{layer_name}: {target_shape}, fill {fill_value}')
                state_dict[layer_name] = torch.full(target_shape, float(fill_value))
        scaled_kaiming = cli_args.get('init_layer_value_scaled_kaiming')
        if scaled_kaiming is not None:
            print('Setting layers to scaled Kaiming')
            for layer_name, scale in group_data_from_list(scaled_kaiming, 2):
                print(f'{layer_name}: {scale}')
                torch.nn.init.kaiming_uniform_(
                    state_dict[layer_name], nonlinearity='linear'
                )
                state_dict[layer_name].mul_(float(scale))
        model.load_state_dict(state_dict)

    init_weights_select = cli_args.get('init_weights_select')
    if init_weights_select is not None:
        step_ri('Initializing some weights from trained model')
        model_tag, model_epoch, *pt_layers = init_weights_select
        print(f'Trained model: {model_tag}, Epoch: {model_epoch}')
        pt_model = Model(model_tag, model_epoch, suppress_logs=True).model
        # Grab the state from the pretrained model
        pt_state = pt_model.state_dict()
        # The state for the new model that will be trained
        model_state = model.state_dict()
        for k, v in pt_state.items():
            for layer in pt_layers:
                # If the passed layer's name is contained in the new layer's
                # name then use its data
                if layer in k:
                    print(f'Init weights for {k}')
                    model_state[k] = v
                    break
        # Set the new state
        model.load_state_dict(model_state)

    use_kaiming_normal = cli_args.get('init_weights_kaiming_normal')
    use_kaiming_normal_v2 = cli_args.get('init_weights_kaiming_normal_simple')
    use_kaiming_fan_in = cli_args['use_kaiming_fan_in']
    if use_kaiming_normal is not None or use_kaiming_normal_v2 is not None:
        step_ri('Using Kaiming normal distribution to init weights')
        slope, *layer_names = use_kaiming_normal or use_kaiming_normal_v2
        print(f'Slope: {slope}')
        if use_kaiming_fan_in:
            fan_mode = 'fan_in'
            print('Will use fan in')
        else:
            fan_mode = 'fan_out'
            print('Will use fan out')
        for name, module in model.named_modules():
            name_to_check = name
            # For the simplified version, look at the first part of the name
            if use_kaiming_normal_v2 is not None:
                name_to_check = name.split('.')[0]
            if name_to_check in layer_names and isinstance(module, torch.nn.Linear):
                print(f'Layer: {name}')
                torch.nn.init.kaiming_normal_(
                    module.weight,
                    a=float(slope),
                    mode=fan_mode,
                    nonlinearity='leaky_relu',
                )

    init_weights_kaiming_uniform = cli_args.get('init_weights_kaiming_uniform')
    if init_weights_kaiming_uniform is not None:
        step_ri('Using Kaiming uniform distribution (fan in) to init weights')
        slope, *layer_names = init_weights_kaiming_uniform
        print(f'Slope: {slope}')
        for name, module in model.named_modules():
            # Look at the first part of the name
            name_to_check = name.split('.')[0]
            if name_to_check in layer_names and isinstance(module, torch.nn.Linear):
                print(f'Layer: {name}')
                torch.nn.init.kaiming_uniform_(
                    module.weight,
                    a=float(slope),
                    mode='fan_in',
                    nonlinearity='leaky_relu',
                )

    init_weights_bn_zero = cli_args.get('init_weights_bn_zero')
    if init_weights_bn_zero is not None:
        step_ri('Zeroing out weights in BatchNorm layers')
        print(f'Layers must contain substrings: {init_weights_bn_zero}')
        for name, module in model.named_modules():
            if any(substr in name for substr in init_weights_bn_zero):
                bn_types = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)
                if isinstance(module, bn_types):
                    print(f'Layer: {name}')
                    torch.nn.init.constant_(module.weight, 0)

    transfer_learn_layers = cli_args.get('transfer_learning_train_layers')
    if transfer_learn_layers:
        step_ri('Preparing network for transfer learning')

        def _set_param_grad(params, val):
            for param in params:
                param.requires_grad = val

        print('Freezing all layers by default')
        _set_param_grad(model.parameters(), False)
        unfreeze_batchnorm = cli_args.get('transfer_learning_batchnorm')
        if unfreeze_batchnorm:
            print('Unfreezing all BatchNorm2d layers')
        print(f'Unfreezing select layers: {transfer_learn_layers}')
        for name, module in model.named_modules():
            is_batch_norm = unfreeze_batchnorm and isinstance(
                module, torch.nn.BatchNorm2d
            )
            is_unfrozen_layer = name in transfer_learn_layers
            if is_batch_norm or is_unfrozen_layer:
                _set_param_grad(module.parameters(), True)
        step('Layer frozen status')
        for name, param in model.named_parameters():
            frozen_str = 'Unfrozen' if param.requires_grad else 'Frozen'
            print(f'Layer: {name} - {frozen_str}')
        dec_print_indent()

    use_rm_weights_for_layer = cli_args.get('use_rm_weights_for_layer')
    if use_rm_weights_for_layer:
        step_ri('Initializing weights for layer with RM')
        rm_name = use_rm_weights_for_layer[0]
        layer_name = use_rm_weights_for_layer[1]
        scaling_factor = float(use_rm_weights_for_layer[2])
        print(f'RM: {rm_name}')
        print(f'Values will go in weights of layer: {layer_name}')
        print(f'Scaling factor of RM: {scaling_factor}')
        # Load in the RM data
        rm_data = ResponseMatrix(rm_name).resp_mat_inv
        # Switch to native byte order, required by `from_numpy`; this is
        # required because the HDF file was created by reading a FITS file
        rm_data = rm_data.astype(rm_data.dtype.newbyteorder('='))
        # Need to tranpose the data since the dims should be flipped
        rm_data = rm_data.T
        # Multiply by the scaling factor
        rm_data *= scaling_factor
        # Convert to a Torch tensor
        rm_data = torch.from_numpy(rm_data)
        # Grab the layer's weights
        layer_weights = model.get_submodule(layer_name).weight
        # Set the weights in the layer
        with torch.no_grad():
            layer_weights.copy_(rm_data)
        # Freeze the weights
        layer_weights.requires_grad = False
        if cli_args['quit_after_loading_rm']:
            step('Saving NN and exiting')
            model_path = f'{output_model_path}/epoch_0'
            print(f'Path: {model_path}')
            torch.save(model.state_dict(), model_path)
            quit()

    use_norm_values_for_layers = cli_args.get('use_norm_values_for_layers')
    if use_norm_values_for_layers:
        step_ri('Initializing values for layers with norm values')
        extra_vars = read_hdf(output_extra_vars_path)
        for table_name, layer_name in group_data_from_list(
            use_norm_values_for_layers, 2
        ):
            print(f'Table name: {table_name}, Layer name: {layer_name}')
            table_data = extra_vars[table_name]
            if len(table_data.shape) == 0:
                # The norm data is a scalar
                table_data = np.array(table_data[()])
            else:
                # The norm data is an array
                table_data = table_data[:]
            # Convert to a Torch tensor
            table_data = torch.from_numpy(table_data)
            # Grab the layer's values
            layer_values = getattr(model, layer_name)
            # Set the values in the layer
            with torch.no_grad():
                layer_values.copy_(table_data)
            # Freeze the values
            layer_values.requires_grad = False

    step_ri('Setting the loss function')
    loss_name = cli_args['loss']

    loss_params = cli_args.get('loss_params')
    if loss_params is not None:
        step('Loss parameters')
        # Group the data into key value pairs
        loss_params = {key: val for key, val in group_data_from_list(loss_params, 2)}
        for param_key, param_value in loss_params.items():
            print(f'{param_key}: {param_value}')
        dec_print_indent()

    # Set the current epoch if the loss function needs it
    loss_function_set_epoch = None
    secondary_loss_function_set_epoch = None

    # Pass along the input to the loss function if it needs it
    loss_function_set_input_data = None

    if loss_name in ('mae', 'mse'):
        if loss_name == 'mae':
            print('MAE')
            loss_func_attr = torch.nn.L1Loss
        else:
            print('MSE')
            loss_func_attr = torch.nn.MSELoss
        # An output mask is currently only supported for MAE and MSE losses
        if cli_args['use_output_mask']:
            print('Using an output mask')
            pytorch_loss_function = loss_func_attr(reduction='none')
            print('Loading in the mask from the extra variables')
            extra_vars = read_hdf(output_extra_vars_path)
            out_mask = torch.from_numpy(extra_vars[OUTPUT_MASK][:]).to(device)

            def loss_function(model_outputs, truth_outputs):
                loss = pytorch_loss_function(model_outputs, truth_outputs)
                # To create the average, need to divide by the
                #   rows * channels * active pixels
                total_pixels = (
                    model_outputs.shape[0] * model_outputs.shape[1] * out_mask.sum()
                )
                return (loss * out_mask).sum() / total_pixels
        else:
            loss_function = loss_func_attr()
    elif loss_name == 'weighted_mse':
        print('Weighted MSE')

        def loss_function(model_outputs, truth_outputs):
            # Constant added in the denominator for stability
            weights = 1.0 / (torch.abs(truth_outputs) + 1e-10)
            # Normalize the weights
            weights = weights / torch.mean(weights)
            loss = weights * (model_outputs - truth_outputs) ** 2
            return loss.mean()
    elif loss_name == 'modified_log_mse':
        print('Modified Log MSE')

        # Same as `modified_log_transform` in the `norm` file, but with torch
        def apply_mlog_trans(values, alpha=1.0):
            return torch.sign(values) * torch.log10(1 + torch.abs(values) / alpha)

        # Takes the log10 of both positive and negative data;
        # outputs values ranging from [0, inf]
        def loss_function(model_outputs, truth_outputs):
            truth_outputs = apply_mlog_trans(truth_outputs)
            model_outputs = apply_mlog_trans(model_outputs)
            loss = (truth_outputs - model_outputs) ** 2
            return loss.mean()
    elif loss_name == 'landman_rms':
        print('Landman RMS')
        loss_obj = LandmanRMS(**loss_params)
        loss_function = loss_obj.forward
    elif loss_name == 'weighted_mae':
        print('Weighted MAE')
        loss_obj = WeightedMAE(
            device,
            extra_variables[OUTPUTS_Z_SCORE_MEAN][:],
            extra_variables[OUTPUTS_Z_SCORE_STD][:],
            **loss_params,
        )
        loss_function = loss_obj.forward
    elif 'weighted_two_dms' in loss_name:
        print('Weighted Two DMs')
        loss_obj = WeightedTwoDMs(
            validation_dataset.get_outputs().shape[1] // 2,
            device,
            **loss_params,
        )
        loss_function = loss_obj.forward
        loss_function_set_epoch = loss_obj.set_epoch
    elif loss_name == 'jacobian_ef':
        print('Jacobian EF')
        loss_obj = JacobianEF(
            device,
            extra_variables[INPUTS_Z_SCORE_MEAN][:],
            extra_variables[INPUTS_Z_SCORE_STD][:],
            extra_variables[OUTPUTS_Z_SCORE_MEAN][:],
            extra_variables[OUTPUTS_Z_SCORE_STD][:],
            **loss_params,
        )
        loss_function = loss_obj.forward
        loss_function_set_epoch = loss_obj.set_epoch
        loss_function_set_input_data = loss_obj.set_input_data
    else:
        terminate_with_message(f'Loss function unknown: {loss_name}')

    multi_headed_output = cli_args.get('multi_headed_output')
    if multi_headed_output is not None:
        step_ri('Multi-headed output architecture')
        # Rename the variables for clarity
        output_heads = multi_headed_output
        multi_headed_output = True
        print(f'Total of {output_heads} heads')
        multi_headed_scaled_loss = cli_args.get('multi_headed_scaled_loss')
        if multi_headed_scaled_loss is not None:
            step_ri('Using scaled multi-headed loss')
            print(f'Head loss scalings: {multi_headed_scaled_loss}')

    treat_multiheaded_as_single = cli_args['treat_multiheaded_as_single']
    if treat_multiheaded_as_single:
        step_ri('Multiheaded output will be treated as single, concat head')

    divide_by_std_before_loss = cli_args['divide_by_std_before_loss']
    if divide_by_std_before_loss:
        step_ri('Will divide values by STD before calling loss function')
        print('Grabbing the STDs')
        outputs_std = extra_variables[OUTPUTS_Z_SCORE_STD][:]
        outputs_std = torch.from_numpy(outputs_std).to(device)

    add_secondary_loss_function = cli_args.get('add_secondary_loss_function')
    secondary_loss_function = None
    if add_secondary_loss_function is not None:
        step_ri('Adding a secondary loss function')
        secondary_loss_name, *secondary_loss_args = add_secondary_loss_function
        secondary_loss_params = {
            key: val for key, val in group_data_from_list(secondary_loss_args, 2)
        }
        for param_key, param_value in secondary_loss_params.items():
            print(f'{param_key}: {param_value}')
        if secondary_loss_name == 'jacobian_ef':
            print('Using the Jacobian EF secondary loss function')
            loss_obj = JacobianEF(
                device,
                extra_variables[OUTPUTS_Z_SCORE_MEAN][:],
                extra_variables[OUTPUTS_Z_SCORE_STD][:],
                **secondary_loss_params,
            )
            secondary_loss_function = loss_obj.forward
            secondary_loss_function_set_epoch = loss_obj.set_epoch
        else:
            terminate_with_message(
                f'Secondary loss function unknown: {secondary_loss_name}'
            )

    early_stopping = cli_args['early_stopping']
    if early_stopping:
        step_ri('Early stopping enabled')
        print(f'Will stop if loss does not improve after {early_stopping} epochs')

    step_ri('Setting the optimizer')
    optimizer = getattr(torch.optim, OPTIMIZERS[cli_args['optimizer']])
    # Currently, the only configurable parameter for each optimizer is the lr
    base_learning_rate = cli_args['learning_rate']
    print(f'Setting learning rate to {base_learning_rate}')

    opt_wd_one_d = cli_args.get('optimizer_one_d_group_weight_decay')
    opt_wd_manual = cli_args.get('optimizer_manual_group_weight_decay')
    if opt_wd_one_d is not None or opt_wd_manual is not None:
        step('Changing weight decay for specific layers')
        decay_params = []
        if opt_wd_one_d is not None:
            decay_params_one_d = []
            step('Will change weight decay for all 1D layers')
            print(f'1D weight decay: {opt_wd_one_d}')
            dec_print_indent()
        if opt_wd_manual is not None:
            decay_params_manual = []
            manual_substrs = opt_wd_manual[1:]
            opt_wd_manual = float(opt_wd_manual[0])
            step('Will change weight decay for all specified layers')
            print(f'Manual weight decay: {opt_wd_manual}')
            print(f'Layer substrings: {manual_substrs}')
            dec_print_indent()
        step('Parameters:')
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            elif opt_wd_manual is not None and any(
                substr in name for substr in manual_substrs
            ):
                print(f'Manual: {name}')
                decay_params_manual.append(param)
            elif opt_wd_one_d is not None and param.ndim <= 1:
                print(f'1D: {name}')
                decay_params_one_d.append(param)
            else:
                print(f'Default: {name}')
                decay_params.append(param)
        optimizer_groups = [{'params': decay_params}]
        if opt_wd_one_d is not None:
            optimizer_groups.append(
                {
                    'params': decay_params_one_d,
                    'weight_decay': opt_wd_one_d,
                }
            )
        if opt_wd_manual is not None:
            optimizer_groups.append(
                {
                    'params': decay_params_manual,
                    'weight_decay': opt_wd_manual,
                }
            )
        optimizer = optimizer(optimizer_groups, lr=base_learning_rate)
        dec_print_indent()
        dec_print_indent()
    else:
        optimizer = optimizer(model.parameters(), lr=base_learning_rate)
    optimizer_params = cli_args.get('optimizer_params')
    if optimizer_params is not None:
        step('Passing additional params to optimizer (first group)')
        for param_name, param_value, param_type in group_data_from_list(
            optimizer_params, 3
        ):
            if int(param_type) == 1:
                param_value = float(param_value)
            elif int(param_type) == 2:
                param_value = int(param_value)
            elif int(param_type) == 3:
                param_value = bool(param_value)
            print(f'Param: {param_name}, Value: {param_value}')
            optimizer.param_groups[0][param_name] = param_value
        dec_print_indent()
    optimizer_params_all_groups = cli_args.get('optimizer_params_all_groups')
    if optimizer_params_all_groups is not None:
        step('Passing additional params to optimizer (each group)')
        for param_name, param_value, param_type in group_data_from_list(
            optimizer_params_all_groups, 3
        ):
            if int(param_type) == 1:
                param_value = float(param_value)
            elif int(param_type) == 2:
                param_value = int(param_value)
            elif int(param_type) == 3:
                param_value = bool(param_value)
            print(f'Param: {param_name}, Value: {param_value}')
            for param_group in optimizer.param_groups:
                param_group[param_name] = param_value
        dec_print_indent()
    print(optimizer)

    # A function to easily grab the current lr from the optimizer
    def _grab_current_lr():
        return optimizer.param_groups[0]['lr']

    # A function to easily set the current lr in the optimizer
    def _set_lr(lr):
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    lr_auto_annealing = cli_args.get('lr_auto_annealing')
    if lr_auto_annealing:
        step_ri('Will use learning rate annealing')
        final_lr = lr_auto_annealing[0]
        lr_scale_factors = lr_auto_annealing[1:]
        print(f'Final learning rate: {final_lr}')
        print(f'Learning rate scale factors: {lr_scale_factors}')
        print(
            'Will switch learning rate every time loss does not '
            f'improve after {early_stopping} epochs'
        )
        # The total number of scale factors to rotate through
        scale_factors = len(lr_scale_factors)
        # The current lr scale factor to use
        current_scale_factor = 0
        upcoming_lrs = []
        next_lr = base_learning_rate / lr_scale_factors[current_scale_factor]
        while next_lr >= final_lr:
            current_scale_factor = (current_scale_factor + 1) % scale_factors
            upcoming_lrs.append(next_lr)
            next_lr /= lr_scale_factors[current_scale_factor]
        print(f'Will use the following learning rates: {upcoming_lrs}')

    lr_warmup = cli_args.get('lr_warmup')
    if lr_warmup:
        step_ri('Will use a learning rate warmup')
        if lr_warmup[0] == 0:
            starting_lr, ending_lr, warmup_epochs = lr_warmup[1:]
            warmup_epochs = int(warmup_epochs)
            print(f'{starting_lr} -> {ending_lr} over {warmup_epochs} epochs')
            lr_warmup = np.linspace(starting_lr, ending_lr, warmup_epochs)
            lr_warmup = list(lr_warmup)
        # Add the base lr at the end so training can continue from there
        upcoming_warmup_lrs = [*lr_warmup, base_learning_rate]
        for idx, lr in enumerate(upcoming_warmup_lrs[:-1]):
            print(f'Epoch {idx}, lr: {lr}')
        print(f'Epochs {idx + 1}+, lr: {base_learning_rate}')
        # Set the first warmup lr
        _set_lr(upcoming_warmup_lrs.pop(0))

    step_ri('Epoch counts')
    epoch_count = cli_args['epochs']
    print(f'Epochs: {epoch_count}')
    training_batches = len(train_loader)
    print(f'Training batches per epoch: {training_batches}')
    validation_batches = len(validation_loader)
    print(f'Validation batches per epoch: {validation_batches}')

    use_cos_annealing = cli_args.get('use_cosine_annealing_lr_scheduler')
    use_cos_annealing_wr = cli_args.get('use_cosine_annealing_wr_lr_scheduler')
    use_modified_cos_annealing_lr = cli_args.get(
        'use_modified_cosine_annealing_lr_scheduler'
    )
    epoch_scheduler = None
    if use_cos_annealing is not None:
        step_ri('Will use the Cosine Annealing learning rate scheduler')
        warmup_epochs, starting_lr, final_lr = use_cos_annealing
        warmup_epochs = int(warmup_epochs)
        # The number of epochs the Cosine Annealing will run for
        annealing_epochs = epoch_count - warmup_epochs
        use_cosine_annealing_tail = cli_args.get('use_cosine_annealing_tail')
        if use_cosine_annealing_tail is not None:
            annealing_epochs, final_tail_lr = use_cosine_annealing_tail
            tail_epochs = epoch_count - annealing_epochs - warmup_epochs
        schedulers = [
            # The linear warmup
            torch.optim.lr_scheduler.LinearLR(
                optimizer,
                # The ratio needed to start with the starting learning rate
                starting_lr / base_learning_rate,
                total_iters=warmup_epochs,
            ),
            # The Cosine Annealing
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                annealing_epochs,
                final_lr,
            ),
        ]
        milestones = [warmup_epochs]
        print(
            f'Linear Warmup: {starting_lr} -> {base_learning_rate} '
            f'({warmup_epochs} epochs)'
        )
        print(
            f'Cosine Annealing: {base_learning_rate} -> {final_lr} '
            f'({annealing_epochs} epochs)'
        )
        if use_cosine_annealing_tail is not None:
            print(f'Linear Tail: {final_lr} -> {final_tail_lr} ({tail_epochs} epochs)')
            schedulers.append(
                torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=final_lr / base_learning_rate,
                    end_factor=final_tail_lr / base_learning_rate,
                    total_iters=tail_epochs,
                )
            )
            milestones.append(warmup_epochs + annealing_epochs)
        epoch_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=schedulers, milestones=milestones
        )
    elif use_cos_annealing_wr is not None:
        step_ri(
            'Will use the Cosine Annealing with warm restarts learning rate scheduler'
        )
        cycle_length = int(use_cos_annealing_wr[0])
        cycle_length_multiplier = int(use_cos_annealing_wr[1])
        final_lr = use_cos_annealing_wr[2]
        print(f'Learning rate per cycle: {base_learning_rate} -> {final_lr}')
        cycle_lengths = [cycle_length]
        while np.sum(cycle_lengths) < epoch_count:
            cycle_lengths.append(cycle_lengths[-1] * cycle_length_multiplier)
        print(
            f'Cycle lenths: {cycle_lengths} epochs '
            f'({cycle_length_multiplier}x multiplier)'
        )
        epoch_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=cycle_length,
            T_mult=cycle_length_multiplier,
            eta_min=final_lr,
        )
    elif use_modified_cos_annealing_lr is not None:
        step_ri('Will use the modified Cosine Annealing learning rate scheduler')
        (
            warmup_epochs,
            starting_lr,
            final_lr,
            first_curve_total_epochs,
            epoch_transition_point,
        ) = use_modified_cos_annealing_lr
        # The number of epochs during the linear warmup
        warmup_epochs = int(warmup_epochs)
        # The total length of the first curve
        first_curve_total_epochs = int(first_curve_total_epochs)
        # The transition point along the first curve's length
        epoch_transition_point = int(epoch_transition_point)
        # The number of epochs spent in the second curve
        second_curve_active_epochs = (
            epoch_count - warmup_epochs - epoch_transition_point
        )
        # Relative size of the second curve to the first curve
        scale_factor = second_curve_active_epochs / (
            first_curve_total_epochs - epoch_transition_point
        )
        print(
            f'Linear Warmup: {starting_lr} -> {base_learning_rate} '
            f'({warmup_epochs} epochs)'
        )
        print(
            f'Cosine Annealing Curves: {base_learning_rate} -> {final_lr} '
            f'({epoch_count - warmup_epochs} epochs)'
        )
        print(
            f'First Curve: {first_curve_total_epochs} total epochs, '
            f'transition at epoch {epoch_transition_point}, '
            f'ending {first_curve_total_epochs - epoch_transition_point} '
            'epochs early'
        )
        print(
            f'Second Curve: total curve {scale_factor:0.2f}x bigger than '
            f'first curve, {second_curve_active_epochs} active epochs'
        )
        # The learning rates for the warmup
        warmup_learning_rates = np.linspace(
            starting_lr, base_learning_rate, warmup_epochs
        )

        def modified_cosine_annealing_scheduler(epoch):
            # The linear warmup
            if epoch < warmup_epochs:
                return warmup_learning_rates[epoch] / base_learning_rate
            # The first curve
            current_epoch = epoch - warmup_epochs
            curve_length = first_curve_total_epochs
            # The second curve
            if current_epoch > epoch_transition_point:
                current_epoch += epoch_transition_point * (scale_factor - 1)
                curve_length *= scale_factor
            # Calculate the learning rate along the Cosine Annealing curve
            current_lr = final_lr + 0.5 * (base_learning_rate - final_lr) * (
                1 + np.cos(np.pi * current_epoch / curve_length)
            )
            # Divide by the peak learning rate to ignore LambdaLR scaling
            return current_lr / base_learning_rate

        epoch_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=modified_cosine_annealing_scheduler
        )

    batch_scheduler = None
    if cli_args.get('use_one_cycle_lr_scheduler'):
        step_ri('Will use the One Cycle learning rate scheduler')
        pct_start = cli_args.get('use_one_cycle_lr_scheduler_pct_start')
        if pct_start is None:
            pct_start = 0.3
        print(f'pct_start: {pct_start}')
        batch_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=base_learning_rate,
            epochs=epoch_count,
            steps_per_epoch=training_batches,
            pct_start=pct_start,
        )

    set_fixed_epoch_for_val_loss = cli_args.get('set_fixed_epoch_for_val_loss')
    if set_fixed_epoch_for_val_loss is not None:
        step_ri(
            f'Will set the epoch to {set_fixed_epoch_for_val_loss} for '
            'each validation loss'
        )

    inject_input_noise = cli_args.get('inject_input_noise')
    if inject_input_noise is not None:
        step_ri('Will inject input noise')
        noise_data_tag, noise_probability, noise_sigma_clip = inject_input_noise
        noise_probability = float(noise_probability)
        noise_sigma_clip = float(noise_sigma_clip)
        print(f'Tag containing noise: {noise_data_tag}')
        print(f'Noise probablity: {noise_probability}')
        print(f'Sigma clip: {noise_sigma_clip}')
        noise_data = read_hdf(raw_sim_data_chunk_paths(noise_data_tag)[0])

        def _load_noise_table(table_name):
            if table_name not in noise_data:
                terminate_with_message(
                    f'{noise_data_tag} must contain the `{table_name}` table'
                )
            table = torch.from_numpy(noise_data[table_name][:]).to(device)
            print(f'Noise {table_name} shape: {table.shape}')
            return table

        noise_mean = _load_noise_table(MEAN)
        noise_std = _load_noise_table(STD)
        corr_noise = cli_args['inject_input_noise_corr']
        if corr_noise:
            print('Will add correlated noise')
            noise_L = _load_noise_table(CHOLESKY_L).T

        def add_input_noise(input_batch):
            rows_in_batch, input_size = input_batch.shape
            # The noise per row
            noise_z = torch.randn(rows_in_batch, input_size, device=device)
            if corr_noise:
                noise = noise_z @ noise_L + noise_mean
            else:
                noise = noise_z * noise_std + noise_mean
            # Clamp the noise so it isn't too large
            noise = torch.clamp(
                noise,
                noise_mean - noise_sigma_clip * noise_std,
                noise_mean + noise_sigma_clip * noise_std,
            )
            # Only apply noise to some of the rows
            noise_mask = (
                torch.rand(rows_in_batch, device=device) < noise_probability
            ).float()[:, None]
            return input_batch + noise * noise_mask
    else:
        add_input_noise = None

    clip_gradient_norm = cli_args.get('clip_gradient_norm')
    step_ri('Gradient norm clipping')
    if clip_gradient_norm is None:
        print('No clipping')
        clip_gradient_norm = INF_VAL
    print(f'Value of {clip_gradient_norm}')

    loss_improve_threshold = cli_args.get('loss_improvement_threshold')
    step_ri('Loss improvement threshold')
    if loss_improve_threshold is None:
        print('Setting default')
        loss_improve_threshold = 7.5e-6
    print(f'Value of {loss_improve_threshold}')

    step_ri('Creating a CSV file to track loss')
    loss_file = f'{output_model_path}/{EPOCH_LOSS_F}'
    loss_keys = 'epoch, training_loss, validation_loss'
    if multi_headed_output:
        for idx in range(output_heads):
            loss_keys += f', training_loss_head_{idx}'
        for idx in range(output_heads):
            loss_keys += f', validation_loss_head_{idx}'
    with open(loss_file, 'w') as loss_writer:
        loss_writer.write(loss_keys)

    save_learning_rates = cli_args['save_learning_rates']
    if save_learning_rates:
        step_ri('Creating a CSV file to track the learning rates')
        lrs_file = f'{output_model_path}/{LEARNING_RATES_F}'
        with open(lrs_file, 'w') as lrs_writer:
            lrs_writer.write('epoch, learning_rate')

    if not cli_args['disable_tag_lookup']:
        step_ri('Writing to the tag lookup')
        tag_lookup_path = f'{OUTPUT_P}/{TAG_LOOKUP_F}'
        # Load in the current lookup if one already exists
        if path_exists(tag_lookup_path):
            tag_lookup = json_load(tag_lookup_path)
        else:
            tag_lookup = {}
        # Add all the cli arguments associated with this tag for easy reference
        tag_lookup[tag] = cli_args
        json_write(tag_lookup_path, tag_lookup)

    step_ri('Saving preferences')
    best_val_loss_epoch = 0
    best_val_loss = INF_VAL
    epoch_save_steps = cli_args.get('epoch_save_steps')
    only_best_epoch = cli_args['only_best_epoch']
    if epoch_save_steps:
        print(f'Will save every {epoch_save_steps} epochs')
    if only_best_epoch:
        best_epoch_path = None
        print('Will save only best epoch based on the loss function')

    step_ri('Beginning training')
    for epoch_idx in range(1, epoch_count + 1):
        step(f'EPOCH {epoch_idx}/{epoch_count}')
        print(f'Learning rate: {_grab_current_lr()}')
        start_time = time()
        # The gradient norm of each batch before clipping
        batch_grad_norms = []
        # Turn gradient tracking on
        model.train(True)
        # Update the current epoch
        if loss_function_set_epoch is not None:
            loss_function_set_epoch(epoch_idx)
        if secondary_loss_function_set_epoch is not None:
            secondary_loss_function_set_epoch(epoch_idx)
        total_train_loss = 0
        if multi_headed_output:
            total_train_loss_heads = [0 for _ in range(output_heads)]
        for inputs, outputs_truth in train_loader:
            inputs = inputs.to(device)
            if add_input_noise is not None:
                inputs = add_input_noise(inputs)
            if loss_function_set_input_data is not None:
                loss_function_set_input_data(inputs)
            outputs_truth = outputs_truth.to(device)
            # Zero gradients for every batch
            optimizer.zero_grad(set_to_none=True)
            # Make predictions for this batch
            outputs_model = model(inputs)
            if divide_by_std_before_loss:
                outputs_truth = outputs_truth * outputs_std
            # When computing the loss, the outputs are all converted to float32
            # to fix an issue that occurs with MSE during backprop
            if multi_headed_output:
                outputs_truth = torch.tensor_split(
                    outputs_truth,
                    output_heads,
                    -1,
                )
                if divide_by_std_before_loss:
                    outputs_std_split = torch.tensor_split(
                        outputs_std, output_heads, -1
                    )
                    outputs_model = [
                        outputs_model[idx] * outputs_std_split[idx]
                        for idx in range(output_heads)
                    ]
                loss = 0
                for head_idx in range(output_heads):
                    loss_scale = 1
                    if multi_headed_scaled_loss is not None:
                        loss_scale = multi_headed_scaled_loss[head_idx]
                    loss_head = (
                        loss_function(
                            outputs_model[head_idx].float(),
                            outputs_truth[head_idx].float(),
                        )
                        * loss_scale
                    )
                    loss = loss + loss_head
                    total_train_loss_heads[head_idx] += loss_head.item()
                if secondary_loss_function is not None:
                    loss = loss + secondary_loss_function(
                        torch.cat(outputs_model, dim=-1).float(),
                        torch.cat(outputs_truth, dim=-1).float(),
                    )
            else:
                if divide_by_std_before_loss:
                    outputs_model = outputs_model * outputs_std
                if treat_multiheaded_as_single:
                    outputs_model = torch.cat(outputs_model, dim=-1)
                loss = loss_function(outputs_model.float(), outputs_truth.float())
                if isinstance(loss, tuple):
                    loss = sum(loss)
                if secondary_loss_function is not None:
                    loss = loss + secondary_loss_function(
                        outputs_model.float(),
                        outputs_truth.float(),
                    )
            loss.backward()
            total_train_loss += loss.item()
            # Add the current batch's grad norm; value is from before clipping
            batch_grad_norms.append(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    clip_gradient_norm,
                ).item()
            )
            # Adjust learning weights
            optimizer.step()
            # Update the batch scheduler if needed
            if batch_scheduler is not None:
                batch_scheduler.step()

        avg_train_loss = total_train_loss / training_batches
        if multi_headed_output:
            avg_train_loss_heads = [
                head_loss / training_batches for head_loss in total_train_loss_heads
            ]

        def _print_grad_norm_stats(clip_str, norms):
            print(f'Gradient Norm ({clip_str}):')
            inc_print_indent()
            print(f'Min|Max: {np.min(norms):0.4f}|{np.max(norms):0.4f}')
            print(f'Avg|Med: {np.mean(norms):0.4f}|{np.median(norms):0.4f}')
            print(f'90 Percentile: {np.percentile(norms, 90):0.4f}')
            dec_print_indent()

        _print_grad_norm_stats('Unclipped', batch_grad_norms)
        if clip_gradient_norm != INF_VAL:
            # These clipped norms are just an approximation; for instance,
            # clipping to 1 may result in a norm of 1 - epsilon
            clipped_norms = np.clip(batch_grad_norms, None, clip_gradient_norm)
            _print_grad_norm_stats('Clipped', clipped_norms)

        # Set the model to evaluation mode (disables dropout)
        model.eval()

        # Set a fixed epoch for the val loss to keep results consistent
        if set_fixed_epoch_for_val_loss is not None:
            if loss_function_set_epoch is not None:
                loss_function_set_epoch(set_fixed_epoch_for_val_loss)
            if secondary_loss_function_set_epoch is not None:
                secondary_loss_function_set_epoch(set_fixed_epoch_for_val_loss)

        total_val_loss = 0
        # If the primary loss returns multiple values
        total_val_loss_multi = None
        if secondary_loss_function is not None:
            total_val_loss_secondary = 0
        if multi_headed_output:
            total_val_loss_heads = [0 for _ in range(output_heads)]
        # Disable gradient computation and reduce memory consumption
        with torch.no_grad():
            for inputs, outputs_truth in validation_loader:
                inputs = inputs.to(device)
                if loss_function_set_input_data is not None:
                    loss_function_set_input_data(inputs)
                outputs_truth = outputs_truth.to(device)
                outputs_model = model(inputs)
                if divide_by_std_before_loss:
                    outputs_truth = outputs_truth * outputs_std
                if multi_headed_output:
                    outputs_truth = torch.tensor_split(outputs_truth, output_heads, -1)
                    if divide_by_std_before_loss:
                        outputs_std_split = torch.tensor_split(
                            outputs_std, output_heads, -1
                        )
                        outputs_model = [
                            outputs_model[idx] * outputs_std_split[idx]
                            for idx in range(output_heads)
                        ]
                    for head_idx in range(output_heads):
                        loss_scale = 1
                        if multi_headed_scaled_loss is not None:
                            loss_scale = multi_headed_scaled_loss[head_idx]
                        loss_head = (
                            loss_function(
                                outputs_model[head_idx], outputs_truth[head_idx]
                            )
                            * loss_scale
                        )
                        total_val_loss += loss_head.item()
                        total_val_loss_heads[head_idx] += loss_head.item()
                    if secondary_loss_function is not None:
                        secondary_loss = secondary_loss_function(
                            torch.cat(outputs_model, dim=-1).float(),
                            torch.cat(outputs_truth, dim=-1).float(),
                        ).item()
                        total_val_loss += secondary_loss
                        total_val_loss_secondary += secondary_loss
                else:
                    if divide_by_std_before_loss:
                        outputs_model = outputs_model * outputs_std
                    if treat_multiheaded_as_single:
                        outputs_model = torch.cat(outputs_model, dim=-1)
                    val_loss = loss_function(outputs_model, outputs_truth)
                    if isinstance(val_loss, tuple):
                        if total_val_loss_multi is None:
                            total_val_loss_multi = [0 for _ in val_loss]
                        for idx, val_loss_term in enumerate(val_loss):
                            total_val_loss += val_loss_term.item()
                            total_val_loss_multi[idx] += val_loss_term.item()
                    else:
                        total_val_loss += val_loss.item()
                    if secondary_loss_function is not None:
                        secondary_loss = secondary_loss_function(
                            outputs_model, outputs_truth
                        ).item()
                        total_val_loss += secondary_loss
                        total_val_loss_secondary += secondary_loss
        avg_val_loss = total_val_loss / validation_batches
        if total_val_loss_multi is not None:
            avg_val_loss_multi = [
                val_loss / validation_batches for val_loss in total_val_loss_multi
            ]
        if secondary_loss_function is not None:
            avg_val_loss_secondary = total_val_loss_secondary / validation_batches
        if multi_headed_output:
            avg_val_loss_heads = [
                head_loss / validation_batches for head_loss in total_val_loss_heads
            ]

        with open(loss_file, 'a+') as loss_writer:
            out_line = f'\n{epoch_idx}, {avg_train_loss}, {avg_val_loss}'
            if multi_headed_output:
                for idx in range(output_heads):
                    out_line += f', {avg_train_loss_heads[idx]}'
                for idx in range(output_heads):
                    out_line += f', {avg_val_loss_heads[idx]}'
            loss_writer.write(out_line)

        if save_learning_rates:
            with open(lrs_file, 'a+') as lrs_writer:
                lrs_writer.write(f'\n{epoch_idx}, {_grab_current_lr()}')

        current_epoch_path = f'{output_model_path}/epoch_{epoch_idx}'

        def _save_epoch(current_epoch_path=current_epoch_path):
            torch.save(model.state_dict(), current_epoch_path)

        # More stable version of = avg_val_loss < best_val_loss
        loss_improved = best_val_loss - avg_val_loss > loss_improve_threshold

        if epoch_save_steps is not None:
            # Always save the current epoch for progress
            _save_epoch()
            # If the last epoch isn't a checkpoint, then delete it
            last_epoch = epoch_idx - 1
            if last_epoch % epoch_save_steps:
                delete_file(f'{output_model_path}/epoch_{last_epoch}', True)
        elif only_best_epoch is True:
            if loss_improved:
                # Save the new epoch
                _save_epoch()
                # Delete the last saved epoch sense it is no longer the best
                if best_epoch_path is not None:
                    delete_file(best_epoch_path, True)
                best_epoch_path = current_epoch_path
        else:
            _save_epoch()

        print('Train Loss: ', float(avg_train_loss))
        if multi_headed_output:
            inc_print_indent()
            for idx, avg_train_loss_head in enumerate(avg_train_loss_heads):
                print(f'Head [{idx}]: {avg_train_loss_head}')
            dec_print_indent()
        print('Validation Loss: ', float(avg_val_loss))
        if multi_headed_output:
            inc_print_indent()
            for idx, avg_val_loss_head in enumerate(avg_val_loss_heads):
                print(f'Head [{idx}]: {avg_val_loss_head}')
            dec_print_indent()
        if total_val_loss_multi is not None:
            inc_print_indent()
            for idx, val_loss in enumerate(avg_val_loss_multi):
                print(f'Tuple {idx}: ', float(val_loss))
            dec_print_indent()
        if secondary_loss_function is not None:
            inc_print_indent()
            print('Primary: ', float(avg_val_loss - avg_val_loss_secondary))
            print('Secondary: ', float(avg_val_loss_secondary))
            dec_print_indent()
        epochs_since_improvement = epoch_idx - best_val_loss_epoch
        difference_from_best = abs(float(best_val_loss - avg_val_loss))
        inc_print_indent()
        if loss_improved:
            print(f'Better by {difference_from_best}')
            best_val_loss_epoch = epoch_idx
            best_val_loss = avg_val_loss
            epochs_since_improvement = 0
        else:
            print(f'Worse by {difference_from_best}')
            print(
                f'Performance has not increased in {epochs_since_improvement} epoch(s)'
            )
        dec_print_indent()

        # Handle the warmup
        if lr_warmup and len(upcoming_warmup_lrs) > 0:
            next_lr = upcoming_warmup_lrs.pop(0)
            print(f'Warmup: updating learning rate to {next_lr}')
            _set_lr(next_lr)
            best_val_loss_epoch = epoch_idx
            best_val_loss = avg_val_loss
            epochs_since_improvement = 0
        # Handle the early stopping
        elif early_stopping and epochs_since_improvement >= early_stopping:
            if lr_auto_annealing and len(upcoming_lrs) > 0:
                next_lr = upcoming_lrs.pop(0)
                print(f'Annealing: updating learning rate to {next_lr}')
                _set_lr(next_lr)
                # Load in the weights from the previous model
                print(f'Reverting to weights from epoch {best_val_loss_epoch}')
                previous_model = Model(tag, best_val_loss_epoch, True).model
                model.load_state_dict(previous_model.state_dict())
                print(
                    f'Saving a copy of epoch {best_val_loss_epoch} as the current epoch'
                )
                # Update to the current epoch
                best_val_loss_epoch = epoch_idx
                # Rename the saved epoch to the current epoch
                _save_epoch()
                best_epoch_path = current_epoch_path
            else:
                print('Ending training due to early stopping')
                break
        # An epoch scheduler is being used
        elif epoch_scheduler is not None:
            epoch_scheduler.step()

        print(f'Time: {time() - start_time}')
        dec_print_indent()
