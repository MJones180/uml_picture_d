"""
Export the full LLOWFS inference pipeline as a single ONNX graph: raw camera
intensity images and base field in, Zernike coefficients (physical units) out.

The graph reproduces the `preprocess_data_llowfs` inference steps:
1. (If the dataset used `--inputs-sum-to-one`) normalize the intensity image
   and the base field to each sum to 1.
2. dI = intensity - base field.
3. Project onto the input basis: coeffs = dI @ pinv(modes).
4. Normalize the coefficients with the saved INPUTS mean/std.
5. Run the network. For zero-pinned networks (a `_forward` method and an `x0`
   buffer), the graph computes `_forward(x) - f(x0)`, with f(x0) precomputed
   as a constant.
6. Denormalize with the saved OUTPUTS mean/std.

The sum-to-one flag and normalization constants are read from the trained
model's extra variables.

Steps 1-4 run in float64 inside the graph: the differential intensity is a
small difference of two large images, so this avoids float32 cancellation.
The network runs in float32.

Graph inputs (float32, batch size 1):
- `intensity`:  [1, H, W] raw camera image.
- `base_field` (optional): [1, H, W] aberration-free reference image. If it
  is not passed, the base field saved with the training data is used; pass a
  newly measured one to override it without re-exporting. Pass raw counts
  like the intensity; the graph applies sum-to-one if the dataset used it.
Graph output:
- `zernikes`: [1, n_zernikes] in the units of the training truth.

The default base field is stored as an ONNX initializer with the same name as
the `base_field` input, which ONNX Runtime treats as an overridable default.
ONNX Runtime logs a one-time warning about this when the session is created;
that is expected.

Written to `<TRAINED_MODELS_P>/exported_<tag>_epoch<epoch>_pipeline/model.onnx`,
alongside the CLI args this script was called with.

The basis (`--switch-input-basis`) must be the same one the dataset was
preprocessed with.
"""

import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch import nn
from utils.constants import (
    TRAINED_MODELS_P,
)
from utils.cli_args import save_cli_args
from utils.hdf_read_and_write import read_hdf
from utils.load_raw_sim_data import raw_sim_data_chunk_paths
from utils.model import Model
from utils.path import make_dir
from utils.printing_and_logging import step_ri, title
from utils.shared_argparser_args import shared_argparser_args
from utils.terminate_with_message import terminate_with_message


def export_model_llowfs_onnx_parser(subparsers):
    subparser = subparsers.add_parser(
        'export_model_llowfs_onnx',
        help='export the full LLOWFS inference pipeline as one ONNX graph',
    )
    subparser.set_defaults(main=export_model_llowfs_onnx)
    shared_argparser_args(subparser, ['tag', 'epoch'])
    subparser.add_argument(
        '--switch-input-basis',
        nargs=3,
        required=True,
        help=(
            'input basis the training dataset was preprocessed with: '
            '<modes_tag> <modes_table> <number_of_modes>'
        ),
    )
    subparser.add_argument(
        '--opset',
        type=int,
        default=17,
        help='ONNX opset version',
    )


class LLOWFSPipeline(nn.Module):
    def __init__(
        self, network, sum_to_one, modes, in_mean, in_std, out_mean, out_std, pinned
    ):
        super().__init__()
        self.network = network.eval()
        self.sum_to_one = bool(sum_to_one)

        def f64(arr):
            return torch.as_tensor(np.asarray(arr, dtype=np.float64))

        def f32(arr):
            return torch.as_tensor(np.asarray(arr, dtype=np.float32))

        modes = np.asarray(modes, dtype=np.float64)
        self.register_buffer('modes_pinv', f64(np.linalg.pinv(modes)))
        self.register_buffer('in_mean', f64(in_mean).reshape(1, -1))
        self.register_buffer('in_std', f64(in_std).reshape(1, -1))
        self.register_buffer('out_mean', f32(out_mean).reshape(1, -1))
        self.register_buffer('out_std', f32(out_std).reshape(1, -1))
        self.pinned = pinned
        if self.pinned:
            with torch.no_grad():
                self.register_buffer(
                    'zero_out', self.network._forward(self.network.x0).detach()
                )

    def forward(self, intensity, base_field):
        x = intensity.reshape(1, -1).to(torch.float64)
        base = base_field.reshape(1, -1).to(torch.float64)
        if self.sum_to_one:
            x = x / x.sum(dim=1, keepdim=True)
            base = base / base.sum(dim=1, keepdim=True)
        coeffs = (x - base) @ self.modes_pinv
        net_in = ((coeffs - self.in_mean) / self.in_std).to(torch.float32)
        if self.pinned:
            out = self.network._forward(net_in) - self.zero_out
        else:
            out = self.network(net_in)
        return out * self.out_std + self.out_mean


def export_model_llowfs_onnx(cli_args):
    title('Export model LLOWFS ONNX script')

    # ==========================================================================
    step_ri('Loading trained model')
    tag = cli_args['tag']
    epoch = cli_args['epoch']
    # Ensure everything is loaded in on the CPU, things get funky otherwise
    model_obj = Model(tag, epoch, force_cpu=True)
    # Grab the epoch number so that the output path has what epoch it is
    epoch = model_obj.epoch
    pytorch_model = model_obj.model.eval()
    print(f'Model: {tag}, epoch {epoch}')

    print(f'Sum to one: {model_obj.inputs_sum_to_one}')
    # Default base field, used when one is not passed in during inference
    saved_base_field = model_obj.base_field
    if saved_base_field is None:
        terminate_with_message(
            'The model was not trained on differential data (no saved base field)'
        )
    img_shape = saved_base_field.shape
    print(f'Image shape: {tuple(img_shape)}')

    # ==========================================================================
    step_ri('Loading input basis')
    modes_tag, modes_table, number_modes = cli_args['switch_input_basis']
    number_modes = int(number_modes)
    modes = read_hdf(raw_sim_data_chunk_paths(modes_tag)[0])[modes_table][:]
    if len(modes) < number_modes:
        terminate_with_message(
            f'Basis `{modes_tag}/{modes_table}` only has {len(modes)} modes, '
            f'{number_modes} requested'
        )
    modes = modes[:number_modes].reshape(number_modes, -1)
    n_pixels = modes.shape[1]
    print(f'Basis: {modes_tag}/{modes_table}, {number_modes} modes, {n_pixels} pixels')
    if int(np.prod(img_shape)) != n_pixels:
        terminate_with_message(
            f'Images have {int(np.prod(img_shape))} pixels, basis has {n_pixels}'
        )

    in_mean = model_obj.inputs_z_score_mean
    out_mean = model_obj.outputs_z_score_mean
    n_inputs = len(in_mean)
    n_outputs = len(out_mean)
    if n_inputs != number_modes:
        terminate_with_message(
            f'Saved input normalization has {n_inputs} features, but the '
            f'basis gives {number_modes}; check `--switch-input-basis` matches '
            'the training dataset'
        )
    pinned = hasattr(pytorch_model, '_forward') and hasattr(pytorch_model, 'x0')
    print(f'Network: {number_modes} inputs -> {n_outputs} outputs (pinned: {pinned})')
    if pinned and np.any(in_mean != 0):
        terminate_with_message(
            'Zero-pinned network but the saved input mean is nonzero, '
            'so zero aberration will not map to zero output'
        )

    pipeline = LLOWFSPipeline(
        pytorch_model,
        model_obj.inputs_sum_to_one,
        modes,
        in_mean,
        model_obj.inputs_z_score_std,
        out_mean,
        model_obj.outputs_z_score_std,
        pinned,
    ).eval()

    # ==========================================================================
    step_ri('Exporting ONNX model')
    output_dir = f'{TRAINED_MODELS_P}/exported_{tag}_epoch{epoch}_pipeline'
    print(f'Creating {output_dir}')
    make_dir(output_dir)
    # Write out the CLI args that this script was called with
    save_cli_args(output_dir, cli_args, 'export_model_llowfs_onnx')
    output_path = f'{output_dir}/model.onnx'
    # Placeholder tensors only define the input shapes; their values are not
    # stored in the graph
    example_inputs = (torch.ones((1, *img_shape)), torch.ones((1, *img_shape)))
    torch.onnx.export(
        pipeline,
        example_inputs,
        output_path,
        input_names=['intensity', 'base_field'],
        output_names=['zernikes'],
        opset_version=cli_args.get('opset') or 17,
        do_constant_folding=True,
        dynamo=False,
    )
    # Store the saved base field as the default for the `base_field` input: an
    # initializer with the same name as a graph input is used when that input
    # is not fed, and is overridden when it is
    base_f32 = saved_base_field.astype(np.float32).reshape(1, *img_shape)
    onnx_model = onnx.load(output_path)
    onnx_model.graph.initializer.append(
        numpy_helper.from_array(base_f32, name='base_field')
    )
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, output_path)
    print(
        f"Inputs: ['intensity', 'base_field' (optional, defaults to the saved "
        f'base field)], each shape [1, {", ".join(map(str, img_shape))}]'
    )
    print(f'Wrote {output_path}')
