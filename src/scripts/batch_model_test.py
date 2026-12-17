"""
This script batch tests multiple models synchronously with one command in the
same process. No parallel or multiprocessed testing is performed.

This is a more opinionated version of the `model_test` script wrapped into one
convenient script for testing lots of models at once. Therefore, some
pre-existing features may not be present in this script.

The testing dataset must be the same for every trained model.

Analyses will be saved like normal.
"""

from scripts.model_test import model_test
from utils.printing_and_logging import dec_print_indent, divider, step_ri, title
from utils.shared_argparser_args import shared_argparser_args


def batch_model_test_parser(subparsers):
    subparser = subparsers.add_parser(
        'batch_model_test',
        help='batch model train different configurations',
    )
    subparser.set_defaults(main=batch_model_test)
    subparser.add_argument(
        'testing_ds',
        help='name of the testing dataset',
    )
    subparser.add_argument(
        '--inputs-need-diff',
        action='store_true',
        help='the inputs need to subtract the base field to get the diff',
    )
    subparser.add_argument(
        '--inputs-need-norm',
        action='store_true',
        help='the inputs need to be normalized',
    )
    subparser.add_argument(
        '--llowfs-inputs-to-coeffs',
        nargs=4,
        help=(
            'convert the LLOWFS inputs to coefficients; use this option instead of '
            '`--inputs-need-norm`; four args expected: modes tag, modes table, number '
            'of modes to use, whether the modes should be transposed'
        ),
    )
    subparser.add_argument(
        '--zero-offset-correction',
        action='store_true',
        help=(
            'feed in a row of all zeros (before normalization) and subtract the result '
            'off each output'
        ),
    )
    subparser.add_argument(
        '--outputs-no-denorm',
        action='store_true',
        help='the outputs do not need to be denormalized',
    )
    subparser.add_argument(
        '--outputs-add-rm-estimate',
        action='store_true',
        help='the output is a residual and needs the rm estimate added back on',
    )
    subparser.add_argument(
        '--scatter-plot',
        nargs=5,
        metavar=(
            '[n_rows]',
            '[n_cols]',
            '[starting_zernike]',
            '[filter_value]',
            '[plot_density]',
        ),
        help=(
            'generate a scatter plot; takes the args: number of rows, '
            'number of cols, first Zernike the model outputs, filter value '
            'range, points per pixel to use for the density plot'
        ),
    )
    subparser.add_argument(
        '--zernike-plots',
        action='store_true',
        help='generate the Zernike plots',
    )
    subparser.add_argument(
        '--disable-zernike-gif-plots',
        action='store_true',
        help='disable generating the Zernike GIF plots',
    )
    subparser.add_argument(
        '--zernike-crosstalk-grid',
        action='store_true',
        help='generate a Zernike crosstalk grid',
    )
    subparser.add_argument(
        '--print-outputs',
        action='store_true',
        help='print out the truth and model outputs',
    )
    subparser.add_argument(
        '--convert-basis',
        nargs='*',
        help=(
            'convert the coefficients to another basis and compute the MAE '
            'and MSE; three arguments should be passed for each '
            'group: tag of the raw dataset containing the basis modes, '
            'the table name, and the number of coefficients in the group; '
            'all the output coefficients should be covered by the modes'
        ),
    )
    subparser.add_argument(
        '--convert-basis-trans-modes',
        nargs='*',
        help=(
            'should be used with the `--convert-basis` arg; '
            'transpose the modes where the table names match'
        ),
    )
    subparser.add_argument(
        '--convert-basis-save-values',
        type=int,
        help=(
            'should be used with the `--convert-basis` arg; '
            'save the values in the new basis to the output datafile; '
            'the passed argument specifies the first n rows to save'
        ),
    )
    subparser.add_argument(
        '--convert-basis-max-rows-to-use',
        type=int,
        help=(
            'should be used with the `--convert-basis` arg; '
            'the max number of rows to convert over'
        ),
    )
    subparser.add_argument(
        '--take-rss-model-outputs',
        action='store_true',
        help='print out the RSS of the model outputs',
    )
    subparser.add_argument(
        '--max-rows-per-model-call',
        type=int,
        help='limit the number of rows per model call',
    )
    subparser.add_argument(
        '--enable-paper-plots',
        type=int,
        help=(
            'plot the paper plots too; the index passed is the model '
            'being used as determined by the plotting script'
        ),
    )
    subparser.add_argument(
        '--plot-coeff-mae-smape',
        type=int,
        nargs='+',
        help=(
            'plot the MAE and sMAPE for the output coefficients; the passed '
            'arguments should be the upper index for each coeff group'
        ),
    )
    subparser.add_argument(
        '--plot-layerscale-gamma',
        nargs='+',
        help=(
            'plot the mean LayerScale gamma from every layer; the passed '
            'argument should specify the variable name (probably `gamma`); '
            'additional args can be passed if there are multiple heads, '
            'each arg represents the depth of a head'
        ),
    )
    subparser.add_argument(
        '--plot-loss-curves',
        action='store_true',
        help='plot the training and validation loss curves',
    )
    subparser.add_argument(
        '--plot-avg-dh-intensity-error',
        nargs=6,
        help=(
            'plot a DH which represents the average intensity error based '
            'on the DM command residuals; this requires that the output '
            'be in terms of basis coefficients; this must be called with '
            'the `--convert-basis` argument; the intensity residual is '
            'computed using the Jacobian; six arguments expected: DH mask '
            'tag, DH mask table, Jacobian tag, Jacobian table, vmin, vmax'
        ),
    )
    subparser.add_argument(
        '--plot-reconstructions',
        nargs='*',
        type=int,
        help=(
            'plot reconstructions between the model output and the truth '
            'in the new basis; this must be called with the '
            '`--convert-basis` argument; arguments expected: idxs to plot'
        ),
    )
    subparser.add_argument(
        '--plot-reconstructions-mask',
        nargs=2,
        help=(
            'mask that maps the 1D outputs in the new basis back to the '
            'original 2D shape; the first row will be used from the passed '
            'datafile to create the mask; this must be called with the '
            '`--plot-reconstructions` argument; two arguments expected: '
            'raw data tag, table'
        ),
    )
    subparser.add_argument(
        '--plot-reconstructions-mask-all',
        action='store_true',
        help=(
            'use with the `--plot-reconstructions-mask` arg to pull all '
            'the rows from the table'
        ),
    )
    subparser.add_argument(
        '--plot-reconstructions-is-ef',
        action='store_true',
        help=(
            'the reconstructions are of an electric field; '
            'must be called with the `--plot-reconstructions` argument'
        ),
    )
    subparser.add_argument(
        '--plot-reconstructions-groups',
        nargs='*',
        help=(
            'the names of the data groupings contained in each output; '
            'must be called with the `--plot-reconstructions` argument; '
            'if the output is an EF then `--plot-reconstructions-is-ef` '
            'should be used instead; arguments expected: grouping names'
        ),
    )
    subparser.add_argument(
        '--plot-r2',
        action='store_true',
        help='plot the R^2 of the outputs',
    )
    shared_argparser_args(subparser, ['force_cpu'])

    selection_group = subparser.add_mutually_exclusive_group()
    selection_group.add_argument(
        '--epoch-and-tag-range',
        help=(
            'one epoch for multiple tags in a row appended with different '
            'index values, the `tag_base` must be the same across them and '
            'contain only the part that is shared'
        ),
        metavar=('[epoch]', '[tag_base]', '[starting_idx]', '[ending_idx]'),
        nargs=4,
    )
    selection_group.add_argument(
        '--tag-and-epoch-range',
        help='one tag for multiple epochs in a row',
        metavar=('[tag]', '[epoch_low]', '[epoch_high]'),
        nargs=3,
    )
    selection_group.add_argument(
        '--tags-and-epochs',
        help=("specific tags and epochs, `last` can be passed for the epoch's value"),
        metavar='[tag].[epoch]',
        nargs='+',
    )


def batch_model_test(cli_args):
    title('Batch model test script')

    step_ri('Gathering all model tests that must be run')
    pairs = []

    # CLI args to copy over
    base_dict = {
        arg: cli_args[arg]
        for arg in (
            'testing_ds',
            'inputs_need_diff',
            'inputs_need_norm',
            'llowfs_inputs_to_coeffs',
            'zero_offset_correction',
            'outputs_no_denorm',
            'outputs_add_rm_estimate',
            'scatter_plot',
            'zernike_plots',
            'disable_zernike_gif_plots',
            'zernike_crosstalk_grid',
            'print_outputs',
            'convert_basis',
            'convert_basis_trans_modes',
            'convert_basis_save_values',
            'convert_basis_max_rows_to_use',
            'take_rss_model_outputs',
            'force_cpu',
            'max_rows_per_model_call',
            'enable_paper_plots',
            'plot_coeff_mae_smape',
            'plot_layerscale_gamma',
            'plot_loss_curves',
            'plot_avg_dh_intensity_error',
            'plot_reconstructions',
            'plot_reconstructions_mask',
            'plot_reconstructions_mask_all',
            'plot_reconstructions_is_ef',
            'plot_reconstructions_groups',
            'plot_r2',
        )
    }

    def _append_pair(epoch, tag):
        pairs.append(
            {
                **base_dict,
                'epoch': epoch,
                'tag': tag,
            }
        )

    epoch_and_tag_range = cli_args.get('epoch_and_tag_range')
    if epoch_and_tag_range:
        print('A range of tags at a given epoch')
        epoch, tag_base, low_idx, high_idx = epoch_and_tag_range
        for tag_idx in range(int(low_idx), int(high_idx) + 1):
            _append_pair(epoch, f'{tag_base}{tag_idx}')
    tag_and_epoch_range = cli_args.get('tag_and_epoch_range')
    if tag_and_epoch_range:
        print('A range of epochs for a specific tag given')
        tag, epoch_low, epoch_high = tag_and_epoch_range
        for epoch in range(int(epoch_low), int(epoch_high) + 1):
            _append_pair(epoch, tag)
    tags_and_epochs = cli_args.get('tags_and_epochs')
    if tags_and_epochs:
        print('Specific tags and epochs given')
        for tag_and_epoch in tags_and_epochs:
            tag, epoch = tag_and_epoch.split('.')
            _append_pair(epoch, tag)
    total_pairs = len(pairs)
    print(f'There are a total of {total_pairs} pairs')

    print('Will begin iteratively calling `model_test` for each pair')
    for idx, pair in enumerate(pairs):
        step_ri(f'Pair {idx + 1}/{total_pairs}')
        for key, val in pair.items():
            print(f'{key}: {val}')
        dec_print_indent()
        divider()
        model_test(pair)
