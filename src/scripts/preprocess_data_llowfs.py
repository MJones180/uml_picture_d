"""
Preprocess LLOWFS simulation data into modal input representations, with an
optional offline response-matrix (RM) residual so the network only learns what
the linear RM misses.

Pipeline with `--offline-jacobian` (requires `--use-field-diff`):
1. Load the 2D input intensities and the truth Zernike coefficients.
2. (Optional, `--inputs-sum-to-one`) Normalize each intensity frame to sum to 1.
3. Load the aberration-free base field(s), apply the same normalization.
4. Subtract the base field to get the differential intensity dI.
5. Apply the RM (the inverted Jacobian R, stored as [zernikes, pixels]):
       rm_coeffs = dI @ R.T                    (linear Zernike estimate)
       dI_lin    = rm_coeffs @ pinv(R).T       (linear intensity reconstruction)
       dI_res    = dI - dI_lin                 (residual differential intensity)
6. Project dI_res onto the basis modes (`--switch-input-basis`) -> residual
   intensity coefficients. With `--create-pca-basis`, a new PCA basis is first
   fit on the first output dataset only and written out; see the PCA notes.
7. New input:  concat([residual intensity coeffs, rm_coeffs])
   New output: truth_coeffs - rm_coeffs
   rm_coeffs are also saved unnormalized in their own table (RM_ESTIMATE).
8. (Optional) Normalize each input/output feature individually, either with a
   Z-score (`--z-score-*-individual`) or STD only (`--std-norm-*-individual`,
   no mean subtraction), using constants from the first output dataset or from
   `--use-existing-norm`. STD-only norm is stored as an all-zero mean in the
   Z-score mean tables, so the same normalize/denormalize functions apply.
   Outputs of tags in `--skip-output-norm-tags` are left unnormalized.
9. Write each dataset plus an extra-variables file containing the camera
   sampling, Zernike terms, sum-to-one flag, normalization constants, and the
   (unnormalized, post sum-to-one) base field with shape [1, H, W].

Without `--offline-jacobian`, steps 5 and 7 are skipped: the (differential)
intensity is projected directly onto the basis modes and the output is the
truth Zernike coefficients.

Creating a PCA basis (`--create-pca-basis <basis_tag>`):
- Must be paired with `--switch-input-basis <basis_tag> <MODES> <n_modes>`:
  the new basis is written out, then loaded back in through the normal
  `--switch-input-basis` path and the first <n_modes> modes are used.
- Fit only on the rows of the first output dataset (assumed to be training),
  after shuffling and splitting, so validation/test rows never inform it. The
  data is whatever gets projected (dI_res with `--offline-jacobian`, else dI).
- Every mode is computed and written (min(rows, pixels) of them) to
  `<RAW_DATA_P>/<basis_tag>/0_<DATA_F>` with tables MEAN (per-pixel mean of
  the fit data), MODES [modes, pixels], SINGULAR_VALUES and
  EXPLAINED_VARIANCE_RATIO, so later runs can pick any number of modes.
- Modes are fit on mean-centered data (standard PCA), but inputs are always
  projected without subtracting MEAN, so a zero (differential) input still
  maps to all-zero coefficients.
- Modes are orthonormal, sorted by explained variance, and sign-fixed so the
  largest-magnitude pixel of each mode is positive (reproducible across runs).
- An existing basis is never overwritten. Later datasets (e.g. a test set with
  `--use-existing-norm`) reuse it with `--switch-input-basis` alone.

Inference with a model trained on the RM-residual data:
1. Normalize the intensity frame and base field the same way (sum to 1).
2. dI = intensity - base field.
3. rm_coeffs = dI @ R.T; dI_res = dI - rm_coeffs @ pinv(R).T.
4. Project dI_res onto the same basis modes (coeffs = dI_res_flat @
   pinv(modes); for a PCA basis this equals dI_res_flat @ modes.T, with no
   mean subtraction).
5. Build the input concat([residual coeffs, rm_coeffs]) and normalize it with
   the saved INPUTS mean/std (the rm_coeffs columns are normalized too; the
   mean is all zeros for STD-only norm).
6. Run the model.
7. Denormalize the output with the saved OUTPUTS mean/std (the mean is all
   zeros for STD-only norm).
8. Add the raw (unnormalized) rm_coeffs from step 3 to get the final Zernike
   coefficients.
"""

import numpy as np
from utils.cli_args import save_cli_args
from utils.constants import (
    BASE_INT_FIELD,
    CAMERA_SAMPLING,
    DATA_F,
    EXPLAINED_VARIANCE_RATIO,
    EXTRA_VARS_F,
    INPUTS,
    INPUTS_SUM_TO_ONE,
    INPUTS_Z_SCORE_MEAN,
    INPUTS_Z_SCORE_STD,
    MEAN,
    MODES,
    NORM_RANGE_ONES_INPUT,
    NORM_RANGE_ONES_OUTPUT,
    OUTPUTS,
    OUTPUTS_ARCSINH,
    OUTPUTS_Z_SCORE_MEAN,
    OUTPUTS_Z_SCORE_STD,
    PROC_DATA_P,
    RAW_DATA_P,
    RESPONSE_MATRIX_INV,
    RM_ESTIMATE,
    RESPONSE_MATRICES_P,
    SINGULAR_VALUES,
    ZERNIKE_TERMS,
)
from utils.group_data_from_list import group_data_from_list
from utils.hdf_read_and_write import HDFWriteModule, read_hdf
from utils.load_raw_sim_data import load_raw_sim_data_chunks, raw_sim_data_chunk_paths
from utils.norm import sum_to_one, z_score_normalize
from utils.path import make_dir, path_exists
from utils.printing_and_logging import step_ri, title
from utils.stats_and_error import mse
from utils.terminate_with_message import terminate_with_message

# Temporary data key holding the flattened [rows, pixels] data to project; it
# goes through the shuffle and split so a PCA basis can be fit on training
# rows only, and is removed before anything is written
_TO_PROJECT = '_to_project'


def _build_inputs(coeffs, rm_coeffs):
    """Model inputs: basis coefficients, plus the RM estimate when present."""
    if rm_coeffs is None:
        return coeffs
    return np.concatenate((coeffs, rm_coeffs), axis=-1)


def preprocess_data_llowfs_parser(subparsers):
    subparser = subparsers.add_parser(
        'preprocess_data_llowfs',
        help='preprocess LLOWFS data and optionally compute response-matrix residuals',
    )
    subparser.set_defaults(main=preprocess_data_llowfs)
    subparser.add_argument(
        '--output-tags',
        nargs='+',
        required=True,
        help=(
            'tags of the output datasets to create; the first tag is treated '
            'as the reference dataset when computing normalization constants'
        ),
    )
    subparser.add_argument(
        '--output-tag-percentages',
        type=int,
        nargs='+',
        required=True,
        help=(
            'percentage of split data each output tag receives; must match the '
            'order and count of `--output-tags` and sum to 100'
        ),
    )
    subparser.add_argument(
        '--raw-data-tags',
        nargs='*',
        default=[],
        help='raw simulation tags to merge and split across output datasets',
    )
    subparser.add_argument(
        '--raw-data-tags-dataset-only',
        nargs='+',
        help=(
            'raw simulation tags assigned exclusively to the first output '
            'dataset (`--output-tags` index 0), not split by percentage'
        ),
    )
    subparser.add_argument(
        '--set-slices-dataset-only',
        nargs='+',
        type=int,
        help=(
            'assign row slices exclusively to one output dataset; pass '
            '<dataset_idx> followed by pairs of <idx_low> <idx_high>'
        ),
    )
    subparser.add_argument(
        '--drop-last-row',
        action='store_true',
        help=(
            'drop the last row of the loaded data (after all raw tags are '
            'merged); row indices in `--set-slices-dataset-only` and '
            '`--use-field-diff-mapping` refer to the data after the drop'
        ),
    )
    subparser.add_argument(
        '--switch-input-basis',
        nargs=3,
        required=True,
        help=(
            'project 2D inputs onto basis modes via '
            '<modes_tag> <modes_table> <number_of_modes>'
        ),
    )
    subparser.add_argument(
        '--create-pca-basis',
        help=(
            'fit a new PCA basis on the first output dataset (training) only, '
            'write every mode to the raw data folder with this tag, then load '
            'it back in; requires `--switch-input-basis <this_tag> '
            f'{MODES} <number_of_modes>`'
        ),
    )
    subparser.add_argument(
        '--inputs-sum-to-one',
        action='store_true',
        help='normalize each 2D input intensity frame to sum to 1',
    )
    subparser.add_argument(
        '--use-field-diff',
        help='raw tag containing the aberration-free base intensity field(s)',
    )
    subparser.add_argument(
        '--use-field-diff-mapping',
        nargs='*',
        type=int,
        help=(
            'map base field indices to row ranges: repeat '
            '<base_field_idx> <idx_low> <idx_high>'
        ),
    )
    subparser.add_argument(
        '--use-field-diff-corresponding',
        action='store_true',
        help='subtract a matching base-field row from each input row',
    )
    subparser.add_argument(
        '--offline-jacobian',
        help=(
            'compute linear Zernike estimates and 2D residuals from the response '
            'matrix with tag <response_tag>; input will become the differential '
            'residual intensity along with the response matrix zernike coefficients, '
            'output will become the residual zernike coefficients'
        ),
    )
    subparser.add_argument(
        '--output-arcsinh-transform',
        type=float,
        help=(
            'take the arcsinh of the output data, done before norm; passed value '
            's specifies arcsinh(data / s)'
        ),
    )
    subparser.add_argument(
        '--z-score-inputs-individual',
        action='store_true',
        help='Z-score normalize each input feature individually',
    )
    subparser.add_argument(
        '--z-score-outputs-individual',
        action='store_true',
        help='Z-score normalize each output feature individually',
    )
    subparser.add_argument(
        '--std-norm-inputs-individual',
        action='store_true',
        help='STD normalize each input feature individually (no mean normalization)',
    )
    subparser.add_argument(
        '--std-norm-outputs-individual',
        action='store_true',
        help='STD normalize each output feature individually (no mean normalization)',
    )
    subparser.add_argument(
        '--skip-output-norm-tags',
        nargs='+',
        default=[],
        help=(
            'output tags whose outputs are left unnormalized (e.g. a test set); '
            'normalization constants are still computed and saved as usual'
        ),
    )
    subparser.add_argument(
        '--use-existing-norm',
        help=(
            'existing processed dataset tag to load normalization constants '
            'from instead of computing them from the first output dataset'
        ),
    )
    subparser.add_argument(
        '--disable-shuffle',
        action='store_true',
        help='keep row order without shuffling prior to splitting',
    )
    subparser.add_argument(
        '--fix-seed',
        type=int,
        help='random seed for reproducible shuffling',
    )


def preprocess_data_llowfs(cli_args):
    title('Preprocess data llowfs script')

    output_tags = cli_args['output_tags']
    num_datasets = len(output_tags)
    percentages = cli_args['output_tag_percentages']
    if len(percentages) != num_datasets:
        terminate_with_message(
            '`--output-tag-percentages` must match the number of `--output-tags`'
        )
    if sum(percentages) != 100:
        terminate_with_message('Percentages must sum to 100%')
    skip_output_norm_tags = cli_args.get('skip_output_norm_tags') or []
    unknown_tags = set(skip_output_norm_tags) - set(output_tags)
    if unknown_tags:
        terminate_with_message(
            f'`--skip-output-norm-tags` not in `--output-tags`: {sorted(unknown_tags)}'
        )
    switch_input_basis = cli_args['switch_input_basis']
    create_pca_basis = cli_args.get('create_pca_basis')
    if create_pca_basis:
        if switch_input_basis[0] != create_pca_basis or switch_input_basis[1] != MODES:
            terminate_with_message(
                f'`--create-pca-basis {create_pca_basis}` must be paired with '
                f'`--switch-input-basis {create_pca_basis} {MODES} '
                '<number_of_modes>` so the new basis is the one loaded'
            )
        if cli_args.get('use_existing_norm'):
            terminate_with_message(
                '`--create-pca-basis` cannot be used with `--use-existing-norm`: '
                'a new basis would not match the loaded normalization constants'
            )

    fix_seed = cli_args.get('fix_seed')
    if fix_seed is not None:
        step_ri('Fixing random seed')
        print(f'Seed value: {fix_seed}')
        np.random.seed(fix_seed)

    # ==========================================================================
    step_ri('Preparing output dataset directories')
    print(f'Output tags: {output_tags} (reference for new norm: `{output_tags[0]}`)')
    output_tag_paths = [f'{PROC_DATA_P}/{tag}' for tag in output_tags]
    for out_path in output_tag_paths:
        print(f'Making {out_path}')
        make_dir(out_path)
        save_cli_args(out_path, cli_args, 'preprocess_data_llowfs')

    # ==========================================================================
    step_ri('Loading raw data')
    # Each source contributes (inputs, outputs, dataset assignment); -1 = split.
    in_parts, out_parts, assign_parts = [], [], []

    # Zernike terms and camera sampling of the first loaded tag; every other
    # data tag must have the same Zernike terms
    sim_meta = {}

    def _load_sim_tags(tags, check_meta=True):
        inputs, outputs = [], []
        for tag in tags:
            print(f'Loading raw data chunks for tag `{tag}`')
            in_chunk, out_chunk, zernike_terms, camera_sampling = (
                load_raw_sim_data_chunks(tag)
            )
            if check_meta:
                if not sim_meta:
                    sim_meta[ZERNIKE_TERMS] = zernike_terms
                    sim_meta[CAMERA_SAMPLING] = camera_sampling
                    print(f'Zernike terms: {zernike_terms}')
                elif not np.array_equal(zernike_terms, sim_meta[ZERNIKE_TERMS]):
                    terminate_with_message(
                        f'Zernike terms from tag `{tag}` differ from the first tag'
                    )
            inputs.append(np.asarray(in_chunk, dtype=np.float32))
            outputs.append(np.asarray(out_chunk, dtype=np.float32))
        return np.vstack(inputs), np.vstack(outputs)

    raw_data_tags = cli_args.get('raw_data_tags')
    if raw_data_tags:
        tag_in, tag_out = _load_sim_tags(raw_data_tags)
        in_parts.append(tag_in)
        out_parts.append(tag_out)
        assign_parts.append(np.full(len(tag_in), -1))

    first_ds_only_tags = cli_args.get('raw_data_tags_dataset_only')
    if first_ds_only_tags:
        print(
            f'Automatically assigning `--raw-data-tags-dataset-only` tags '
            f'{first_ds_only_tags} to first output dataset `{output_tags[0]}`'
        )
        tag_in, tag_out = _load_sim_tags(first_ds_only_tags)
        in_parts.append(tag_in)
        out_parts.append(tag_out)
        assign_parts.append(np.zeros(len(tag_in), dtype=int))
        print(
            f'Appended {len(tag_in)} rows exclusively to first dataset '
            f'`{output_tags[0]}`'
        )

    if not in_parts:
        terminate_with_message(
            'No raw data loaded from `--raw-data-tags` or '
            '`--raw-data-tags-dataset-only`'
        )
    input_data = np.vstack(in_parts)
    output_data = np.vstack(out_parts)
    assignment = np.concatenate(assign_parts)
    print(f'Total loaded rows: {len(input_data)}')

    if cli_args.get('drop_last_row'):
        if len(input_data) < 2:
            terminate_with_message('`--drop-last-row` would leave no data')
        print('Dropping the last loaded row')
        input_data = input_data[:-1]
        output_data = output_data[:-1]
        assignment = assignment[:-1]
        print(f'Rows after drop: {len(input_data)}')

    slice_args = cli_args.get('set_slices_dataset_only')
    if slice_args:
        ds_idx, *slice_bounds = slice_args
        if not slice_bounds or len(slice_bounds) % 2 != 0:
            terminate_with_message(
                '`--set-slices-dataset-only` requires <dataset_idx> followed by '
                'one or more <idx_low> <idx_high> pairs'
            )
        if not 0 <= ds_idx < num_datasets:
            terminate_with_message(f'Dataset index {ds_idx} out of range')
        for idx_l, idx_h in group_data_from_list(slice_bounds, 2):
            print(
                f'Dataset {ds_idx} (`{output_tags[ds_idx]}`) slice: {idx_l} - {idx_h}'
            )
            assignment[idx_l:idx_h] = ds_idx

    # ==========================================================================

    inputs_sum_to_one = cli_args.get('inputs_sum_to_one')
    if inputs_sum_to_one:
        step_ri('Normalizing 2D input intensity to sum to 1')
        input_data = sum_to_one(input_data, tuple(range(1, input_data.ndim)))

    use_field_diff = cli_args.get('use_field_diff')
    # Base field saved to the extra variables, shape [1, H, W]
    saved_base_field = None
    if cli_args.get('offline_jacobian') and not use_field_diff:
        terminate_with_message(
            '`--offline-jacobian` requires `--use-field-diff`: the response '
            'matrix acts on differential intensity'
        )
    if use_field_diff:
        step_ri('Subtracting base field for differential intensity')
        base_inputs, _ = _load_sim_tags([use_field_diff], check_meta=False)
        if inputs_sum_to_one:
            base_inputs = sum_to_one(base_inputs, tuple(range(1, base_inputs.ndim)))
        mapping = cli_args.get('use_field_diff_mapping')
        if mapping:
            if len(mapping) % 3 != 0:
                terminate_with_message(
                    '`--use-field-diff-mapping` requires repeated '
                    '<base_field_idx> <idx_low> <idx_high> triplets'
                )
            # Every row must be covered by exactly one mapping range
            coverage = np.zeros(len(input_data), dtype=int)
            for _, idx_low, idx_high in group_data_from_list(mapping, 3):
                coverage[idx_low:idx_high] += 1
            unmapped = np.flatnonzero(coverage == 0)
            overlapping = np.flatnonzero(coverage > 1)
            if len(unmapped) or len(overlapping):
                terminate_with_message(
                    '`--use-field-diff-mapping` must cover every row exactly once '
                    f'({len(input_data)} rows total): {len(unmapped)} unmapped '
                    f'rows (first: {unmapped[:5].tolist()}), {len(overlapping)} '
                    f'rows in overlapping ranges (first: {overlapping[:5].tolist()})'
                )
            for base_idx, idx_low, idx_high in group_data_from_list(mapping, 3):
                print(f'Using base field {base_idx} on rows {idx_low} - {idx_high}')
                input_data[idx_low:idx_high] -= base_inputs[base_idx]
            print('Creating an averaged base field that will be saved')
            base_idxs = np.array(mapping[::3])
            saved_base_field = np.mean(base_inputs[base_idxs], axis=0)[None]
        elif cli_args.get('use_field_diff_corresponding'):
            if len(base_inputs) != len(input_data):
                terminate_with_message(
                    f'`--use-field-diff-corresponding` needs one base field per '
                    f'input row ({len(base_inputs)} base vs {len(input_data)} inputs)'
                )
            print('Subtracting corresponding base field row for each input row')
            input_data -= base_inputs
            print('Creating an averaged base field that will be saved')
            saved_base_field = np.mean(base_inputs, axis=0)[None]
        else:
            print('Subtracting base field row 0 from all inputs')
            input_data -= base_inputs[0]
            saved_base_field = base_inputs[0][None]

    # ==========================================================================
    # The true intensity in terms of RM coeffs
    rm_coeffs = None
    offline_jacobian = cli_args.get('offline_jacobian')
    if offline_jacobian:
        step_ri('Computing response-matrix residuals')
        print(f'Computing 2D residuals using response matrix {offline_jacobian}')
        path = f'{RESPONSE_MATRICES_P}/{offline_jacobian}.h5'
        print(f'Response matrix path: {path}')
        # Inverted Jacobian, stored as [zernikes, pixels]
        resp_mat = read_hdf(path)[RESPONSE_MATRIX_INV][:].astype(np.float32)
        rm_coeffs = input_data.reshape(len(input_data), -1) @ resp_mat.T
        # Re-invert to get the forward Jacobian: pinv gives [pixels, zernikes],
        # transposed to [zernikes, pixels] so that dI_lin = rm_coeffs @ jacobian
        jacobian = np.linalg.pinv(resp_mat).T
        # 2D intensity residual is what gets projected onto the basis modes
        to_project = input_data - (rm_coeffs @ jacobian).reshape(input_data.shape)
        print(f'RM-only Zernike MSE vs truth: {mse(output_data, rm_coeffs):0.3e}')
        label = 'Residual'
    else:
        to_project = input_data
        label = 'Input'

    # Flatten to [rows, pixels] for the basis projection
    to_project = to_project.reshape(len(to_project), -1)

    data = {OUTPUTS: output_data}
    if rm_coeffs is not None:
        data[OUTPUTS] = output_data - rm_coeffs
        data[RM_ESTIMATE] = rm_coeffs

    # Projection happens after the split (it is row-wise, so the result is the
    # same) so that `--create-pca-basis` can fit on training rows only
    data[_TO_PROJECT] = to_project

    # ==========================================================================
    output_arcsinh_transform = cli_args.get('output_arcsinh_transform') or 0
    if output_arcsinh_transform:
        step_ri('Applying arcsinh transform to output')
        print(f'Using s={output_arcsinh_transform}')
        data[OUTPUTS] = np.arcsinh(data[OUTPUTS] / output_arcsinh_transform)

    # ==========================================================================
    if not cli_args.get('disable_shuffle'):
        step_ri('Shuffling rows')
        perm = np.random.permutation(len(assignment))
        data = {key: arr[perm] for key, arr in data.items()}
        assignment = assignment[perm]

    # ==========================================================================
    step_ri('Splitting into output datasets')
    split_mask = assignment == -1
    split_data = {key: arr[split_mask] for key, arr in data.items()}
    num_split = int(split_mask.sum())

    chunks = []
    row_cursor = 0
    for idx, pct in enumerate(percentages):
        if idx == num_datasets - 1:
            # Last dataset takes the rounding remainder so no rows are dropped
            n_rows = num_split - row_cursor
        else:
            n_rows = int(num_split * pct / 100)
        only_mask = assignment == idx
        chunk = {
            key: np.concatenate(
                (arr[row_cursor : row_cursor + n_rows], data[key][only_mask])
            )
            for key, arr in split_data.items()
        }
        num_only = int(only_mask.sum())
        if num_only:
            print(
                f'[`{output_tags[idx]}`] {n_rows} split + {num_only} '
                f'dataset-only = {len(chunk[OUTPUTS])} rows'
            )
        else:
            print(f'[`{output_tags[idx]}`] {n_rows} rows ({pct}%)')
        chunks.append(chunk)
        row_cursor += n_rows

    # ==========================================================================
    if create_pca_basis:
        step_ri('Creating PCA basis from the training dataset')
        print(f'Fitting on `{output_tags[0]}` only ({label.lower()} data)')
        out_dir = f'{RAW_DATA_P}/{create_pca_basis}'
        datafile_path = f'{out_dir}/0_{DATA_F}'
        training_data = np.array(chunks[0][_TO_PROJECT], dtype=np.float64)
        n_rows, n_pixels = training_data.shape
        print(f'Fitting {n_pixels} PCA modes on ({n_rows}, {n_pixels})')
        training_data_mean = training_data.mean(axis=0)
        pca_mode_data = {MEAN: training_data_mean.astype(np.float32)}
        # Give each pixel a zero mean for the fit only
        training_data -= training_data_mean
        # Eigendecomposition is cheaper than running SVD on the full data
        eig_vals, eig_vecs = np.linalg.eigh(training_data.T @ training_data)
        order = np.argsort(eig_vals)[::-1][:n_pixels]
        modes = eig_vecs[:, order].T
        sing_vals = np.sqrt(np.clip(eig_vals[order], 0, None))
        # Fix each mode's arbitrary sign: largest-magnitude pixel is positive
        peak_idxs = np.abs(modes).argmax(axis=1)
        signs = np.sign(modes[np.arange(n_pixels), peak_idxs])
        signs[signs == 0] = 1
        modes *= signs[:, None]
        print(f'Modes shape: {modes.shape}')
        pca_mode_data[MODES] = modes.astype(np.float32)
        pca_mode_data[SINGULAR_VALUES] = sing_vals.astype(np.float32)
        explained = sing_vals**2 / np.sum(training_data**2)
        pca_mode_data[EXPLAINED_VARIANCE_RATIO] = explained.astype(np.float32)
        step_ri('Writing out PCA modes')
        print(f'Creating {out_dir}')
        make_dir(out_dir)
        save_cli_args(out_dir, cli_args, 'preprocess_data_llowfs')
        print(f'Path: {datafile_path}')
        HDFWriteModule(datafile_path).create_and_write_hdf_simple(pca_mode_data)

    # ==========================================================================
    step_ri('Projecting inputs onto required basis')
    modes_tag, modes_table, number_modes = switch_input_basis
    number_modes = int(number_modes)
    modes = read_hdf(raw_sim_data_chunk_paths(modes_tag)[0])[modes_table][:]
    if len(modes) < number_modes:
        terminate_with_message(
            f'Basis `{modes_tag}/{modes_table}` only has {len(modes)} modes, '
            f'{number_modes} requested'
        )
    modes = modes[:number_modes].astype(np.float32).reshape(number_modes, -1)
    n_pixels = to_project.shape[1]
    if modes.shape[1] != n_pixels:
        terminate_with_message(
            f'Basis modes have {modes.shape[1]} pixels, data has {n_pixels}'
        )
    modes_pinv = np.linalg.pinv(modes)
    for output_tag, chunk in zip(output_tags, chunks):
        flat = chunk.pop(_TO_PROJECT)
        coeffs = flat @ modes_pinv
        if len(flat):
            proj_mse = mse(flat, coeffs @ modes)
            print(
                f'[`{output_tag}`] {label} basis projection ({modes_tag}/'
                f'{modes_table}, {number_modes} modes) MSE: {proj_mse:0.3e}'
            )
        chunk[INPUTS] = _build_inputs(coeffs, chunk.get(RM_ESTIMATE))
    print(f'Input shape: {chunks[0][INPUTS].shape}')
    print(f'Output shape: {chunks[0][OUTPUTS].shape}')

    # ==========================================================================
    step_ri('Computing or loading normalization constants')
    # Each spec: (data key, mean key, std key, STD-only flag). STD-only norm
    # stores an all-zero mean so the saved constants work unchanged with the
    # Z-score normalize/denormalize functions.
    norm_specs = []
    for key, mean_key, std_key, z_score_arg, std_norm_arg in (
        (
            INPUTS,
            INPUTS_Z_SCORE_MEAN,
            INPUTS_Z_SCORE_STD,
            'z_score_inputs_individual',
            'std_norm_inputs_individual',
        ),
        (
            OUTPUTS,
            OUTPUTS_Z_SCORE_MEAN,
            OUTPUTS_Z_SCORE_STD,
            'z_score_outputs_individual',
            'std_norm_outputs_individual',
        ),
    ):
        z_score = cli_args.get(z_score_arg)
        std_only = cli_args.get(std_norm_arg)
        if z_score and std_only:
            terminate_with_message(
                f'`--{z_score_arg.replace("_", "-")}` and '
                f'`--{std_norm_arg.replace("_", "-")}` are mutually exclusive'
            )
        if z_score or std_only:
            norm_type = 'STD-only' if std_only else 'Z-score'
            print(f'{key}: {norm_type} normalization')
            norm_specs.append((key, mean_key, std_key, bool(std_only)))

    norm_consts = {}
    use_existing_norm = cli_args.get('use_existing_norm')
    if use_existing_norm:
        norm_path = f'{PROC_DATA_P}/{use_existing_norm}/{EXTRA_VARS_F}'
        if not path_exists(norm_path):
            terminate_with_message(f'Normalization file not found: {norm_path}')
        print(
            f'Loading normalization constants from existing dataset {use_existing_norm}'
        )
        existing_vars = read_hdf(norm_path)
        for key, mean_key, std_key, std_only in norm_specs:
            norm_consts[mean_key] = existing_vars[mean_key][:]
            norm_consts[std_key] = existing_vars[std_key][:]
            # A Z-score norm has a nonzero mean, so it can't be reused as
            # STD-only (and vice versa would silently re-center the data)
            if std_only and np.any(norm_consts[mean_key] != 0):
                terminate_with_message(
                    f'STD-only {key} norm requested, but `{use_existing_norm}` '
                    f'has a nonzero {key} mean (it was Z-score normalized)'
                )
    else:
        print(
            f'Computing normalization constants with respect to the first '
            f'passed output dataset `{output_tags[0]}`'
        )
        for key, mean_key, std_key, std_only in norm_specs:
            norm_type = 'STD-only' if std_only else 'Z-score'
            print(
                f'Calculating individual {key} {norm_type} constants from '
                f'`{output_tags[0]}`'
            )
            mean = np.mean(chunks[0][key], axis=0)
            norm_consts[std_key] = np.std(chunks[0][key], axis=0)
            norm_consts[mean_key] = np.zeros_like(mean) if std_only else mean

    if norm_specs:
        step_ri('Applying normalization to all output datasets')
        for output_tag, chunk in zip(output_tags, chunks):
            for key, mean_key, std_key, _ in norm_specs:
                if key == OUTPUTS and output_tag in skip_output_norm_tags:
                    print(f'[`{output_tag}`] Leaving outputs unnormalized')
                    continue
                chunk[key] = z_score_normalize(
                    chunk[key], norm_consts[mean_key], norm_consts[std_key]
                )

    # ==========================================================================
    step_ri('Writing processed datasets')
    # Extra variables needed for training and inference; always written (even
    # when the norm is loaded from `--use-existing-norm`) so every dataset
    # folder is self-contained
    extra_vars = {
        CAMERA_SAMPLING: sim_meta[CAMERA_SAMPLING],
        ZERNIKE_TERMS: sim_meta[ZERNIKE_TERMS],
        INPUTS_SUM_TO_ONE: bool(inputs_sum_to_one),
        OUTPUTS_ARCSINH: output_arcsinh_transform,
        NORM_RANGE_ONES_INPUT: False,
        NORM_RANGE_ONES_OUTPUT: False,
        **norm_consts,
    }
    # Unnormalized base field (after sum-to-one), subtracted before any
    # normalization at inference time
    if saved_base_field is not None:
        extra_vars[BASE_INT_FIELD] = saved_base_field
    for output_tag, out_path, chunk in zip(output_tags, output_tag_paths, chunks):
        HDFWriteModule(f'{out_path}/{EXTRA_VARS_F}').create_and_write_hdf_simple(
            extra_vars
        )
        datafile_path = f'{out_path}/{DATA_F}'
        print(f'Writing `{output_tag}` to {datafile_path}')
        HDFWriteModule(datafile_path).create_and_write_hdf_simple(chunk)
        print(f'[`{output_tag}`] Input shape: {chunk[INPUTS].shape}')
        print(f'[`{output_tag}`] Output shape: {chunk[OUTPUTS].shape}')
