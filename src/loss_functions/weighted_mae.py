import torch
from utils.group_data_from_list import group_data_from_list
from utils.norm import z_score_denormalize
from utils.terminate_with_message import terminate_with_message


class WeightedMAE(torch.nn.Module):
    def __init__(
        self,
        device,
        mu,
        sigma,
        weighted_modes=None,
        small_amplitude_boost=None,
    ):
        """The WeightedMAE class.

        Parameters
        ----------
        device : str
            The torch device to use.
        mu : np.array
            Per-mode output normalization means.
        sigma : np.array
            Per-mode output normalization STDs.
        weighted_modes : str
            Relative weight for selected output modes; unspecified modes get a weight
            of 1; format: "<mode_idx>,<weight>[,<mode_idx>,<weight>]*".
        small_amplitude_boost : str
            Boost the weight of selected modes when their true amplitude is small;
            format: "<alpha>,<beta>,<mode_idx>[,<mode_idx>]*".

        Notes
        -----
        This loss function should only be used with outputs that are Z-score normalized.
        Mode indices are 0-based positions in the output vector (not Noll indices).
        The `weighted_modes` option gives a relative MAE weighting between output terms.
        The `small_amplitude_boost` gives a boost to small amplitudes:
            - `beta` must be in the same units as the denormalized outputs
            - Errors are computed in normalized units; weights are computed per element
              from the true denormalized amplitude y:
                  Boosted modes:  w = mode_weight * (1 + c(y))
                  Other modes:    w = mode_weight
              where c(y) = alpha * beta / (|y| + beta); reference values:
                  - c(y) =  alpha      at   y  =  0
                  - c(y) =  alpha / 2  at  |y| =  beta
                  - c(y) -> 0          for |y| >> alpha * beta

        Gradients: let e = prediction - truth (normalized units). Since the weights
        depend only on the truth, they are constant with respect to the predictions,
        so the per-element gradient (before the mean) is:
            Pure MAE:              sign(e)
            Weighted MAE:          w_k * sign(e)
            Weighted MAE + boost:  w_k * (1 + c(y)) * sign(e)
                |y| >> alpha * beta  ->  w_k * sign(e)
                 y  =  0             ->  w_k * (1 + alpha) * sign(e)
        """
        super().__init__()

        # Store the output normalization values
        self.register_buffer('mu', torch.from_numpy(mu).to(device))
        self.register_buffer('sigma', torch.from_numpy(sigma).to(device))

        # The number of output mode
        n_modes = len(sigma)

        # Default to a relative weight of 1 on each output mode
        mode_weights = torch.ones(n_modes)
        if weighted_modes is not None:
            print('Using relative mode weighting')
            weighted_mode_vals = weighted_modes.split(',')
            for mode_idx, mode_weight in group_data_from_list(weighted_mode_vals, 2):
                mode_idx = int(mode_idx)
                mode_weight = float(mode_weight)
                if not 0 <= mode_idx < n_modes:
                    terminate_with_message(f'Mode index {mode_idx} out of range')
                print(f'Mode idx {mode_idx}: {mode_weight}')
                mode_weights[mode_idx] = mode_weight

        # Store the relative mode weights
        self.register_buffer('mode_weights', mode_weights.to(device))
        print(f'Mode weights: {mode_weights}')

        self.small_amplitude_boost = False
        if small_amplitude_boost is not None:
            print('Using small amplitude boost')
            self.small_amplitude_boost = True
            alpha, beta, *select_mode_idxs = small_amplitude_boost.split(',')
            self.alpha = float(alpha)
            self.beta = float(beta)
            select_mode_idxs = [int(idx) for idx in select_mode_idxs]
            for mode_idx in select_mode_idxs:
                if not 0 <= mode_idx < n_modes:
                    terminate_with_message(f'Mode index {mode_idx} out of range')
            boost_mask = torch.zeros(n_modes)
            boost_mask[select_mode_idxs] = 1.0
            self.register_buffer('boost_mask', boost_mask.to(device))
            print(
                f'Small amplitude boost: alpha={self.alpha}, '
                f'beta={self.beta}, modes={select_mode_idxs}'
            )

    def forward(self, model_outputs, truth_outputs):
        weights = self.mode_weights
        if self.small_amplitude_boost:
            # True amplitudes in denormalized units
            y = z_score_denormalize(truth_outputs, self.mu, self.sigma)
            boost = self.alpha * self.beta / (y.abs() + self.beta)
            weights = weights * (1 + self.boost_mask * boost)
        abs_diff = (model_outputs - truth_outputs).abs()
        return (weights * abs_diff).mean()
