import numpy as np
from utils.constants import NORM_STABILITY_VALUE


def sum_to_one(data, dims=None):
    """Have the values sum to one.

    Parameters
    ----------
    data : np.array
        The data to have sum to one.
    dims : int or list, optional
        The dimensions to sum along, by default will sum along every dim.

    Returns
    -----
    np.array
        The data that sums to one.
    """
    if np.sum(data) == 0:
        return data
    return data / np.sum(data, axis=dims, keepdims=True)


def z_score_normalize(data, mean, std):
    """Apply Z-score normalization.

    Parameters
    ----------
    data : np.array
        The data to normalize.
    mean : float
        The mean of the data.
    std : float
        The standard deviation of the data.

    Returns
    -----
    np.array
        The z-score normalized data.
    """
    return (data - mean) / std


def z_score_denormalize(data, mean, std):
    """Undo Z-score normalization.

    Parameters
    ----------
    data : np.array
        The data to denormalize.
    mean : float
        The mean of the data.
    std : float
        The standard deviation of the data.

    Returns
    -----
    np.array
        The denormalized data.
    """
    return (data * std) + mean


def modified_log_transform(data, alpha=1.0, in_place=False):
    """Transforms postive and negative values with log10.

    Parameters
    ----------
    data : np.array
        The data to normalize.
    alpha : float
        The alpha parameter - what the data is divided by inside the log.
    in_place : bool
        Whether to modify the array in place.

    Returns
    -----
    np.array
        The normalized data.
    """
    if in_place:
        signs = np.sign(data)
        # Take the absolute value
        np.absolute(data, out=data)
        # Divide the data by alpha
        data /= alpha
        # Add 1 to the data
        data += 1
        # Take the log10
        np.log10(data, out=data)
        # Add back on the original sign
        data *= signs
        return data
    return np.sign(data) * np.log10(np.abs(data) / alpha + 1)


def undo_modified_log_transform(data, alpha=1.0):
    """Undoes the modified log10 transformation.

    Parameters
    ----------
    data : np.array
        The data to denormalize.
    alpha : float
        The alpha parameter - what the data was divided by inside the log.

    Returns
    -----
    np.array
        The denormalized data.
    """
    return np.sign(data) * alpha * (10 ** np.abs(data) - 1)


def min_max_norm(
    data,
    max_min_diff,
    min_x,
    ones_range=False,
    numerical_stability_constant=NORM_STABILITY_VALUE,
):
    """Min max normalize values given the max_min_diff and min_x.

    Parameters
    ----------
    data : np.array
        The data to normalize.
    max_min_diff : float or np.array
        Difference between the min and max values.
    min_x : float or np.array
        The minimum value.
    ones_range : bool
        If true, will normalize between -1 and 1 instead of 0 to 1.
    numerical_stability_constant : float
        A constant added to the denominator for numerical stability.

    Returns
    -----
    np.array
        The normalized data.
    """

    # (data - min_x) / (max_x - min_x)
    # -> (data - min_x) / max_min_diff
    norm = (data - min_x) / (max_min_diff + numerical_stability_constant)
    if ones_range:
        # -> 2 * [ (data - min_x) / max_min_diff ] - 1
        return 2 * norm - 1
    return norm


def min_max_denorm(
    data,
    max_min_diff,
    min_x,
    ones_range=False,
    numerical_stability_constant=NORM_STABILITY_VALUE,
):
    """Min max denormalize values given the max_min_diff and min_x.

    Parameters
    ----------
    data : np.array
        The data to denormalize.
    max_min_diff : float or np.array
        Difference between the min and max values.
    min_x : float or np.array
        The minimum value.
    ones_range : bool
        If true, data was normalized between -1 and 1 instead of 0 to 1.
    numerical_stability_constant : float
        The constant added during normalization for numerical stability.

    Returns
    -----
    np.array
        The denormalized data.
    """

    if ones_range:
        return (
            ((data + 1) / 2) * (max_min_diff + numerical_stability_constant)
        ) + min_x
    # norm = (original - min_x) / max_min_diff
    # -> original = (norm * max_min_diff) + min_x
    return (data * (max_min_diff + numerical_stability_constant)) + min_x


def find_min_max_norm(
    data,
    globally=False,
    ones_range=False,
    round_values=None,
    scale_values=None,
    numerical_stability_constant=NORM_STABILITY_VALUE,
):
    """Find the max_min_diff and min_x and then normalize the data.

    Parameters
    ----------
    data : np.array
        The data to normalize.
    globally : bool, optional
        Whether to normalize across columns.
    ones_range : bool
        If true, will normalize between -1 and 1 instead of 0 to 1.
    round_values : int, optional
        Round the `max_min_diff` and `min_x` to n decimal places as given by
        this argument.
    scale_values : float, optional
        Multiply the `max_min_diff` and `min_x` by a scaling factor.
    numerical_stability_constant : float
        A constant added to the denominator for numerical stability.

    Returns
    -----
    tuple
        (normalized data, max_min_diff, min_x)
    """

    # All elements are equal, set everything to zero for the constant case
    if np.all(data == data[0]):
        data = np.zeros(data.shape)
        return data, data[0], data[0]
    if globally:
        min_x = data.min()
        max_min_diff = data.max() - min_x
    else:
        min_x = data.min(axis=0)
        max_min_diff = data.max(axis=0) - min_x
    if round_values is not None:
        print(f'Original min_x: {min_x}')
        print(f'Original max_min_diff: {max_min_diff}')
        print(f'Rounding values to {round_values} decimal places')
        min_x = np.round(min_x, round_values)
        max_min_diff = np.round(max_min_diff, round_values)
        print(f'Rounded min_x: {min_x}')
        print(f'Rounded max_min_diff: {max_min_diff}')
    if scale_values is not None:
        print(f'Original min_x: {min_x}')
        print(f'Original max_min_diff: {max_min_diff}')
        print(f'Scaling factor: {scale_values}')
        min_x *= scale_values
        max_min_diff *= scale_values
        print(f'Scaled min_x: {min_x}')
        print(f'Scaled max_min_diff: {max_min_diff}')
    normalized = min_max_norm(
        data, max_min_diff, min_x, ones_range, numerical_stability_constant
    )
    return normalized, max_min_diff, min_x
