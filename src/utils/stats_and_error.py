"""
The following statistical functions are implemented (some might not be useful
or standard, but they are all there just in case):
    Function Name         Acronym  Equation
    -------------         -------  --------
    sum_of_abs                     Σ_i abs(x_i)
    mean_of_abs                    Σ_i abs(x_i) / N
    root_sum_of_abs                sqrt( Σ_i abs(x_i) )
    root_mean_of_abs               sqrt( Σ_i abs(x_i) / N )
    sum_of_squares                 Σ_i (x_i)**2
    mean_of_squares                Σ_i (x_i)**2 / N
    root_sum_of_squares   RSS      sqrt( Σ_i (x_i)**2 )
    root_mean_of_squares  RMS      sqrt( Σ_i (x_i)**2 / N )

The following error metrics are implemented (takes two arrays):
    Function Name           Acronym   Equation
    -------------           -------   --------
    mean_absolute_error     MAE       Σ_i abs(x1_i - x2_i) / N
    mean_square_error       MSE       Σ_i (x1_i - x2_i)**2 / N
    root_mean_square_error  RMSE      sqrt( Σ_i (x1_i - x2_i)**2 / N )
    percent_error                     abs((x2 - x1)/x1); x1 is truth
    symmetric_mean_absolute_percentage_error
                            SMAPE     mean(abs(x1-x2)/((abs(x1)+abs(x2))/2))*100
    r2

If a function has an acronym, it can be accessed via it instead.

All functions take the `axes` argument, it is the axes that should be summed or
averaged over. The value must be either None (all axes), a single integer, or a
tuple of integers.
"""

import numpy as np

# ==============================================================================
# Statistical functions


def sum_of_abs(x, axes=None):
    return np.sum(np.abs(x), axes)


def mean_of_abs(x, axes=None):
    return np.mean(np.abs(x), axes)


def root_sum_of_abs(x, axes=None):
    return sum_of_abs(x, axes) ** 0.5


def root_mean_of_abs(x, axes=None):
    return mean_of_abs(x, axes) ** 0.5


def sum_of_squares(x, axes=None):
    return np.sum(x**2, axes)


def mean_of_squares(x, axes=None):
    return np.mean(x**2, axes)


def root_sum_of_squares(x, axes=None):
    return sum_of_squares(x, axes) ** 0.5


def root_mean_of_squares(x, axes=None):
    return mean_of_squares(x, axes) ** 0.5


# ==============================================================================
# Error functions


def mean_absolute_error(x1, x2, axes=None):
    return mean_of_abs(x1 - x2, axes)


def mean_square_error(x1, x2, axes=None):
    return mean_of_squares(x1 - x2, axes)


def root_mean_square_error(x1, x2, axes=None):
    return root_mean_of_squares(x1 - x2, axes)


def percent_error(truth, x):
    return np.abs((x - truth) / truth)


def symmetric_mean_absolute_percentage_error(truth, x, axes=None):
    values = np.abs(truth - x) / ((np.abs(truth) + np.abs(x)) / 2)
    values = np.nan_to_num(values, nan=0)
    return np.mean(values, axis=axes) * 100


def r2(truth, x, return_errors=False):
    # Data should be shape (rows, ...)
    # Error from the predictions
    model_error = sum_of_squares(truth - x, 0)
    # Error from guessing the mean
    mean_error = sum_of_squares(truth - truth.mean(axis=0), 0)
    # R^2 describes much better the model predictions are
    # than just guessing the mean of the data
    r2_per_value = 1 - model_error / mean_error
    if return_errors:
        return r2_per_value, model_error, mean_error
    return r2_per_value


# ==============================================================================
# Shorthand functions


def rss(*args, **kwargs):
    return root_sum_of_squares(*args, **kwargs)


def rms(*args, **kwargs):
    return root_mean_of_squares(*args, **kwargs)


def mae(*args, **kwargs):
    return mean_absolute_error(*args, **kwargs)


def mse(*args, **kwargs):
    return mean_square_error(*args, **kwargs)


def rmse(*args, **kwargs):
    return root_mean_square_error(*args, **kwargs)


def smape(*args, **kwargs):
    return symmetric_mean_absolute_percentage_error(*args, **kwargs)
