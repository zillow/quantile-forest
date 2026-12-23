from libc.math cimport NAN, ceil, fabs, floor, fma, fmin, fmod, frexp, ldexp, round
from libcpp.algorithm cimport sort as sort_cpp
from libcpp.map cimport map
from libcpp.pair cimport pair
from libcpp.queue cimport priority_queue
from libcpp.string cimport string
from libcpp.vector cimport vector

import numpy as np
cimport numpy as cnp

from ._utils cimport parallel_qsort_asc

cnp.import_array()


cpdef double calc_mean(vector[double]& inputs) noexcept nogil:
    """Return the mean for list of inputs.

    Parameters
    ----------
    inputs : list of floats
        List of inputs from which to compute mean.

    Returns
    -------
    out : float
        Mean for `inputs` as float.
    """
    cdef intp_t n_inputs
    cdef intp_t i
    cdef double out = 0

    n_inputs = inputs.size()

    if n_inputs < 1:
        return out

    for i in range(n_inputs):
        out += inputs[i]
    out /= <double>n_inputs

    return out


cpdef double calc_weighted_mean(
    vector[double]& inputs,
    vector[double]& weights,
) noexcept nogil:
    """Return the mean for list of weighted inputs.

    Parameters
    ----------
    inputs : list of floats
        List of inputs from which to compute mean.

    weights : list of ints
        List of weights for `inputs`.

    Returns
    -------
    out : float
        Mean for `inputs` as float.
    """
    cdef intp_t n_inputs
    cdef intp_t i
    cdef double weight, cum_weights
    cdef double out = 0

    n_inputs = inputs.size()

    if n_inputs < 1:
        return out

    cum_weights = 0
    for i in range(n_inputs):
        weight = weights[i]
        if weight > 0:
            out += inputs[i] * <double>weight
            cum_weights += weight
    out /= <double>cum_weights

    return out


cdef inline double calc_quantile_index(
    double n,
    double quantile,
    double C,
) noexcept nogil:
    """Return the 0-based (fractional) index of a quantile.

    The index is ``(n + 1 - 2C)q + C - 1``, the 0-based form of the input rank
    ``x = (n + 1 - 2C)q + C``, where ``n`` is the number of inputs (or the total
    weight) and ``C`` is a constant (degree of freedom). ``C = 1`` matches
    NumPy's "linear" method, ``C = 1/2`` its "hazen" method, and ``C = 0`` its
    "weibull" method.

    The index is computed with one multiplication and one addition of the
    constant ``C - 1``, which avoids extra rounding at exact ranks. For
    ``C = 1``, this is exactly NumPy's ``(n - 1)q``.
    """
    return quantile * (n - (2 * C - 1)) + (C - 1)


cdef struct weighted_rank:
    double high
    double low


cdef inline weighted_rank rank_sum(double left, double right) noexcept nogil:
    """Keep the rounding residual of a sum (TwoSum)."""
    cdef double high = left + right
    cdef double rounded_right = high - left
    return weighted_rank(high, (left - (high - rounded_right)) + (right - rounded_right))


cdef inline weighted_rank rank_add(weighted_rank left, weighted_rank right) noexcept nogil:
    cdef weighted_rank high_sum = rank_sum(left.high, right.high)
    return rank_sum(high_sum.high, high_sum.low + (left.low + right.low))


cdef inline weighted_rank rank_scale(weighted_rank rank, double factor) noexcept nogil:
    cdef double high = rank.high * factor
    return rank_sum(high, fma(rank.high, factor, -high) + rank.low * factor)


cdef inline weighted_rank rank_subtract(weighted_rank left, weighted_rank right) noexcept nogil:
    return rank_add(left, weighted_rank(-right.high, -right.low))


cdef inline double calc_inverted_cdf_quantile(
    vector[double]& inputs,
    double quantile,
    bint average,
) noexcept nogil:
    """Return a quantile of sorted inputs from their inverted CDF.

    The quantile is the smallest input such that a fraction ``q`` of the
    inputs are at or below it. If `average` and that fraction is exact (that
    is, ``q`` times the number of inputs is an integer), then the input and
    the next one are averaged, which makes the median the usual median. These
    match NumPy's "inverted_cdf" and "averaged_inverted_cdf" methods.
    """
    cdef intp_t n_inputs = inputs.size()
    cdef double target = quantile * n_inputs
    cdef intp_t k

    if target >= n_inputs:
        return inputs[n_inputs - 1]
    if target < 1:
        return inputs[0]

    k = <intp_t>floor(target)
    if target == k:  # exactly k inputs are at or below the k-th input
        if average:
            # Average the k-th and next inputs, with NumPy's arithmetic.
            return inputs[k] - (inputs[k] - inputs[k - 1]) * 0.5
        return inputs[k - 1]
    return inputs[k]


cpdef vector[double] calc_quantile(
    vector[double]& inputs,
    vector[double] quantiles,
    char* interpolation=b"linear",
    bint issorted=<bint>False,
    double C=1,
) noexcept nogil:
    """Return quantiles for list of inputs.

    A desired quantile is calculated from the input rank ``x`` such that
    ``x = (N + 1 - 2C)q + C``, where ``q`` is the quantile, ``N`` is the
    number of samples, and ``C`` is a constant (degree of freedom).

    If the desired quantile lies between two input ranks ``i < j``, then the
    quantile is interpolated based on the specified `interpolation` method.

    Parameters
    ----------
    inputs : list of floats
        List of inputs from which to compute quantiles.

    quantiles : list of floats
        Quantiles in the range [0, 1] to compute.

    interpolation : {"linear", "lower", "higher", "midpoint", "nearest", \
            "inverted_cdf", "averaged_inverted_cdf"}, default="linear"
        Specifies the interpolation method to use when the desired quantile
        lies between two data points ``i < j``:

        - If "'linear", then ``i + (j - i) * fraction``, where ``fraction`` is
          the fractional part of the index surrounded by ``i`` and ``j``.
        - If "lower", then ``i``.
        - If "higher", then ``j``.
        - If "nearest", then ``i`` or ``j``, whichever is nearest.
        - If "midpoint", then ``(i + j) / 2``.

        Or, instead of the input rank ``x``, use the inverted cumulative
        distribution function (CDF), as NumPy's methods of the same names do:

        - If "inverted_cdf", then the smallest input such that a fraction
          ``q`` of the inputs are at or below it.
        - If "averaged_inverted_cdf", then the same, except that if the
          fraction is exact, the input and the next one are averaged.

    issorted : bool, default=False
        Inputs are sorted in ascending order.

    C : float, default=1
        The constant ``C`` in the input rank ``x``, in the range [0, 1]. The
        default of 1 matches NumPy's "linear" method, 1/2 matches "hazen", and
        0 matches "weibull". With other values, the interpolation methods are
        applied at the same rank.

    Returns
    -------
    out : array-like of shape (n_quantiles,)
        Quantiles for `inputs` as floats. Empty list if empty inputs.
    """
    cdef intp_t n_inputs, n_quantiles
    cdef string s_interpolation
    cdef bint inverted_cdf, average
    cdef intp_t i
    cdef double quantile
    cdef double idx, v_floor, v_ceil, frac
    cdef vector[double] out

    n_inputs = inputs.size()
    n_quantiles = quantiles.size()

    s_interpolation = <string>interpolation
    average = s_interpolation == <char*>b"averaged_inverted_cdf"
    inverted_cdf = average or s_interpolation == <char*>b"inverted_cdf"

    if n_inputs < 1:
        return out
    elif n_inputs == 1:
        out = vector[double](n_quantiles)
        for i in range(n_quantiles):
            out[i] = inputs[0]
        return out

    if not issorted:
        sort_cpp(inputs.begin(), inputs.end())

    out = vector[double](n_quantiles)

    for i in range(n_quantiles):
        quantile = quantiles[i]

        if inverted_cdf:
            out[i] = calc_inverted_cdf_quantile(inputs, quantile, average)
            continue

        # Calculate the quantile's (potentially fractional) index.
        idx = calc_quantile_index(<double>n_inputs, quantile, C)

        # Check if the quantile is the first or last value.
        if idx >= <int>n_inputs - 1:
            out[i] = inputs[n_inputs - 1]
            continue
        if idx <= 0:
            out[i] = inputs[0]
            continue

        v_floor = inputs[<intp_t>floor(idx)]
        v_ceil = inputs[<intp_t>ceil(idx)]

        # Check if the quantile does not lie between two values.
        if v_floor == v_ceil:
            out[i] = v_floor
            continue

        # Calculate the fractional remainder.
        frac = idx % (<int>floor(idx)) if idx >= 1 else idx

        # Interpolate the quantile, as it lies between two values.
        if s_interpolation == <char*>b"lower":
            out[i] = v_floor
        elif s_interpolation == <char*>b"higher":
            out[i] = v_ceil
        elif s_interpolation == <char*>b"midpoint":
            out[i] = 0.5 * (v_floor + v_ceil)
        elif s_interpolation == <char*>b"nearest":
            if fabs(frac - 0.5) < 1e-16:
                out[i] = inputs[<intp_t>(round(idx / 2) * 2)]
            else:
                out[i] = v_floor if frac < 0.5 else v_ceil
        elif s_interpolation == <char*>b"linear":
            out[i] = v_floor + frac * (v_ceil - v_floor)

    return out


cpdef vector[double] calc_weighted_quantile(
    vector[double]& inputs,
    vector[double]& weights,
    vector[double] quantiles,
    char* interpolation=b"linear",
    bint issorted=<bint>False,
    double C=1,
) noexcept nogil:
    """Return quantiles for list of weighted inputs.

    The weighted quantile is calculated by first calculating the empirical
    cumulative distribution function (ECDF) from the weights, treating an
    input with weight ``w`` as occupying ``w`` consecutive ranks, and then
    finding the inputs on either side of the desired rank. Inputs with zero
    weight are ignored.

    If the weights represent frequencies of appearance ``f_v`` for each value
    ``v``, the output is equivalent to calculating the unweighted quantile
    with each value ``v`` appearing ``f_v`` times.

    A desired quantile is calculated from the input rank ``x`` such that
    ``x = (W + 1 - 2C)q + C``, where ``q`` is the quantile, ``W`` is the
    total weight, and ``C`` is a constant (degree of freedom). That is, as
    ``q`` runs from 0 to 1, ``x`` runs from the first rank to the last,
    extended past them by ``1 - C``.

    An input with weight ``w`` below 1 occupies a single rank instead, at the
    centre of where its ``w`` ranks would be, so the centres of neighbouring
    inputs are always half their total weight apart. If the first or last
    input has weight ``w`` below 1, ``x`` runs from or to its rank, extended
    past it by ``(1 - C)w``. So quantiles still run from the first input to
    the last (for ``C = 1``), and linear interpolation stays continuous in
    ``q``. Scaling weights that are all at most 1 (keeping them at most 1)
    does not change the quantiles, so inputs of equal weight at most 1 give
    the unweighted quantiles. With "nearest", a tie goes to the even positive-weight
    input index if all weights are at most 1 or either input has weight below 1.
    An input with weight below 1 can still bend the interpolation between its
    neighbours, even when its weight is very small.

    Equal inputs with positive weight form a run of ties. In the rules above,
    both ends of a run take the heaviest weight ``w`` in the run, so the order
    of the tied inputs does not change the quantiles.

    If the desired quantile lies between two input ranks ``i < j``, then the
    quantile is interpolated based on the specified `interpolation` method.

    Parameters
    ----------
    inputs : list of floats
        List of inputs from which to compute quantiles.

    weights : list of floats
        List of weights for `inputs`.

    quantiles : list of floats
        Quantiles in the range [0, 1] to compute.

    interpolation : {"linear", "lower", "higher", "midpoint", "nearest", \
            "inverted_cdf", "averaged_inverted_cdf"}, default="linear"
        Specifies the interpolation method to use when the desired quantile
        lies between two data points ``i < j``:

        - If "linear", then ``i + (j - i) * fraction``, where ``fraction`` is
          the fractional part of the index surrounded by ``i`` and ``j``.
        - If "lower", then ``i``.
        - If "higher", then ``j``.
        - If "nearest", then ``i`` or ``j``, whichever is nearest.
        - If "midpoint", then ``(i + j) / 2``.

        Or, instead of the input rank ``x``, use the inverted cumulative
        distribution function (CDF) of the weights, which depends only on the
        relative weights:

        - If "inverted_cdf", then the first input whose cumulative weight
          reaches the fraction ``q`` of the total weight.
        - If "averaged_inverted_cdf", then the same, except that if the
          cumulative weight equals that fraction exactly, the input and the
          next one with positive weight are averaged.

        For both methods, the quantile at 1 is the largest input with
        positive weight.

        For integer weights, these match NumPy's methods of the same names
        with each input repeated, as does scikit-learn's
        ``_weighted_percentile`` (``average=True`` for the averaged method).

    issorted : bool, default=False
        Inputs and weights are sorted by inputs in ascending order.

    C : float, default=1
        The constant ``C`` in the input rank ``x``, in the range [0, 1]. The
        default of 1 matches NumPy's "linear" method, 1/2 matches "hazen", and
        0 matches "weibull". With other values, the interpolation methods are
        applied at the same rank.

    Returns
    -------
    out : array-like of shape (n_quantiles,)
        Quantiles for `inputs` as floats. Empty list if empty inputs.
    """
    cdef intp_t n_inputs, n_quantiles
    cdef string s_interpolation
    cdef bint inverted_cdf, average
    cdef intp_t i, j, k
    cdef intp_t idx_floor, idx_ceil, idx_last
    cdef intp_t n_floor, run_start, run_end
    cdef int weight_exponent
    cdef double total_weight, weight_unit, min_weight
    cdef double w_first, w_last, w_floor, w_ceil, run_weight
    cdef double quantile, pos, pos_floor, frac, target
    cdef double v_floor, v_ceil, midpoint_delta
    cdef bint fractional = False
    cdef bint all_weights_at_most_one
    cdef bint frequency_tie = True
    cdef weighted_rank running_weight, pos_lo, pos_hi, span, rank_pos, delta, gap
    cdef vector[weighted_rank] last_positions
    cdef vector[double] cum_weights, sorted_quantile_indices, end_weights
    cdef vector[double] out, positive_inputs

    n_inputs = inputs.size()
    n_quantiles = quantiles.size()

    s_interpolation = <string>interpolation
    average = s_interpolation == <char*>b"averaged_inverted_cdf"
    inverted_cdf = average or s_interpolation == <char*>b"inverted_cdf"

    if n_inputs < 1:
        return out

    if not issorted:
        parallel_qsort_asc(inputs, weights, 0, n_inputs - 1)

    cum_weights = vector[double](n_inputs)

    # Calculate the empirical cumulative distribution function (ECDF).
    cum_weights[0] = weights[0]
    for i in range(1, n_inputs):
        cum_weights[i] = cum_weights[i - 1] + weights[i]

    total_weight = cum_weights[n_inputs - 1]
    if total_weight <= 0:
        return out

    # Inputs with zero weight are never part of the distribution.
    idx_floor = 0
    while weights[idx_floor] <= 0:
        idx_floor += 1
    j = idx_floor

    if not inverted_cdf:
        idx_last = n_inputs - 1
        while weights[idx_last] <= 0:
            idx_last -= 1
        weight_unit = min_weight = weights[idx_floor]
        for i in range(idx_floor + 1, idx_last + 1):
            if weights[i] > weight_unit:
                weight_unit = weights[i]
            elif 0 < weights[i] < min_weight:
                min_weight = weights[i]
        fractional = min_weight < 1

        if fractional and min_weight == weight_unit:
            # Equal positive weights give the unweighted result, including its
            # treatment of exact integer ranks and ties.
            for i in range(idx_floor, idx_last + 1):
                if weights[i] > 0:
                    positive_inputs.push_back(inputs[i])
            return calc_quantile(positive_inputs, quantiles, interpolation, True, C)

        if fractional:
            # Scale small weights by a power of two. This keeps tiny weights
            # away from underflow without moving exact binary ranks and ties.
            all_weights_at_most_one = weight_unit <= 1
            if weight_unit < 1:
                frexp(weight_unit, &weight_exponent)
                weight_unit = ldexp(1.0, weight_exponent)
            else:
                weight_unit = 1
            running_weight = weighted_rank(0, 0)
            last_positions = vector[weighted_rank](n_inputs)
            end_weights = vector[double](n_inputs)
            run_start = idx_floor
            while run_start <= idx_last:
                # Find the run of ties.
                run_end = run_start
                run_weight = 0
                while run_end <= idx_last and (
                    run_end == run_start
                    or inputs[run_end] == inputs[run_start]
                ):
                    w_floor = weights[run_end] / weight_unit
                    running_weight = rank_add(running_weight, weighted_rank(w_floor, 0))
                    run_weight = max(run_weight, fmin(w_floor, 1))
                    run_end += 1
                # Shift the last position up by 1/2 so tiny initial ranks are
                # near zero. Keep the residual so ranks after large weights
                # can still differ by less than one floating-point step.
                for i in range(run_start, run_end):
                    end_weights[i] = run_weight
                    last_positions[i] = rank_add(
                        running_weight, weighted_rank(-run_weight * 0.5, 0)
                    )
                run_start = run_end
            w_first = end_weights[idx_floor]
            w_last = end_weights[idx_last]
            # Extend the first and last ranks by (1 - C) times their weights,
            # capped at one per endpoint as in the original frequency ranks.
            pos_lo = rank_scale(weighted_rank(w_first, 0), C - 0.5)
            pos_hi = rank_add(
                last_positions[idx_last], rank_scale(weighted_rank(w_last, 0), 1 - C)
            )
            span = rank_subtract(pos_hi, pos_lo)

    # Get the indices that would sort the quantiles in ascending order.
    sorted_quantile_indices = vector[double](n_quantiles)
    for i in range(<intp_t>(sorted_quantile_indices.size())):
        sorted_quantile_indices[i] = <double>i

    # Sort the quantiles in ascending order to help reuse calculations.
    # The sorted indices allow assigning output based on the input ordering.
    parallel_qsort_asc(quantiles, sorted_quantile_indices, 0, n_quantiles - 1)

    out = vector[double](n_quantiles)

    if inverted_cdf:
        # Find the first input with positive weight whose cumulative weight
        # reaches the fraction `quantile` of the total weight.
        idx_last = n_inputs - 1
        while weights[idx_last] <= 0:
            idx_last -= 1
        for i in range(n_quantiles):
            k = <intp_t>sorted_quantile_indices[i]
            # A small final weight can round away in the cumulative sum.
            if quantiles[i] == 1:
                out[k] = inputs[idx_last]
                continue
            target = quantiles[i] * total_weight
            while j < idx_last and (weights[j] <= 0 or cum_weights[j] < target):
                j += 1
            out[k] = inputs[j]
            if average and cum_weights[j] == target:
                # Average the input and the next one with positive weight,
                # with NumPy's arithmetic.
                idx_ceil = j + 1
                while idx_ceil < idx_last and weights[idx_ceil] <= 0:
                    idx_ceil += 1
                if idx_ceil <= idx_last:
                    out[k] = inputs[idx_ceil] - (inputs[idx_ceil] - inputs[j]) * 0.5
        return out

    # The number of inputs with positive weight up to and including the floor.
    n_floor = 0

    for i in range(n_quantiles):
        quantile = quantiles[i]

        # Assign the output based on the input quantile ordering.
        k = <intp_t>sorted_quantile_indices[i]

        if fractional:
            if quantile == 0:
                out[k] = inputs[idx_floor]
                continue
            if quantile == 1:
                out[k] = inputs[idx_last]
                continue
            rank_pos = rank_add(pos_lo, rank_scale(span, quantile))
            while j <= idx_last:
                if weights[j] > 0:
                    delta = rank_subtract(rank_pos, last_positions[j])
                    if delta.high < 0:
                        break
                    idx_floor = j
                    n_floor += 1
                j += 1
            delta = rank_subtract(rank_pos, last_positions[idx_floor])
            frac = delta.high
        else:
            # Retain the frequency-rank arithmetic for weights of at least 1.
            pos = calc_quantile_index(total_weight, quantile, C)
            while j < n_inputs and cum_weights[j] - 1 <= pos:
                if weights[j] > 0:
                    idx_floor = j
                j += 1
            pos_floor = cum_weights[idx_floor] - 1
            frac = pos - pos_floor

        # Check if the quantile lies within the positions of the first input.
        if frac < 0:
            out[k] = inputs[idx_floor]
            continue

        # Find the next input with positive weight.
        idx_ceil = idx_floor + 1
        while idx_ceil < n_inputs and weights[idx_ceil] <= 0:
            idx_ceil += 1

        # Check if the floor input is the last input with positive weight.
        if idx_ceil >= n_inputs:
            out[k] = inputs[idx_floor]
            continue

        v_floor = inputs[idx_floor]
        v_ceil = inputs[idx_ceil]
        # Check if the quantile lies at the floor value or within the ceiling.
        if frac <= 0 or v_floor == v_ceil:
            out[k] = v_floor
            continue
        if fractional:
            w_floor = end_weights[idx_floor]
            w_ceil = end_weights[idx_ceil]
            gap = rank_scale(rank_sum(w_floor, w_ceil), 0.5)
            # Compare compensated distances before division. The rounded
            # fraction alone could turn a near-boundary rank into an exact one.
            if rank_subtract(delta, gap).high >= 0:
                out[k] = v_ceil
                continue
        elif frac >= 1:
            out[k] = v_ceil
            continue

        # Interpolate the quantile, as it lies between two values.
        if s_interpolation == <char*>b"lower":
            out[k] = v_floor
        elif s_interpolation == <char*>b"higher":
            out[k] = v_ceil
        elif s_interpolation == <char*>b"midpoint":
            out[k] = 0.5 * (v_floor + v_ceil)
        elif s_interpolation == <char*>b"nearest":
            if fractional:
                midpoint_delta = rank_subtract(delta, rank_scale(gap, 0.5)).high
                frequency_tie = not all_weights_at_most_one and w_floor == 1 and w_ceil == 1
            else:
                midpoint_delta = frac - 0.5
            if midpoint_delta == 0:
                # Use even frequency ranks for repeated positions and even
                # positive-weight input indices for single fractional ranks.
                if frequency_tie:
                    if fractional:
                        delta = rank_add(last_positions[idx_floor], weighted_rank(-0.5, 0))
                        # Reduce both terms modulo 2 before adding them, so a
                        # large rank does not round away its low-order parity.
                        delta = rank_sum(fmod(delta.high, 2), fmod(delta.low, 2))
                        out[k] = v_floor if delta.low == 0 and fmod(delta.high, 2) == 0 else v_ceil
                    else:
                        out[k] = v_floor if floor(pos_floor / 2) * 2 == pos_floor else v_ceil
                else:
                    out[k] = v_floor if (n_floor - 1) % 2 == 0 else v_ceil
            else:
                out[k] = v_floor if midpoint_delta < 0 else v_ceil
        elif s_interpolation == <char*>b"linear":
            if fractional:
                frac = (delta.high + delta.low) / (gap.high + gap.low)
            out[k] = v_floor + frac * (v_ceil - v_floor)

    return out


cpdef double calc_quantile_rank(
    vector[double]& inputs,
    double score,
    char* kind=b"rank",
    bint issorted=<bint>False,
) noexcept nogil:
    """Return quantile rank of score relative to inputs.

    Parameters
    ----------
    inputs : list of floats
        List of inputs with which `score` is compared.

    score : float
        Value for which to get quantile rank.

    kind : {"rank", "weak", "strict", "mean"}, default="rank"
        Specifies the interpretation of the resulting score:

        - If "rank", then average percentage ranking of score. If multiple
          matches, average the percentage rankings of all matching scores.
        - If "weak", then only values that are less than or equal to the
          provided score are counted. Corresponds to the definition of a
          cumulative distribution function.
        - If "strict", then similar to "weak", except that only values that
          are strictly less than the provided score are counted.
        - If "mean", then the average of the "weak" and "strict" scores.

    issorted : bool, default=False
        Inputs are sorted in ascending order.

    Returns
    -------
    out : float
        Quantile rank for `score` as float. -1 if empty inputs.
    """
    cdef intp_t n_inputs
    cdef string s_kind
    cdef intp_t i
    cdef int left, right
    cdef double out = -1

    n_inputs = inputs.size()

    s_kind = <string>kind

    if n_inputs < 1:
        return out

    if not issorted:
        sort_cpp(inputs.begin(), inputs.end())

    left = 0
    right = 0
    for i in range(n_inputs):
        if inputs[i] < score:
            left = right = <int>i + 1
        elif inputs[i] == score:
            right = <int>i + 1
        else:
            break

    if s_kind == <char*>b"rank":
        out = (right + left + (1 if right > left else 0)) * 0.5 / n_inputs
    elif s_kind == <char*>b"weak":
        out = right / (<double>n_inputs)
    elif s_kind == <char*>b"strict":
        out = left / (<double>n_inputs)
    elif s_kind == <char*>b"mean":
        out = (left + right) * 0.5 / n_inputs

    return out


cpdef double calc_weighted_quantile_rank(
    vector[double]& inputs,
    vector[double]& weights,
    double score,
    char* kind=b"rank",
) noexcept nogil:
    """Return quantile rank of score relative to weighted inputs.

    An input with weight ``w`` counts like ``w`` repeated inputs, so that
    integer weights give the same rank as `calc_quantile_rank` with each
    input repeated. Inputs with zero weight are ignored.

    Parameters
    ----------
    inputs : list of floats
        List of inputs with which `score` is compared.

    weights : list of floats
        List of weights for `inputs`.

    score : float
        Value for which to get quantile rank.

    kind : {"rank", "weak", "strict", "mean"}, default="rank"
        Specifies the interpretation of the resulting score:

        - If "rank", then average percentage ranking of score. If multiple
          matches, average the percentage rankings of all matching scores.
          If the matching inputs have a total weight below 1, then the
          "weak" rank.
        - If "weak", then only values that are less than or equal to the
          provided score are counted. Corresponds to the definition of a
          cumulative distribution function.
        - If "strict", then similar to "weak", except that only values that
          are strictly less than the provided score are counted.
        - If "mean", then the average of the "weak" and "strict" scores.

    Returns
    -------
    out : float
        Quantile rank for `score` as float. -1 if empty inputs or if the
        total weight is not positive.
    """
    cdef intp_t n_inputs
    cdef string s_kind
    cdef intp_t i
    cdef double left, right, total_weight, tie
    cdef double out = -1

    n_inputs = inputs.size()

    s_kind = <string>kind

    # Sum the weights of the inputs below (left) and up to (right) the score.
    left = 0
    right = 0
    total_weight = 0
    for i in range(n_inputs):
        if weights[i] > 0:
            total_weight += weights[i]
            if inputs[i] < score:
                left += weights[i]
            if inputs[i] <= score:
                right += weights[i]

    if total_weight <= 0:
        return out

    if s_kind == <char*>b"rank":
        # The matching inputs take the ranks from `left + 1` to `right`, so
        # their average rank is `(left + 1 + right) / 2`. If their total weight
        # is below 1, use it in place of 1, which gives the "weak" rank.
        tie = right - left
        if tie > 1:
            tie = 1
        out = (right + left + tie) * 0.5 / total_weight
    elif s_kind == <char*>b"weak":
        out = right / total_weight
    elif s_kind == <char*>b"strict":
        out = left / total_weight
    elif s_kind == <char*>b"mean":
        out = (left + right) * 0.5 / total_weight

    return out


def _compact_from_padded(y_train_leaves, n_outputs):
    """Return the compact layout of training indices that are padded with 0s.

    Parameters
    ----------
    y_train_leaves : array-like of shape \
            (n_estimators, n_nodes, n_outputs, n_indices)
        The one-based indices of the training samples of each node, padded to
        equal length with 0s, as earlier versions stored them.

    n_outputs : int
        Number of outputs, for an empty `y_train_leaves`.

    Returns
    -------
    tree_offsets, leaf_offsets, y_train_indices : arrays
        The compact layout, as described for `QuantileForest`.
    """
    y_train_leaves = np.asarray(y_train_leaves)
    if y_train_leaves.size > 0 and y_train_leaves.shape[2] != n_outputs:
        raise ValueError(
            f"y_train_leaves must have {n_outputs} outputs, got shape {y_train_leaves.shape}."
        )
    # A node keeps the same number of samples for every output.
    is_stored = (y_train_leaves != 0).any(axis=2)
    n_stored = is_stored.sum(axis=2)
    leaf_offsets = np.zeros((n_stored.shape[0], n_stored.shape[1] + 1), dtype=np.int64)
    np.cumsum(n_stored, axis=1, out=leaf_offsets[:, 1:])
    tree_offsets = np.zeros(n_stored.shape[0] + 1, dtype=np.int64)
    np.cumsum(leaf_offsets[:, -1], out=tree_offsets[1:])
    y_train_indices = np.empty((n_outputs, n_stored.sum()), dtype=np.int64)
    for output in range(y_train_leaves.shape[2]):
        y_train_indices[output] = y_train_leaves[:, :, output, :][is_stored]
    return tree_offsets, leaf_offsets, y_train_indices


cdef class QuantileForest:
    """Representation of a quantile forest.

    The training samples of each node are stored without padding, so that
    the memory taken is proportional to the number of samples stored, however
    unevenly they are spread across the nodes: those of node ``n`` of tree
    ``t`` are ``y_train_indices[:, start:end]``, where ``start`` is
    ``tree_offsets[t] + leaf_offsets[t, n]`` and ``end`` is
    ``tree_offsets[t] + leaf_offsets[t, n + 1]``.

    Attributes
    ----------
    y_train : array-like of shape (n_outputs, n_samples)
        Training target values. Assumes that the values are sorted in
        ascending order for each output. The outputs are assigned to the first
        dimension (n_outputs) of the array for ease of indexing.

    tree_offsets : array-like of shape (n_estimators + 1,)
        Position in `y_train_indices` of the first training sample of each
        tree, followed by the number of training samples stored.

    leaf_offsets : array-like of shape (n_estimators, n_nodes + 1)
        Position of the first training sample of each node, relative to the
        position of its tree, followed by the number of training samples of
        the tree. Nodes are indexed as by ``est.apply``. Nodes with no samples
        (e.g., internal nodes) are empty.

    y_train_indices : array-like of shape (n_outputs, n_stored)
        One-based indices into `y_train` of the training samples of each node,
        for each output, ordered by tree and node.

    y_train_leaves : array-like of shape \
            (n_estimators, n_nodes, n_outputs, n_indices)
        The indices of the training samples of each node, padded to equal
        length with 0s, as earlier versions stored them. Built when accessed,
        so it can take far more memory than the forest. It can be passed in
        place of the other indices (e.g., by a forest that an earlier version
        pickled), which are then built from it.

    y_bound_leaves : array-like of shape (n_estimators, n_leaves, 2), \
            default=None
        Minimum and maximum bounds for target values for each leaf node. Used
        to enforce monotonicity constraints. None if no constraints.

    sample_weight : array-like of shape (n_outputs, n_samples), default=None
        Weights of the training samples, in the same order as `y_train`. Each
        training sample in a leaf node counts like that many samples. Where the
        number of samples matters (e.g., quantiles that interpolate between
        samples), a sample of average positive weight counts as one sample.
        None if the samples are not weighted.
    """

    def __cinit__(
        self,
        cnp.ndarray[float64_t, ndim=2] y_train,
        y_train_leaves=None,
        cnp.ndarray[float64_t, ndim=3] y_bound_leaves=None,
        _sparse_pickle=None,
        cnp.ndarray[float64_t, ndim=2] sample_weight=None,
        tree_offsets=None,
        leaf_offsets=None,
        y_train_indices=None,
    ):
        """Constructor.

        The positional arguments are those that earlier versions pickled, whose
        fourth one (whether they pickled sparse matrices) is unused.
        """
        if y_bound_leaves is None:
            y_bound_leaves = np.empty(shape=(0, 0, 0), dtype=np.float64)
        if sample_weight is None:
            sample_weight = np.empty(shape=(0, 0), dtype=np.float64)
        elif np.shape(sample_weight) != np.shape(y_train):
            raise ValueError(
                f"sample_weight must have the shape of y_train {np.shape(y_train)}, "
                f"got {np.shape(sample_weight)}."
            )

        self.y_train = np.ascontiguousarray(y_train)
        if y_train_indices is None:
            if y_train_leaves is None:
                raise ValueError("Either y_train_indices or y_train_leaves must be given.")
            self._set_indices(*_compact_from_padded(y_train_leaves, y_train.shape[0]))
        else:
            self._set_indices(tree_offsets, leaf_offsets, y_train_indices)
        self.y_bound_leaves = np.ascontiguousarray(y_bound_leaves)
        self.sample_weight = np.ascontiguousarray(sample_weight)

        # The average positive weight, which counts as one sample where the
        # number of samples matters (e.g., interpolating between them).
        self.weight_unit = 1
        if sample_weight.size > 0:
            positive_weight = np.asarray(sample_weight)[0]
            positive_weight = positive_weight[positive_weight > 0]
            if positive_weight.size > 0:
                self.weight_unit = positive_weight.mean()

    def _set_indices(self, tree_offsets, leaf_offsets, y_train_indices):
        """Set the indices of the training samples of each node."""
        if tree_offsets is None or leaf_offsets is None:
            raise ValueError("tree_offsets and leaf_offsets must be given with y_train_indices.")

        # Arrays of the right types are kept as they are (e.g., memory-mapped).
        tree_offsets = np.ascontiguousarray(tree_offsets, dtype=np.int64)
        leaf_offsets = np.asarray(leaf_offsets)
        y_train_indices = np.asarray(y_train_indices)
        if (
            tree_offsets.ndim != 1
            or leaf_offsets.ndim != 2
            or y_train_indices.ndim != 2
            or tree_offsets.shape[0] != leaf_offsets.shape[0] + 1
            or y_train_indices.shape
            != (self.y_train.shape[0], tree_offsets[tree_offsets.shape[0] - 1])
        ):
            raise ValueError(
                "tree_offsets, leaf_offsets and y_train_indices do not match, with "
                f"shapes {tree_offsets.shape}, {leaf_offsets.shape} and "
                f"{y_train_indices.shape} for y_train of shape {np.shape(self.y_train)}."
            )

        self.tree_offsets = tree_offsets
        self.leaf_offsets = np.ascontiguousarray(leaf_offsets, dtype=np.int32)
        self.y_train_indices = np.ascontiguousarray(y_train_indices, dtype=np.int32)

    def __reduce__(self):
        """Reduce re-implementation, for pickling."""
        sample_weight = None
        if self.sample_weight.shape[0] > 0:
            sample_weight = np.asarray(self.sample_weight)
        args = (
            np.asarray(self.y_train),
            None,
            np.asarray(self.y_bound_leaves),
            None,
            sample_weight,
            np.asarray(self.tree_offsets),
            np.asarray(self.leaf_offsets),
            np.asarray(self.y_train_indices),
        )
        return (QuantileForest, args)

    def __setstate__(self, d):
        """Setstate re-implementation, for unpickling forests of earlier versions.

        Earlier versions could pickle the padded training indices and the leaf
        bounds as sparse matrices (with ``fit(..., sparse_pickle=True)``).
        """
        if d and "matrix1" in d:
            y_train_leaves = d["matrix1"].toarray().reshape(d["shape1"])
            self._set_indices(*_compact_from_padded(y_train_leaves, self.y_train.shape[0]))
            # Dense arrays from sparse matrices may not be C-contiguous.
            self.y_bound_leaves = np.ascontiguousarray(d["matrix2"].toarray().reshape(d["shape2"]))

    def first_train_indices(self, intp_t tree, const intp_t[:] leaves, intp_t output):
        """Return the index of the first training sample of each of the leaves.

        For a forest whose leaf nodes keep at most one training sample each.

        Parameters
        ----------
        tree : int
            Index of the tree.

        leaves : array-like of shape (n_leaves,)
            Indices of leaf nodes of the tree.

        output : int
            Index of the output.

        Returns
        -------
        train_indices : array-like of shape (n_leaves,)
            The one-based index into `y_train` of the first training sample of
            each leaf node, or 0 if the leaf node has none.
        """
        cdef intp_t i, start
        cdef cnp.ndarray[intp_t, ndim=1] train_indices = np.zeros(leaves.shape[0], dtype=np.intp)

        for i in range(leaves.shape[0]):
            start = self.leaf_offsets[tree, leaves[i]]
            if self.leaf_offsets[tree, leaves[i] + 1] > start:
                train_indices[i] = self.y_train_indices[output, self.tree_offsets[tree] + start]

        return train_indices

    @property
    def y_train_leaves(self):
        """The indices of the training samples of each node, padded with 0s."""
        n_outputs = self.y_train.shape[0]
        n_trees = self.leaf_offsets.shape[0]
        n_nodes = self.leaf_offsets.shape[1] - 1
        n_stored = np.diff(self.leaf_offsets, axis=1)
        n_indices = n_stored.max(initial=0)
        is_stored = np.arange(n_indices) < n_stored[:, :, np.newaxis]
        y_train_leaves = np.zeros((n_trees, n_nodes, n_outputs, n_indices), dtype=np.int64)
        for output in range(n_outputs):
            y_train_leaves[:, :, output, :][is_stored] = np.asarray(self.y_train_indices)[output]
        return y_train_leaves

    cpdef cnp.ndarray predict(
        self,
        vector[double] quantiles,
        intp_t[:, :] X_leaves,
        uint8_t[:, :] X_indices=None,
        char* interpolation=b"linear",
        bint weighted_quantile=<bint>True,
        bint weighted_leaves=<bint>False,
        bint aggregate_leaves_first=<bint>True,
    ):
        """Return predictions for ``est.apply`` outputs.

        Parameters
        ----------
        quantiles : list of floats
            Quantiles in the range [0, 1] to compute. -1 to compute mean.

        X_leaves : array-like of shape (n_samples, n_estimators)
            Target leaf node indices along samples and trees.

        X_indices : array-like of shape (n_samples, n_estimators), \
                default=None
            For each sample, the list of base estimators used. For generating
            OOB leaf members, it is the list of training samples excluded from
            the bootstrapping process. By default, selects all samples across
            all base estimators. 1 if sample should be selected, 0 otherwise.

        interpolation : {"linear", "lower", "higher", "midpoint", "nearest", \
                "inverted_cdf", "averaged_inverted_cdf"}, default="linear"
            The interpolation method to use when calculating quantiles.

        weighted_quantile : bool, default=True
            Calculate weighted quantiles.

        weighted_leaves : bool, default=False
            Weight samples inversely to the size of their leaf node. Only used
            for weighted quantiles of leaf values aggregated across trees.

        aggregate_leaves_first : bool, default=True
            Calculate predictions using leaf values aggregated across trees.

        Returns
        -------
        preds : array-like of shape (n_samples, n_outputs, n_quantiles)
            Quantiles or means for samples as floats.
        """
        cdef intp_t n_samples, n_outputs, n_quantiles
        cdef intp_t n_trees, n_train
        cdef intp_t i, j, k, l
        cdef intp_t start, end
        cdef bint use_mean
        cdef double q
        cdef list[char*] interpolations
        cdef vector[double] leaf_samples
        cdef vector[double] leaf_weights
        cdef vector[intp_t] touched_indices
        cdef vector[double] touched_weights
        cdef vector[vector[intp_t]] train_indices
        cdef vector[vector[double]] train_weights
        cdef intp_t idx, train_idx
        cdef double train_wgt
        cdef bint use_sample_weight
        cdef double weight_scale
        cdef vector[double] n_leaf_samples
        cdef double n_total_samples
        cdef int n_total_trees
        cdef vector[vector[double]] leaf_preds
        cdef vector[double] pred
        cdef cnp.ndarray[float64_t, ndim=3] preds
        cdef double[:, :, :] preds_view

        n_samples = X_leaves.shape[0]
        n_outputs = self.y_train.shape[0]
        n_quantiles = len(quantiles)

        n_trees = X_leaves.shape[1]
        n_train = self.y_train.shape[1]

        # With sample weights, sum the weights of each training sample, as for
        # weighted quantiles, since a sample's weight split across entries can
        # give different quantiles (e.g., if each entry has a weight below 1).
        use_sample_weight = self.sample_weight.shape[0] > 0
        if use_sample_weight:
            weighted_quantile = True

        # The samples of a leaf all have the same leaf weight, so the weights
        # only matter for leaves that are aggregated across trees. Applied to
        # the leaf of a single tree, they would still change its quantiles:
        # methods that interpolate count the weights as numbers of samples,
        # and sums of the weights round at exact fractions of their total.
        if not aggregate_leaves_first:
            weighted_leaves = False

        if n_quantiles == 0:
            raise ValueError("Quantiles must not be empty.")

        use_mean = False
        if len(quantiles) == 1 and quantiles[0] == -1:
            use_mean = True
        else:
            for q in quantiles:
                if not 0 <= q <= 1:  # also rejects NaN
                    raise ValueError(f"Quantiles must be in the range [0, 1], got {q}.")

        if X_indices is not None:
            if X_indices.shape[1] != X_leaves.shape[1]:
                raise ValueError(
                    f"X_indices.shape[1]={X_indices.shape[1]} must equal "
                    f"X_leaves.shape[1]={X_leaves.shape[1]}, or X_indices "
                    "must be None."
                )

        interpolations = [
            b"linear",
            b"lower",
            b"higher",
            b"midpoint",
            b"nearest",
            b"inverted_cdf",
            b"averaged_inverted_cdf",
        ]
        if interpolation not in interpolations:
            raise ValueError(
                f"Invalid interpolation method {interpolation.decode('utf-8', 'replace')!r}, "
                f"which must be one of: {b', '.join(interpolations).decode()}."
            )

        # Quantiles that interpolate between samples count a sample of average
        # weight as one sample. Inverted CDF quantiles depend only on relative
        # weights, so they keep the weights unscaled (and exact).
        weight_scale = 1
        if use_sample_weight and interpolation not in [b"inverted_cdf", b"averaged_inverted_cdf"]:
            weight_scale = 1 / self.weight_unit

        # Initialize NumPy array with NaN values and get view for nogil.
        preds = np.full((n_samples, n_outputs, n_quantiles), np.nan, dtype=np.float64)
        preds_view = preds  # memoryview

        with nogil:
            idx = 1 if aggregate_leaves_first else n_trees
            train_indices = vector[vector[intp_t]](idx)

            n_leaf_samples = vector[double](n_trees)
            leaf_preds = vector[vector[double]](n_quantiles)
            for i in range(<intp_t>(leaf_preds.size())):
                leaf_preds[i].reserve(idx)

            if weighted_quantile:
                train_weights = vector[vector[double]](idx)
                leaf_weights = vector[double](n_train)

            for i in range(n_samples):
                n_total_samples = 0
                n_total_trees = 0

                if weighted_leaves:
                    # Get the size (total weight) of each leaf.
                    for j in range(n_trees):
                        if X_indices is None or X_indices[i, j] is True:
                            start = self.tree_offsets[j] + self.leaf_offsets[j, X_leaves[i, j]]
                            end = self.tree_offsets[j] + self.leaf_offsets[j, X_leaves[i, j] + 1]
                            n_leaf_samples[j] = 0
                            for k in range(start, end):
                                train_idx = self.y_train_indices[0, k]
                                if train_idx != 0:
                                    if use_sample_weight:
                                        n_leaf_samples[j] += self.sample_weight[0, train_idx - 1]
                                    else:
                                        n_leaf_samples[j] += 1
                            if n_leaf_samples[j] > 0:
                                n_total_samples += n_leaf_samples[j]
                                n_total_trees += 1

                for j in range(n_outputs):
                    for k in range(<intp_t>(train_indices.size())):
                        train_indices[k].clear()
                    for k in range(<intp_t>(leaf_preds.size())):
                        leaf_preds[k].clear()

                    # Accumulate training indices across leaves for each tree.
                    # If `aggregate_leaves_first`, also accumulate across trees.
                    for k in range(n_trees):
                        if X_indices is None or X_indices[i, k] is True:
                            idx = 0 if aggregate_leaves_first else k
                            start = self.tree_offsets[k] + self.leaf_offsets[k, X_leaves[i, k]]
                            end = self.tree_offsets[k] + self.leaf_offsets[k, X_leaves[i, k] + 1]
                            train_indices[idx].insert(
                                train_indices[idx].end(),
                                &self.y_train_indices[j, start],
                                &self.y_train_indices[j, end],
                            )

                    if weighted_quantile:
                        for k in range(<intp_t>(train_weights.size())):
                            train_weights[k].clear()
                        for k in range(n_trees):
                            if X_indices is None or X_indices[i, k] is True:
                                idx = 0 if aggregate_leaves_first else k
                                train_wgt = 1
                                if weighted_leaves:
                                    train_wgt = 0
                                    if n_leaf_samples[k] > 0:
                                        train_wgt = 1 / n_leaf_samples[k]
                                        train_wgt *= n_total_samples
                                        train_wgt /= <double>n_total_trees
                                train_weights[idx].insert(
                                    train_weights[idx].end(),
                                    self.leaf_offsets[k, X_leaves[i, k] + 1]
                                    - self.leaf_offsets[k, X_leaves[i, k]],
                                    train_wgt,
                                )

                        # For each list of training indices, calculate output.
                        for k in range(<intp_t>(train_indices.size())):
                            if train_indices[k].size() == 0:
                                continue

                            # Sum the weights/counts for each training index,
                            # and record the indices with a weight, so that only
                            # they are used rather than all `n_train` indices.
                            touched_indices.clear()
                            for l in range(<intp_t>(train_indices[k].size())):
                                train_idx = train_indices[k][l]
                                train_wgt = train_weights[k][l]
                                if train_idx != 0:
                                    if use_sample_weight:
                                        train_wgt *= self.sample_weight[j, train_idx - 1]
                                    if leaf_weights[train_idx - 1] == 0:
                                        touched_indices.push_back(train_idx - 1)
                                    leaf_weights[train_idx - 1] += train_wgt

                            # Get the targets and weights in sorted order, and
                            # reset the leaf weights to 0.
                            sort_cpp(touched_indices.begin(), touched_indices.end())
                            leaf_samples.resize(touched_indices.size())
                            touched_weights.resize(touched_indices.size())
                            for l in range(<intp_t>(touched_indices.size())):
                                train_idx = touched_indices[l]
                                leaf_samples[l] = self.y_train[j, train_idx]
                                touched_weights[l] = leaf_weights[train_idx] * weight_scale
                                leaf_weights[train_idx] = 0

                            # Calculate quantiles (or mean).
                            if not use_mean:
                                pred = calc_weighted_quantile(
                                    leaf_samples,
                                    touched_weights,
                                    quantiles,
                                    interpolation,
                                    issorted=True,
                                )
                                for l in range(<intp_t>(pred.size())):
                                    leaf_preds[l].push_back(pred[l])
                            else:
                                if n_train > 0:
                                    pred = vector[double](1)
                                    if touched_indices.size() > 0:
                                        pred[0] = calc_weighted_mean(leaf_samples, touched_weights)
                                    else:  # all weights are 0, so the mean is NaN, as before
                                        pred[0] = NAN
                                    leaf_preds[0].push_back(pred[0])
                    else:
                        # For each list of training indices, calculate output.
                        for k in range(<intp_t>(train_indices.size())):
                            if train_indices[k].size() == 0:
                                continue

                            # Clear list of training target values.
                            leaf_samples.clear()

                            # Get training target values associated with indices.
                            for train_idx in train_indices[k]:
                                if train_idx != 0:
                                    leaf_samples.push_back(self.y_train[j, train_idx - 1])

                            # Calculate quantiles (or mean).
                            if not use_mean:
                                pred = calc_quantile(
                                    leaf_samples,
                                    quantiles,
                                    interpolation,
                                    issorted=False,
                                )
                                for l in range(<intp_t>(pred.size())):
                                    leaf_preds[l].push_back(pred[l])
                            else:
                                if leaf_samples.size() > 0:
                                    pred = vector[double](1)
                                    pred[0] = calc_mean(leaf_samples)
                                    leaf_preds[0].push_back(pred[0])

                    # Average the quantile predictions across accumulations.
                    for k in range(<intp_t>(leaf_preds.size())):
                        if leaf_preds[k].size() == 1:
                            preds_view[i, j, k] = leaf_preds[k][0]
                        elif leaf_preds[k].size() > 1:
                            preds_view[i, j, k] = calc_mean(leaf_preds[k])

        return np.asarray(preds_view)

    cpdef cnp.ndarray quantile_ranks(
        self,
        double[:, :] y_scores,
        intp_t[:, :] X_leaves,
        uint8_t[:, :] X_indices=None,
        char* kind=b"rank",
        bint aggregate_leaves_first=<bint>True,
    ):
        """Return quantile ranks for ``est.apply`` outputs with scores.

        Parameters
        ----------
        y_scores : array-like of shape (n_samples, n_outputs)
            Target values for which to calculate quantile ranks.

        X_leaves : array-like of shape (n_samples, n_estimators)
            Target leaf node indices along samples and trees.

        X_indices : array-like of shape (n_samples, n_estimators), \
                default=None
            For each sample, the list of base estimators used. For generating
            OOB leaf members, this is the list of training samples excluded
            from the bootstrap process. By default, selects all samples across
            all base estimators. 1 if sample should be selected, 0 otherwise.

        kind : {"rank", "weak", "strict", "mean"}, default="rank"
            Specifies the interpretation of the resulting score.

        aggregate_leaves_first : bool, default=True
            Calculate ranks using using leaf values aggregated across trees.

        Returns
        -------
        ranks : array-like of shape (n_samples, n_outputs)
            Quantiles ranks in range [0, 1] for samples as floats.
        """
        cdef intp_t n_samples, n_outputs
        cdef intp_t n_trees
        cdef intp_t i, j, k
        cdef intp_t start, end
        cdef list[char*] kinds
        cdef vector[double] leaf_samples
        cdef bint use_sample_weight
        cdef double weight_scale
        cdef vector[double] sample_weights
        cdef vector[vector[intp_t]] train_indices
        cdef intp_t idx, train_idx
        cdef vector[double] leaf_preds
        cdef double pred
        cdef cnp.ndarray[float64_t, ndim=2] ranks
        cdef double[:, :] ranks_view

        n_samples = y_scores.shape[0]
        n_outputs = y_scores.shape[1]

        # Ranks of ties count a sample of average weight as one sample.
        use_sample_weight = self.sample_weight.shape[0] > 0
        weight_scale = 1 / self.weight_unit

        if n_outputs != self.y_train.shape[0]:
            raise ValueError(
                f"Number of target outputs in training data ({self.y_train.shape[0]}) does not "
                f"match the number of outputs in test data being scored ({n_outputs})."
            )

        n_trees = X_leaves.shape[1]

        if X_indices is not None:
            if X_indices.shape[1] != X_leaves.shape[1]:
                raise ValueError(
                    f"X_indices.shape[1]={X_indices.shape[1]} must equal "
                    f"X_leaves.shape[1]={X_leaves.shape[1]}, or X_indices "
                    "must be None."
                )

        kinds = [b"rank", b"weak", b"strict", b"mean"]
        if kind not in kinds:
            raise ValueError(
                f"Invalid kind {kind.decode('utf-8', 'replace')!r}, which must be one of: "
                f"{b', '.join(kinds).decode()}."
            )

        # Initialize NumPy array with NaN values and get view for nogil.
        ranks = np.full((n_samples, n_outputs), np.nan, dtype=np.float64)
        ranks_view = ranks  # memoryview

        with nogil:
            idx = 1 if aggregate_leaves_first else n_trees
            train_indices = vector[vector[intp_t]](idx)

            for i in range(n_samples):
                for j in range(n_outputs):
                    for k in range(<intp_t>(train_indices.size())):
                        train_indices[k].clear()
                    leaf_preds.clear()

                    # Accumulate training indices across leaves for each tree.
                    # If `aggregate_leaves_first`, also accumulate across trees.
                    for k in range(n_trees):
                        if X_indices is None or X_indices[i, k] is True:
                            idx = 0 if aggregate_leaves_first else k
                            start = self.tree_offsets[k] + self.leaf_offsets[k, X_leaves[i, k]]
                            end = self.tree_offsets[k] + self.leaf_offsets[k, X_leaves[i, k] + 1]
                            train_indices[idx].insert(
                                train_indices[idx].end(),
                                &self.y_train_indices[j, start],
                                &self.y_train_indices[j, end],
                            )

                    # For each list of training indices, calculate rank.
                    for k in range(<intp_t>(train_indices.size())):
                        if train_indices[k].size() == 0:
                            continue

                        # Clear list of training target values.
                        leaf_samples.clear()
                        sample_weights.clear()

                        # Get training target values associated with indices.
                        for train_idx in train_indices[k]:
                            if train_idx != 0:
                                leaf_samples.push_back(self.y_train[j, train_idx - 1])
                                if use_sample_weight:
                                    sample_weights.push_back(
                                        self.sample_weight[j, train_idx - 1] * weight_scale
                                    )

                        # Calculate rank.
                        if use_sample_weight:
                            pred = calc_weighted_quantile_rank(
                                leaf_samples, sample_weights, y_scores[i, j], kind=kind
                            )
                        else:
                            pred = calc_quantile_rank(leaf_samples, y_scores[i, j], kind=kind)
                        if pred != -1:
                            leaf_preds.push_back(pred)

                    # Average the rank predictions across accumulations.
                    if leaf_preds.size() == 1:
                        ranks_view[i, j] = leaf_preds[0]
                    elif leaf_preds.size() > 1:
                        ranks_view[i, j] = calc_mean(leaf_preds)

        return np.asarray(ranks_view)

    cpdef vector[map[intp_t, int]] proximity_counts(
        self,
        intp_t[:, :] X_leaves,
        uint8_t[:, :] X_indices=None,
        uint32_t max_proximities=0,
        const intp_t[:, :] sorter=None,
    ):
        """Return proximity counts of the training samples for target leaves.

        For each tree, iterates through each scoring sample's leaf and counts
        occurrence (proximity) of training samples residing in the same node.

        Parameters
        ----------
        X_leaves : array-like of shape (n_samples, n_estimators)
            Target leaf node indices along samples and trees.

        X_indices : array-like of shape (n_samples, n_estimators), \
                default=None
            For each sample, the list of base estimators used. For generating
            OOB leaf members, this is the list of training samples excluded
            from the bootstrap process. By default, selects all samples across
            all base estimators. 1 if sample should be selected, 0 otherwise.

        max_proximities : int, default=0
            Maximum number of proximities to return for each scoring sample,
            prioritized by proximity count. By default, return all proximity
            counts for each sample.

        sorter : array-like of shape (n_train, n_outputs), default=None
            The indices that would sort the target values in ascending order.
            Used to associate ``est.apply`` outputs with sorted target values.

        Returns
        -------
        proximities : list of dicts, length = n_samples
            List of dicts mapping training sample indices to proximity counts.
        """
        cdef intp_t n_samples
        cdef intp_t n_trees, n_train
        cdef intp_t i, j
        cdef intp_t start, end
        cdef vector[intp_t] train_indices
        cdef vector[int] leaf_weights
        cdef vector[intp_t] touched_indices
        cdef intp_t train_idx
        cdef int cutoff, train_wgt
        cdef priority_queue[pair[int, intp_t]] queue
        cdef pair[int, intp_t] entry
        cdef vector[map[intp_t, int]] proximities

        n_samples = X_leaves.shape[0]

        n_trees = X_leaves.shape[1]
        n_train = self.y_train.shape[1]

        if X_indices is not None:
            if X_indices.shape[1] != X_leaves.shape[1]:
                raise ValueError(
                    f"X_indices.shape[1]={X_indices.shape[1]} must equal "
                    f"X_leaves.shape[1]={X_leaves.shape[1]}, or X_indices "
                    "must be None."
                )

        if max_proximities < 1 or n_train < max_proximities:
            max_proximities = <uint32_t>n_train

        # Initialize map of proximity counts for every target leaf node.
        proximities = vector[map[intp_t, int]](n_samples)

        with nogil:
            leaf_weights = vector[int](n_train)
            for i in range(n_samples):
                train_indices.clear()
                touched_indices.clear()

                # Accumulate training indices across leaves for each tree.
                # Choose the first target output index, even if multi-output.
                for j in range(n_trees):
                    if X_indices is None or X_indices[i, j] is True:
                        start = self.tree_offsets[j] + self.leaf_offsets[j, X_leaves[i, j]]
                        end = self.tree_offsets[j] + self.leaf_offsets[j, X_leaves[i, j] + 1]
                        train_indices.insert(
                            train_indices.end(),
                            &self.y_train_indices[0, start],
                            &self.y_train_indices[0, end],
                        )

                # Sum the weights/counts for each training index, and record
                # the indices with a count, so that only they are ranked.
                for train_idx in train_indices:
                    if train_idx != 0:
                        train_idx -= 1
                        if sorter is not None:
                            # Align to the input (unsorted) training index.
                            train_idx = sorter[:, 0][train_idx]
                        if leaf_weights[train_idx] == 0:
                            touched_indices.push_back(train_idx)
                        leaf_weights[train_idx] += 1

                # Build priority queue by -weight (so smallest weight is top).
                # Using a priority queue can avoid having to sort all samples.
                # The kept proximities don't depend on the order of the pushes.
                cutoff = 1
                for train_idx in touched_indices:
                    train_wgt = leaf_weights[train_idx]
                    leaf_weights[train_idx] = 0  # reset for the next sample
                    if train_wgt >= cutoff:
                        queue.push(pair[int, intp_t](-train_wgt, train_idx))
                        if queue.size() > max_proximities:
                            queue.pop()  # remove the top (smallest) weight
                            cutoff = -queue.top().first  # set the new cutoff

                # Build map of proximity indices and counts.
                while not queue.empty():
                    entry = queue.top()
                    proximities[i][entry.second] = -entry.first
                    queue.pop()

        return proximities
