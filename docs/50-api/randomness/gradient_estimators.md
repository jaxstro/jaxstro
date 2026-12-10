---
title: Expectations and gradients over random draws
---

# Expectations and gradients over random draws

## Owner import path

`jaxstro.numerics.gradient_estimators`

## Purpose

Unbiased first derivatives of an expectation over independent discrete labels,
$c_i \sim \mathrm{Categorical}\big(p_i(\theta)\big)$, for any observable $g$ of the
labelled sample:

$$
\frac{d}{d\theta}\,\mathbb{E}[g] = \mathbb{E}\!\left[\left.\frac{\partial g}{\partial\theta}\right|_{c}\right]
+ \sum_i \sum_k \frac{\partial p_{ik}}{\partial\theta}\,
\mathbb{E}\!\left[g(c_i \leftarrow k) - g(c)\right].
$$

The second term is the measure-valued derivative of the categorical law (Mohamed et al.
2020, JMLR 21, 132, Sec. 6): replace one label, hold every other draw fixed. It is
unbiased for non-additive observables such as pair statistics, ranks and minimum
spanning trees, where a per-object mixture is not.

The module also estimates the expectation itself. `rqmc_expectation` treats one whole
realization as one point of a scrambled Sobol net in the space of all its uniforms
(objects inside a realization stay independent, so pair statistics are unbiased) and
reports a standard error from independent scramblings. Above the Joe-Kuo table's
21201 dimensions it pads with independent uniforms (Owen 1998), which keeps it
unbiased. `control_variate_estimate` subtracts controls with exactly known means,
with coefficients cross-fitted on the other replicates so each corrected replicate
stays unbiased.

## Public records and callables

`categorical_label_surrogate(observable, probs, labels, *, probes=None)` and
`bernoulli_label_surrogate(observable, probs, labels, *, probes=None)` return a scalar
equal in value to `observable(labels)` whose first derivative is the estimator above.
`rqmc_expectation(fun, dimension, *, key, level, replicates=16, scramble=None)` and
`control_variate_estimate(replicate_means, control_replicate_means, control_means)`
return an `ExpectationEstimate(mean, stderr, replicate_means)`.

## Shape and dtype expectations

`probs` is $(N, K)$ (or $(N,)$ for the Bernoulli form), `labels` is an integer $(N,)$
array, and `probes` is an optional integer $(P,)$ array of object indices drawn
uniformly with replacement; the replacement sum is then scaled by $N/P$.

## JAX transforms and AD classification

First derivatives only. The labels carry no derivative; pathwise derivatives of the
observable at fixed labels pass through unchanged. Second derivatives of the surrogate
estimate nothing and are unsupported. Cost is $NK$ (or $PK$) observable evaluations.

## Failure behavior

No value checks: rows of `probs` must sum to one and `labels` must be drawn from
`probs` independently of `probes`, or the estimator is biased.

## Contract and evidence links

Unbiasedness is checked exactly by enumerating every labeling of six binary and four
three-way labels (`tests/unit/test_gradient_estimators.py`, agreement $10^{-12}$). On a
smooth six-dimensional product the RQMC standard error falls by $28\times$ from $2^7$
to $2^{11}$ points (plain Monte Carlo: $4\times$); a control variate with
$\mathbb{E}[C]$ known cuts the error of a test integrand by $3.8\times$.

## Canonical import example

```python
from jaxstro.numerics.gradient_estimators import bernoulli_label_surrogate
```
