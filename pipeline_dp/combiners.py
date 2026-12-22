# Copyright 2022 OpenMined.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Combiners for computing DP aggregations."""

import abc
import collections
import copy
from typing import Callable, Iterable, Sized, Tuple, List, Union

import numpy as np
import pydp
from pydp.algorithms import quantile_tree

import pipeline_dp
from pipeline_dp import budget_accounting
from pipeline_dp import dp_computations
from pipeline_dp import aggregate_params as ap

ArrayLike = Union[np.ndarray, List[float]]
ExplainComputationReport = Union[Callable, str, List[Union[Callable, str]]]


class Combiner(abc.ABC):
    """Base class for all combiners.

    Combiners are objects that encapsulate aggregations and computations of
    differential private metrics. Combiners use accumulators to store the
    aggregation state. Combiners contain logic, while accumulators contain data.
    The API of combiners is inspired by Apache Beam CombineFn class.
    https://beam.apache.org/documentation/transforms/python/aggregation/combineperkey/#example-5-combining-with-a-combinefn

    Here's how PipelineDP uses combiners to perform an aggregation on some
    dataset X:
    1. Split dataset X on sub-datasets which might be kept in memory.
    2. Call create_accumulators() for each sub-dataset and keep resulting accumulators.
    3. Choosing any pair of accumulators and merge them by calling merge_accumulators().
    4. Continue 3 until 1 accumulator is left.
    5. Call compute_metrics() for the accumulator that left.

    Assumption: merge_accumulators is an associative binary operation.

    The type of accumulator depends on the aggregation performed by this Combiner.
    For example, this can be a primitive type (e.g., int for a simple "count"
    aggregation) or a more complex structure (e.g., for "mean")
    """

    @abc.abstractmethod
    def create_accumulator(self, values):
        """Creates an accumulator from a collection of privacy ID contributions.

            Args:
                values: A collection of contributions from a single privacy ID within a
                    specific partition. These contributions will be aggregated into
                    the accumulator.

            Returns:
                An accumulator object representing the aggregated contributions.
        """

    @abc.abstractmethod
    def merge_accumulators(self, accumulator1, accumulator2):
        """Merges the accumulators and returns accumulator."""

    @abc.abstractmethod
    def compute_metrics(self, accumulator):
        """Computes and returns the result of aggregation."""

    @abc.abstractmethod
    def metrics_names(self) -> List[str]:
        """Return the list of names of the metrics this combiner computes"""

    @abc.abstractmethod
    def explain_computation(self) -> ExplainComputationReport:
        pass

    def expects_per_partition_sampling(self) -> bool:
        """Whether this combiner expects sampled data per partition.

        If this method returns True, the framework samples data per partition
        up to aggregate_params.max_contributions_per_partition elements before
        calling self.create_accumulator(). Otherwise, all elements per
        (privacy_id, partition_key) are passed to create_accumulator(), and this
        combiner has the full responsibility to bound sensitivity.
        """
        return True


class CustomCombiner(Combiner, abc.ABC):
    """Base class for custom combiners.

    Warning: this is an experimental API. It might not work properly and it
    might be changed/removed without any notifications.

    Custom combiners are combiners provided by PipelineDP users and they allow
    to add custom DP aggregations for extending the PipelineDP functionality.

    The responsibility of CustomCombiner:
      1.Implement DP mechanism in `compute_metrics()`.
      2.If needed implement contribution bounding in
    `create_accumulator()`.

    Warning: this is an advanced feature that can break differential privacy
    guarantees if not implemented correctly.

    TODO(dvadym): after full implementation of Custom combiners to figure out
    whether CustomCombiner class is needed or Combiner can be used.
    """

    @abc.abstractmethod
    def request_budget(self,
                       budget_accountant: budget_accounting.BudgetAccountant):
        """Requests the budget.

        It is called by PipelineDP during the construction of the computations.
        The custom combiner can request a DP budget by calling
        'budget_accountant.request_budget()'. The budget object needs to be
        stored in a field of 'self'. It will be serialized and distributed
        to the workers together with 'self'.

        Warning: do not store 'budget_accountant' in 'self'. It is assumed to
        live in the driver process.
        """
        pass

    def set_aggregate_params(self,
                             aggregate_params: pipeline_dp.AggregateParams):
        """Sets aggregate parameters.

        The custom combiner can optionally use it for own DP parameter
        computations.
        """
        self._aggregate_params = aggregate_params

    def metrics_names(self) -> List[str]:
        """Metrics that 'self' computes.

        It returns the class name by default.
        """
        return self.__class__.__name__


class CombinerParams:
    """Parameters for a combiner.

    Wraps all the information needed by the combiner to do the
    differentially-private computation, e.g., privacy budget and mechanism.

    Note: 'aggregate_params' is copied.
    """

    def __init__(self, spec: budget_accounting.MechanismSpec,
                 aggregate_params: pipeline_dp.AggregateParams):
        self.mechanism_spec = spec
        self.aggregate_params = copy.copy(aggregate_params)

    @property
    def eps(self):
        return self.mechanism_spec.eps

    @property
    def delta(self):
        return self.mechanism_spec.delta

    @property
    def scalar_noise_params(self):
        return dp_computations.ScalarNoiseParams(
            self.eps, self.delta, self.aggregate_params.min_value,
            self.aggregate_params.max_value,
            self.aggregate_params.min_sum_per_partition,
            self.aggregate_params.max_sum_per_partition,
            self.aggregate_params.max_partitions_contributed,
            self.aggregate_params.max_contributions_per_partition,
            self.aggregate_params.noise_kind)

    @property
    def additive_vector_noise_params(
            self) -> dp_computations.AdditiveVectorNoiseParams:
        return dp_computations.AdditiveVectorNoiseParams(
            eps=self.eps,
            delta=self.delta,
            max_norm=self.aggregate_params.vector_max_norm,
            l0_sensitivity=self.aggregate_params.max_partitions_contributed,
            linf_sensitivity=self.aggregate_params.
            max_contributions_per_partition,
            norm_kind=self.aggregate_params.vector_norm_kind,
            noise_kind=self.aggregate_params.noise_kind)


class MechanismContainerMixin(abc.ABC):
    """Abstract class with implementation for handling DP mechanism.

    A class that inherits this Mixin and implements create_mechanism() will get
     a support for managing a DP mechanism instance.
    """

    @abc.abstractmethod
    def create_mechanism(
        self
    ) -> Union[dp_computations.AdditiveMechanism, dp_computations.MeanMechanism,
               dp_computations.ThresholdingMechanism]:
        pass

    def __getstate__(self):
        # This method is called when serialization happens and its output is
        # serialized. So we can choose what will be serialized. It is needed
        # because '_mechanism' is not serializable, and it can be created on
        # demand. So '_mechanism' is dropped from serialization.
        state = self.__dict__.copy()
        if "_mechanism" in state:
            del state["_mechanism"]  # do not serialize _mechanism.
        return state

    def get_mechanism(self) -> dp_computations.AdditiveMechanism:
        if not hasattr(self, "_mechanism"):
            self._mechanism = self.create_mechanism()

        return self._mechanism


class AdditiveMechanismMixin(MechanismContainerMixin):
    """Abstract class with implementation of DP Additive mechanism handling.

    A class that inherits this Mixin and implements sensitivities() and
    mechanism_spec() will get a support for creating and managing
    an AdditiveMechanism instance.
    """

    def create_mechanism(self) -> dp_computations.AdditiveMechanism:
        return dp_computations.create_additive_mechanism(
            self.mechanism_spec(), self.sensitivities())

    @abc.abstractmethod
    def sensitivities(self) -> dp_computations.Sensitivities:
        pass

    @abc.abstractmethod
    def mechanism_spec(self) -> budget_accounting.MechanismSpec:
        pass


class CountCombiner(Combiner, AdditiveMechanismMixin):
    """Combiner for computing DP Count.

    The type of the accumulator is int, which represents count of the elements
    in the dataset for which this accumulator is computed.
    """
    AccumulatorType = int

    def __init__(self, mechanism_spec: budget_accounting.MechanismSpec,
                 params: pipeline_dp.AggregateParams):
        self._mechanism_spec = mechanism_spec
        self._sensitivities = dp_computations.compute_sensitivities_for_count(
            params)
        self._output_noise_stddev = params.output_noise_stddev

    def create_accumulator(self, values: Sized) -> AccumulatorType:
        return len(values)

    def merge_accumulators(self, count1: AccumulatorType,
                           count2: AccumulatorType):
        return count1 + count2

    def compute_metrics(self, count: AccumulatorType) -> dict:
        mechanism = self.get_mechanism()
        result = {'count': mechanism.add_noise(count)}
        if self._output_noise_stddev:
            result["count_noise_stddev"] = mechanism.std
        return result

    def metrics_names(self) -> List[str]:
        return ['count']

    def explain_computation(self) -> ExplainComputationReport:

        def explain_computation_fn():
            return (f"Computed DP count with\n"
                    f"     {self.get_mechanism().describe()}")

        return explain_computation_fn

    def mechanism_spec(self) -> budget_accounting.MechanismSpec:
        return self._mechanism_spec

    def sensitivities(self) -> dp_computations.Sensitivities:
        return self._sensitivities


class PrivacyIdCountCombiner(Combiner, AdditiveMechanismMixin):
    """Combiner for computing DP privacy id count.

    The type of the accumulator is int, which represents the count of
    privacy IDs.
    """
    AccumulatorType = int

    def __init__(self, mechanism_spec: budget_accounting.MechanismSpec,
                 params: pipeline_dp.AggregateParams):
        self._mechanism_spec = mechanism_spec
        self._sensitivities = dp_computations.compute_sensitivities_for_privacy_id_count(
            params)
        self._output_noise_stddev = params.output_noise_stddev

    def create_accumulator(self, values: Sized) -> AccumulatorType:
        return 1 if values else 0

    def merge_accumulators(self, accumulator1: AccumulatorType,
                           accumulator2: AccumulatorType):
        return accumulator1 + accumulator2

    def compute_metrics(self, count: AccumulatorType) -> dict:
        mechanism = self.get_mechanism()
        result = {'privacy_id_count': mechanism.add_noise(count)}
        if self._output_noise_stddev:
            result["privacy_id_count_noise_stddev"] = mechanism.std
        return result

    def metrics_names(self) -> List[str]:
        return ['privacy_id_count']

    def explain_computation(self) -> ExplainComputationReport:

        def explain_computation_fn():
            return (f"Computed DP privacy_id_count with\n"
                    f"     {self.get_mechanism().describe()}")

        return explain_computation_fn

    def mechanism_spec(self) -> budget_accounting.MechanismSpec:
        return self._mechanism_spec

    def sensitivities(self) -> dp_computations.Sensitivities:
        return self._sensitivities

    def expects_per_partition_sampling(self) -> bool:
        return False


class PostAggregationThresholdingCombiner(Combiner, MechanismContainerMixin):
    """Combiner for computing DP privacy id count and applying thresholding.

    The type of the accumulator is int, which represents the count of
    privacy IDs.
    """
    AccumulatorType = int

    def __init__(self, budget_accountant: pipeline_dp.BudgetAccountant,
                 aggregate_params: pipeline_dp.AggregateParams):
        mechanism_type = pipeline_dp.aggregate_params.noise_to_thresholding(
            aggregate_params.noise_kind)
        self._mechanism_spec = budget_accountant.request_budget(
            mechanism_type,
            name="PostAggregationThresholding",
            weight=aggregate_params.budget_weight)
        self._sensitivities = dp_computations.compute_sensitivities_for_privacy_id_count(
            aggregate_params)
        self._pre_threshold = aggregate_params.pre_threshold

    def create_accumulator(self, values: Sized) -> AccumulatorType:
        return 1 if values else 0

    def merge_accumulators(self, accumulator1: AccumulatorType,
                           accumulator2: AccumulatorType):
        return accumulator1 + accumulator2

    def compute_metrics(self, count: AccumulatorType) -> dict:
        return {
            "privacy_id_count":
                self.get_mechanism().noised_value_if_should_keep(count)
        }

    def metrics_names(self) -> List[str]:
        return ['privacy_id_count']

    def explain_computation(self) -> ExplainComputationReport:

        def explain_computation_fn():
            # TODO
            return (f"Computed DP privacy_id_count with\n"
                    f"     {self.get_mechanism().describe()}")

        return explain_computation_fn

    def mechanism_spec(self) -> budget_accounting.MechanismSpec:
        return self._mechanism_spec

    def sensitivities(self) -> dp_computations.Sensitivities:
        return self._sensitivities

    def expects_per_partition_sampling(self) -> bool:
        return False

    def create_mechanism(self) -> dp_computations.ThresholdingMechanism:
        return dp_computations.create_thresholding_mechanism(
            self.mechanism_spec(),
            self.sensitivities().l0, self._pre_threshold)


class SumCombiner(Combiner, AdditiveMechanismMixin):
    """Combiner for computing dp sum.

    the type of the accumulator is int, which represents sum of the elements
    in the dataset for which this accumulator is computed.
    """
    AccumulatorType = float

    def __init__(self, mechanism_spec: budget_accounting.MechanismSpec,
                 params: pipeline_dp.AggregateParams):
        self._mechanism_spec = mechanism_spec
        self._sensitivities = dp_computations.compute_sensitivities_for_sum(
            params)
        self._bounding_per_partition = params.bounds_per_partition_are_set
        if self._bounding_per_partition:
            self._min_bound = params.min_sum_per_partition
            self._max_bound = params.max_sum_per_partition
        else:
            self._min_bound = params.min_value
            self._max_bound = params.max_value
        self._output_noise_stddev = params.output_noise_stddev

    def create_accumulator(self, values: Iterable[float]) -> AccumulatorType:
        values = [value for value in values if value is not None]
        if self._bounding_per_partition:
            # Sum values and clip.
            return np.clip(sum(values), self._min_bound, self._max_bound)
        # Clip each value and sum.
        return np.clip(values, self._min_bound, self._max_bound).sum()

    def merge_accumulators(self, sum1: AccumulatorType, sum2: AccumulatorType):
        return sum1 + sum2

    def compute_metrics(self, sum_: AccumulatorType) -> dict:
        mechanism = self.get_mechanism()
        result = {'sum': mechanism.add_noise(sum_)}
        if self._output_noise_stddev:
            result["sum_noise_stddev"] = mechanism.std
        return result

    def metrics_names(self) -> List[str]:
        return ['sum']

    def expects_per_partition_sampling(self) -> bool:
        return not self._bounding_per_partition

    def explain_computation(self) -> ExplainComputationReport:

        def explain_computation_fn():
            return (f"Computed DP sum with\n"
                    f"     {self.get_mechanism().describe()}")

        return explain_computation_fn

    def mechanism_spec(self) -> budget_accounting.MechanismSpec:
        return self._mechanism_spec

    def sensitivities(self) -> dp_computations.Sensitivities:
        return self._sensitivities


class MeanCombiner(Combiner, MechanismContainerMixin):
    """Combiner for computing DP Mean.

    It can also return sum and count in addition to the mean.

    The type of the accumulator is a tuple(count: int, normalized_sum: float)
    that holds the count and normalized sum of elements in the dataset for which
    this accumulator is computed.
    """
    AccumulatorType = Tuple[int, float]

    def __init__(self, count_spec: budget_accounting.MechanismSpec,
                 sum_spec: budget_accounting.MechanismSpec,
                 params: pipeline_dp.AggregateParams,
                 metrics_to_compute: Iterable[str]):
        if len(metrics_to_compute) != len(set(metrics_to_compute)):
            raise ValueError(f"{metrics_to_compute} cannot contain duplicates")
        for metric in metrics_to_compute:
            mean_metrics = ['count', 'sum', 'mean']
            if metric not in mean_metrics:
                raise ValueError(f"{metric} should be one of {mean_metrics}")
        if 'mean' not in metrics_to_compute:
            raise ValueError(
                f"one of the {metrics_to_compute} should be 'mean'")
        self._count_spec = count_spec
        self._sum_spec = sum_spec
        self._metrics_to_compute = metrics_to_compute
        self._min_value = params.min_value
        self._max_value = params.max_value
        self._count_sensitivities = dp_computations.compute_sensitivities_for_count(
            params)
        self._sum_sensitivities = dp_computations.compute_sensitivities_for_normalized_sum(
            params)

    def create_accumulator(self, values: Iterable[float]) -> AccumulatorType:
        values = [value for value in values if value is not None]
        middle = dp_computations.compute_middle(self._min_value,
                                                self._max_value)
        normalized_values = np.clip(values, self._min_value,
                                    self._max_value) - middle

        return len(values), normalized_values.sum()

    def merge_accumulators(self, accum1: AccumulatorType,
                           accum2: AccumulatorType):
        count1, sum1 = accum1
        count2, sum2 = accum2
        return count1 + count2, sum1 + sum2

    def compute_metrics(self, accum: AccumulatorType) -> dict:
        total_count, total_normalized_sum = accum
        noisy_count, noisy_sum, noisy_mean = self.get_mechanism().compute_mean(
            total_count, total_normalized_sum)
        mean_dict = {'mean': noisy_mean}
        if 'count' in self._metrics_to_compute:
            mean_dict['count'] = noisy_count
        if 'sum' in self._metrics_to_compute:
            mean_dict['sum'] = noisy_sum
        return mean_dict

    def metrics_names(self) -> List[str]:
        return self._metrics_to_compute

    def explain_computation(self) -> ExplainComputationReport:
        return lambda: f"DP mean computation:\n" + self.get_mechanism(
        ).describe()

    def create_mechanism(self) -> dp_computations.MeanMechanism:
        range_middle = dp_computations.compute_middle(self._min_value,
                                                      self._max_value)
        return dp_computations.create_mean_mechanism(range_middle,
                                                     self._count_spec,
                                                     self._count_sensitivities,
                                                     self._sum_spec,
                                                     self._sum_sensitivities)

    def mechanism_spec(
        self
    ) -> Tuple[budget_accounting.MechanismSpec,
               budget_accounting.MechanismSpec]:
        return (self._count_spec, self._sum_spec)


class VarianceCombiner(Combiner):
    """Combiner for computing DP Variance.

    It can also return mean, sum and count in addition to the variance.

    The accumulator type is a
      tuple(count: int, normalized_sum: float, normalized_sum_of_squares: float)
    that holds the count, normalized sum and normalized sum of squares of
    elements in the dataset for which this accumulator is computed.
    """
    AccumulatorType = Tuple[int, float, float]

    def __init__(self, params: CombinerParams,
                 metrics_to_compute: Iterable[str]):
        self._params = params
        if len(metrics_to_compute) != len(set(metrics_to_compute)):
            raise ValueError(f"{metrics_to_compute} cannot contain duplicates")
        for metric in metrics_to_compute:
            variance_metrics = ['count', 'sum', 'mean', 'variance']
            if metric not in variance_metrics:
                raise ValueError(
                    f"{metric} should be one of {variance_metrics}")
        if 'variance' not in metrics_to_compute:
            raise ValueError(
                f"one of the {metrics_to_compute} should be 'variance'")
        self._metrics_to_compute = metrics_to_compute

    def create_accumulator(self, values: Iterable[float]) -> AccumulatorType:
        values = [value for value in values if value is not None]
        min_value = self._params.aggregate_params.min_value
        max_value = self._params.aggregate_params.max_value
        middle = dp_computations.compute_middle(min_value, max_value)

        clipped_values = np.clip(values, min_value, max_value)
        normalized_values = clipped_values - middle

        return len(values), normalized_values.sum(), (
            normalized_values**2).sum()

    def merge_accumulators(self, accum1: AccumulatorType,
                           accum2: AccumulatorType):
        count1, sum1, sum_of_squares1 = accum1
        count2, sum2, sum_of_squares2 = accum2
        return count1 + count2, sum1 + sum2, sum_of_squares1 + sum_of_squares2

    def compute_metrics(self, accum: AccumulatorType) -> dict:
        total_count, total_normalized_sum, total_normalized_sum_of_squares = accum
        noisy_count, noisy_sum, noisy_mean, noisy_variance = dp_computations.compute_dp_var(
            total_count, total_normalized_sum, total_normalized_sum_of_squares,
            self._params.scalar_noise_params)
        variance_dict = {'variance': noisy_variance}
        if 'count' in self._metrics_to_compute:
            variance_dict['count'] = noisy_count
        if 'sum' in self._metrics_to_compute:
            variance_dict['sum'] = noisy_sum
        if 'mean' in self._metrics_to_compute:
            variance_dict['mean'] = noisy_mean
        return variance_dict

    def metrics_names(self) -> List[str]:
        return self._metrics_to_compute

    def explain_computation(self) -> ExplainComputationReport:
        return lambda: f"Computed variance with (eps={self._params.eps} delta={self._params.delta})"

    def mechanism_spec(self) -> budget_accounting.MechanismSpec:
        return self._params.mechanism_spec


class QuantileAccumulator:
    """Accumulator for QuantileCombiner.

    It keeps elements in a list up to 1000 elements. Beyond that, it creates a
    QuantileTree and adds elements to it. This avoids expensive serialization
    of QuantileTree when there are few elements.
    """

    TREE_HEIGHT = 4
    BRANCHING_FACTOR = 16
    MAX_ELEMENTS_IN_LIST = 1000

    def __init__(self, min_value: float, max_value: float):
        self.min_value = min_value
        self.max_value = max_value
        self.elements = []
        self.tree = None

    def add_entry(self, value: float):
        if self.tree is not None:
            self.tree.add_entry(value)
        else:
            self.elements.append(value)
            if len(self.elements) >= self.MAX_ELEMENTS_IN_LIST:
                self.create_tree()

    def create_tree(self):
        self.tree = quantile_tree.QuantileTree(
            self.min_value,
            self.max_value,
            self.TREE_HEIGHT,
            self.BRANCHING_FACTOR,
        )
        for v in self.elements:
            self.tree.add_entry(v)
        self.elements = None

    def merge(self, other: 'QuantileAccumulator'):
        if self.tree is not None and other.tree is not None:
            self.tree.merge(
                pydp._pydp.bytes_to_summary(other.tree.serialize().to_bytes()))
        elif self.tree is not None and other.elements is not None:
            for v in other.elements:
                self.tree.add_entry(v)
        elif self.elements is not None and other.tree is not None:
            self.create_tree()
            self.tree.merge(
                pydp._pydp.bytes_to_summary(other.tree.serialize().to_bytes()))
        else:
            self.elements.extend(other.elements)
            if len(self.elements) >= self.MAX_ELEMENTS_IN_LIST:
                self.create_tree()

    def __getstate__(self):
        if self.tree is not None:
            return {
                'tree': self.tree.serialize().to_bytes(),
                'min_value': self.min_value,
                'max_value': self.max_value,
            }
        else:
            return {
                'elements': self.elements,
                'min_value': self.min_value,
                'max_value': self.max_value,
            }

    def __setstate__(self, state):
        self.min_value = state['min_value']
        self.max_value = state['max_value']
        if 'tree' in state:
            self.tree = quantile_tree.QuantileTree(
                self.min_value,
                self.max_value,
                self.TREE_HEIGHT,
                self.BRANCHING_FACTOR,
            )
            self.tree.merge(pydp._pydp.bytes_to_summary(state['tree']))
            self.elements = None
        else:
            self.elements = state['elements']
            self.tree = None


class QuantileCombiner(Combiner):
    """Combiner for computing DP quantiles.

    It can compute any number of quantiles at once with the same accuracy.
    It uses QuantileTree algorithm from Google C++ DP library
    https://github.com/google/differential-privacy/blob/main/cc/algorithms/quantile-tree.h
    with the wrapper from PyDP.

    The accumulator is QuantileTree object serialized to string.
    """

    def __init__(self, params, percentiles_to_compute: List[float]):
        self._params = params
        self._percentiles = percentiles_to_compute
        self._quantiles_to_compute = [p / 100 for p in percentiles_to_compute]

    def create_accumulator(self, values) -> QuantileAccumulator:
        acc = QuantileAccumulator(
            self._params.aggregate_params.min_value,
            self._params.aggregate_params.max_value,
        )
        for value in values:
            if value is None:
                continue
            acc.add_entry(value)
        return acc

    def merge_accumulators(
            self, accumulator1: QuantileAccumulator,
            accumulator2: QuantileAccumulator) -> QuantileAccumulator:
        accumulator1.merge(accumulator2)
        return accumulator1

    def compute_metrics(self, accumulator: QuantileAccumulator) -> dict:
        if accumulator.tree is None:
            accumulator.create_tree()
        tree = accumulator.tree

        quantiles = dp_computations.compute_dp_quantiles(
            tree,
            self._params.mechanism_spec,
            self._quantiles_to_compute,
            self._params.aggregate_params.max_partitions_contributed,
            self._params.aggregate_params.max_contributions_per_partition,
        )

        return dict([(name, value)
                     for name, value in zip(self.metrics_names(), quantiles)])

    def metrics_names(self) -> List[str]:

        def format_metric_name(p: float):
            int_p = int(round(p))
            if int_p == p:
                p = int_p
            else:
                p = str(p).replace('.', '_')
            return f"percentile_{p}"

        return list(map(format_metric_name, self._percentiles))

    def explain_computation(self) -> ExplainComputationReport:
        return lambda: f"Computed percentiles {self._percentiles} with (eps={self._params.eps} delta={self._params.delta})"

    def mechanism_spec(self) -> budget_accounting.MechanismSpec:
        return self._params.mechanism_spec


# Cache for namedtuple types. It should be used only in
# '_get_or_create_named_tuple()' function.
_named_tuple_cache = {}


def _get_or_create_named_tuple(type_name: str,
                               field_names: tuple) -> 'MetricsTuple':
    """Creates namedtuple type with a custom serializer."""

    # The custom serializer is required for supporting serialization of
    # namedtuples in Apache Beam.
    cache_key = (type_name, field_names)
    named_tuple = _named_tuple_cache.get(cache_key)
    if named_tuple is None:
        named_tuple = collections.namedtuple(type_name, field_names)
        named_tuple.__reduce__ = lambda self: (_create_named_tuple_instance,
                                               (type_name, field_names,
                                                tuple(self)))
        _named_tuple_cache[cache_key] = named_tuple
    return named_tuple


def _create_named_tuple_instance(type_name: str, field_names: tuple, values):
    return _get_or_create_named_tuple(type_name, field_names)(*values)


class CompoundCombiner(Combiner):
    """Combiner for computing a set of dp aggregations.

    CompoundCombiner contains one or more combiners of other types for computing
    multiple metrics. For example, it can contain [CountCombiner, SumCombiner].
    CompoundCombiner delegates all operations to the internal combiners.

    In case one of the combiners is MeanCombiner, which computes count and sum
    in addition to mean, output_count and output_sum should be set to True if
    they are to be outputted from MeanCombiner. For VarianceCombiner you can
    additionally set output_mean to True.


    The type of the accumulator is a tuple of int and an iterable:
    - The first int represents the number of input rows. If rows are grouped by privacy ID,
      this will effectively be privacy ID count.
    - The second iterable contains accumulators from internal combiners.

    Returns:
        if return_named_tuple == False tuple with elements returned from the
            internal combiners in order in which internal combiners are specified.
        else returns namedtuple (MetricsTuple) whose fields are one or more of
            pipeline_dp.Metrics, depending on what the combiners compute.
            E.g., if CompoundCombiner has a PrivacyIdCountCombiner that computes
            'privacy_id_count' and a MeanCombiner that computes 'mean' and 'sum',
            CompoundCombiner will return a MetricsTuple(
                privacy_id_count=dp_privacy_id_count,
                sum=dp_sum,
                mean=dp_mean,
            )
    """

    AccumulatorType = Tuple[int, Tuple]

    def __init__(self, combiners: Iterable['Combiner'],
                 return_named_tuple: bool):
        self._combiners = list(combiners)
        self._metrics_to_compute = []
        self._return_named_tuple = return_named_tuple
        if not self._return_named_tuple:
            return
        # Creates namedtuple type based on what the internal combiners return.
        for combiner in self._combiners:
            self._metrics_to_compute.extend(combiner.metrics_names())
        if len(self._metrics_to_compute) != len(set(self._metrics_to_compute)):
            raise ValueError(
                f"two combiners in {combiners} cannot compute the same metrics")
        self._metrics_to_compute = tuple(self._metrics_to_compute)
        self._MetricsTuple = _get_or_create_named_tuple(
            "MetricsTuple", self._metrics_to_compute)

    def create_accumulator(self, values) -> AccumulatorType:
        return (1,
                tuple(
                    combiner.create_accumulator(values)
                    for combiner in self._combiners))

    def merge_accumulators(
            self, compound_accumulator1: AccumulatorType,
            compound_accumulator2: AccumulatorType) -> AccumulatorType:
        merged_accumulators = []
        row_count1, accumulator1 = compound_accumulator1
        row_count2, accumulator2 = compound_accumulator2
        for combiner, acc1, acc2 in zip(self._combiners, accumulator1,
                                        accumulator2):
            merged_accumulators.append(combiner.merge_accumulators(acc1, acc2))
        return (row_count1 + row_count2, tuple(merged_accumulators))

    def compute_metrics(self, compound_accumulator: AccumulatorType):
        _, accumulator = compound_accumulator

        if not self._return_named_tuple:
            # returns tuple of what the internal combiners return.
            return tuple(
                combiner.compute_metrics(acc)
                for combiner, acc in zip(self._combiners, accumulator))

        # Concatenates output of the internal combiners into Namedtype, raises
        # Exception if there are any duplicates.
        combined_metrics = {}
        for combiner, acc in zip(self._combiners, accumulator):
            metrics_for_combiner = combiner.compute_metrics(acc)
            for metric, value in metrics_for_combiner.items():
                if metric in combined_metrics:
                    raise Exception(
                        f"{metric} computed by {combiner} was already computed by another combiner"
                    )
            combined_metrics.update(metrics_for_combiner)
        return _create_named_tuple_instance("MetricsTuple",
                                            tuple(combined_metrics.keys()),
                                            tuple(combined_metrics.values()))

    def metrics_names(self) -> List[str]:
        return self._metrics_to_compute

    def explain_computation(self) -> ExplainComputationReport:
        return [combiner.explain_computation() for combiner in self._combiners]

    def expects_per_partition_sampling(self) -> bool:
        return any(c.expects_per_partition_sampling() for c in self._combiners)


class VectorSumCombiner(Combiner):
    """Combiner for computing dp vector sum.

    The type of the accumulator is np.ndarray, which represents sum of the vectors of the same size
    for which this accumulator is computed.
    """
    AccumulatorType = np.ndarray

    def __init__(self, params: CombinerParams):
        self._params = params

    def create_accumulator(self,
                           values: Iterable[ArrayLike]) -> AccumulatorType:
        vector_size = self._params.aggregate_params.vector_size
        array_sum = None
        for val in values:
            if val is None:
                continue
            if not isinstance(val, np.ndarray):
                val = np.array(val)
            if val.shape != (vector_size,):
                raise TypeError(
                    f"Shape mismatch: {val.shape} != {(vector_size,)}")
            if val.dtype == object and any(coord is None for coord in val):
                continue
            if array_sum is None:
                # Copy, so that the caller's array is not modified below.
                array_sum = val.astype(float)
            else:
                array_sum += val
        if array_sum is None:
            array_sum = np.zeros((vector_size,), dtype=float)
        return self._clip_vector(array_sum)

    def _clip_vector(self, vec: np.ndarray):
        norm_kind: ap.NormKind = self._params.aggregate_params.vector_norm_kind
        max_norm: float = self._params.aggregate_params.vector_max_norm
        if norm_kind == ap.NormKind.Linf:
            return np.clip(vec, -max_norm, max_norm)
        if norm_kind in {ap.NormKind.L1, ap.NormKind.L2}:
            norm_ord = 1 if norm_kind == ap.NormKind.L1 else 2
            vec_norm = np.linalg.norm(vec, ord=norm_ord)
            if vec_norm == 0.0:
                return vec
            mul_coef = min(1, max_norm / vec_norm)
            return vec * mul_coef
        raise NotImplementedError(
            f"Vector Norm of kind '{norm_kind}' is not supported.")

    def merge_accumulators(self, array_sum1: AccumulatorType,
                           array_sum2: AccumulatorType):
        return array_sum1 + array_sum2

    def compute_metrics(self, array_sum: AccumulatorType) -> dict:
        return {
            'vector_sum':
                dp_computations.add_noise_vector(
                    array_sum, self._params.additive_vector_noise_params)
        }

    def metrics_names(self) -> List[str]:
        return ['vector_sum']

    def explain_computation(self) -> ExplainComputationReport:
        # TODO: add information about vector size, norm, amount of noise.
        return lambda: (f"Computed vector sum with (eps={self._params.eps} "
                        f"delta={self._params.delta})")

    def mechanism_spec(self) -> budget_accounting.MechanismSpec:
        return self._params.mechanism_spec


def create_compound_combiner(
        aggregate_params: pipeline_dp.AggregateParams,
        budget_accountant: budget_accounting.BudgetAccountant
) -> CompoundCombiner:
    combiners = []
    mechanism_type = aggregate_params.noise_kind.convert_to_mechanism_type()

    if pipeline_dp.Metrics.VARIANCE in aggregate_params.metrics:
        budget_variance = budget_accountant.request_budget(
            mechanism_type,
            name="Variance",
            weight=aggregate_params.budget_weight)
        metrics_to_compute = ['variance']
        if pipeline_dp.Metrics.MEAN in aggregate_params.metrics:
            metrics_to_compute.append('mean')
        if pipeline_dp.Metrics.COUNT in aggregate_params.metrics:
            metrics_to_compute.append('count')
        if pipeline_dp.Metrics.SUM in aggregate_params.metrics:
            metrics_to_compute.append('sum')
        combiners.append(
            VarianceCombiner(CombinerParams(budget_variance, aggregate_params),
                             metrics_to_compute))
    elif pipeline_dp.Metrics.MEAN in aggregate_params.metrics:
        budget_count = budget_accountant.request_budget(
            mechanism_type,
            name="MeanCount",
            weight=aggregate_params.budget_weight)
        budget_sum = budget_accountant.request_budget(
            mechanism_type,
            name="MeanSum",
            weight=aggregate_params.budget_weight)
        metrics_to_compute = ['mean']
        if pipeline_dp.Metrics.COUNT in aggregate_params.metrics:
            metrics_to_compute.append('count')
        if pipeline_dp.Metrics.SUM in aggregate_params.metrics:
            metrics_to_compute.append('sum')
        combiners.append(
            MeanCombiner(budget_count, budget_sum, aggregate_params,
                         metrics_to_compute))
    else:
        if pipeline_dp.Metrics.COUNT in aggregate_params.metrics:
            budget_count = budget_accountant.request_budget(
                mechanism_type,
                name="Count",
                weight=aggregate_params.budget_weight)
            combiners.append(CountCombiner(budget_count, aggregate_params))
        if pipeline_dp.Metrics.SUM in aggregate_params.metrics:
            budget_sum = budget_accountant.request_budget(
                mechanism_type,
                name="Sum",
                weight=aggregate_params.budget_weight)
            combiners.append(SumCombiner(budget_sum, aggregate_params))
    if pipeline_dp.Metrics.PRIVACY_ID_COUNT in aggregate_params.metrics:
        if aggregate_params.post_aggregation_thresholding:
            combiners.append(
                PostAggregationThresholdingCombiner(budget_accountant,
                                                    aggregate_params))
        else:
            budget_privacy_id_count = budget_accountant.request_budget(
                mechanism_type,
                name="PrivacyIdCount",
                weight=aggregate_params.budget_weight)
            combiners.append(
                PrivacyIdCountCombiner(budget_privacy_id_count,
                                       aggregate_params))
    if pipeline_dp.Metrics.VECTOR_SUM in aggregate_params.metrics:
        budget_vector_sum = budget_accountant.request_budget(
            mechanism_type,
            name="VectorSum",
            weight=aggregate_params.budget_weight)
        combiners.append(
            VectorSumCombiner(
                CombinerParams(budget_vector_sum, aggregate_params)))

    percentiles_to_compute = [
        metric.parameter
        for metric in aggregate_params.metrics
        if metric.is_percentile
    ]
    if percentiles_to_compute:
        budget_percentile = budget_accountant.request_budget(
            mechanism_type,
            name="Quantile",
            weight=aggregate_params.budget_weight)
        combiners.append(
            QuantileCombiner(
                CombinerParams(budget_percentile, aggregate_params),
                percentiles_to_compute))

    return CompoundCombiner(combiners, return_named_tuple=True)


def create_compound_combiner_with_custom_combiners(
        aggregate_params: pipeline_dp.AggregateParams,
        budget_accountant: budget_accounting.BudgetAccountant,
        custom_combiners: Iterable[CustomCombiner]) -> CompoundCombiner:
    for combiner in custom_combiners:
        copy_aggregate_params = copy.copy(aggregate_params)
        copy_aggregate_params.custom_combiners = None
        combiner.set_aggregate_params(copy_aggregate_params)
        combiner.request_budget(budget_accountant)

    return CompoundCombiner(custom_combiners, return_named_tuple=False)
