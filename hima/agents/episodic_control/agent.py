#  Copyright (c) 2024 CogAI Lab.
#  All rights reserved.
#
#  Licensed under the AGPLv3 license. See LICENSE in the project root for license information.
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from enum import Enum, auto

from hima.common.sdr import sparse_to_dense
from hima.common.smooth_values import SSValue
from hima.common.utils import softmax, safe_divide
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances, pairwise_distances
from scipy.stats import entropy
from copy import copy
from PIL import Image
import pygraphviz as pgv
import io
import colormap
import seaborn as sns

from hima.experiments.successor_representations.runners.check_sf import dkl_sim
from hima.modules.belief.utils import normalize

EPS = 1e-24

def norm_cdf(z):
    """
        Normal CDF approximation https://doi.org/10.1016/0096-3003(95)00190-5
        works for z in [-8, 8]
        x: standard normal random variable, i.e. z = (x - mean)/std
    """
    b1, b2, b3 = -0.0004406, 0.0418198, 0.9
    pol = b1 * np.power(z, 5) + b2 * np.power(z, 3) + b3 * z
    return 1/(1 + np.exp(-np.sqrt(np.pi) * pol))

def euclidian_sim(X, Y=None):
    return np.exp(-euclidean_distances(X, Y))

def correlation_sim(X, Y=None):
    return 1 - pairwise_distances(X, Y, metric='correlation')

def dummy_sim(X, Y=None):
    if Y is None:
        return np.zeros((X.shape[0], X.shape[0]))
    else:
        return np.zeros((X.shape[0], Y.shape[0]))

class ExplorationPolicy(Enum):
    SOFTMAX = 1
    EPS_GREEDY = auto()


class ECAgent:
    similarities = {
        "cos": cosine_similarity,
        "euc": euclidian_sim,
        "corr": correlation_sim,
        "dummy": dummy_sim
    }
    def __init__(
            self,
            n_obs_states,
            n_actions,
            plan_steps,
            mt_lr,
            mt_beta,
            use_cluster_size_bias,
            use_memory_trace,
            update_period,
            third_level_mode,
            clamp_transitions,
            clamp_labels,
            normalise_labels,
            link_threshold,
            gamma,
            reward_lr,
            inverse_temp,
            exploration_eps,
            trace_gamma,
            sim_metric,
            sleep_period,
            sleep_iterations,
            merge_iterations,
            split_iterations,
            entropy_scale,
            error_scale,
            clusters_per_obs,
            check_contradictions,
            split_mode,
            merge_mode,
            perfect_sf_noise,
            split_noise,
            split_candidates_mode,
            merge_plan_steps,
            merge_min_plan_steps,
            merge_sim_threshold,
            min_cluster_size,
            merge_gamma,
            merge_sf_use_second_level,
            cls_error_lr,
            mt_sim_metric,
            oracle_mode,
            perfect_trace,
            trace_error,
            new_cluster_rate,
            assign_cluster_error_rate,
            seed,
            logger=None
    ):
        self.n_obs_states = n_obs_states
        self.n_actions = n_actions
        self.plan_steps = plan_steps

        self.update_period = update_period
        self.sleep_period = sleep_period
        self.min_cluster_size = min_cluster_size
        self.sleep_iterations = sleep_iterations
        self.merge_iterations = merge_iterations
        self.split_iterations = split_iterations
        # +1 for the initial state (the last state)
        self.first_order_transitions = np.zeros((n_actions, n_obs_states + 1, n_obs_states + 1))
        self.first_level_transitions = [dict() for _ in range(self.n_actions)]
        self.state_to_memory_trace = dict()
        self.state_to_sf = dict()
        self.second_level_transitions = [dict() for _ in range(self.n_actions)]
        self.third_level_transitions = [dict() for _ in range(self.n_actions)]
        self.link_threshold = link_threshold
        self.cluster_to_states = dict()
        self.cluster_to_obs = dict()
        self.state_to_cluster = dict()
        self.cluster_to_entropy = dict()
        self.cluster_to_timestamp = dict()
        self.cluster_to_error = dict()
        self.obs_to_clusters = {obs: set() for obs in range(self.n_obs_states)}
        self.mt_merge_thresholds = dict()
        # memory trace
        self.mt_lr = mt_lr
        self.mt_beta = mt_beta
        self.use_cluster_size_bias = use_cluster_size_bias
        self.use_memory_trace = use_memory_trace
        # contradictions parameters
        self.check_contradictions = check_contradictions
        self.split_mode = split_mode
        self.split_candidates_mode = split_candidates_mode
        self.entropy_scale = entropy_scale
        # merge phase
        self.merge_mode = merge_mode
        self.merge_plan_steps = merge_plan_steps
        self.merge_min_plan_steps = merge_min_plan_steps
        self.merge_sim_threshold = merge_sim_threshold
        self.merge_sf_use_second_level = merge_sf_use_second_level
        self.merge_gamma = merge_gamma
        # cluster metrics
        self.cls_error_lr = cls_error_lr
        self.error_scale = error_scale
        # debug
        self.oracle_mode = oracle_mode
        self.perfect_trace = perfect_trace
        self.new_cluster_rate = new_cluster_rate
        self.assign_cluster_error_rate = assign_cluster_error_rate
        self.trace_error = trace_error
        self.perfect_sf_noise = perfect_sf_noise
        self.split_noise = split_noise
        self.third_level_mode = third_level_mode
        self.clamp_transitions = clamp_transitions
        self.normalise_labels = normalise_labels
        self.clamp_labels = clamp_labels

        self.state = (-1, -1)
        self.cluster = {(-1, -1): 1.0}
        self.winner = None
        self.cluster_to_states[-1] = {(-1, -1)}
        self.obs_to_free_states = {obs_state: set() for obs_state in range(self.n_obs_states)}
        self.state_to_cluster[(-1, -1)] = -1
        self.cluster_to_obs[-1] = -1
        self.cluster_to_timestamp[-1] = 0
        self.should_update_second_level = False
        self.should_sleep = False
        self.use_bias = False
        # debug
        self.true_state = None
        self.true_transition_matrix = None
        self.true_emission_matrix = None
        self.diagonal_sim = 0
        self.off_diagonal_sim = 0
        self.merge_acc = 0
        self.split_keep_acc = 0
        self.split_separate_acc = 0
        self.state_labels = dict()
        self.cluster_labels = dict()
        self.label_to_clusters = defaultdict(set)

        self.clusters_allocated = clusters_per_obs > 0
        if self.clusters_allocated:
            for obs_state in self.obs_to_clusters:
                clusters = set(
                        range(
                            obs_state * clusters_per_obs, (obs_state + 1) * clusters_per_obs
                        )
                    )
                self.obs_to_clusters[obs_state].update(
                    clusters
                )
                for c in clusters:
                    self.cluster_to_states[c] = set()
                    self.cluster_to_obs[c] = obs_state

        self.gamma = gamma
        self.trace_gamma = trace_gamma
        self.sim_func = self.similarities[sim_metric]
        self.mt_sim_func = self.similarities[mt_sim_metric]
        self.reward_lr = reward_lr
        self.rewards = np.zeros(self.n_obs_states, dtype=np.float32)
        self.num_clones = np.zeros(self.n_obs_states, dtype=np.uint32)
        self.action_values = np.zeros(self.n_actions)

        if isinstance(self.trace_gamma, float):
            self.trace_gamma = np.array([self.trace_gamma])
        else:
            self.trace_gamma = np.array(self.trace_gamma)

        self.memory_trace = np.zeros((len(self.trace_gamma), self.n_obs_states))

        self.first_order_error = 0
        self.first_order_acc = 0
        self.first_level_acc = 0
        self.second_level_error = 0
        self.second_level_acc = 0
        self.first_level_none = 0
        self.second_level_none = 0
        self.generalised = 0
        self.surprise = 0
        self.sf_steps = 0
        self.cluster_counter = 0
        self.time_step = 0
        self.merge_step = 0
        self.split_step = 0
        self.goal_found = False

        self.learn = True
        self.seed = seed
        self._rng = np.random.default_rng(self.seed)

        self.logger = logger

        self.inverse_temp = inverse_temp
        if exploration_eps < 0:
            self.exploration_policy = ExplorationPolicy.SOFTMAX
            self.exploration_eps = 0
        else:
            self.exploration_policy = ExplorationPolicy.EPS_GREEDY
            self.exploration_eps = exploration_eps

    def reset(self):
        self.true_state = None
        self.state = (-1, -1)
        self.cluster = {(-1, -1): 1.0}
        self.winner = None
        self.goal_found = False
        self.surprise = 0
        self.first_order_error = 0
        self.first_order_acc = 0
        self.first_level_acc = 0
        self.second_level_error = 0
        self.second_level_acc = 0
        self.generalised = 0
        self.first_level_none = 0
        self.second_level_none = 0
        self.sf_steps = 0
        self.action_values = np.zeros(self.n_actions)
        self.memory_trace = np.zeros(self.n_obs_states)

        if self.should_update_second_level:
            self._update_second_level()
            self.should_update_second_level = False

        if self.should_sleep:
            for _ in range(self.sleep_iterations):
                self.sleep_phase(self.merge_iterations, self.split_iterations)
            self.should_sleep = False

    def observe(self, observation, _reward, learn=True):
        # o_t, a_{t-1}
        obs_state, action = observation
        obs_dense = sparse_to_dense(obs_state, size=self.n_obs_states, dtype=np.float32)
        self.memory_trace = self.trace_gamma[:, None] * self.memory_trace

        obs_state = int(obs_state[0])
        predicted_state = self.first_level_transitions[action].get(self.state)
        self.first_level_none = float(predicted_state is None)
        if (predicted_state is None) or (predicted_state[0] != obs_state):
            self.first_level_acc = 0
            current_state = self._new_state(obs_state)
        else:
            self.first_level_acc = 1
            current_state = predicted_state

        # debug
        if self.true_state is not None:
            self.state_labels[current_state] = self.true_state

        # first order baseline
        obs_probs = self.first_order_transitions[action][self.state[0]]
        obs_probs = normalize(obs_probs).squeeze()
        self.first_order_error = - np.log(obs_probs[obs_state] + EPS)
        self.first_order_acc = np.argmax(obs_probs) == obs_state

        predicted_clusters = dict()
        obs_probs = np.zeros(self.n_obs_states)
        for c in self.cluster:
            obs_probs_c = np.zeros(self.n_obs_states)
            pcs = self.second_level_transitions[action].get(c)
            if pcs is not None:
                for pc in pcs:
                    pc, prob = pc[:2], pc[-1]
                    prob = self.cluster[c] * prob
                    if pc in predicted_clusters:
                        predicted_clusters[pc] += prob
                    else:
                        predicted_clusters[pc] = prob
                    obs_probs_c[pc[0]] += prob
            obs_probs += obs_probs_c
            obs_probs_c = normalize(obs_probs_c).squeeze()
            error = - np.log(obs_probs_c[obs_state] + EPS)
            old_error = self.cluster_to_error.get(c[1], 0)
            self.cluster_to_error[c[1]] = old_error + self.cls_error_lr * (
                    error * self.cluster[c] - old_error
            )

        self.second_level_none = 1 - obs_probs.sum()
        obs_probs = normalize(obs_probs).squeeze()
        self.second_level_error = - np.log(obs_probs[obs_state] + EPS)
        self.second_level_acc = np.argmax(obs_probs) == obs_state

        # posterior update of predicted clusters
        predicted_clusters = {c: p for c, p in predicted_clusters.items() if c[0] == obs_state}
        norm = sum(list(predicted_clusters.values())) + EPS
        predicted_clusters = {c: p/norm for c, p in predicted_clusters.items()}

        if self.true_state is not None:
            for c, p in predicted_clusters.items():
                self.cluster_labels[c[1]][self.true_state] += p
                self.label_to_clusters[self.true_state].add(c[1])

        self.generalised = self.second_level_acc > self.first_level_acc

        # state induced cluster
        cluster = self.state_to_cluster.get(current_state)
        if cluster is not None:
            predicted_clusters = {(current_state[0], cluster): 1.0}

        current_clusters = predicted_clusters

        if learn and self.learn:
            current_mem_trace = self.memory_trace.flatten()
            if current_state is not None:
                self.state_to_memory_trace[current_state] = current_mem_trace

            if (self.state is not None) and (current_state is not None):
                self.first_level_transitions[action][self.state] = current_state
                self.first_order_transitions[action][self.state[0]][current_state[0]] += 1

            if cluster is None:
                # add state to a cluster with the most similar memory trace
                winner = self.assign_cluster(obs_state, current_mem_trace, predicted_clusters)
                self.winner = winner

                # or create a new cluster
                if winner is None:
                    self.obs_to_free_states[obs_state].add(current_state)
                else:
                    if current_state in self.obs_to_free_states[obs_state]:
                        self.obs_to_free_states[obs_state].discard(current_state)
                    self.cluster_to_states[winner].add(current_state)
                    self.state_to_cluster[current_state] = winner

            if (self.time_step % self.update_period) == 0:
                self.should_update_second_level = True

            if (self.time_step % self.sleep_period) == 0:
                self.should_sleep = True

        self.memory_trace += obs_dense[None]
        self.state = current_state
        self.cluster = current_clusters
        self.time_step += 1

    def assign_cluster(self, obs_state, mem_trace, predicted_clusters):
        # transition-based predictions
        candidates = list(self.obs_to_clusters[obs_state])
        if len(candidates) == 0:
            return None

        if self.oracle_mode:
            cluster_labels = dict()

            if len(candidates) == 0:
                return None

            create_new_cluster = self._rng.random() < self.new_cluster_rate
            if create_new_cluster:
                return None

            random_choice = self._rng.random() < self.assign_cluster_error_rate
            if random_choice:
                return self._rng.choice(candidates)

            for c in candidates:
                c_label = self.get_cluster_label(self.cluster_to_states[c])
                if c_label in cluster_labels:
                    cluster_labels[c_label].add(c)
                else:
                    cluster_labels[c_label] = {c}

            if self.true_state in cluster_labels:
                true_clusters = list(cluster_labels[self.true_state])
                return self._rng.choice(true_clusters)
            else:
                return None

        pred_probs = np.array(
            [predicted_clusters.get((obs_state, c), 0.0) for c in candidates]
        )
        pred_probs = normalize(pred_probs).squeeze(axis=0)
        candidates = np.array(candidates)

        if self.use_memory_trace:
            if self.perfect_trace:
                cluster_labels = np.array(
                    [
                        self.get_cluster_label(self.cluster_to_states[c])
                        for c in candidates
                    ]
                )
                mt_probs = np.zeros_like(pred_probs)
                if self._rng.random() < self.trace_error:
                    mt_probs[cluster_labels != self.true_state] = 1.0
                else:
                    mt_probs[cluster_labels == self.true_state] = 1.0
            else:
                # memory-trace-based predictions
                traces = list()
                for c in candidates:
                    trace = [self.state_to_memory_trace[s] for s in self.cluster_to_states[c]]
                    trace = np.vstack(trace).mean(axis=0)
                    traces.append(trace)

                means, stds = self.extract_thresholds(
                    candidates, self.mt_merge_thresholds
                )
                means = np.array(means)
                stds = np.array(stds)

                traces = np.vstack(traces)
                scores = self.mt_sim_func(traces, mem_trace[None])[:, 0]
                scores[np.isnan(scores)] = 0
                self.update_thresholds(
                    scores, candidates, self.mt_merge_thresholds, self.mt_lr
                )
                # standardise scores
                scores = (scores - means) / (stds + EPS)
                mt_probs = np.exp(self.mt_beta * scores)

                # filter noisy scores
                filter_scores = norm_cdf(scores)
                mt_probs *= filter_scores

            mt_probs = normalize(mt_probs).squeeze(axis=0)
            q = pred_probs * mt_probs
            q = normalize(q).squeeze(axis=0)
        else:
            q = pred_probs

        if self.use_cluster_size_bias:
            # cluster-size-based prior
            lengths = [
                len(self.cluster_to_states[c])
                for c in candidates
            ]
            lengths = np.array(lengths, dtype=np.float32)
            c_prior = lengths / (lengths.sum() + EPS)
            q *= c_prior
            q = normalize(q).squeeze(axis=0)

        # decide if we create a new cluster
        new_cluster_prob = np.exp(entropy(q)) / len(candidates)
        if (self._rng.random() > new_cluster_prob) or self.clusters_allocated:
            winner = self._rng.choice(candidates, p=q)
        else:
            winner = None
        return winner

    def get_cluster_label(self, states: set, return_purity: bool = False):
        # return cluster label and its purity
        cluster_labels = np.array([self.state_labels[s] for s in states])
        labels, counts = np.unique(cluster_labels, return_counts=True)
        label_id = np.argmax(counts)
        max_counts = counts[label_id]
        label = labels[label_id]

        if return_purity:
            return label, max_counts / counts.sum()
        else:
            return label

    @staticmethod
    def update_thresholds(score, clusters, thresholds, lr):
        for s, c in zip(score, clusters):
            if c in thresholds:
                thresholds[c].update(s)
            else:
                thresholds[c] = SSValue(1.0, lr, mean_ini=s)

    @staticmethod
    def extract_thresholds(clusters, thresholds):
        means = list()
        stds = list()
        for c in clusters:
            if c in thresholds:
                sv = thresholds[c]
                means.append(sv.mean)
                stds.append(sv.std)
            else:
                means.append(0.0)
                stds.append(1.0)
        return means, stds

    def sample_action(self):
        action_values = self.evaluate_actions()
        action_dist = self._get_action_selection_distribution(
            action_values, on_policy=True
        )
        action = self._rng.choice(self.n_actions, p=action_dist)
        return action

    def reinforce(self, reward):
        if self.state is not None:
            obs = self.state[0]
            self.rewards[obs] += self.reward_lr * (
                    reward -
                    self.rewards[obs]
            )

    def evaluate_actions(self):
        self.action_values = np.zeros(self.n_actions)

        planning_steps = 0
        self.goal_found = False

        for action in range(self.n_actions):
            predicted_state = self.first_level_transitions[action].get(self.state)
            sf, steps, gf = self.generate_sf({predicted_state}, self.plan_steps, self.gamma)
            self.goal_found = gf or self.goal_found
            planning_steps += steps
            self.action_values[action] = np.sum(sf * self.rewards)

        self.sf_steps = planning_steps / self.n_actions
        return self.action_values

    def generate_sf(
            self,
            initial_state: set,
            steps: int,
            gamma: float,
            early_stop: bool = True,
            expand_clusters: bool = False
    ):
        sf = np.zeros(self.n_obs_states, dtype=np.float32)
        goal_found = False

        if (initial_state is None) or (len(initial_state) == 0):
            return sf, 0, False

        predicted_states = initial_state
        sf, _ = self._states_obs_dist(initial_state)

        discount = gamma
        i = -1
        for i in range(steps):
            # uniform strategy
            predicted_states = set().union(
                *[
                    self._predict_first_level(predicted_states, a, expand_clusters)
                    for a in range(self.n_actions)
                ]
            )
            if len(predicted_states) == 0:
                break

            obs_probs, obs_states = self._states_obs_dist(predicted_states)
            sf += discount * obs_probs

            if np.any(
                self.rewards[list(obs_states)] > 0
            ):
                goal_found = True
                if early_stop:
                    break

            discount *= gamma

        return sf, i+1, goal_found

    def generate_sf_second_level(
            self,
            initial_state: dict,
            steps: int,
            gamma: float,
    ):
        def get_obs_probs(states):
            probs = np.zeros(self.n_obs_states)
            for s in states:
                probs[s[0]] += states[s]
            return probs

        sf = get_obs_probs(initial_state)
        predicted_states = initial_state
        # uniform strategy
        actions = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}
        discount = gamma
        i = -1
        for i in range(steps):
            predicted_states = self._predict_second_level(predicted_states, actions)
            if len(predicted_states) == 0:
                break
            obs_probs = get_obs_probs(predicted_states)
            sf += discount * obs_probs
            discount *= gamma
        return sf, i+1

    def _predict_second_level(self, clusters: dict, actions: dict):
        predicted_clusters = dict()
        for a in actions:
            for c in clusters:
                pcs = self.second_level_transitions[a].get(c)
                if pcs is not None:
                    for pc in pcs:
                        pc, prob = pc[:2], pc[-1]
                        prob = actions[a] * clusters[c] * prob
                        if pc in predicted_clusters:
                            predicted_clusters[pc] += prob
                        else:
                            predicted_clusters[pc] = prob
        if len(predicted_clusters) != 0:
            norm = sum(list(predicted_clusters.values())) + EPS
            predicted_clusters = {c: p / norm for c, p in predicted_clusters.items()}
        return predicted_clusters

    def sleep_phase(self, merge_iterations, split_iterations):
        # initialise clusters from free states
        self.initialise_clusters(self.min_cluster_size)

        for _ in range(merge_iterations):
            n_cls = self.num_clusters
            n_clusters = [len(self.obs_to_clusters[obs]) for obs in range(self.n_obs_states)]
            n_clusters = np.array(n_clusters, dtype=np.float32)

            # choose obs state to perform merging
            probs = np.clip(n_clusters - 1, 0, None)
            norm = probs.sum()
            if norm == 0:
                # no pairs of clusters
                break
            probs /= norm
            obs_state = self._rng.choice(self.n_obs_states, p=probs)

            clusters = np.array(list(self.obs_to_clusters[obs_state]))
            # merge clusters based on SF
            pairs_to_merge = self._get_merge_candidates(clusters, mode=self.merge_mode)

            if len(pairs_to_merge) == 0:
                # skip merge step
                break

            for i in range(pairs_to_merge.shape[0]):
                pair = pairs_to_merge[i]
                if pair[0] != pair[1]:
                    parent, child = self._merge_clusters(
                        pair[0], pair[1], obs_state,
                        check_contradictions=self.check_contradictions
                    )
                    # replace merged clusters ids
                    if child is not None:
                        pairs_to_merge[pairs_to_merge == child] = parent

            if self.logger is not None:
                prefix = "merge/"
                self.logger.log(
                    {
                        prefix + 'num_candidate_pairs': len(pairs_to_merge),
                        prefix + 'delta_num_clusters': self.num_clusters - n_cls,
                        prefix + 'diagonal_perfect_sf_sim': self.diagonal_sim,
                        prefix + 'off_diagonal_perfect_sf_sim': self.off_diagonal_sim,
                        prefix + 'acc': self.merge_acc,
                        'merge_step': self.merge_step
                    }
                )

            self.merge_step += 1

        self._update_second_level()

        for _ in range(split_iterations):
            n_cls = self.num_clusters
            clusters_to_split = set()

            if 'entropy' in self.split_candidates_mode:
                # sample clusters proportionally to
                # the entropy of their predictions
                clusters = np.array(list(self.cluster_to_entropy.keys()), dtype=np.int32)
                cluster_entropies = np.array(
                    list(self.cluster_to_entropy.values()), dtype=np.float32
                )
                probs = 1 - np.exp(-cluster_entropies * self.entropy_scale)
                g = self._rng.random(len(probs))
                clusters_to_split = clusters_to_split.union(set(clusters[g < probs]))
            if 'error' in self.split_candidates_mode:
                clusters = np.array(list(self.cluster_to_error.keys()), dtype=np.int32)
                cluster_errors = np.array(
                    list(self.cluster_to_error.values()), dtype=np.float32
                )
                probs = 1 - np.exp(-cluster_errors * self.error_scale)
                g = self._rng.random(len(probs))
                clusters_to_split = clusters_to_split.union(set(clusters[g < probs]))
            if -1 in clusters_to_split:
                clusters_to_split.remove(-1)

            if len(clusters_to_split) == 0:
                break

            n_split = 0
            split_acc_sep = []
            split_acc_keep = []
            for cluster in clusters_to_split:
                if self._split_cluster(cluster, self.split_mode) is not None:
                    n_split += 1
                split_acc_sep.append(self.split_separate_acc)
                split_acc_keep.append(self.split_keep_acc)

            if n_split:
                self._update_second_level()

            prefix = "split/"
            if self.logger is not None:
                self.logger.log(
                    {
                        prefix + 'num_candidates': len(clusters_to_split),
                        prefix + 'delta_num_clusters': self.num_clusters - n_cls,
                        prefix + 'num_split': n_split,
                        prefix + 'acc_sep': np.mean(split_acc_sep),
                        prefix + 'acc_keep': np.mean(split_acc_keep),
                        'split_step': self.split_step
                    }
                )

            self.split_step += 1

    def initialise_clusters(self, cluster_size):
        new_obs_to_free_states = dict()
        for obs_state in self.obs_to_free_states:
            free_states = np.array(list(self.obs_to_free_states[obs_state]))
            self._rng.shuffle(free_states)
            n_new_clusters = len(free_states) // cluster_size
            i = -1
            for i in range(n_new_clusters):
                cluster_states = {
                    tuple(s) for s in free_states[i * cluster_size: (i + 1) * cluster_size]
                }
                self._create_cluster(cluster_states, obs_state)

            new_obs_to_free_states[obs_state] = {
                    tuple(s) for s in free_states[(i + 1) * cluster_size:]
                }

        self.obs_to_free_states = new_obs_to_free_states

    def _get_true_merge_candidates(self, clusters):
        pairs = np.triu_indices(len(clusters), k=1)
        cluster_pairs = clusters[np.column_stack(pairs)]
        labels = np.array([self.get_cluster_label(self.cluster_to_states[c]) for c in clusters])
        label_pairs = labels[np.column_stack(pairs)]
        true_top_indices = np.flatnonzero(
            ~((label_pairs[:, 0] - label_pairs[:, 1]).astype(np.bool8))
        )
        true_pairs_to_merge = cluster_pairs[true_top_indices]
        return true_pairs_to_merge

    def _get_merge_candidates(self, clusters, mode='random'):
        if mode in {'sf', 'perfect_sf', 'random_sf'}:
            embds = list()
            perfect_sfs = list()
            eligible_clusters = list()
            for c in clusters:
                embd = self._cluster_embedding(
                    c,
                    plan_steps=self.merge_plan_steps,
                    min_plan_steps=self.merge_min_plan_steps,
                    gamma=self.merge_gamma
                )
                if embd is None:
                    continue

                eligible_clusters.append(c)
                embds.append(embd)
                perfect_sfs.append(
                    self._get_perfect_sf(
                        self.cluster_to_states[c],
                        self.merge_plan_steps,
                        self.merge_gamma,
                        self.perfect_sf_noise)
                )
            if len(eligible_clusters) < 2:
                return np.empty(0)

            perfect_sfs = np.vstack(perfect_sfs)
            embds = np.vstack(embds)
            clusters = np.array(eligible_clusters)

            # compare to perfect sfs
            psims = self.sim_func(embds, perfect_sfs)
            psims[np.isnan(psims)] = 0
            self.diagonal_sim = np.diagonal(psims).mean()
            self.off_diagonal_sim = psims[np.triu_indices_from(psims, k=1)].mean()

            # merge candidates
            if mode == 'perfect_sf':
                embds = perfect_sfs

            # split cluster into two groups
            # avoid duplicates and self-loops
            split = np.arange(len(embds))
            self._rng.shuffle(split)
            clusters_x = clusters[split[:len(embds)//2]]
            clusters_y = clusters[split[len(embds)//2:]]
            embds_x = embds[split[:len(embds)//2]]
            embds_y = embds[split[len(embds)//2:]]

            if mode == 'random_sf':
                index_y = self._rng.integers(len(clusters_y), size=len(clusters_x))
                index_x = np.arange(len(clusters_x))
            else:
                scores = self.sim_func(embds_x, embds_y)
                score_mean = np.mean(scores, axis=-1)
                score_std = np.std(scores, axis=-1)

                index_y = np.argmax(scores, axis=-1)
                max_scores = scores[(np.arange(scores.shape[0]), index_y)]
                # select only out of distribution pairs
                probs = norm_cdf((max_scores - score_mean)/(score_std + EPS))
                filter_false_pairs = (
                    (self._rng.random(size=len(probs)) < probs) &
                    (score_std > EPS) &
                    (max_scores > self.merge_sim_threshold)
                )
                index_x = np.flatnonzero(filter_false_pairs)
                index_y = index_y[filter_false_pairs]

            pairs_to_merge = np.column_stack((clusters_x[index_x], clusters_y[index_y]))

            # check true labels for selected pairs
            labels = np.array(
                [
                    self.get_cluster_label(self.cluster_to_states[c])
                    for c in pairs_to_merge.flatten()
                ]
            )
            label_pairs = labels.reshape(-1, 2)
            n_coincide = np.count_nonzero(
                ~((label_pairs[:, 0] - label_pairs[:, 1]).astype(np.bool8))
            )
            self.merge_acc = n_coincide / (len(pairs_to_merge) + EPS)
        elif mode == 'perfect':
            pairs = np.triu_indices(len(clusters), k=1)
            cluster_pairs = clusters[np.column_stack(pairs)]

            labels = np.array([self.get_cluster_label(self.cluster_to_states[c]) for c in clusters])
            label_pairs = labels[np.column_stack(pairs)]
            true_indices = np.flatnonzero(
                ~((label_pairs[:, 0] - label_pairs[:, 1]).astype(np.bool8))
            )
            true_pairs_to_merge = cluster_pairs[true_indices]
            pairs_to_merge = true_pairs_to_merge
            self.merge_acc = 1.0
        else:
            raise ValueError(f'no mode {mode}')

        return pairs_to_merge

    def _get_perfect_sf(self, states, plan_steps, gamma, noise=0):
        # compare to perfect sf
        assert self.true_transition_matrix is not None
        assert self.true_emission_matrix is not None
        T = np.mean(self.true_transition_matrix, axis=0)
        E = self.true_emission_matrix

        init_label = self.get_cluster_label(states)
        current_state = sparse_to_dense([init_label], size=T.shape[0])
        perfect_sf = E[init_label].copy()

        discount = gamma
        for i in range(plan_steps):
            current_state = current_state @ T
            obs_dist = current_state @ E
            if noise > 0:
                obs_dist = self._rng.dirichlet((1 / noise**2) * (obs_dist + EPS))
            perfect_sf += discount * obs_dist
            discount *= gamma
        return perfect_sf

    def _cluster_embedding(
            self,
            cluster_id: int,
            plan_steps: int = 0,
            min_plan_steps: int = 0,
            gamma: float = 0.0
    ):
        states = self.cluster_to_states[cluster_id]
        if self.merge_sf_use_second_level:
            states = {(self.cluster_to_obs[cluster_id], cluster_id): 1.0}
            sf, n_steps = self.generate_sf_second_level(
                states,
                plan_steps,
                gamma
            )
        else:
            sf, n_steps, _ = self.generate_sf(
                states,
                plan_steps,
                gamma,
                early_stop=False,
            )

        if n_steps >= min_plan_steps:
            return sf
        else:
            return None

    def _split_cluster(self, cluster_id, mode='random'):
        if mode == 'delete':
            obs_state = self.cluster_to_obs[cluster_id]
            states = self.cluster_to_states[cluster_id]
            self.obs_to_free_states[obs_state].update(states)
            for s in states:
                self.state_to_cluster.pop(s)
            self._delete_cluster(cluster_id, obs_state)
            return cluster_id

        states = list(self.cluster_to_states[cluster_id])

        cluster_label = self.get_cluster_label(states)
        state_labels = np.array([self.state_labels[s] for s in states])
        true_mask = state_labels == cluster_label

        if mode == 'random':
            fraction = self._rng.random()
            mask = np.ones(len(states)).astype(np.bool8)
            n_new = int(np.clip(np.round(len(states) * fraction), 0, len(states)-1))
            mask[:n_new] = False
            self._rng.shuffle(mask)
        elif mode == 'hidden':
            mask = self._test_cluster(states, use_obs=False)
        elif mode == 'obs':
            mask = self._test_cluster(states, use_obs=True)
        elif mode == 'perfect':
            if self.split_noise > 0:
                mask = true_mask ^ (self._rng.random(len(true_mask)) < self.split_noise)
                if np.count_nonzero(mask) == 0:
                    mask[self._rng.integers(len(mask))] = True
            else:
                mask = true_mask
        else:
            raise ValueError(f'no such split mode {mode}')

        n_keep = np.count_nonzero(mask)
        n_keep_coincide = np.count_nonzero(mask & true_mask)
        n_separate = np.count_nonzero(~mask)
        n_separate_coincide = np.count_nonzero(~(mask | true_mask))
        self.split_keep_acc = n_keep_coincide / n_keep
        if n_separate == 0:
            self.split_separate_acc = 1.0
        else:
            self.split_separate_acc = n_separate_coincide / n_separate

        states = np.array(states)
        obs_state = self.cluster_to_obs[cluster_id]
        old_cluster = states[mask]
        new_cluster = states[~mask]
        if len(new_cluster) == 0:
            return
        # update old cluster
        self.cluster_to_states[cluster_id] = {tuple(s) for s in old_cluster}

        # create new cluster
        new_cluster_id = self._create_cluster({tuple(s) for s in new_cluster}, obs_state)
        return new_cluster_id

    def _test_cluster(self, cluster: list, use_obs=False) -> np.ndarray:
        if use_obs:
            mapping = lambda state: state[0] if state else np.nan
        else:
            mapping = lambda state: self.state_to_cluster.get(state, np.nan)

        test = np.ones((self.n_actions, len(cluster))).astype(np.bool8)
        n_empty = []
        for a, d_a in enumerate(self.first_level_transitions):
            labels = np.full(len(cluster), fill_value=np.nan)
            for pos, s in enumerate(cluster):
                ps = d_a.get(s)
                labels[pos] = mapping(ps)
            # detect contradiction
            empty = np.isnan(labels)
            n_empty.append(np.count_nonzero(empty))
            cls, counts = np.unique(labels[~empty], return_counts=True)
            if len(counts) > 0:
                test[a] = (labels == cls[np.argmax(counts)]) | empty
        return test[np.argmin(n_empty)]

    def _merge_clusters(self, c1, c2, obs_state, check_contradictions=False):
        new_states = self.cluster_to_states[c1].union(self.cluster_to_states[c2])

        if check_contradictions:
            new_states = list(new_states)
            mask = self._test_cluster(new_states, use_obs=True)
            new_states = np.array(new_states)
            c1_states = {tuple(x) for x in new_states[mask]}
            c2_states = {tuple(x) for x in new_states[~mask]}
        else:
            c1_states = new_states
            c2_states = {}

        parent, child = None, None
        for c, states in zip((c1, c2), (c1_states, c2_states)):
            if len(states) == 0:
                child = c
                self._delete_cluster(c, obs_state)
            else:
                parent = c
                self.cluster_to_states[c] = states
                for s in states:
                    self.state_to_cluster[s] = c
        return parent, child

    def _create_cluster(self, states, obs_state):
        cluster_id = self.cluster_counter
        self.cluster_counter += 1

        self.cluster_to_states[cluster_id] = states
        self.cluster_to_obs[cluster_id] = obs_state
        self.cluster_to_timestamp[cluster_id] = self.time_step
        self.obs_to_clusters[obs_state].add(cluster_id)
        self.cluster_labels[cluster_id] = defaultdict(lambda: 0)

        for s in states:
            self.state_to_cluster[s] = cluster_id

        return cluster_id

    def _delete_cluster(self, cluster_id, obs_state):
        self.cluster_to_states.pop(cluster_id)
        self.obs_to_clusters[obs_state].remove(cluster_id)
        for label in self.label_to_clusters:
            self.label_to_clusters[label].discard(cluster_id)
        if cluster_id in self.cluster_to_entropy:
            self.cluster_to_entropy.pop(cluster_id)
        if cluster_id in self.cluster_to_error:
            self.cluster_to_error.pop(cluster_id)
        if cluster_id in self.cluster_to_timestamp:
            self.cluster_to_timestamp.pop(cluster_id)
        if cluster_id in self.cluster_labels:
            self.cluster_labels.pop(cluster_id)

    def _update_second_level(self):
        for d_a in self.second_level_transitions:
            d_a.clear()
        for cluster_id in self.cluster_to_states:
            # update transition matrix
            cluster_entropy = 0
            for a, d_a in enumerate(self.second_level_transitions):
                predicted_states = [
                    self.first_level_transitions[a][s]
                    for s in self.cluster_to_states[cluster_id]
                    if s in self.first_level_transitions[a]
                ]
                predicted_clusters = [
                    self.state_to_cluster[s] for s in predicted_states
                    if s in self.state_to_cluster
                ]
                predicted_clusters, counts = np.unique(predicted_clusters, return_counts=True)
                # assert len(set([self.cluster_to_obs[c] for c in predicted_clusters])) <= 1
                if len(counts) > 0:
                    probs = counts / counts.sum()
                    cluster_entropy += entropy(probs)
                    cluster = (self.cluster_to_obs[cluster_id], cluster_id)
                    pred_clusters = {(self.cluster_to_obs[pc], pc, p) for pc, p in zip(predicted_clusters, probs)}
                    d_a[cluster] = pred_clusters

            self.cluster_to_entropy[cluster_id] = cluster_entropy

    def _update_third_level(self,
            mode='purity',
            clamp_transitions=True,
            clamp_labels=True,
            normalise_labels=False,
    ):
        if mode == 'empirical':
            cluster_labels = self.cluster_labels
        elif mode == 'purity':
            cluster_labels = dict()
            for c in self.cluster_labels:
                label, purity = self.get_cluster_label(
                    self.cluster_to_states[c], return_purity=True
                )
                cluster_labels[c] = {label: purity}
        else:
            raise NotImplementedError

        if clamp_labels:
            for c in cluster_labels:
                max_label = max(cluster_labels[c], key=lambda x: cluster_labels[c][x])
                clamped_labels = {max_label: 1.0}
                cluster_labels[c] = clamped_labels

        transitions = [dict() for _ in range(self.n_actions)]
        if normalise_labels:
            # normalise cluster labels
            normalised_cluster_labels = copy(cluster_labels)
            for label, clusters in self.label_to_clusters.items():
                norm = sum([cluster_labels[c].get(label, 0) for c in clusters])
                for c in clusters:
                    if label in normalised_cluster_labels[c]:
                        normalised_cluster_labels[c][label] /= norm
        else:
            normalised_cluster_labels = cluster_labels

        for label, clusters in self.label_to_clusters.items():
            for a in range(self.n_actions):
                label_scores = defaultdict(lambda: 0)
                for c in clusters:
                    predicted_clusters = self.second_level_transitions[a].get(
                            (self.cluster_to_obs[c], c), []
                    )
                    if (len(predicted_clusters) > 0) and clamp_transitions:
                        cs = max(predicted_clusters, key=lambda x: x[-1])
                        predicted_clusters = {(*cs[:2], 1.0)}
                    for next_cluster in predicted_clusters:
                        obs_state, next_cluster_id, p = next_cluster
                        for next_label in cluster_labels[next_cluster_id]:
                            label_scores[next_label] += (
                                    p * normalised_cluster_labels[next_cluster_id].get(next_label, 0) *
                                    normalised_cluster_labels[c].get(label, 0)
                            )
                # normalise scores
                norm = sum(list(label_scores.values()))
                if norm > 0:
                    label_scores = {label: score/norm for label, score in label_scores.items()}
                    transitions[a][label] = label_scores

        self.third_level_transitions = transitions

    @property
    def structured_index(self):
        self._update_second_level()
        self._update_third_level(
            self.third_level_mode,
            self.clamp_transitions,
            self.clamp_labels,
            self.normalise_labels,
        )
        sindex = 0
        for a, d_a in enumerate(self.third_level_transitions):
            for label, next_labels in d_a.items():
                for next_label, q in next_labels.items():
                    p = self.true_transition_matrix[a][label][next_label]
                    if p > 0:
                        sindex += p * np.log(p / q)
        return sindex

    def _predict_first_level(self, state: set, action: int, expand_clusters: bool = False) -> set:
        state_expanded = state
        if expand_clusters:
            clusters = [self.state_to_cluster.get(s) for s in state]
            state_expanded = state_expanded.union(
                *[self.cluster_to_states[c] for c in clusters if c is not None]
            )

        d_a = self.first_level_transitions[action]
        predicted_state = set()
        for s in state_expanded:
            if s in d_a:
                predicted_state.add(d_a[s])
        return predicted_state

    def _convert_to_obs_states(self, states):
        return [s[0] for s in states if s is not None]

    def _new_state(self, obs_state):
        h = int(self.num_clones[obs_state])
        self.num_clones[obs_state] += 1
        return obs_state, h

    def _states_obs_dist(self, states: set):
        obs_states = np.array(
            self._convert_to_obs_states(states),
            dtype=np.uint32
        )
        obs_states, counts = np.unique(obs_states, return_counts=True)
        obs_probs = np.zeros(self.n_obs_states, dtype=np.float32)
        obs_probs[obs_states] = counts
        obs_probs /= (obs_probs.sum() + EPS)
        return obs_probs, obs_states

    def _get_action_selection_distribution(
            self, action_values, on_policy: bool = True
    ) -> np.ndarray:
        # off policy means greedy, on policy — with current exploration strategy
        if on_policy and self.exploration_policy == ExplorationPolicy.SOFTMAX:
            # normalize values before applying softmax to make the choice
            # of the softmax temperature scale invariant
            action_values = safe_divide(action_values, np.abs(action_values.sum()))
            action_dist = softmax(action_values, beta=self.inverse_temp)
        else:
            # greedy off policy or eps-greedy
            random_tie_breaker = self._rng.random(size=self.n_actions) * EPS
            best_action = np.argmax(action_values + random_tie_breaker)
            # make greedy policy
            # noinspection PyTypeChecker
            action_dist = sparse_to_dense([best_action], like=action_values)

            if on_policy and self.exploration_policy == ExplorationPolicy.EPS_GREEDY:
                # add uniform exploration
                action_dist[best_action] = 1 - self.exploration_eps
                action_dist[:] += self.exploration_eps / self.n_actions

        return action_dist

    @property
    def total_num_clones(self):
        return self.num_clones.sum()

    @property
    def num_clusters(self):
        return len(self.cluster_to_states)

    @property
    def average_cluster_size(self):
        return np.array([len(self.cluster_to_states[c]) for c in self.cluster_to_states]).mean()

    @property
    def num_transitions_second_level(self):
        return sum([len(d_a) for d_a in self.second_level_transitions])

    @property
    def cluster_to_lifetime(self):
        return {c: self.time_step - self.cluster_to_timestamp[c] for c in self.cluster_to_states}

    @property
    def draw_transition_graph(self):
        cmap = colormap.cmap_builder('Pastel1')
        g = pgv.AGraph(strict=False, directed=True)
        w = np.sqrt(self.true_transition_matrix.shape[-1])

        for a, d_a in enumerate(self.third_level_transitions):
            for c in d_a:
                obs_state = np.flatnonzero(self.true_emission_matrix[c])[0]
                g.add_node(
                    c,
                    label=f'{obs_state}: ({c//w}, {c%w})',
                    style='filled',
                    fillcolor=colormap.rgb2hex(
                        *(cmap(obs_state)[:-1]),
                        normalised=True
                    ),
                    pos=f'{c//w},{c%w}',
                    pin=True
                )
                outs = d_a[c]
                for out, p in outs.items():
                    if p > self.link_threshold:
                        g.add_edge(c, out, label=f"{a}:{round(p, 2)}")

        g.layout(prog='dot')
        buf = io.BytesIO()
        g.draw(buf, format='png')
        buf.seek(0)
        im = Image.open(buf)
        return im

    @property
    def render_third_level(self):
        transitions = np.zeros_like(self.true_transition_matrix)
        for a, d_a in enumerate(self.third_level_transitions):
            for c in d_a:
                outs = d_a[c]
                for next_c, p in outs.items():
                    transitions[a][c][next_c] = p

        fig, axs = plt.subplots(nrows=1, ncols=2)
        sns.heatmap(transitions.mean(axis=0), ax=axs[0])
        axs[0].set_title('Reconstructed Transitions')
        sns.heatmap(self.true_transition_matrix.mean(axis=0), ax=axs[1])
        axs[1].set_title('Ground True Transitions')
        buf = io.BytesIO()
        fig.save(buf, format='png')
        buf.seek(0)
        im = Image.open(buf)
        return im