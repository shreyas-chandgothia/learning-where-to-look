"""Learning Where to Look: Pandora's Box with travel costs on lines and spiders.

Companion code for the CS 388D (UT Austin, Fall 2026) project by Shreyas Chandgothia and
Arjun Panwar. Section and theorem numbers refer to the project handbook / paper.
"""
from .instance import Site, Spider, line, spider, point, two_point, make_dist
from .dp import CostModel, Solution, solve, evaluate, replay, start
from .bruteforce import brute_force_value
from .fixed_route import routes, RoutePolicy, ThresholdRoutePolicy, best_fixed_route, one_sided_values
from .baselines import (WeitzmanDistancePolicy, nearest_first_policy, no_walkback_policy,
                        best_one_sided_policy, all_baselines, reservation_value)
from .rounding import round_instance, round_down, rounded_policy
from .learning import sample_missions, empirical_instance, plug_in, fixed_route_learner, erm_fixed_route
from .examples import running_example, spider_example, one_sided_tight, fr_gap_example

__all__ = [n for n in dir() if not n.startswith("_")]
