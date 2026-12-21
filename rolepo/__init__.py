"""RolePO: role-decoupled policy optimization for a Planner -> parallel Workers -> Aggregator team.

  planner_ca.py   Planner credit: plans of the same state are compared, round by round, after the Workers' luck is removed
  worker_ca.py    step-level Worker credit from reading changes (GAE) and leave-one-out report contributions
"""

__version__ = "0.2.0"
