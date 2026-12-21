"""RoleMAS: role-decoupled credit assignment for a Planner -> parallel Workers -> Aggregator team.

  planner_ca.py   Planner credit: plans of the same state are compared, round by round, after the Workers' luck is removed
  worker_ca.py    step-level Worker credit: what a report is worth against stopping without it, dealt out to the steps by GAE
"""

__version__ = "0.2.0"
