"""CAESAR: Credit Assignment for Each Search Agent's Role.

Role-decoupled credit assignment for a Planner -> parallel Workers -> Aggregator search team:
  planner_ca.py   luck-corrected, group-relative Planner credit with sibling report swaps
  worker_ca.py    step-level Worker credit from reading changes (GAE) and leave-one-out report contributions
"""

__version__ = "0.1.0"
