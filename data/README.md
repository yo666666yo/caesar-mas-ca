Only question ids and row numbers are stored here, never question text:

- `bcp_split_seed2027.json`: the 747 / 83 split of the 830 BrowseComp-Plus questions (written by scripts/download_assets.py).
- `browsecomp_eval300_seed2027.json`: rows of the official BrowseComp CSV used for evaluation, drawn after removing the 747
  training questions (written by scripts/prepare_browsecomp.py). The two files belong together.
