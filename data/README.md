Only question numbers and row numbers are stored here, never question text:

- `openresearcher_split_seed2027.json`: the 2,873 training questions and the 64 that are only used for monitoring, by their `qid` in
  OpenResearcher-Dataset. They are what `rolemas/data.py: openresearcher_questions` keeps of the 6,102 questions; `left_out` counts the
  others by reason. scripts/download_assets.py reads the questions and answers from Hugging Face.
- `browsecomp_eval300_seed2027.json`: 300 rows of the official BrowseComp CSV. All 1,266 questions are used for the main table; these
  300 are evaluated on their own, because the ablations use only them. They were drawn when the training data was BrowseComp-Plus, after
  removing its 747 training questions (the program that drew them is in commit c63a836: scripts/prepare_browsecomp.py). The training
  data has changed since, the 300 questions have not.

None of the training questions occurs in BrowseComp (1,266 questions) or in the GAIA validation set (165), compared by their text without
punctuation; pairs that share eight words in a row were looked at and have nothing but common phrases in common (2026-12-27).
scripts/download_assets.py repeats the first comparison.
