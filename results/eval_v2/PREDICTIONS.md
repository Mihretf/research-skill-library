# Skill v2 predictions (written before running the v2 eval; every task gets reported)

Based on what detect.py v2 returns on each task file (run offline, before the eval).
v1 with-skill results in brackets.

- **shared65** [v1: 0/20, answered none]: SVD is at 0.995 of the edge (k = 0), but group
  quality is 0.082 vs a shuffled-data null of 0.051, and group_top_rows holds 19/20 real
  anomalies. *Predicted: big improvement, ~18-19 hits.*
- **indep8** [v1: 0/20, answered none]: no group (quality = null), k = 0. Only row norm can
  help, and it is weak at strength 8: rows with z >= 3.5 are 5 rows, 4 real.
  *Predicted: small improvement, ~4 hits, recall ~0.2. Still below no-skill v1 (8/20).*
- **shared8** [v1: 19/20]: k = 1 and group finds 20/20. *Predicted: unchanged or 20/20.*
- **messy8** [v1: 20/20]: same detection as shared8, and v2 now reports all three data
  problems (text column `name`, missing value in row 3, constant column `const`), where v1
  reported only the text column. *Predicted: 20/20, and all three problems mentioned.*
- **shared3** [v1: none]: below every detector's reach (group quality = null, k = 0). Norm
  z >= 3.5 catches 1 row, which is noise. *Predicted: none, or 1 false alarm. This is the
  check that v2 doesn't start over-flagging.*
