# Predictions (written before running; every task gets reported, win or lose)

- **indep8:** the skill tells Claude that SVD says k = 0 and to use row length. Without it,
  Claude may run PCA and miss most of them. *Predicted: the skill wins on recall.*
- **messy8:** the skill's detect.py reports the text column (`name`) as dropped, and
  SKILL.md tells Claude to mention it. It does NOT report the NaN (that row is silently
  dropped) or the constant column (`const`). Without the skill, Claude may crash on the
  text column or silently drop things. *Predicted: the skill wins on reporting the text
  column; no clear advantage on the NaN or the constant column.*
- **shared65 (strength 6.5, right at the edge):** hard for both. The detector itself only
  gets about 34% here (precision@m, 5 seeds). *Predicted: close to a tie, and both may be low.*
