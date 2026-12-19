"""Write the lit-survey skill's model file from the BUILD-fitted FS parameters.

  python src/scripts/lit_export_model.py
reads results/lit_survey/fs_params.json, writes .claude/skills/lit-survey/fs_model.json
"""
import json

from research_skills.lit.check import export_model
from research_skills.lit.fetch import REPO_ROOT

SRC = REPO_ROOT / "results" / "lit_survey" / "fs_params.json"
DST = REPO_ROOT / ".claude" / "skills" / "lit-survey" / "fs_model.json"

if __name__ == "__main__":
    model = export_model(json.loads(SRC.read_text(encoding="utf-8")))
    model["source"] = "results/lit_survey/fs_params.json (fitted on the BUILD half)"
    DST.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {DST.relative_to(REPO_ROOT)}: threshold {model['threshold']:.3f}")
