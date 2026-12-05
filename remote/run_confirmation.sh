#!/usr/bin/env bash
# NOTE: Legacy pre-pinning script; superseded by run_job6_donor1_pinned.sh / run_job2_donors23_frozen.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ "$#" != 1 || "$1" != --confirm-donor1-gate-passed ]]; then
  echo 'Refusing confirmation: pass --confirm-donor1-gate-passed after reviewing Donor 1.' >&2
  exit 2
fi
source remote/run_donor1.sh
if [[ ! -s "$RESULTS_ROOT/donor1/audit/audit_summary.json" ]]; then
  echo 'Refusing confirmation: Donor 1 audit summary is missing.' >&2
  exit 2
fi
python - "$RESULTS_ROOT/donor1/audit/audit_summary.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
assert rows and all(row['test_donor'] == 'Donor 1' for row in rows), 'Invalid Donor 1 audit summary'
assert any(r['subset'] == 'unseen_drugs' and r['gene_scope'] == 'full_genome' for r in rows), 'Incomplete Donor 1 audit'
PY
python remote/preflight.py --bundle-dir "$BUNDLE_DIR"
run_fold 'Donor 2' donor2
run_fold 'Donor 3' donor3
