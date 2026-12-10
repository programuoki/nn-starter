#!/usr/bin/env bash
# Points for the practical tasks and the project. For each task puNN it runs
# `python -m pytest puNN` and writes a table, e.g. "PU 1 (A neuron by hand):
# 10/10 ✓", "PU 2 (Tensors): 0/10 (not done yet)". A task gets 10 points
# when all its tests pass; one whose folder isn't in the repository yet is
# "not available yet". For each project checkpoint pN it runs
# project/tests/test_p1.py … test_pN.py: passed when they all pass.
#
# A run for a hand-in tag (pu01 … pu09, p1 … p3) also says whether that task
# or checkpoint is handed in. The "Result" step then turns the run red when
# it isn't (tag=failed in $GITHUB_OUTPUT).
#
# RUFF (the CI step's outcome) and LOGS (the folder with its log) are
# optional: with them the summary starts with the checks.
#
# On GitHub the Summary is also printed into the log between
# "::group::programuoki summary" and "::endgroup::": the teacher's page on
# programuoki.lt reads it from there (GitHub's API doesn't return a run's
# Summary). This step never turns red.
set -u

tasks=(
  "pu01|PU 1 (A neuron by hand)"
  "pu02|PU 2 (Tensors and a neuron)"
  "pu03|PU 3 (Gradient descent)"
  "pu04|PU 4 (Training loop and MLP)"
  "pu05|PU 5 (Regularization)"
  "pu06|PU 6 (CNN)"
  "pu07|PU 7 (Datasets and augmentation)"
  "pu08|PU 8 (Transfer learning)"
  "pu09|PU 9 (Sequences and attention)"
)
checkpoints=(
  "p1|P1 (Data and a baseline MLP)"
  "p2|P2 (CNN or transfer learning, evaluated)"
  "p3|P3 (Final model deployed)"
)
per_task=10
python="${PYTHON:-python}"

summary="${GITHUB_STEP_SUMMARY:-/dev/null}"
output_file="${GITHUB_OUTPUT:-/dev/null}"
logs="${LOGS:-}"

# The hand-in tag of this run, if it is one: pu01 … pu09 or p1 … p3 (or a
# tag that looks like one but names nothing, e.g. pu10).
tag=""
if [ "${GITHUB_REF_TYPE:-}" = "tag" ] && [[ "${GITHUB_REF_NAME:-}" =~ ^(pu[0-9][0-9]|p[0-9]+)$ ]]; then
  tag="$GITHUB_REF_NAME"
fi
tag_name=""
tag_status=""
tag_ok=0

# run_tests PATH...: pytest on the paths; sets out (its output) and code.
run_tests() {
  out="$(timeout 900 "$python" -m pytest -p no:cacheprovider "$@" 2>&1)"
  code=$?
}

# count WORD: the number before WORD in pytest's summary line ("3 failed, 7 passed
# in 0.05s"), the last line that has one. pyproject.toml's addopts already give
# -q; a second -q (-qq) would drop that line, so run_tests passes none.
count() {
  local n
  n=$(grep -E "[0-9]+ (passed|failed|error|errors|skipped)( |,|$)" <<<"$out" | tail -n 1 |
    grep -oE "[0-9]+ $1" | grep -oE '^[0-9]+')
  echo "${n:-0}"
}

# ── practical tasks ────────────────────────────────────────────────────

rows=""
total=0
max=0
for t in "${tasks[@]}"; do
  label="${t%%|*}"
  name="${t#*|}"
  max=$((max + per_task))
  ok=0
  points=0

  if [ ! -d "$label" ]; then
    status="0/$per_task (not available yet)"
  else
    run_tests "$label"
    passed=$(count passed)
    failed=$(count failed)
    of=$((passed + failed))
    if [ $code -eq 0 ]; then
      points=$per_task
      ok=1
      status="$per_task/$per_task ✓"
    elif [ $code -ne 1 ]; then
      status="0/$per_task (the tests don't run: an error before them)"
      echo "$name: the tests don't run. pytest said:"
      grep -E 'Error|error' <<<"$out" | head -n 8 | sed 's/^/    /'
    elif [ "$passed" -eq 0 ]; then
      status="0/$per_task (not done yet)"
    else
      status="0/$per_task (not finished: $passed of $of tests pass)"
    fi
  fi

  if [ "$label" = "$tag" ]; then
    tag_name="$name"
    tag_status="$status"
    tag_ok=$ok
  fi
  total=$((total + points))
  echo "$name: $status"
  rows+="| $name | $status |"$'\n'
done

echo
echo "Total: $total/$max"
echo "0 for tasks you haven't done yet is normal."

# ── project checkpoints ────────────────────────────────────────────────

prows=""
n=0
for c in "${checkpoints[@]}"; do
  label="${c%%|*}"
  name="${c#*|}"
  n=$((n + 1))
  ok=0
  # A checkpoint is available once the project has its tests.
  if [ ! -f "project/tests/test_p$n.py" ]; then
    status="not available yet"
  else
    files=()
    for i in $(seq 1 $n); do
      [ -f "project/tests/test_p$i.py" ] && files+=("project/tests/test_p$i.py")
    done
    run_tests "${files[@]}"
    if [ $code -eq 0 ]; then
      ok=1
      status="passed ✓"
      [ $n -gt 1 ] && status="passed ✓ (P1 … P$n)"
    elif [ $code -ne 1 ]; then
      status="the tests don't run: an error before them"
    else
      status="not passed yet"
    fi
  fi
  if [ "$label" = "$tag" ]; then
    tag_name="$name"
    tag_status="$status"
    tag_ok=$ok
  fi
  echo "$name: $status"
  prows+="| $name | $status |"$'\n'
done

# ── the summary ────────────────────────────────────────────────────────

# check_row NAME OUTCOME: a row of the checks table.
check_row() {
  case "$2" in
  success) echo "| $1 | ok |" ;;
  failure) echo "| $1 | **FAIL** |" ;;
  *) echo "| $1 | not run |" ;;
  esac
}

# log_block TITLE FILE: the first lines of a failed check's log.
log_block() {
  [ -n "$logs" ] && [ -s "$logs/$2" ] || return 0
  echo "### $1"
  echo
  echo '```'
  head -n 15 "$logs/$2"
  echo '```'
  echo
}

tmp="$(mktemp)"
{
  if [ -n "$tag" ]; then
    if [ $tag_ok = 1 ]; then
      echo "## $tag handed in: $tag_name, all tests pass ✓"
    elif [ -z "$tag_name" ]; then
      echo "## $tag: there is no such task or checkpoint"
      echo
      echo "Hand-in tags are pu01 ... pu09 and p1 ... p3. Delete this one:"
      echo "\`git tag -d $tag\` and \`git push origin :refs/tags/$tag\`."
    else
      echo "## $tag NOT handed in: $tag_name, $tag_status"
      echo
      echo "It is handed in when all of its tests pass. Why a test failed is in the"
      echo "\"Tests\" step (or run \`python -m pytest\` yourself). Fix it, commit, push, then move the tag:"
      echo "\`git tag -f $tag\` and \`git push -f origin $tag\`."
    fi
    echo
  fi
  if [ -n "${RUFF:-}" ]; then
    echo "## Checks"
    echo
    echo "| Check | Result |"
    echo "|---|---|"
    check_row "ruff check" "${RUFF:-}"
    echo
    [ "${RUFF:-}" = failure ] && log_block "What ruff reported (fix it, or run ruff check --fix .)" ruff.log
  fi
  echo "## Practical tasks"
  echo
  echo "| Task | Points |"
  echo "|---|---|"
  printf '%s' "$rows"
  echo "| **Total** | **$total/$max** |"
  echo
  echo "0 for tasks you haven't done yet is normal: the points appear once all of its tests pass."
  echo
  echo "## Project"
  echo
  echo "| Checkpoint | Result |"
  echo "|---|---|"
  printf '%s' "$prows"
} >"$tmp"

cat "$tmp" >>"$summary"
if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  # Test names and logs come from the repository, so workflow commands are
  # switched off while the summary is printed.
  token="summary-$RANDOM$RANDOM$RANDOM"
  echo "::group::programuoki summary"
  echo "::stop-commands::$token"
  cat "$tmp"
  echo "::$token::"
  echo "::endgroup::"
fi
rm -f "$tmp"

if [ -n "$tag" ] && [ $tag_ok != 1 ]; then
  echo "tag=failed" >>"$output_file"
elif [ -n "$tag" ]; then
  echo "tag=passed" >>"$output_file"
fi
exit 0
