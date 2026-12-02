# Standalone LangGraph Harness

This experiment harness is isolated from `src/tool_stability/` and does not change the Laya pipeline. It runs each task as a LangGraph closed-loop episode against the existing localhost Laya service. The graph state contains observed facts, action history, and steps; a node requests a decision and applies it to the deterministic sandbox, while a conditional edge loops until success, no legal tool, or the step limit. This follows LangGraph's state/node/edge model.

## Setup and run

From the repository root, install the harness in a separate environment (Python 3.12 or 3.13 recommended; this keeps Laya's PyTorch environment independent):

```sh
bash standalone/harness/setup.sh
standalone/harness/.venv/bin/python standalone/harness/cli.py plan
standalone/harness/.venv/bin/python standalone/harness/cli.py preflight
standalone/harness/.venv/bin/python standalone/harness/cli.py run
```

Start the Laya service separately using `standalone/laya/README.md`. `preflight` verifies that the service is healthy and has loaded `english`. Edit `suites/laya_pilot.json` to change the dataset, policies, variants, service URL, or step limit. Each configuration/task/variant receives a separate episode record. Candidate-order variants use the same deterministic seed across policies.

## State, artifacts, and resume

Every run creates a fresh directory under `runs/` (ignored by Git), with a resolved suite snapshot, `harness.sqlite`, LangGraph state in `checkpoints.sqlite`, a database-derived `episodes.jsonl`, episode events under `episodes/`, and `report.json`. The harness database is authoritative for episode status; completed episodes are never repeated. Failed infrastructure and timed-out episodes can be retried with:

```sh
standalone/harness/.venv/bin/python standalone/harness/cli.py resume standalone/harness/runs/<run-id>
standalone/harness/.venv/bin/python standalone/harness/cli.py report standalone/harness/runs/<run-id>
```

An interrupted episode resumes from the latest LangGraph checkpoint under the same thread ID. Each retry writes an `attempt_started` marker to the episode event stream. The local service is shared, so the harness runs sequentially to avoid competing for the single model. Model usage/tokens are retained in raw Laya responses; electricity and full-device memory are not measured. `overall_pass_rate` uses all planned episodes as denominator; conditional success is reported separately.

This MVP covers the synthetic Laya adapter only. BFCL, distributed workers, automatic hard process timeouts, and statistical confidence intervals remain follow-up work. Do not interpret the synthetic sandbox result as benchmark accuracy.


## Development validation (2026-11-09)

The current suite pins `expected_device: mps` and a local checkpoint manifest. On another device, explicitly edit the expected device; no automatic device fallback is used. Runs save checkpoint file hashes, a resolved suite digest, Python/package versions, and exact executable files under `source_snapshot/`. Resume rejects changes to these inputs. The checked-in `requirements.resolved.txt` records this platform's full installation; install it to reproduce the same dependency versions.

```sh
standalone/harness/.venv/bin/python -m unittest discover -s standalone/harness/tests -v
standalone/harness/.venv/bin/python standalone/harness/cli.py run --suite standalone/harness/suites/laya_smoke.json
standalone/harness/.venv/bin/python standalone/harness/diagnostics.py --output standalone/harness/runs/my-fixed-state-run
standalone/harness/.venv/bin/python standalone/harness/cli.py run --suite standalone/harness/suites/laya_narrative_development.json
```

Run model experiments sequentially against the resident service. The run lock protects one run directory; it does not coordinate separate directories or unrelated clients. `diagnostics.py` labels shortest-path next actions offline and does not include targets in model inputs. It measures fixed-state decisions, not end-to-end success. `state_template` supports `current`, `completed`, and `narrative`; only development fixtures have been evaluated.

The nine harness tests cover readiness failures, malformed responses, real HTTP timeout, source/suite integrity, safe IDs, initial completion/no legal tool, result denominators, locking, transient failure recovery and SIGKILL/disk-checkpoint recovery. Completed-trajectory usage and all-attempt usage are reported separately; unanswered requests have unknown usage. A completed CLI batch may still contain failed episodes, so inspect the report's statuses.

The reviewer package includes the [synthetic inertia results](../../docs/results/synthetic-inertia.md) and the [pinned LAYA setup and smoke suite](../../docs/model-backends.md#laya-本機權重與-http-服務). Git ignores raw run directories.
