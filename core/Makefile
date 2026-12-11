PYTEST = pytest
JUNIT_SERIAL = serial.xml
JUNIT_EXCLUSIVE = exclusive.xml
JUNIT_MERGED = merged.xml

.PHONY: install tests tests-full clean ray-clean ray-status frontend start stop restart sweep-pi-swap

# Build/repair the project venv so it EXACTLY matches uv.lock — the
# single source of truth every Mac in the cluster syncs to. `--frozen`
# refuses to silently re-resolve: if pyproject.toml changed without a
# fresh `uv lock`, this errors instead of drifting. Run on every node.
# pyproject.toml + uv.lock live at the repo root (one level up).
install:
	cd .. && uv sync --frozen
	$(MAKE) install-graxpert
	@echo "✅ venv synced to uv.lock. Run the app with: uv run python main.py"

# GraXpert goes in its OWN environment, deliberately — not pyproject.toml, not
# `uv pip install` into the venv. graxpert 3.2.0a2 requires numpy<=2.2.6 while
# this project pins numpy==2.4.6 (see pyproject.toml: every node must share one
# numpy or pickled ndarrays don't cross the cluster or the on-disk cache).
#   * adding it to pyproject → `uv lock` calls it unsatisfiable and refuses.
#   * `uv pip install` into the venv → SILENTLY downgrades numpy to 2.2.6,
#     which is the dangerous one: it "works" until a node re-syncs the lock and
#     the cluster is running two numpys.
# `uv tool install` sidesteps the conflict entirely by giving GraXpert its own
# interpreter and numpy. We only ever invoke it as a subprocess
# (graxpert_cli.py), so its numpy never has to agree with ours. The version is
# spelled as a pre-release floor because GraXpert has only ever shipped
# pre-releases and uv won't resolve one unless the requirement names it.
#
# `--with onnxruntime` is required, not an extra: the bare graxpert wheel omits
# it and GraXpert aborts at startup ("ONNX Runtime ... misconfigured"). AI is
# its only headless interpolation method — the others need interactively placed
# sample points and crash in CLI mode.
#
# Run on EVERY node: post_process_stack_graxpert declares no custom Ray
# resource, so the scheduler will place it on any worker, and one without
# GraXpert fails the task with GraXpertNotFoundError.
.PHONY: install-graxpert
install-graxpert:
	uv tool install 'graxpert>=3.2.0a2' --with onnxruntime
	@cd .. && .venv/bin/python -c "import numpy; assert numpy.__version__ == '2.4.6', \
		f'numpy is {numpy.__version__}, not the cluster pin 2.4.6 — did GraXpert land in the venv?'"
	@cd .. && PATH= .venv/bin/python -c "import sys; sys.path.insert(0, 'core'); \
		import graxpert_cli; print('✅ GraXpert resolves to', graxpert_cli.graxpert_base_command()[0])"
	@echo "   (the AI model downloads on first run)"

# Two-phase strategy that works around Ray + parallel-pytest instability:
#   SERIAL phase — `serial` (timing/benchmark) + `exclusive` (state-isolation)
#     tests as plain `pytest -n 0`. They flake under xdist/parallelism (Ray
#     cluster init/teardown races) but are rock-solid single-process, and few.
#   PARALLEL phase — all correctness tests, sharded across process-per-file
#     `-n 0` runs (scripts/run_parallel_tests.py): the reliable way to
#     parallelize Ray tests (each shard is its own process + Ray cluster).
# Every phase runs even if an earlier one fails; exits non-zero if any did.
tests:
	@rm -f $(JUNIT_SERIAL) $(JUNIT_EXCLUSIVE) $(JUNIT_MERGED) shard*.xml; rc=0; \
	echo "→ serial (timing/benchmark) tests — plain -n 0"; \
	PYTHONPATH=. uv run pytest -n 0 -m "not exhaustive and serial and not slow" --junitxml=$(JUNIT_SERIAL) || rc=1; \
	echo "→ exclusive tests — plain -n 0"; \
	PYTHONPATH=. uv run pytest -n 0 -m "not exhaustive and exclusive and not slow" --junitxml=$(JUNIT_EXCLUSIVE) || rc=1; \
	echo "→ parallel correctness tests — process-per-file shards"; \
	uv run python scripts/run_parallel_tests.py || rc=1; \
	python merge_junitxml.py $(JUNIT_SERIAL) $(JUNIT_EXCLUSIVE) shard*.xml > $(JUNIT_MERGED) 2>/dev/null || true; \
	[ $$rc -eq 0 ] && echo "✅ all phases green — report: $(JUNIT_MERGED)" || echo "❌ a phase failed — report: $(JUNIT_MERGED)"; \
	exit $$rc

# The unit tier: what a cloud runner with no fixtures and no Siril can run
# (.github/workflows/tests.yml, every pull request). Tests marked `testdata`
# or `siril` are deselected; one that reaches either without the mark fails
# there with the tool's own message, which is the cue to mark it. Exit 5 is
# pytest's "nothing collected", fine for a phase the marks empty out.
tests-unit:
	@rc=0; m="not exhaustive and not slow and not testdata and not siril"; \
	echo "→ serial tests"; PYTHONPATH=. uv run pytest -n 0 -m "$$m and serial" || [ $$? -eq 5 ] || rc=1; \
	echo "→ exclusive tests"; PYTHONPATH=. uv run pytest -n 0 -m "$$m and exclusive" || [ $$? -eq 5 ] || rc=1; \
	echo "→ parallel correctness tests"; ASTROFLOW_TEST_MARKS="not testdata and not siril" uv run python scripts/run_parallel_tests.py || rc=1; \
	exit $$rc

# The top-of-the-pyramid full-pipeline tests, parallelized per-TEST across
# private Ray clusters (same isolation model as `tests`). "Exhaustive" means
# slow, not serial-only. ~15-20 min wall (the slowest single test), not the
# serial sum (~2h).
tests-exhaustive:
	@rm -f exhshard*.xml; \
	uv run python scripts/run_parallel_tests.py exhaustive

# EVERYTHING at once: serial + exclusive alone first (~30s — wall-time and
# state-isolation assertions can't share the box), then light file-shards AND
# exhaustive per-test shards in ONE 8-wide pool (exhaustive first, light
# backfills). One command, one verdict, ~15-20 min.
tests-all:
	@rm -f $(JUNIT_SERIAL) $(JUNIT_EXCLUSIVE) $(JUNIT_MERGED) shard*.xml exhshard*.xml; rc=0; \
	echo "→ serial (timing/benchmark) tests — plain -n 0"; \
	PYTHONPATH=. uv run pytest -n 0 -m "not exhaustive and serial and not slow" --junitxml=$(JUNIT_SERIAL) || rc=1; \
	echo "→ exclusive tests — plain -n 0"; \
	PYTHONPATH=. uv run pytest -n 0 -m "not exhaustive and exclusive and not slow" --junitxml=$(JUNIT_EXCLUSIVE) || rc=1; \
	echo "→ light + exhaustive — one 8-wide shard pool"; \
	uv run python scripts/run_parallel_tests.py all 8 || rc=1; \
	python merge_junitxml.py $(JUNIT_SERIAL) $(JUNIT_EXCLUSIVE) shard*.xml exhshard*.xml > $(JUNIT_MERGED) 2>/dev/null || true; \
	[ $$rc -eq 0 ] && echo "✅ all phases green — report: $(JUNIT_MERGED)" || echo "❌ a phase failed — report: $(JUNIT_MERGED)"; \
	exit $$rc

# Same, but also include tests marked `slow` (threaded to the runner via INCLUDE_SLOW).
tests-full:
	@rm -f $(JUNIT_SERIAL) $(JUNIT_EXCLUSIVE) $(JUNIT_MERGED) shard*.xml; rc=0; \
	PYTHONPATH=. uv run pytest -n 0 -m "not exhaustive and serial" --junitxml=$(JUNIT_SERIAL) || rc=1; \
	PYTHONPATH=. uv run pytest -n 0 -m "not exhaustive and exclusive" --junitxml=$(JUNIT_EXCLUSIVE) || rc=1; \
	INCLUDE_SLOW=1 uv run python scripts/run_parallel_tests.py || rc=1; \
	python merge_junitxml.py $(JUNIT_SERIAL) $(JUNIT_EXCLUSIVE) shard*.xml > $(JUNIT_MERGED) 2>/dev/null || true; \
	exit $$rc

clean:
	rm -f $(JUNIT_SERIAL) $(JUNIT_EXCLUSIVE) $(JUNIT_MERGED) shard*.xml

# Aggressive Ray reset — as close to a reboot as you can get without one.
# Use when tests hang or `ray.init()` blows up with
# `ActorDiedError: ContextActor` / `LocalRayletDiedError`. Idempotent.
ray-clean:
	@echo "→ ray stop --force"
	-ray stop --force >/dev/null 2>&1
	@echo "→ pkill ray subprocesses (raylet, gcs_server, plasma_store, default_worker, ray:: workers)"
	-pkill -9 -f "raylet" >/dev/null 2>&1 || true
	-pkill -9 -f "gcs_server" >/dev/null 2>&1 || true
	-pkill -9 -f "plasma_store" >/dev/null 2>&1 || true
	-pkill -9 -f "default_worker" >/dev/null 2>&1 || true
	-pkill -9 -f "ray::" >/dev/null 2>&1 || true
	-pkill -9 -f "ray/_private/runtime_env" >/dev/null 2>&1 || true
	-pkill -9 -f "log_monitor" >/dev/null 2>&1 || true
	-pkill -9 -f "dashboard" >/dev/null 2>&1 || true
	-pkill -9 -f "monitor.py" >/dev/null 2>&1 || true
	@echo "→ pkill stray pytest"
	-pkill -9 -f "pytest" >/dev/null 2>&1 || true
	@sleep 1
	@echo "→ rm the app's Ray session root (base_path.ray_temp_root) and /tmp/ray* (tests, old installs)"
	-rm -rf /var/tmp/astroflow/ray 2>/dev/null
	-rm -rf /tmp/ray 2>/dev/null
	-rm -rf /tmp/ray-* 2>/dev/null
	-rm -rf /tmp/ray-gw* 2>/dev/null
	-rm -rf /tmp/ray_* 2>/dev/null
	@echo "→ rm /var/folders/.../T/ray* (macOS per-user temp ray state)"
	-find /var/folders -maxdepth 5 -name "ray*" -type d -exec rm -rf {} + 2>/dev/null || true
	-find /var/folders -maxdepth 5 -name "ray-*" -type d -exec rm -rf {} + 2>/dev/null || true
	@echo "→ rm /tmp/claude-*/tmp* (test temp dirs leaked by previous runs)"
	-find /tmp -maxdepth 3 -name "tmp*" -type d -mmin +5 -exec rm -rf {} + 2>/dev/null || true
	@echo "→ check no stragglers"
	@count=$$(pgrep -f "raylet|gcs_server|plasma_store|default_worker|ray::" 2>/dev/null | wc -l | tr -d ' '); \
	if [ "$$count" -gt 0 ]; then \
	  echo "⚠  $$count ray processes still alive after cleanup (may take a moment to exit)"; \
	  pgrep -fl "raylet|gcs_server|plasma_store|default_worker|ray::" 2>/dev/null | head -5; \
	else \
	  echo "✅ ray clean: no ray procs, no /tmp/ray dirs"; \
	fi
	@count=$$(ls /tmp/ray* 2>/dev/null | wc -l | tr -d ' '); \
	if [ "$$count" -gt 0 ]; then \
	  echo "⚠  /tmp/ray* paths remain:"; \
	  ls /tmp/ray* 2>/dev/null | head -5; \
	fi
	@netstat_count=$$(netstat -anp tcp 2>/dev/null | grep -cE "TIME_WAIT|CLOSE_WAIT" || echo 0); \
	if [ "$$netstat_count" -gt 1000 ]; then \
	  echo "⚠  $$netstat_count sockets in TIME_WAIT/CLOSE_WAIT — high churn; may take ~60s to drain"; \
	fi

# Quick status: what's alive and what's on disk?
ray-status:
	@echo "=== ray processes ==="
	@pgrep -fl "raylet|gcs_server|plasma_store|default_worker|ray::|dashboard|log_monitor" 2>/dev/null | head -10 || echo "  (none)"
	@echo "=== ray temp dirs ==="
	@ls -d /tmp/ray* 2>/dev/null | head -5 || echo "  (none)"
	@echo "=== socket churn ==="
	@printf "  TIME_WAIT/CLOSE_WAIT: %s\n" $$(netstat -anp tcp 2>/dev/null | grep -cE "TIME_WAIT|CLOSE_WAIT")
	@echo "=== swap usage ==="
	@sysctl vm.swapusage 2>/dev/null | sed 's/^/  /'

# --- App lifecycle ---------------------------------------------------------
# Start the live app (Ray head + gunicorn web server) in the FOREGROUND.
# Run from core/. Ctrl-C stops it (main.py's atexit cleans up gunicorn + ray).
# The UI on :8000 is the COMPILED frontend (web_server/frontend/build), which
# nothing else rebuilds: on 2026-10-17 it was still the build of 10-06, so :8000
# showed an old UI while the :3000 dev server showed the current one. Rebuilt
# only when its source is newer than the build, so an unchanged frontend costs
# a second; `npm ci` first when the lock file changed.
frontend:
	@cd web_server/frontend && \
	if [ ! -f build/index.html ] || [ -n "$$(find src public package.json package-lock.json -newer build/index.html -print -quit)" ]; then \
		if [ ! -d node_modules ] || [ package-lock.json -nt node_modules ]; then npm ci --no-audit --no-fund --loglevel=error; fi; \
		echo "→ building the frontend (its source changed)"; npm run build --silent; \
	else echo "→ frontend up to date"; fi

start: frontend sweep-pi-swap sweep-vips-scratch sweep-staging sweep-siril-scratch
	# Unbuffered: main.py's own lines ("Got first ctrl-c", the shutdown steps)
	# reach the boot log as they happen, not when a buffer fills.
	# Ray folds forwarded worker lines that differ only in words with digits
	# into "[repeated Nx across cluster]": a `### node_exec` line differs from
	# its siblings only in its hashes, so all but the first vanished from the
	# boot log (8 trace lines for 27 traced items, 2026-12-10). Our `### `
	# records are the log's ledger; they pass through untouched.
	PYTHONUNBUFFERED=1 RAY_DEDUP_LOGS_ALLOW_REGEX='### ' uv run python main.py

# Reap the scratch files a killed producer left (`.<stem>.partial.<pid>.*`,
# `*.tmp.<pid>.*`). Runs at START, with the cluster DOWN, which is what makes it
# safe: a file is only touched when its writer is dead AND it is stale, and a
# shared filesystem means a PID from another node can look dead here. Scratch
# is never the product — see file_io/staging.py.
# Siril works in `.siril-*` beside its output (stacks/stacking/siril.py):
# calibrated + registered frames, up to ~170 GB for one stack. A finished
# integration deletes its own; a killed one leaves it. Nothing runs at start.
.PHONY: sweep-siril-scratch
sweep-siril-scratch:
	@d="$$(PYTHONPATH=. uv run python -c 'from context import local_context as c; print(c.output_dir)' 2>/dev/null)/integrate_with_siril"; \
	for x in $$(find "$$d" "$${TMPDIR:-/tmp}" -maxdepth 1 -name '.siril-*' 2>/dev/null); do \
		echo "→ swept orphaned Siril scratch $$x ($$(du -sh $$x | cut -f1))"; rm -rf "$$x"; \
	done

.PHONY: sweep-staging
sweep-staging:
	@PYTHONPATH=. uv run python -m scripts.sweep_staging --apply 2>/dev/null \
		| grep -vE "^\s*$$" || true

# Reclaim orphaned PixInsight swap files (~PI~*.swp) stranded by hard-killed PI
# sessions — the inactivity watchdog, `make stop`, or crashes. PI only deletes
# its swap on a GRACEFUL quit, and nothing else reclaims these: not an app
# restart, not a PI relaunch, not even a reboot (they live in the Caches dir,
# which macOS never clears). Left alone, these multi-GB gigapixel-mosaic swaps
# accumulated to 79 GB and wedged the boot volume. Safe ONLY when no PI is
# running — then every ~PI~*.swp is abandoned; if one is alive we skip the sweep
# so an in-use swap is never deleted, and the next clean start reclaims it.
# libvips renders a striped gigapixel source into `$TMPDIR/vips-*.v` when an
# op needs random access to it; a task that dies mid-op leaves the file (boot
# 91: 87 GB in idle workers). Nothing is running at `make start`, so any such
# file is an orphan. Same shape as the PI swap sweep below.
sweep-vips-scratch:
	@d="$$(getconf DARWIN_USER_TEMP_DIR)"; \
	n=$$(find "$$d" -maxdepth 1 -name 'vips-*.v' 2>/dev/null | wc -l | tr -d ' '); \
	if [ "$$n" -gt 0 ]; then \
		sz=$$(find "$$d" -maxdepth 1 -name 'vips-*.v' -exec du -ch {} + 2>/dev/null | tail -1 | cut -f1); \
		find "$$d" -maxdepth 1 -name 'vips-*.v' -delete 2>/dev/null; \
		echo "→ swept $$n orphaned libvips scratch file(s) ($$sz) from $$d"; \
	fi

sweep-pi-swap:
	@if pgrep -f 'PixInsight.app' >/dev/null 2>&1; then \
		echo "→ PixInsight running — skipping PI swap sweep"; \
	else \
		for d in "$$(getconf DARWIN_USER_CACHE_DIR)" "$$(getconf DARWIN_USER_TEMP_DIR)"; do \
			[ -d "$$d" ] || continue; \
			n=$$(find "$$d" -maxdepth 1 -name '~PI~*.swp' 2>/dev/null | wc -l | tr -d ' '); \
			[ "$$n" -eq 0 ] && continue; \
			sz=$$(find "$$d" -maxdepth 1 -name '~PI~*.swp' -exec du -ch {} + 2>/dev/null | tail -1 | cut -f1); \
			find "$$d" -maxdepth 1 -name '~PI~*.swp' -delete 2>/dev/null; \
			echo "→ swept $$n orphaned PI swap file(s) ($$sz) from $$d"; \
		done; \
	fi

# Stop the live app: kill the DRIVER (main.py) first, then ray + gunicorn +
# PixInsight. `make stop` used to leave `main.py` running (it only stopped
# ray/gunicorn/PixInsight), so `make stop` + a fresh launch STACKED a second
# driver — multiple mains then fought over the same diskcache/output dir and the
# derivation crawled to a halt. Killing main.py here is the fix.
# NOTE the `[g]unicorn` / `[P]ixInsight` / ` [m]ain.py` bracket trick: `pkill -f`
# matches full command lines, and this recipe's own shell has the pattern in its
# command line — a bare pattern would SIGTERM the recipe shell and abort `stop`.
# The bracketed form is the same regex whose literal text no longer matches
# itself. ` [m]ain.py` (LEADING SPACE) hits the app driver `python main.py` and
# its `uv run` parent, but NOT ray's own `.../agent/main.py` (slash-prefixed).
# `-9` guarantees the driver dies (it survived plain SIGTERM in the wild); the
# explicit ray/gunicorn/PixInsight kills then reap the orphans a hard-killed
# main.py leaves behind (no atexit runs). `-` prefixes ignore "no match".
stop:
	-pkill -9 -f " [m]ain.py"
	-ray stop
	-pkill -f "[g]unicorn"
	-pkill -f "[m]cp_server --port"
	-pkill -f "[P]ixInsight"
	@echo "✅ app stopped (main.py + ray + gunicorn + PixInsight)"

# Bounce the app: stop, let ray/sockets settle, start again (foreground).
restart: stop
	@sleep 2
	@$(MAKE) start
