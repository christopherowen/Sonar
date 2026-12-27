# Sonar

Measurements and verdicts for OpenAI-compatible LLM servers: steady-state load, the
engine's own step cost, what the model computes, long-prompt prefill and the stalls it
causes, and a verdict that says whether a change is real once boot-to-boot noise is
counted.

Sonar is standard-library Python (3.11 or later). It runs from a checkout or a `pip
install`, against any server that speaks the OpenAI chat and completions API; with vLLM it
also reads the server's Prometheus counters, which split speed into engine steps per second
and tokens per step. It knows nothing about the deployment it measures: a caller that does
records the deployment's identity beside the measurements.

```sh
python3 -m sonar run http://127.0.0.1:8000 --mode closed --concurrency 16 --output c16.json
python3 -m sonar suite http://127.0.0.1:8000 --suite standard --out runs/candidate --label candidate
python3 -m sonar table runs/candidate runs/base runs/candidate-again --floors floors.json
```

## Why

A benchmark that starts N requests at once and times them from the first token to the last
measures a ramp (all prefills together) and a tail (fast streams finish first, so the batch
drains toward one): a "16-stream" number is partly an 8-, 4- and 1-stream number. A few
prompts tie speculative decoding's acceptance to a few texts, so a change in the text (a
precision change) reads as a change in speed. And one run of each build is one draw of the
boot: on a multi-node server the same build moves by a few tenths of a percent between
boots, more than many changes being judged.

Sonar measures in a steady state, separates the engine's speed from the text's, pairs
requests across builds so the text cancels, and judges a change against a recorded A/A
floor. The methods follow MLPerf Inference's server scenario, GuideLLM and AIPerf.
[docs/methodology.md](docs/methodology.md) has the details.

## Commands

| Command | What it measures |
| --- | --- |
| `run` | Steady-state load: `closed` (N in flight), `poisson` (open-loop arrivals, with SLO goodput) or `burst`; optionally at depth (`--context`) or with long prompts among the arrivals (`--long-share`). Throughput over sub-windows with intervals, server step rate and tokens per step, latency percentiles, and a per-request table for pairing. |
| `engine` | The engine cost grid: the server times identical fixed-shape dummy steps (needs a server that exposes `engine_grid` to its dev-mode collective RPC). No text, acceptance or scheduling in it. |
| `model` | What a build computes, with no timing: greedy generation with token ids and speculative acceptance by draft position, then teacher-forced log-probabilities (KL, top-1 agreement, perplexity) on its own or another run's text. |
| `prefill` | Cold prefill rate on real-text prompts of fixed sizes, calibrated with the server's tokenizer; optionally the same prompt again at once (`--replay`). |
| `stall` | What decoding streams wait while one long cold prompt prefills, with optional short probes' time to first token, and the same probes without the long prompt (`--control`). |
| `returning` | First token of long conversations that come back after many others. |
| `rewrite` | Decode speed on a new file, and on small changes to a file in the prompt. |
| `repeatability` | Temperature-0 answers alone, in a busy batch and after a cached prompt, compared as text; it says when it cannot judge. |
| `api` | Which parts of the chat API work: streaming, tools, JSON, images, reasoning, token counts. |
| `score` | How well the served model predicts a fixed text (nats a token). Engines that compute one model exactly agree. |
| `recall` | Facts planted anywhere in prompts of up to a million tokens; each answer needs two of them. |
| `climb` | One conversation that grows to the engine's limit: reading speed and facts found at each length, and how soon it answers when the conversation comes back. |
| `sessions` | Many long conversations at once, each with several turns. |
| `agents` | Small office jobs with tools, judged by what the records look like at the end. |
| `computer` | Finding buttons on drawn screens, and working through forms from screenshots. |
| `check` | A check written for one model, from a file of its own, so Sonar knows nothing about any model. |
| `startup` | How long an engine takes, from the command that starts it to the first token of its first answer. |
| `trace` | What every machine's GPU runs during one forward pass, on one clock. |
| `suite` | A fixed, named set of the above (data, with a SHA-256), into one directory; `--metadata` records the caller's identity for the run, `--node` each machine's model, kernel and driver, `--power-node` those and the energy and heat of every step, `--startup` how long this start took, `--seats` how many requests the engine is configured to run at once. Tests past the engine's limits are not started. |
| `compare` | Two results, or two suite runs step by step: Welch intervals, exact paired intervals, tolerances for metrics without one. |
| `table` | The verdict: candidate, reference, candidate again. Headline rows judged against the candidate's own repeat and a recorded A/A floor. |
| `spread` | Boot-to-boot spread of engine grids, one grid a boot. |
| `determinism` | Temperature-0 determinism: the same prompts alone, eight at once, staggered, beside a long prefill, cached, fifteen at once, and again; token and log-probability equality, with digests. |
| `streams`, `single`, `acceptance` | Quick looks: N distinct prompts at once, one stream over many texts, speculative acceptance per prompt. |
| `ttft`, `mixed` | Short-prompt time to first token; latency under mixed traffic (decoding streams, long prompts and short requests on a fixed schedule). |
| `matrix` | Decode points (case x concurrency) sampled until each is precise, with quality, structured-output compliance, sampled acceptance, prefill, prefix-cache and admission checks. |
| `watch` | A window of a server's traffic described from its counters alone (no requests sent). |
| `site` | Builds the engine page: engines that serve one model, side by side, from recorded results (no requests sent). |

Every command takes the server's base URL first and prints a one-line JSON summary last.
`python3 -m sonar COMMAND --help` lists the options.

## Suites

A suite is data: steps, each a command with its arguments. A run writes every step's result
and `suite.json` (the suite, its SHA-256 and the caller's metadata). `compare` and `table`
refuse runs of different suites: a changed suite is a new suite. Built in (`sonar suites`
lists them with their digests):

- `smoke`, about 5 minutes: one and four streams, cold prefill at 8K.
- `standard`, about 40 minutes: model behaviour, closed loops at 1, 4 and 16 streams, prefill
  from 8K to 128K, stalls during a 32K prefill.
- `engine`, about 25 minutes, for kernel and engine changes: model behaviour, the engine grid,
  sixteen streams, prefill at 32K and 128K.

A deployment usually keeps its own suites, sized to its limits (streams, context, arrival
rates) and with its chat template's switches in `extra_body`; pass the file to `--suite`.

## Judging a change

Boot the candidate, run the suite; boot the reference, run it (or reuse a recorded run of the
reference: a released build's numbers do not change); boot the candidate again, run it again.

```sh
python3 -m sonar table runs/candidate runs/reference runs/candidate-again --floors floors.json
```

The verdict block judges reference to candidate against the candidate's repeat. The closed
loops' verdict row, `decode tok/s, paired`, pairs each request with the same prompt on the
other build and takes the median ratio over both candidate boots; its margin is the interval
over requests and the A/A floor in quadrature. The floor (`--floors`, a JSON object of step id
to percent) is the 95% bound of one boot against another for that step, measured on your own
hardware from repeated runs of one build: Sonar cannot know it for you. Without floors the
paired rows are not judged, since their own intervals (a few hundredths of a percent) would
call a build different from itself about half the time. An engine grid step with a floor is
judged the same way. Boot the reference again too (`--reference-repeat`) and every row becomes
the mean over both boots of each side, with the boot term down to x0.707 of one pair's.

## Server features used

- vLLM request extras (`cache_salt`, `ignore_eos`, `min_tokens`, per-chunk usage with
  `continuous_usage_stats`) unless `--no-vllm`. With it, and always for `returning`, `rewrite`,
  `repeatability`, `api`, `recall`, `climb`, `sessions`, `agents`, `computer` and `check`, Sonar needs only
  `/v1/chat/completions` and `/v1/models`. `score` also needs log-probabilities of a prompt from
  `/v1/completions`, and says so where a server has none;
- `/metrics` counters and gauges (`vllm:*`) for step rates, acceptance, prefix-cache hits,
  foreign-request detection and idle checks;
- `/tokenize` to size documents, and `prompt_logprobs` for teacher-forced scoring;
- for `engine` only, a worker method `engine_grid` reachable through the dev-mode collective
  RPC (`VLLM_SERVER_DEV_MODE=1`), which a production server should not expose.

Sonar sends nothing model-specific unless told: a chat template's reasoning switch, for
example, goes in `--extra-body` (or the matrix's `--reasoning-off`).

## Environment

- `SONAR_STREAM_COLLECTOR`: `current` (default) or `text-chunks`, the earlier rule for which
  streamed chunks count as output; select it to compare with records that rule wrote.
- `SONAR_SCHEMA_ALIASES`: a JSON object mapping other schema names to Sonar's, so records
  written under them compare with Sonar's.
- `SONAR_MODEL_CONTRACT` and `SONAR_MODEL_CONTRACT_SHA256`: an opt-in model barrier for
  `suite` (a frozen contract binding the suite and two saved reference results; the suite
  stops before timing when the model step's result differs). See `sonar/model_evidence.py`.

## The engine page

`python3 -m sonar site build` writes `dist/index.html`, one self-contained page comparing the
engines that serve DeepSeek's published weights with DeepSeek's own arithmetic. Its data is in
`site/`:

- `engines.json`: the engines that qualify, their current versions, and a link to the code or
  document that shows each claim: the weights, the math and every setup it is listed on (`setups`).
  `python3 -m sonar site versions` refreshes the versions from GitHub releases. An engine that
  publishes no releases (no `releases` key) is updated by hand.
- `lineups/ID/lineup.json`: one session's conditions. A chart draws one line-up only, so its points
  share the hardware, the client and the prompts.
- `lineups/ID/RUN/`: the folder `sonar suite` wrote for one start of an engine, as it is. The build
  works out every figure from these files, so there is nothing to convert, and anyone can check a
  figure against the requests behind it. Runs of the same version of an engine count as its starts.
  A line-up may hold several versions of one engine. They share the engine's colour, and the page
  shows the newest until the reader turns on the others.
- `lineups/ID/*.json`: records of results that Sonar didn't measure itself.
- `checks/`: checks that fit one model only, such as DeepSeek's start-token noise. Each has its
  own `VERSION`.
- `traces/`: one forward pass of an engine on every Spark, and `kernels.json`, which sorts each
  engine's kernels into kinds of work.

The page keeps six setups apart: TP1, TP2, TP3-triangle, TP4-ring, TP6-switched and TP8-switched
(`shape` in a line-up). An engine appears only on the setups under its `setups`, and a record for
any other is refused. Each setup has the same categories, and each category opens with the question
its tests answer:

| Category | Question | Tests |
| --- | --- | --- |
| Correctness | Does it compute the model faithfully? | `score`, `repeatability`, `check` |
| Agents and computer use | Can it finish a job with tools and screens? | `agents`, `computer` |
| Pacing and smoothness | Does text keep flowing while other requests arrive? | `run --mode poisson` at three rates, `stall` |
| Concurrency and throughput | How fast is it, for one person and for many? | `run` with 1 to 64 streams, `rewrite`, `sessions` |
| Long prompts | Can it read, search and remember very long prompts? | `prefill`, `recall`, `returning`, or `climb` for all three |
| API features | Do the parts of the API that apps rely on work? | `api` |
| Startup | How soon can it answer after a start? | `startup` |
| Energy | What does the speed cost in power? | power readings during `run` |

The page counts how many tests of each category gave a result. It gives no overall score.

A run says itself which build it measured (`--engine ID --engine-version V --seats N`). With
`--unreleased` it is left out unless the page is built with `--private`; keep such runs outside Git
(`results/` is ignored) and pass the folder that holds their line-ups with `--extra`. A metric without a result
needs a reason, which the page shows. Sonar gives it where it can tell. Otherwise add `--missing NAME=REASON`,
or write it into the run's `suite.json` afterwards (`"build": {"missing": {"NAME": "REASON"}}`).
A version that serves another model than the page is about, such as last month's weights, is measured
with `--weights NAME`: the page says so and leaves its prompt score out of the comparison.

Runs in `site/` are public. The build stops when one of their files names a home folder, a private
address or a server other than localhost, so run Sonar on the machine it asks, or through a tunnel.

To measure an engine, start it twice and run `site/suite.json` on each start. Restart the machines
before each, and start the engine once before the first, so that one-time work isn't counted. Every engine can be
asked for all of it; one without tools, pictures or log-probabilities gets a reason instead of a
figure. Expect about two hours each on four DGX Sparks: an hour is fixed, and half an hour goes
into reading 8 million tokens for `returning`. On one Spark run `site/suite-one-spark.json` instead,
which ends within 30 minutes: one text read once, up to the engine's limit, answers all the questions about
long prompts (`climb`), and it stops at 16 streams, the most any engine runs on one Spark. A single start is enough for a result. Name every Spark with `--power-node`, or with `--node` to leave power
out: the suite then records each one's model, kernel, NVIDIA driver, DGX OS and firmware, which the
page shows beside the results. The page needs them, and refuses two starts that differ. Write each
start straight into its line-up, and build the page:

```sh
python3 -m sonar startup http://127.0.0.1:8000 --start "COMMAND THAT STARTS IT" --output one.json \
  --node spark-1 --node spark-2
python3 -m sonar suite http://127.0.0.1:8000 --suite site/suite.json --startup one.json \
  --power-node spark-1 --power-node spark-2 --engine ID --engine-version V --seats N \
  --out site/lineups/LINEUP/one
python3 -m sonar site build
```

A step in which anything failed gives no figure, only a reason. An engine
that turned requests away because it was full (HTTP 429 or 503) is the exception: the page shows
the load at which it did.

A result says which version of each test, with which settings, gave each figure (`tests`). A chart
only shows records that agree on the steps they share, so a suite can gain a step without
invalidating anything, while a changed test starts afresh. Where records differ, the version most
of them share stays (the newest, if none leads), and the page says why the others are missing.

`site import` makes a record from a SparkModelBench Protocol 5 result (one folder). It reads only the
tests whose first version counted correctly, so pacing, long-prompt interference, determinism and
stock sampling stay out.

To record a forward pass, build the recorder on a machine with the CUDA toolkit
(`trace/build.sh OUT`), copy `OUT` to every Spark, and start the engine with two environment
variables: `CUDA_INJECTION64_PATH=OUT/libsonar_trace.so` and `SONAR_TRACE_DIR`, a folder it may
write to (mount both into a container). Nothing is recorded until asked for. Then:

```sh
python3 -m sonar trace http://127.0.0.1:8000 --nodes spark-1,spark-2 --folder TRACE_DIR \
  --kernels site/traces/kernels.json --engine ID --engine-version V --shape tp2 \
  --output site/traces/ID-tp2-write.json
```

`--streams 8` records a step for eight requests at once, and `--what read` a prompt being read.
Keep the whole recording with `--raw FILE`: when the kernel list or the way a pass is cut changes,
`--from-raw FILE` makes the pass again without the engine.

An engine whose kernels carry marks for NVIDIA's IKET can also show what goes on inside them.
Record those in a second run of the same build, since IKET and CUPTI can't record together, and lay
them over the pass:

```sh
run-iket --output-dir IKET_DIR profile --postprocess json -- ENGINE_COMMAND
python3 -m sonar trace http://127.0.0.1:8000 ... --from-raw FILE --inside IKET_DIR/iket_pid_N.trace.json
```

[How it works](docs/methodology.md#inside-one-forward-pass) says what it can and cannot show.

`.github/workflows/pages.yml` refreshes the versions and publishes the page once GitHub Pages is
turned on for the repository (source: GitHub Actions).

## Results

Results are JSON (`.gz` to compress): `sonar-run/1`, `sonar-engine/1`, `sonar-model/1`,
`sonar-prefill/1`, `sonar-stall/1`, `sonar-returning/1`, `sonar-rewrite/1`, `sonar-repeatability/1`,
`sonar-api/1`, `sonar-score/1`, `sonar-recall/1`, `sonar-climb/1`, `sonar-sessions/1`, `sonar-agents/1`,
`sonar-computer/1`, `sonar-check/1`, `sonar-trace/1` and `sonar-suite/1`; the engine page's data is
`sonar-site-engines/2`, `sonar-site-lineup/1` and `sonar-site-record/1`; a kept recording is
`sonar-recording/1`. Each result also names the Sonar that wrote it (`tool`) and the version of the
test (`test`, such as `agents/1`): `compare` refuses results of different versions
([why both](docs/methodology.md#records-and-compatibility)). A caller whose records name
these formats otherwise (an earlier client's) maps those names to Sonar's
(`sonar.add_schema_aliases`, or `SONAR_SCHEMA_ALIASES`, a JSON object, for child processes), so its
records compare with new runs.

## Tests

```sh
python3 -m unittest discover -s tests -t .
```

Everything runs against fake servers in-process: no GPU and no network. The model barrier's
bounded parser needs Linux; the matrix's JSON cases need `jsonschema`
(`requirements/jsonschema.txt`, hashed).

`tests/test_versions.py` fails when code that a test's figures pass through has changed. Decide
whether the same engine could now get another figure. If so, raise the test's number in
`sonar/versions.py`. Either way, record the change with `python3 -m tests.test_versions`.

## License

Apache License 2.0; see [LICENSE](LICENSE).
