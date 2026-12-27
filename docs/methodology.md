# Methodology

How Sonar measures, and why each choice was made. The [README](../README.md) lists the
commands; this page is the reasoning behind them.

## Method

- **Load.** `closed` keeps N requests in flight, starting the next as each ends, so the
  server sees a steady N with new prefills mixed into decode steps. `poisson` sends
  requests at a fixed rate whatever the server does (open loop), so queueing shows as
  latency. `burst` starts N at once, the shape older burst benchmarks use, for comparison.
- **Context.** With `--context TOKENS` (closed loop) each stream owns a long document,
  Python standard-library source sized by the server's tokenizer, and asks every question
  after it under one cache salt. Each document is prefilled once before the clock starts,
  so the window measures decode at that depth plus each question's short prefill, as with
  a long conversation or a coding agent's repository context. The window's prefix-cache
  hit rate shows whether the documents stayed cached. Streams x context must fit the KV
  cache.
- **Window.** A warm-up (default 60 s) runs before the measurement window (default
  300 s); when the window closes no new requests start, and the in-flight ones drain
  outside it.
- **Tokens.** Every streamed chunk is timed with the request's cumulative token count
  (vLLM's per-chunk usage), so the window counts exactly the tokens produced inside it.
- **Any engine.** `--no-vllm` uses plain chat only: no cache salt, no fixed length, no
  per-chunk usage. A random first line keeps each prompt out of the cache, answers may end
  early, and the pieces of a stream share out the token total the server reports at the end.
- **Long arrivals.** `--long-share 0.1 --long-tokens 16384` (Poisson only) gives that share of
  the arrivals a long new document. Documents are built before the clock starts, and the
  shares are drawn apart from the arrival times, so adding them moves no arrival. Short and
  long requests are reported apart. `sent_late_max_s` is how far the client fell behind its
  own schedule: a client that sends late hides the server's queue.
- **Prompts.** 256 distinct prompts (sixteen task styles by 32 topics), each request with
  a fresh cache salt so repeats never hit the prefix cache, and by default exactly
  `--max-tokens` output tokens each (`ignore_eos`), so output length is not a variable.
- **Intervals.** The window is cut into equal sub-windows (default 10); each is one
  sample of throughput and of every server rate (batch means), with Student t intervals.
- **Speed and text apart.** With the vLLM adapter the server's counters are read at
  every sub-window boundary: output tok/s = engine steps/s x output tokens per step.
  The step rate is the engine's speed; tokens per step moves with draft acceptance, that
  is with the text. A precision change that alters the text shows in the second, a
  kernel change in the first. The speculative counters by draft position are read too:
  survival (accepted at position k a draft) and coverage (verified at k a draft).
- **Pairs.** Every run keeps a compact table of its requests (`request_table`). The seed
  fixes the prompt order, so two runs of one workload send the same prompt as their i-th
  request. `compare` pairs the requests both runs sent in their windows. It gives the
  median ratio of each pair's decode rate (output tokens after the first, from the first
  chunk to the last) and of its time to first token, with an exact (sign-test) interval.
  A window holds whichever prompts fell in it, and greedy text gives each prompt its own
  acceptance, so windows differ by text more than builds do. On one system, at one stream, the
  window interval was ±3.7% where the same build repeated within 0.13%. Pairs cancel the text.
  A run without a table (one kept before tables existed) is paired window by window
  instead. With a real change the faster build's windows drift onto later prompts, so
  that interval also holds text: about ±2% for a 2% change at one stream.
- **Latency.** Time to first token, time per output token and per-user tok/s
  (percentiles over requests started in the window); with `--slo-ttft` / `--slo-tpot`,
  SLO attainment and goodput (requests per second meeting both limits). `--slo-long-ttft`
  sets a limit of its own for long arrivals, and `--slo-gap` limits each request's
  99th-percentile wait between pieces of text. `pauses` gives the waits themselves, the longest
  one, and the share of requests that stopped for over half a second.
- **Compare.** Batch-mean metrics get a Welch interval; percentile metrics are judged
  against a tolerance (default 3%) and marked "no interval"; paired rows are judged by
  their exact interval. The comparison warns when the two runs' workloads differ.
- **Boots.** A paired interval is a few hundredths of a percent, but a boot moves a build
  by a few tenths. A suite's verdict block (`suite.with_floor`) therefore judges the paired
  decode row, and an engine grid step's geometric mean, against a recorded A/A floor that
  the caller supplies by step: the 95% bound of one boot against another. The run's own
  repeat widens it when larger. With a second candidate boot, the change is the mean over
  both boots and the floor shrinks by sqrt(3/4). The margin is the interval and the floor in
  quadrature. A single repeat is one draw of the boot noise: judged against it alone, a
  build differs from itself half the time.
- **Both boots of each.** Given the reference's own repeat (`--reference-repeat`: the
  reference booted again, against itself and against both candidate boots), every headline
  row is the mean over all four pairings and the boot term counts both boots on each side
  (`suite.boot_term`: sqrt(F_c^2/2b + F_r^2/2r), x0.707 of one pair's for two of each).
  Without it, rows are judged as before.

## Prefill

`python3 -m sonar prefill URL --sizes 32768,262144 --repeats 3` times cold prompts of
fixed sizes. Each prompt is Python standard-library source from a fixed seed, so every
build reads the same text; it is sized by the server's tokenizer and sent with a fresh
cache salt. The rate is prompt tokens over time to first token. Repeats go round the
sizes in turn, and comparisons use Welch intervals.

With `--no-vllm` there is no tokenizer to ask, so prompts are sized through chat: samples of
the source are sent, the prompt tokens the server reports give its characters a token, and
the document is cut to match, aiming 3% short. Engines with one tokenizer therefore read the
same text. The random first line comes before the document, so nothing is reused. A repeat is
refused, not reported, when the server counts over 10% more or fewer tokens than asked for, or
says it reused some. A server that never reports reuse is measured, and marked `cold_reported` false.
`--replay` sends each prompt again straight after its first reading and records that time to
first token too.

## Stalls during a long prefill

`python3 -m sonar stall URL --sizes 131072 --streams 8 --repeats 3` measures what
other streams wait while one long cold prompt prefills. The streams decode first (fixed
length, fresh salts, the default prompts); after `--warmup` seconds the prefill step's
document is sent for one output token, and the streams stop `--tail` seconds after its
first token. A stream's gaps between output chunks are its step times: those ending
before the document was sent are the decode baseline, those overlapping its prefill the
stall. It reports the worst overlapping gap (the longest step that carried a prefill
chunk, which the long-prefill budget sets), the overlapping gaps' median and p99, the
baseline median and the prefill rate under decode. A repeat fails unless every stream
decoded across the whole prefill (`--max-tokens` must outlast warm-up and prefill).

Measure more than one depth. With free slots the scheduler can admit work during the
prefill, and policies that reorder admitted work act only then; at `--max-num-seqs` − 1
streams the long prompt takes the last slot and nothing else is admitted until it ends.
At `--max-num-seqs` streams the long prompt waits for a slot instead of stalling anyone:
low decode gaps there are queueing, not interleaving, and the step fails because the
streams stop before it prefills.

`--probes 2,5,8` also sends short cold requests that many seconds after the document
(`--probe-tokens` of real text, default 500; `--probe-max-tokens`, default 64) and reports
the time to first token of those sent before the document's first token: what a new
conversation waits while a long prompt prefills. Leave them free slots: the streams, the
document and the probes in flight must fit `--max-num-seqs`, or the probes measure slot
queueing. Use prompts longer than the unused decode rows ((max-num-seqs − streams) x 6
tokens), which can ride beside a long chunk.

`--control` sends the same short requests first with no document, on the same streams, and
waits `--tail` seconds before the document. Four streams already pause a little for a short
request: the difference between the two halves is the long prompt's own cost. With `--no-vllm`
the streams are asked for endless text and cannot be held to a length, so a repeat needs at
least one stream that decoded across the prefill, and `covering` says how many did.

## Engine cost grid

```sh
python3 -m sonar engine http://127.0.0.1:8000 --output grid.json
python3 -m sonar compare base-grid.json candidate-grid.json
```

The server times its own fixed-shape dummy steps, the speculative-decoding cost profile's
steps, at the shapes asked for. The default grid is verification rows (requests x (1 +
depth)):
- 1, 4, 8 and 16 requests at depths 1 and 2, at 4K context. This is what adaptive
  verification runs under load: about two rows a request at 8-16 streams.
- 1-16 requests at the full five drafts, at 4K.
- Depth 2 at 64K and 256K and at the server's longest context.

Every build does identical work with no text, acceptance or scheduling in it, so the step
times are the engine's speed. This is the measurement that judges kernel and engine changes
at decode; tok/s judges what users get. It needs vLLM's dev-mode collective RPC
(`VLLM_SERVER_DEV_MODE=1`) and a worker exposing `engine_grid`; a production server should
not expose that RPC, so suites with a grid step run against a development server. It
refuses a busy server and resets the prefix cache afterwards, since dummy steps write KV
slots. `--max-requests` (the server's `--max-num-seqs`, default 16) leaves out shapes of
more requests.

- **Timing.** Each shape is warmed, then timed in rounds of alternating order (default
  100). Each timed step follows an untimed one of the same shape (`--settle`): switching
  shapes rebuilds the dummy metadata, which once cost 11 ms after a jump between 1M and
  no context. That is the harness's cost, not the engine's.
- **Comparison.**
  - Slow outliers (above the median by five scaled MADs) are dropped first.
  - The Welch intervals hold for all shapes at once (Bonferroni), so a grid of twenty
    shapes does not flag one by chance.
  - The decode shapes' geometric mean gives one overall verdict.
- **Prefill is not in the default grid.** On one system dummy prefill ran 1.7x faster than a real 16K
  prefill's kernels, and called a build 1% slower that real cold prefill found level or
  faster, presumably because identical dummy tokens route the MoE unlike text. `--prefill`
  adds 8K chunks for completeness; judge prefill on real prompts.

### Boot-to-boot spread

`python3 -m sonar spread GRID... [--against GRID...]` takes engine grids of one build,
each from its own boot. It gives every boot's decode geometric mean against the set's mean,
and their standard deviation. With `--against`, it compares two sets with boots as the
samples. On one system grids repeated to about ±0.05% within a boot and moved up to 0.5% between
boots, so changes that small need several boots per build.

## Model behaviour

```sh
python3 -m sonar model http://127.0.0.1:8000 --label base --output base.json.gz
python3 -m sonar model http://127.0.0.1:8000 --label candidate --corpus base.json.gz \
    --output candidate.json.gz
python3 -m sonar compare base.json.gz candidate.json.gz
```

What a build computes, with no timing in it, so a repeat gives the same answer:
- **Greedy generation.** Every prompt once at temperature 0, at a fixed concurrency (default
  16), with each response's token ids. The speculative-decoding counters are read before
  and after: mean acceptance length, draft tokens verified per step, and per draft
  position the acceptance rate and how often that position was verified. On a
  batch-invariant server the text, and with it the acceptance, belongs to the build.
  Compared runs report how many responses are token-identical and where the rest diverge.
- **Teacher-forced scoring.** Token sequences (by default this run's own prompts and
  responses; with `--corpus`, an earlier run's) go back as prompts with
  `prompt_logprobs`, keeping per response token its log-probability and rank and the top K
  (`--top`, vLLM's `--max-logprobs` limit, default 20). Two builds that scored the same
  tokens compare position by position:
  - identical distributions;
  - top-1 agreement;
  - KL divergence, estimated from the top K with the rest of the vocabulary as one bucket;
  - the given token's log-probability change;
  - perplexity.
- **Self-agreement.** A build scoring its own greedy text should rank every given token
  first. Anything less means its prefill arithmetic and the decode arithmetic that wrote the
  text pick different tokens.

The base run is a property of the base build, so it can be kept and reused for every
candidate measured against that build.

## Verdicts across boots

`sonar table CANDIDATE REFERENCE CANDIDATE-AGAIN` turns suite runs into a verdict. Arms run
candidate first (it also heat-soaks the hardware), then the reference, then the candidate
again. The reference may be a recorded run of an earlier build: its numbers do not change,
so it need not be measured again, but it must be a run of the same suite (same digest).

- **Window rows** (output tok/s, the grid's decode geometric mean, prefill rates) count a
  change only beyond its interval plus the candidate's own repeat: one boot moves a build by
  a few tenths of a percent that no within-run interval sees.
- **Paired rows** (`decode tok/s, paired`) have intervals of a few hundredths of a percent, so
  the boot is nearly all of their uncertainty. They, and an engine grid step's geometric mean,
  are judged against a recorded A/A floor,
  `--floors`: by step id, the 95% bound of one boot against another (1.96 x the standard
  deviation of the change between repeated boots of one build, over as many pairs as you
  have). The run's own repeat widens the floor when larger; with both candidate boots the
  change is their mean and the floor shrinks by sqrt(3/4); the margin is the interval and the
  floor in quadrature. Record the floors once per system and keep them with the suites; a
  step without one gets no paired verdict. With the reference's repeat boot as well
  (`--reference-repeat`), each row is the mean over both boots of each side.
- **Rows a step** follow: per arm and closed loop, tokens and verified rows per engine step,
  row yield, wasted rows, and per draft position survival and coverage, so a speed change can
  be read as an engine change (rows cost more or less) or a text change (more or fewer rows
  accepted).

## Determinism

`sonar determinism` serves eight prompts at temperature 0 alone (the reference), all at once,
arriving 100 ms apart, beside a long prompt's prefill, from the prefix cache, fifteen at once
(`--wide`) and alone again, and compares every token and log-probability with the reference.
A batch-invariant server writes the same tokens whatever company a request keeps; equal
tokens with unequal log-probabilities is a numeric difference that has not flipped a token
yet. The summary's digests (with and without log-probabilities) let two builds be compared bit
for bit without keeping the texts: a build that must not change the model's output has the
previous build's digests. `--no-logprobs` compares texts, which on some servers takes a
different verification path.

`sonar repeatability` asks a smaller question of any chat server: does the same text come
back? Each prompt is answered alone, then again, in a busy batch, and after a first part that
was read before. Reasoning and answer are compared apart. A server too full for the whole batch
is asked again until it has room. The cached cases count only when the
server says it reused the prompt: otherwise equal text is `unverified`, since a full second
reading would give it too. `repeatable` is false when any pair differs or fails, null when
some could not be judged.

`sonar run` keeps a digest of every answer in its per-request table. A suite without `repeatability`
uses those: its closed loops ask the same questions at one, four and sixteen streams at temperature 0,
and the page compares each question's answer alone with its answers at the busier levels.

## Coming back to a conversation

`sonar returning` reads 192 different prompts of 131,072 tokens (`--conversations`; the engine
page's suite reads 64) and then sends the first eight again, word for word. Together they are
25 million tokens, more than GPU memory holds, so the
time to first token shows what the engine kept somewhere else, and `reused_share` what it
says it kept. The eight are read one at a time, so the first and second readings compare; the
rest go four at a time. After three failures in a row it stops, and an incomplete run exits 1.

## Finding facts in a long prompt

`sonar recall` plants 80 short notes through real source text, at even distances. Half say which
bay a crate is in, half who inspects a bay. A question names a crate and asks who inspects its
bay, so an answer needs two notes from different places, and every other note is a wrong answer
of the right shape. The five crates asked about sit near the start, the end and three places
between. All five go in one request, so an engine reads each length once whether or not it keeps
prompts. `bay_right` tells an engine that lost the second note from one that lost both. A length
the server refuses is its limit, not a failure.

## One conversation that grows

`sonar climb` answers three questions with one text: how fast an engine reads, whether it finds
facts, and what it still has when a conversation comes back. The text grows to 16,384, 65,536,
262,144, 524,288 and 1,048,576 tokens (`--sizes`). Every step sends all of it again with more at the
end and asks five questions like those of `sonar recall`, about facts from the start to the end. An
engine that keeps prompts reads only what is new, so a million tokens cost one reading and not
several; `read_tps` counts the new tokens only. An engine that keeps nothing reads everything again,
and its figure shows that, as its users would notice it.

It ends at the longest prompt the engine takes, which it asks for first; when that lies between two
lengths, the last step is the limit itself. With `--time-limit` it works out from the last
step's speed how long the next would take, and doesn't send one that would not end in time: the
result says how many seconds it would need. Whatever is still going shortly before the limit is
given up, and the rest is kept.

Then a short question about something else goes in between, and the conversation comes back with five
new questions, at 65,536 tokens (`--again`) and at its longest. The questions are new because an engine
may keep the end of a prompt it has seen and answer the same words at once, which says little about
going on with a conversation. Last, the 65,536-token prompt is sent once more word for word, to see
whether its answer is the same.

## Many long conversations

`sonar sessions` starts 32 and then 64 conversations together, each with its own document of
8,192 tokens and three turns, and sends the whole conversation back each time as chat clients
do. The first turn shows how an engine reads many prompts at once, the later ones whether it
still has them.

## Jobs with tools and screens

`sonar agents` sets six kinds of office job, twice each with new records, four at a time. Each
needs several calls and holds a tempting wrong answer, and is judged by the records at the end:
one change too many fails it. The tools are functions inside Sonar. Nothing the model writes is
run, and no file, network or shell is touched.

`sonar computer` draws its own screens. The model finds a named button on six of them, one at a
time and then eight at once, and works through four forms by clicking and typing, with a new
screenshot after every action.

Both ask as much of the model as of the engine. Engines that serve one model should do equally
well, so a lower count points at the chat template, the parsing of tool calls or the arithmetic.
An engine that refuses every request with tools, or the first picture, is `supported` false; without
pictures `sonar computer` stops there and sends nothing more.

## The prompt score

`sonar score` sends five fixed texts and asks for the log-probability of each token of them:
`echo` with `logprobs`, or `prompt_logprobs`. The mean, sign reversed, is the score. Engines that
compute one model exactly agree to within rounding, whatever their speed. The first 24 tokens
do not count, so a start token added by one server and not by another changes nothing. The score
shows that engines agree. That they are exact needs a score from the model's own code.

## Checks for one model

`sonar check --file` runs a check that makes sense for one model only. The file says which model
names it is for, and on any other it is skipped. Sonar itself holds no such knowledge.

## Inside one forward pass

`sonar trace` records what each machine's GPU runs. CUDA loads a small library
(`trace/sonar_trace.c`) into the engine because two environment variables say so. The library asks
CUPTI, NVIDIA's own profiling interface, for the start and end of every kernel and copy, also of
those inside graphs, and does nothing until a file named `record` appears.

- **One clock.** The machines exchange small messages, and the quickest of 2,000 gives the
  difference between two clocks. Half its round trip is the most it can be wrong
  (`clock_error_us`, about 30 µs over a switch).
- **One pass.** The kernels that run once a pass share one steady interval, whatever the engine.
  Of those, the one that starts after the longest wait begins the pass. Of the passes recorded on
  every machine, one of middling length is kept.
- **Where the time goes.** Kernels overlap. Each counts for the time it added after those before it
  had ended, so the parts add up to the pass. `together_us` is the time with two or more running.
- **Kinds of work** come from regular expressions on kernel names, one set for each engine
  (`site/traces/kernels.json`). They read a kernel's own name only, not its parameters.
- **Its own cost.** `gap_ms` compares the time between pieces of text while recording and otherwise.
- **What it cannot show.** CUPTI sees the GPU, not the network card. A transfer appears as the kernel
  that waits for it or combines what arrived, or as a gap. A machine that waits is not
  necessarily the slow one.

CUPTI needs nothing from an engine, so every pass has this. NVIDIA's IKET adds the parts of a kernel,
such as loading, waiting and computing, but only where the engine's authors marked them. It is an
optional layer (`sonar trace --inside`, `layers` in the result). Without it a pass is the same, and
a Sonar that doesn't know a layer leaves it off.

- **Two recordings.** `run-iket` can't run beside other users of CUPTI, and its clock
  belongs to one trace. So the marks come from another run of the same build, and are matched by the
  kernel's name and grid size, never by time.
- **What it says.** Up to 16 launches of a kernel, and up to 1,024 warps (groups of 32 threads) of
  each, are stretched to one length and averaged. In each of 24 slices, the numbers are the share of
  the warps running then that were in each part. With nested marks the one entered last counts.
- **What it doesn't.** Marks cost time, so the layer gives the kernel's length with them beside its
  length in the pass. If the two are far apart, the split is not to be trusted. A mark that begins
  in one warp and ends in another is left out.

## What makes a picture of pacing complete

Requests arrive at random moments (Poisson), whether or not the engine keeps up, at a quarter, a
half and one a second. The page then shows the time to the first token (TTFT), the time for each
token after that (TPOT), the share of answers that stopped for over half a second, how evenly
speed was shared, and the share of requests that met every target. `stall` adds what one long
prompt costs everybody else. Three rates, and not one, show where an engine reaches its limit.

Some engines queue a request they have no room for, others answer 429 or 503. `turned_away`
counts those, as long as a later request was answered; an engine that stopped answering has
broken. Such a request met no target. The checks written for one model ask a full server again,
because they count answers and not time. In a closed loop its client waits a second before it asks
again, and the page gives no speed for that load, since fewer requests ran than were asked for.

A suite asks for the engine's own limits before its first step, and plans around them. The longest
prompt comes from `max_model_len` in the model list, or from `--longest` where a server doesn't say.
Nothing longer is sent: `prefill`, `recall`, `climb` and `api` leave those lengths out, and a test
that needs them doesn't start. How many requests an engine runs at once is stated nowhere, so give
`--seats` from its configuration. Of the closed loops with more streams than that, only the first
runs: it shows what waiting for a seat costs, and more streams would only wait longer. `suite.json`
keeps the limits, and the page names what they ruled out.

In a suite, a step with `"unless_behind": "ID"` runs only if the engine kept up in step ID, at a
lower arrival rate. It has fallen behind when more than a quarter of the requests that came in the
window were still unanswered as it closed. Any higher rate then only adds to the backlog, which can
take hours to clear, so the step is left out and `suite.json` and the page say why.

A suite's `limit_s` is the most seconds its steps may take together, and a step's `needs_s` about how
many it takes. A step that no longer fits is left out, so a slow engine loses the last tests, not the
evening; put the most telling ones first. `time_left` names the argument that tells a step how many seconds are
left: `climb` goes last in `site/suite-one-spark.json` and takes what the other tests leave, so every
category is measured first and a fast engine gets further. `without` names the page's tests that a suite doesn't have.

A step that fails doesn't end the suite; `suite.json` keeps its reason. A run that was cut short, by
a fault or a machine that went down, goes on with `--resume` and the same `--out`, suite, label and
engine limits: the finished steps are kept and only the others run. `limit_s` then counts from the
new start. `continued` in `suite.json` says when that was and how many steps it found, and the page
says that the tests took two starts.

## Rewriting a file

`sonar rewrite` asks for a new file, then for a file from the prompt with a few small changes,
and times each after its first token. Engines that draft from the prompt copy the unchanged
lines, so the second is the speed a coding agent sees. `repeated_share` says how much of
an answer was in the prompt and `exact` whether the edit was carried out to the letter: a fast
wrong answer shows. Files and edits are drawn from `--seed`.

## API checks

`sonar api` tries fifteen features, each with a question whose answer depends on the feature:
the arguments a tool was called with, a number only the tool returned, the colours of a
picture drawn for this run. Each check works, does not work (with the reason) or is skipped:
reasoning needs `--reasoning-on` and `--reasoning-off`, the long prompt needs `--context`. When
the server has stopped by the end, nothing is counted and the exit code is 1. A missing
feature exits 0, because that is a finding.

## Power and heat

`suite --power-node MACHINE` (repeat it for every machine that serves the model) reads power
each second and GPU temperature every two, over ssh or locally, and gives each step its watts,
joules, hottest GPU and time slowed by heat. `run` and `rewrite` steps also get joules per 1,000
output tokens, over the whole step with its warm-up. The scope is recorded, and only like
compares with like:

- `system`: the whole machine. A DGX Spark has a sensor for it that DGX OS leaves off;
  `sudo python3 sonar/power_sensor.py on`, on each machine, turns it on until the next restart
  (the file stands alone, so it can be copied there by itself).
- `wall`: a meter, read by any command that prints watts (`--power-meter`). It includes the
  power supply's own loss.
- `gpu`: nvidia-smi's figure when there is neither. It leaves out the CPU, memory and network,
  so the engine page does not draw it.

A step whose readings stopped for ten seconds has no figure. `power.json` keeps them all.

## Starting the engine

`startup URL --start COMMAND` runs the command that starts the engine and asks for the model list
twice a second. A server that lists its model may still be loading, so the clock stops at the first
token of a short answer; requests refused with 503 before that are sent again. Both times are kept.
The command may return or be the server itself, and it is left running. It isn't recorded.

Two things decide most of the time besides the engine. After a restart of the machine no weights are
left in memory, so restart it before every start you compare; `--node MACHINE` notes how long each
machine had been up, and the engine page says whether it had just been restarted (less than half an
hour). And the first start of all may convert the weights or compile kernels. That belongs to setting
the engine up, so start it once before the start that counts. `suite --startup FILE` keeps the result
with the run it belongs to.

## The machines

A driver or kernel update can change an engine's speed by itself, so a suite records what it ran on.
`suite --node MACHINE` (repeat it; every `--power-node` counts too) asks each machine once, over ssh or
locally, for its maker and model, kernel, memory page size, NVIDIA driver, operating system, and board
and network-card firmware. Host names, addresses and serial numbers are not read. The engine page
needs the model, kernel and driver of every Spark in the setup, and both starts on machines that say
the same; the suite warns before it starts when a machine leaves one out. SparkModelBench Protocol 5 results never kept this, so the page says
"not recorded" for them.

## The model barrier

A suite run can be bound to a frozen contract (`SONAR_MODEL_CONTRACT`, by exact SHA-256 in
`SONAR_MODEL_CONTRACT_SHA256`): the suite's name and digest, the model step's workload shape,
the corpus and number of scored positions, two saved reference results from distinct boots,
and optionally the run labels allowed and run metadata the candidate must carry (any subset of
what the caller stores with `--metadata`). Before any timed step, the model step's result must
equal both references: the same greedy token ids and the same teacher-forced scores. If it
does not, the suite stops before timing, so a build that computes something else is never
timed as if it were the same build. The references are parsed in a fresh interpreter with
Linux resource limits, and nothing in the barrier sends a request.

## Quick probes

`streams`, `single`, `acceptance`, `ttft` and `mixed` take a few minutes each and print a
JSON line per sample. They are quick looks, not verdicts: a burst holds a ramp and a tail, and
one sample per prompt has no window interval. `streams` reads the server's finished-request
counter around each sample and exits 3 when someone else's requests finished meanwhile.

## The measurement matrix

`sonar matrix` samples decode points (a case at a concurrency) in shuffled rounds until the
metric each converges on (tok/s, step time, or accepted tokens per verified draft) has a 95%
interval within `--precision`, after one discarded warm-up sample a point. Every sample waits
for an idle server and is repeated when other traffic overlapped it. Beside decode it runs a
quality gate (a fixed request whose answer must parse and have the right shape; a failure
stops the run), structured-output compliance with and without the server's JSON-schema
constraint, sampled acceptance, cold prefill on filler, pseudo-words or real text, prefix-cache
replay and long-context admission without preemption. Step time comes from each sample's
decode window and acceptance, (1 + accepted per draft) / per-stream decode rate, which stays
steady when the text, and with it the acceptance, moves.

Its cases send one prompt to N streams (or a fixed set of prompts) in bursts, so on a
batch-invariant server the streams write one text: the matrix shows where a build moves, and
the steady-state suites say by how much. A caller that watches the hardware (memory,
temperatures) passes a guard that can stop the run; Sonar itself watches only the server.

## Reading a server's traffic

`sonar watch` sends nothing: it reads the counters before and after a window (a fixed time or
a command's run), samples the gauges, and reports what the server did: requests by finish
reason, preemptions, prompt tokens and the prefix cache's share, latency quantiles from the
server's own histograms, acceptance by draft position, the share of steps that carried prefill,
and the load gauges. Use it beside production traffic, or around another load generator.

## Records and compatibility

Three things have a version, because they change for different reasons:

- **The suite** is data with a digest, and a changed suite is a new suite: `compare` and `table`
  refuse runs of different digests.
- **Each test** has a number (`sonar/versions.py`), raised when a change could give another figure
  for the same engine: other prompts, other scoring, another way of timing. The digest can't see
  that, as it covers a test's settings only. Every result carries it, and different numbers are
  never compared. A guard in Sonar's own tests follows the code each figure passes through, and
  fails when it changed without a decision about the number.
- **Each format** has one in its schema's name. New fields don't raise it. When a field changes its
  meaning, it is raised, and an upgrade turns older files into the new form as they are read. A file
  from a newer Sonar is refused by name, not misread.

Results from before tests had numbers count as each test's first version. The engine page applies the
same rule to each chart: a test's number and settings (and, for the prompt score, the text itself)
have to match, step by step. The rest of the suite doesn't have to.

A result names its schema; a caller's own earlier names for these formats compare as Sonar's once mapped to them
(`SONAR_SCHEMA_ALIASES`).
The stream collector's rule for which chunks count as output can be switched back to the
earlier text-chunk rule (`SONAR_STREAM_COLLECTOR=text-chunks`) to compare with records it wrote.
