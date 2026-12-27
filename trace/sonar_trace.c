/* Records what a GPU runs, inside any program that uses CUDA, without changing the program.
 *
 * CUDA loads the library named by CUDA_INJECTION64_PATH into each process and calls
 * InitializeInjection. Nothing is recorded until a file called "record" appears in
 * SONAR_TRACE_DIR; recording stops when it goes away, or after LIMIT_S. Each recording is a text
 * file in that folder, one line for each kernel, copy and fill, with CUPTI's own times:
 *
 *   V form                       first line: the form of these lines, FORM below
 *   K start end stream graph node grid_x grid_y grid_z name
 *   C start end stream graph node bytes kind
 *   S start end stream graph node bytes
 *   T cupti_ns realtime_ns       both clocks read together, at the start and at the end
 *   E dropped lost_lines         last line: the recording is whole
 *
 * CUPTI is loaded from beside this library, so an engine's container needs no copy of it.
 * Build it with trace/build.sh on a machine that has the CUDA toolkit. */
#define _GNU_SOURCE
#include <cupti.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define FORM 1 /* raise it when a line changes its meaning, with LINES in sonar/trace.py */
#define LIMIT_S 30
#define BUFFER_BYTES (1 << 20)
#define MAX_LINES 2000000

static CUptiResult (*activity_enable)(CUpti_ActivityKind);
static CUptiResult (*activity_disable)(CUpti_ActivityKind);
static CUptiResult (*activity_register)(CUpti_BuffersCallbackRequestFunc, CUpti_BuffersCallbackCompleteFunc);
static CUptiResult (*activity_flush)(uint32_t);
static CUptiResult (*activity_next)(uint8_t *, size_t, CUpti_Activity **);
static CUptiResult (*activity_dropped)(CUcontext, uint32_t, size_t *);
static CUptiResult (*get_timestamp)(uint64_t *);

static const CUpti_ActivityKind KINDS[] = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
                                           CUPTI_ACTIVITY_KIND_MEMSET};
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static FILE *out;
static size_t lines, lost, dropped;
static char folder[512];

static void say(const char *what) { fprintf(stderr, "sonar_trace[%d]: %s\n", (int)getpid(), what); }

static void write_record(const CUpti_Activity *record) {
  if (lines >= MAX_LINES) { lost++; return; }
  if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
    const CUpti_ActivityKernel10 *k = (const CUpti_ActivityKernel10 *)record;
    fprintf(out, "K %llu %llu %u %u %llu %d %d %d %s\n", (unsigned long long)k->start, (unsigned long long)k->end, k->streamId,
            k->graphId, (unsigned long long)k->graphNodeId, k->gridX, k->gridY, k->gridZ, k->name ? k->name : "?");
  } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
    const CUpti_ActivityMemcpy6 *c = (const CUpti_ActivityMemcpy6 *)record;
    fprintf(out, "C %llu %llu %u %u %llu %llu %u\n", (unsigned long long)c->start, (unsigned long long)c->end, c->streamId,
            c->graphId, (unsigned long long)c->graphNodeId, (unsigned long long)c->bytes, (unsigned)c->copyKind);
  } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
    const CUpti_ActivityMemset4 *s = (const CUpti_ActivityMemset4 *)record;
    fprintf(out, "S %llu %llu %u %u %llu %llu\n", (unsigned long long)s->start, (unsigned long long)s->end, s->streamId,
            s->graphId, (unsigned long long)s->graphNodeId, (unsigned long long)s->bytes);
  } else {
    return;
  }
  lines++;
}

static void CUPTIAPI buffer_wanted(uint8_t **buffer, size_t *size, size_t *max_records) {
  *max_records = 0;
  *size = BUFFER_BYTES;
  if (posix_memalign((void **)buffer, 8, BUFFER_BYTES)) { *buffer = NULL; *size = 0; }
}

static void CUPTIAPI buffer_done(CUcontext context, uint32_t stream, uint8_t *buffer, size_t size, size_t valid) {
  (void)size;
  CUpti_Activity *record = NULL;
  size_t missed = 0;
  pthread_mutex_lock(&lock);
  while (out && valid && activity_next(buffer, valid, &record) == CUPTI_SUCCESS) write_record(record);
  if (activity_dropped(context, stream, &missed) == CUPTI_SUCCESS) dropped += missed;
  pthread_mutex_unlock(&lock);
  free(buffer);
}

static void write_clocks(void) {
  /* The closest of several pairs: a pause between the two reads would shift one Spark's lane. */
  uint64_t best = ~0ull, cupti = 0, real = 0;
  for (int i = 0; i < 50; i++) {
    struct timespec before, after;
    uint64_t now;
    clock_gettime(CLOCK_REALTIME, &before);
    get_timestamp(&now);
    clock_gettime(CLOCK_REALTIME, &after);
    uint64_t a = before.tv_sec * 1000000000ull + before.tv_nsec, b = after.tv_sec * 1000000000ull + after.tv_nsec;
    if (b - a < best) { best = b - a; cupti = now; real = a + (b - a) / 2; }
  }
  fprintf(out, "T %llu %llu\n", (unsigned long long)cupti, (unsigned long long)real);
}

static void *watch(void *unused) {
  (void)unused;
  char flag[600], partial[700], final[640];
  int count = 0;
  snprintf(flag, sizeof flag, "%s/record", folder);
  for (;;) {
    usleep(5000);
    if (access(flag, F_OK)) continue;
    snprintf(final, sizeof final, "%s/pass-%d-%d.txt", folder, (int)getpid(), count++);
    snprintf(partial, sizeof partial, "%s.part", final);
    FILE *file = fopen(partial, "w");
    if (!file) { say("cannot write to SONAR_TRACE_DIR"); sleep(1); continue; }
    pthread_mutex_lock(&lock);
    out = file;
    lines = lost = dropped = 0;
    fprintf(out, "V %d\n", FORM);
    write_clocks();
    pthread_mutex_unlock(&lock);
    for (size_t i = 0; i < sizeof KINDS / sizeof *KINDS; i++)
      if (activity_enable(KINDS[i]) != CUPTI_SUCCESS) say("an activity kind could not be switched on");
    for (int waited = 0; !access(flag, F_OK) && waited < LIMIT_S * 200; waited++) usleep(5000);
    activity_flush(0);
    for (size_t i = 0; i < sizeof KINDS / sizeof *KINDS; i++) activity_disable(KINDS[i]);
    activity_flush(0);
    pthread_mutex_lock(&lock);
    write_clocks();
    fprintf(out, "E %zu %zu\n", dropped, lost);
    fclose(out);
    out = NULL;
    pthread_mutex_unlock(&lock);
    rename(partial, final);
    while (!access(flag, F_OK)) usleep(5000);
  }
  return NULL;
}

static int load_cupti(void) {
  Dl_info self;
  char path[700];
  if (!dladdr((void *)load_cupti, &self)) return 0;
  const char *slash = strrchr(self.dli_fname, '/');
  snprintf(path, sizeof path, "%.*s/libcupti.so.13", slash ? (int)(slash - self.dli_fname) : 1, slash ? self.dli_fname : ".");
  void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!library) library = dlopen("libcupti.so.13", RTLD_NOW | RTLD_LOCAL);
  if (!library) { say(dlerror()); return 0; }
  *(void **)&activity_enable = dlsym(library, "cuptiActivityEnable");
  *(void **)&activity_disable = dlsym(library, "cuptiActivityDisable");
  *(void **)&activity_register = dlsym(library, "cuptiActivityRegisterCallbacks");
  *(void **)&activity_flush = dlsym(library, "cuptiActivityFlushAll");
  *(void **)&activity_next = dlsym(library, "cuptiActivityGetNextRecord");
  *(void **)&activity_dropped = dlsym(library, "cuptiActivityGetNumDroppedRecords");
  *(void **)&get_timestamp = dlsym(library, "cuptiGetTimestamp");
  return activity_enable && activity_disable && activity_register && activity_flush && activity_next && activity_dropped && get_timestamp;
}

/* CUDA calls this once, inside the program's first CUDA call. A failure here must never stop the
 * program: it runs on, unrecorded. */
int InitializeInjection(void) {
  static int started;
  const char *where = getenv("SONAR_TRACE_DIR");
  pthread_t thread;
  char ready[600];
  if (started++ || !where) return 1;
  snprintf(folder, sizeof folder, "%s", where);
  if (!load_cupti() || activity_register(buffer_wanted, buffer_done) != CUPTI_SUCCESS) { say("CUPTI is not usable here"); return 1; }
  if (pthread_create(&thread, NULL, watch, NULL)) { say("no thread to watch with"); return 1; }
  pthread_detach(thread);
  snprintf(ready, sizeof ready, "%s/ready-%d", folder, (int)getpid());
  FILE *file = fopen(ready, "w");
  if (file) fclose(file);
  say("ready");
  return 1;
}
