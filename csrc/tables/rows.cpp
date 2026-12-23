// XTier row tables: exact rows of large embedding tables read straight from the checkpoint files on NVMe, for lookups
// that run as cudaLaunchHostFunc nodes of captured CUDA graphs (this file calls no CUDA API).
//
// Grown out of the Engram row store of the DeepSeek V4.1 1017 pipeline (adapter/row_store.cpp, 2026-10-22): rows of
// any width with an optional block of scale bytes per row (DeepSeek V4.1 Engram: 256 FP8 bytes + 8 E8M0 scales;
// Qwen3.8 PLE n-gram table: 160 FP8 bytes, no scales), one table split over segments (checkpoint tensors) in one or
// more files. Misses are deduplicated by 4 KiB page, sorted in ascending LBA order, and read with O_DIRECT by a pool
// of reader threads (XTIER_ROWS_IO_THREADS, default 32) in rounds of up to kBatchPages 4 KiB pages; a bounded
// 4-way set-associative TinyLFU cache keeps hot rows across cold prefill scans; the scales of the owned rows can be preloaded. XTIER_ROWS_MODE=ram maps and
// locks the files instead (no cache, no reads). A lookup returns zero bytes for ids outside the owned range [lo, hi)
// (TP shards: the all-reduce adds them up) and aborts the process on ids outside the table or on failed reads: a
// generation never continues with wrong rows.
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <utility>
#include <vector>
#ifdef XTIER_HAS_URING
#include <liburing.h>
#endif

#define XTIER_API extern "C" __attribute__((visibility("default")))

static constexpr size_t kPage = 4096;
static constexpr size_t kLegacyBatchPages = 512;
static constexpr size_t kBatchPages = 16384;   // 64 MiB staging per store: avoids ~500 barriers on 49K-token chunks
static constexpr size_t kBounce = 8u << 20;    // read size of the scale preload
static constexpr uint64_t kWays = 4;
static constexpr uint64_t kPinned = 1ull << 63;
static constexpr uint64_t kClockMask = ~kPinned;

struct Segment {
  int file;                               // index into Store::fds
  uint64_t first, rows;                   // global rows [first, first + rows)
  uint64_t weight_offset, scale_offset;   // file offsets of the segment's row 0
};

struct Store {
  std::vector<std::string> paths;
  std::vector<int> fds;
  std::vector<size_t> sizes;
  std::vector<uint8_t *> maps;            // XTIER_ROWS_MODE=ram: whole-file mappings
  std::vector<Segment> segments;
  uint64_t rows = 0, row_bytes = 0, scale_bytes = 0, entry = 0;
  uint64_t uniform = 0;                   // rows of every segment but the last when they are all equal, else 0
  uint64_t row_lo = 0, row_hi = 0;
  bool ram = false;
  uint8_t *pages = nullptr;               // kBatchPages aligned read buffers
  uint8_t *scale_data = nullptr;          // preloaded scales of rows [scale_row_lo, scale_row_hi)
  size_t scale_allocation = 0;
  uint64_t scale_row_lo = 0, scale_row_hi = 0;
  uint64_t slots = 0, sets = 0, ways = 0, clock = 0;
  uint8_t *cache = nullptr;               // slots x entry bytes: the row, then its scales
  uint64_t *keys = nullptr;               // id + 1 of the row in each slot, 0 = empty
  uint64_t *stamps = nullptr;             // recency tick (+ kPinned on prefetch until consumed)
  uint8_t *cms = nullptr;                 // 4-stripe u8 Count-Min Sketch for TinyLFU admission
  size_t cms_bytes = 0, cms_samples = 0, dk_samples = 0;
  std::mutex batch_lock;                  // one lookup at a time owns the read buffers and the cache
  std::atomic<uint64_t> hits{0}, misses{0}, reads{0}, batches{0}, peak_pages{0}, scale_loaded{0};
  std::atomic<uint64_t> lookup_ns{0}, lookups{0}, lookup_max_ns{0};
};

struct Work {   // one lookup, the argument of the host function
  Store *store;
  const int64_t *ids;
  uint8_t *weights, *scales;   // count x row_bytes, count x scale_bytes
  uint64_t count;
};

[[noreturn]] static void fail(const char *reason) {
  std::fprintf(stderr, "xtier row table: %s (errno=%d)\n", reason, errno);
  std::abort();   // never let a generation continue with missing or stale rows
}

static const Segment &segment_of(const Store *s, uint64_t id) {
  const size_t n = s->segments.size();
  if (s->uniform) return s->segments[std::min<uint64_t>(id / s->uniform, n - 1)];
  size_t lo = 0, hi = n;   // the last segment that starts at or before id
  while (hi - lo > 1) {
    const size_t mid = (lo + hi) / 2;
    (s->segments[mid].first <= id ? lo : hi) = mid;
  }
  return s->segments[lo];
}

// Interleave a fresh anonymous mapping over the NUMA nodes with memory (best effort, like xtier/engine/memory.py for
// the pinned tables): the cache and the scales (DeepSeek: ~10 GB) would otherwise land on the node of the thread
// that touches them first, beside the engine's node-bound expert shards, which then may find no pages there.
static void interleave(void *addr, size_t length) {
  static const unsigned long mask = [] {
    unsigned long m = 0;
    if (FILE *f = std::fopen("/sys/devices/system/node/has_memory", "r")) {
      char text[256] = {0};
      const size_t n = std::fread(text, 1, sizeof(text) - 1, f);
      std::fclose(f);
      text[n] = 0;
      for (char *p = text; *p && *p != '\n';) {   // "0-7" or "0,2-3"
        char *end;
        const long lo = std::strtol(p, &end, 10);
        if (end == p) break;
        long hi = lo;
        if (*end == '-') hi = std::strtol(end + 1, &end, 10);
        for (long k = lo; k <= hi && k < 64; ++k) m |= 1ul << k;
        p = *end == ',' ? end + 1 : end;
      }
    }
    return m;
  }();
  if (mask) syscall(SYS_mbind, addr, length, 3 /* MPOL_INTERLEAVE */, &mask, 65ul, 0u);
}

static uint64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}

// Persistent reader threads (XTIER_ROWS_IO_THREADS, default 32): the O_DIRECT reads of one round run concurrently, so
// the drive sees real queue depth. The calling (CUDA callback) thread takes part as well. One round at a time.
struct IoPool {
  std::mutex job_lock, m;
  std::condition_variable start, finish;
  std::vector<std::thread> threads;
  uint64_t generation = 0;
  const int *fds = nullptr;
  const uint64_t *offsets = nullptr;
  const uint32_t *required = nullptr;
  uint8_t *pages = nullptr;
  size_t count = 0, active = 0;
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};

  void run_share() {
    for (size_t j; (j = next.fetch_add(1, std::memory_order_relaxed)) < count;) {
      ssize_t got;
      do { got = pread(fds[j], pages + j * kPage, kPage, offsets[j]); } while (got < 0 && errno == EINTR);
      if (got < 0 || uint64_t(got) < required[j]) failed.store(true, std::memory_order_relaxed);
    }
  }
  void worker() {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(m);
        start.wait(lock, [&] { return generation != seen; });
        seen = generation;
      }
      run_share();
      std::lock_guard<std::mutex> lock(m);
      if (--active == 0) finish.notify_one();
    }
  }
  IoPool() {
    const char *env = std::getenv("XTIER_ROWS_IO_THREADS");
    const int n = env ? std::atoi(env) : 32;
    for (int k = 0; k < std::max(0, n); ++k) threads.emplace_back([this] { worker(); });
    for (auto &t : threads) t.detach();
  }
  void read(const int *fds_, const uint64_t *offsets_, const uint32_t *required_, uint8_t *pages_, size_t count_) {
    if (count_ == 0) return;
    if (count_ == 1 || threads.empty()) {
      for (size_t j = 0; j < count_; ++j) {
        ssize_t got;
        do { got = pread(fds_[j], pages_ + j * kPage, kPage, offsets_[j]); } while (got < 0 && errno == EINTR);
        if (got < 0 || uint64_t(got) < required_[j]) fail("short or failed direct read");
      }
      return;
    }
    std::lock_guard<std::mutex> job(job_lock);
    {
      std::lock_guard<std::mutex> lock(m);
      fds = fds_; offsets = offsets_; required = required_; pages = pages_; count = count_;
      next.store(0, std::memory_order_relaxed);
      failed.store(false, std::memory_order_relaxed);
      active = threads.size();
      ++generation;
    }
    start.notify_all();
    run_share();
    std::unique_lock<std::mutex> lock(m);
    finish.wait(lock, [&] { return active == 0; });
    if (failed.load(std::memory_order_relaxed)) fail("short or failed direct read");
  }
};

struct PagePiece {
  uint64_t page_key;   // (uint64_t(file) << 52) | (base >> 12)
  uint8_t *dst;
  uint16_t delta;
  uint16_t take;
  bool operator<(const PagePiece &o) const { return page_key < o.page_key; }
};

static IoPool &io_pool() {
  static IoPool *pool = new IoPool();   // never destroyed: the threads are detached
  return *pool;
}

#ifdef XTIER_HAS_URING
// Multi-ring io_uring zero-copy READ_FIXED + IOSQE_FIXED_FILE reader pool:
// - 4 dedicated worker rings by default (XTIER_ROWS_URING_RINGS, 1..8), each initialized on its own thread with
//   COOP_TASKRUN | SINGLE_ISSUER | DEFER_TASKRUN and pinned to idle SMT siblings on 128-T NPS4 hosts.
// - Shares ONE 64 MiB (kBatchPages * kPage) page-aligned DMA buffer partitioned into disjoint per-ring registered
//   READ_FIXED slices (64 MiB total RLIMIT_MEMLOCK across all rings, ZERO extra memcpy!).
// - Registers open file descriptors via io_uring_register_files_sparse (64 slots) to eliminate fget/fput atomic
//   contention across rings, with synchronous unregister before close() in destroy().
// - Coalesces sorted contiguous 4 KiB pages on the same fd into up to 64 KiB (16-page) extents within each ring's slice.
// - Small decode batches (<= 64 pages) run on Ring 0 in a single submit_and_wait syscall (~75 us vs ~120 us pread).
// - Automatically falls back to IoPool (pread) if disabled (XTIER_ROWS_URING=0) or unsupported by kernel/memlock.
struct UringPool {
  static constexpr size_t kMaxExtentPages = 16;   // up to 64 KiB coalesced O_DIRECT read
  static constexpr size_t kRingDepth = 256;
  static constexpr size_t kFixedFiles = 64;

  struct Extent {
    int fd;
    int file_slot;   // >= 0: registered IOSQE_FIXED_FILE slot, -1: raw fd
    uint64_t offset;
    size_t first_page;
    uint32_t n_pages;
    uint32_t min_req;
  };

  struct Ring {
    io_uring ring{};
    uint8_t *slice_base = nullptr;
    size_t slice_bytes = 0;
    bool ring_ready = false;
    bool has_fixed_buf = false;
    bool has_fixed_files = false;
    int cpu = -1;
    int local_fds[kFixedFiles];
    uint64_t seen_file_gen = 0;

    std::mutex m;
    std::condition_variable cv;
    uint64_t gen = 0;
    std::atomic<uint64_t> gen_atomic{0};
    bool sync_files_only = false;
    const int *target_fds = nullptr;
    uint64_t target_file_gen = 0;
    const Extent *extents = nullptr;
    size_t lo = 0, hi = 0;
    uint8_t *pages = nullptr;
    const PagePiece *pieces = nullptr;
    const size_t *u_bounds = nullptr;
    std::atomic<bool> *failed = nullptr;
    std::atomic<size_t> *done_count = nullptr;
    std::mutex *done_m = nullptr;
    std::condition_variable *done_cv = nullptr;

    Ring() { std::fill(std::begin(local_fds), std::end(local_fds), -1); }
  };

  std::mutex job_lock;
  uint8_t *shared_buf = nullptr;
  size_t slice_pages = kBatchPages;
  Ring *caller_ring = nullptr;   // executes small decode batches (<=64 pages) directly on calling thread (0 wakeup!)
  std::vector<Ring *> rings;
  int target_fds[kFixedFiles];
  uint64_t file_gen = 0;
  bool available = false;

  static std::vector<int> parse_cpus(size_t n_rings) {
    std::vector<int> out;
    const char *env = std::getenv("XTIER_ROWS_URING_CPUS");
    if (env && *env) {
      const char *p = env;
      while (*p) {
        char *end = nullptr;
        long c = std::strtol(p, &end, 10);
        if (end == p) break;
        if (c >= 0 && c < CPU_SETSIZE) out.push_back(int(c));
        p = (*end == ',') ? (end + 1) : end;
      }
      return out;
    }
    const long nproc = sysconf(_SC_NPROCESSORS_ONLN);
    if (nproc == 128) {
      cpu_set_t allowed;
      CPU_ZERO(&allowed);
      if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        static constexpr int kIdleSmt[8] = {126, 127, 118, 119, 110, 111, 70, 71};
        for (int c : kIdleSmt) {
          if (CPU_ISSET(c, &allowed)) out.push_back(c);
          if (out.size() >= n_rings) break;
        }
      }
    }
    return out;
  }

  static void pin_current_thread(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  }

  static bool pread_extent(const Extent &e, uint8_t *dst) {
    const size_t total = size_t(e.n_pages) * kPage;
    size_t off = 0;
    while (off < e.min_req) {
      ssize_t got;
      do { got = pread(e.fd, dst + off, total - off, e.offset + off); } while (got < 0 && errno == EINTR);
      if (got <= 0) return false;
      off += size_t(got);
      if (off >= total) break;
    }
    return off >= e.min_req;
  }

  static bool init_one_ring(Ring &r, bool single_issuer = true) {
    io_uring_params params{};
    params.flags = IORING_SETUP_CQSIZE;
    params.cq_entries = kRingDepth * 2;
#ifdef IORING_SETUP_COOP_TASKRUN
    params.flags |= IORING_SETUP_COOP_TASKRUN;
#endif
#ifdef IORING_SETUP_SINGLE_ISSUER
    if (single_issuer) params.flags |= IORING_SETUP_SINGLE_ISSUER;
#else
    (void)single_issuer;
#endif
#ifdef IORING_SETUP_DEFER_TASKRUN
    if (single_issuer) params.flags |= IORING_SETUP_DEFER_TASKRUN;
#endif
    if (io_uring_queue_init_params(kRingDepth, &r.ring, &params) != 0) {
      if (io_uring_queue_init(kRingDepth, &r.ring, 0) != 0) return false;
    }
    r.ring_ready = true;
    iovec iov{r.slice_base, r.slice_bytes};
    if (io_uring_register_buffers(&r.ring, &iov, 1) == 0) {
      r.has_fixed_buf = true;
    }
    if (io_uring_register_files_sparse(&r.ring, unsigned(kFixedFiles)) == 0) {
      r.has_fixed_files = true;
    }
    return true;
  }

  static void sync_ring_files(Ring &r, const int *target, uint64_t gen) {
    if (!r.has_fixed_files || r.seen_file_gen == gen) return;
    for (size_t i = 0; i < kFixedFiles; ++i) {
      if (r.local_fds[i] != target[i]) {
        int val = target[i];
        if (io_uring_register_files_update(&r.ring, unsigned(i), &val, 1) == 1) {
          r.local_fds[i] = val;
        }
      }
    }
    r.seen_file_gen = gen;
  }

  static inline void scatter_extent(const Extent &e, const uint8_t *pages, const PagePiece *pieces,
                                    const size_t *u_bounds) {
    if (!pieces || !u_bounds) return;
    for (uint32_t k = 0; k < e.n_pages; ++k) {
      const size_t b = e.first_page + k;
      const uint8_t *page_ptr = pages + b * kPage;
      const size_t p0 = u_bounds[b], p1 = u_bounds[b + 1];
      for (size_t pi = p0; pi < p1; ++pi) {
        std::memcpy(pieces[pi].dst, page_ptr + pieces[pi].delta, pieces[pi].take);
      }
    }
  }

  static bool run_ring_slice(Ring &r, const Extent *extents, size_t lo, size_t hi, uint8_t *pages,
                             const PagePiece *pieces = nullptr, const size_t *u_bounds = nullptr) {
    if (lo >= hi) return true;
    const bool use_fixed_buf = r.has_fixed_buf && (pages == r.slice_base - (extents[lo].first_page * kPage -
                                                   size_t((pages + extents[lo].first_page * kPage) - r.slice_base)));
    (void)use_fixed_buf;
    size_t next = lo;
    size_t inflight = 0;
    bool ok = true;

    while (next < hi || inflight > 0) {
      while (next < hi && inflight < kRingDepth) {
        io_uring_sqe *sqe = io_uring_get_sqe(&r.ring);
        if (!sqe) break;
        const Extent &e = extents[next];
        uint8_t *dst = pages + e.first_page * kPage;
        const unsigned nbytes = unsigned(e.n_pages) * unsigned(kPage);
        const bool in_slice = r.has_fixed_buf && (dst >= r.slice_base) && (dst + nbytes <= r.slice_base + r.slice_bytes);
        const bool fixed_f = r.has_fixed_files && (e.file_slot >= 0) && (r.local_fds[e.file_slot] == e.fd);
        const int fd_arg = fixed_f ? e.file_slot : e.fd;
        if (in_slice) {
          io_uring_prep_read_fixed(sqe, fd_arg, dst, nbytes, e.offset, 0);
        } else {
          io_uring_prep_read(sqe, fd_arg, dst, nbytes, e.offset);
        }
        if (fixed_f) sqe->flags |= IOSQE_FIXED_FILE;
        io_uring_sqe_set_data64(sqe, uint64_t(next));
        ++next;
        ++inflight;
      }

      const unsigned wait_nr = (next >= hi)
          ? unsigned(inflight)
          : unsigned(std::min<size_t>(inflight, 64));
      int ret;
      do {
        ret = io_uring_submit_and_wait(&r.ring, wait_nr);
      } while (ret == -EINTR);
      if (ret < 0 && ret != -EAGAIN) {
        ok = false;
        while (inflight > 0) {
          io_uring_cqe *cqe = nullptr;
          if (io_uring_wait_cqe(&r.ring, &cqe) == 0 && cqe) {
            io_uring_cqe_seen(&r.ring, cqe);
            --inflight;
          } else {
            break;
          }
        }
        return false;
      }

      unsigned head = 0;
      unsigned seen = 0;
      io_uring_cqe *cqe = nullptr;
      io_uring_for_each_cqe(&r.ring, head, cqe) {
        const size_t idx = size_t(io_uring_cqe_get_data64(cqe));
        const int res = cqe->res;
        const Extent &e = extents[idx];
        if (res < 0 || size_t(res) < e.min_req) {
          if (!pread_extent(e, pages + e.first_page * kPage)) ok = false;
        }
        if (ok) scatter_extent(e, pages, pieces, u_bounds);
        --inflight;
        ++seen;
      }
      if (seen) io_uring_cq_advance(&r.ring, seen);
    }
    return ok;
  }

  static void worker_loop(Ring *r, std::atomic<int> *init_state) {
    if (r->cpu >= 0) pin_current_thread(r->cpu);
    std::memset(r->slice_base, 0, r->slice_bytes);
    const bool ready = init_one_ring(*r);
    init_state->store(ready ? 1 : -1, std::memory_order_release);
    if (!ready) return;

    uint64_t seen = 0;
    for (;;) {
      bool sync_only = false;
      const int *tfds = nullptr;
      uint64_t fgen = 0;
      const Extent *extents = nullptr;
      size_t lo = 0, hi = 0;
      uint8_t *pages = nullptr;
      const PagePiece *pieces = nullptr;
      const size_t *u_bounds = nullptr;
      std::atomic<bool> *failed = nullptr;
      std::atomic<size_t> *done_count = nullptr;
      std::mutex *done_m = nullptr;
      std::condition_variable *done_cv = nullptr;
      // Brief adaptive spin (~250 us) to catch back-to-back prefill rounds without paying C2 wakeup latency.
      for (int sp = 0; sp < 8000 && r->gen_atomic.load(std::memory_order_acquire) == seen; ++sp) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
      }
      {
        std::unique_lock<std::mutex> lk(r->m);
        r->cv.wait(lk, [&] { return r->gen != seen; });
        seen = r->gen;
        sync_only = r->sync_files_only;
        tfds = r->target_fds; fgen = r->target_file_gen;
        extents = r->extents; lo = r->lo; hi = r->hi; pages = r->pages; pieces = r->pieces; u_bounds = r->u_bounds;
        failed = r->failed; done_count = r->done_count; done_m = r->done_m; done_cv = r->done_cv;
      }
      if (tfds) sync_ring_files(*r, tfds, fgen);
      if (!sync_only && !run_ring_slice(*r, extents, lo, hi, pages, pieces, u_bounds)) {
        failed->store(true, std::memory_order_relaxed);
      }
      if (done_count->fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> dlk(*done_m);
        done_cv->notify_one();
      }
    }
  }

  UringPool() {
    std::fill(std::begin(target_fds), std::end(target_fds), -1);
    const char *en = std::getenv("XTIER_ROWS_URING");
    if (en && std::strcmp(en, "0") == 0) return;
    int nr = 4;
    if (const char *rn = std::getenv("XTIER_ROWS_URING_RINGS")) nr = std::max(1, std::min(8, std::atoi(rn)));
    // Round nr to a divisor of kBatchPages (16384 = 2^14) so every ring gets an equal page-aligned slice!
    int pow2 = 1;
    while (pow2 * 2 <= nr) pow2 *= 2;
    nr = pow2;   // 1, 2, 4, or 8
    slice_pages = kBatchPages / size_t(nr);
    const size_t slice_bytes = slice_pages * kPage;
    if (posix_memalign(reinterpret_cast<void **>(&shared_buf), kPage, kBatchPages * kPage) != 0) return;

    caller_ring = new Ring();
    caller_ring->slice_base = shared_buf;
    caller_ring->slice_bytes = slice_bytes;
    if (!init_one_ring(*caller_ring, /*single_issuer=*/false)) {
      delete caller_ring;
      caller_ring = nullptr;
    }

    std::vector<int> cpus = parse_cpus(size_t(nr));
    for (int i = 0; i < nr; ++i) {
      auto *r = new Ring();
      r->cpu = (size_t(i) < cpus.size()) ? cpus[i] : -1;
      r->slice_base = shared_buf + size_t(i) * slice_bytes;
      r->slice_bytes = slice_bytes;
      std::atomic<int> init_state{0};
      std::thread(worker_loop, r, &init_state).detach();
      while (init_state.load(std::memory_order_acquire) == 0) std::this_thread::yield();
      if (init_state.load(std::memory_order_acquire) > 0) {
        rings.push_back(r);
      } else {
        delete r;
        break;
      }
    }
    if (rings.size() == size_t(nr)) {
      available = true;
    } else {
      // Partial init: keep rings[0] only if ready, else disable cleanly.
      available = !rings.empty();
      if (available) slice_pages = kBatchPages;
    }
  }

  int ensure_fd_locked(int fd) {
    int free_slot = -1;
    for (size_t i = 0; i < kFixedFiles; ++i) {
      if (target_fds[i] == fd) return int(i);
      if (target_fds[i] == -1 && free_slot < 0) free_slot = int(i);
    }
    if (free_slot >= 0) {
      target_fds[free_slot] = fd;
      ++file_gen;
    }
    return free_slot;
  }

  void unregister_fds(const std::vector<int> &fds) {
    if (!available || fds.empty()) return;
    std::lock_guard<std::mutex> job(job_lock);
    bool changed = false;
    for (int fd : fds) {
      for (size_t i = 0; i < kFixedFiles; ++i) {
        if (target_fds[i] == fd) {
          target_fds[i] = -1;
          changed = true;
        }
      }
    }
    if (!changed) return;
    ++file_gen;
    if (caller_ring) sync_ring_files(*caller_ring, target_fds, file_gen);
    std::atomic<size_t> done_count{rings.size()};
    std::mutex done_m;
    std::condition_variable done_cv;
    for (Ring *ring : rings) {
      {
        std::lock_guard<std::mutex> lk(ring->m);
        ring->sync_files_only = true;
        ring->target_fds = target_fds;
        ring->target_file_gen = file_gen;
        ring->done_count = &done_count;
        ring->done_m = &done_m;
        ring->done_cv = &done_cv;
        ++ring->gen;
        ring->gen_atomic.store(ring->gen, std::memory_order_release);
      }
      ring->cv.notify_one();
    }
    for (int sp = 0; sp < 4000 && done_count.load(std::memory_order_acquire) > 0; ++sp) {
#if defined(__x86_64__) || defined(_M_X64)
      __builtin_ia32_pause();
#endif
    }
    if (done_count.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> dlk(done_m);
      done_cv.wait(dlk, [&] { return done_count.load(std::memory_order_acquire) == 0; });
    }
  }

  // Reads count_ (<= kBatchPages) pages into `dst_pages` (when dst_pages == shared_buf, uses zero-copy READ_FIXED!).
  void read(const int *fds_, const uint64_t *offsets_, const uint32_t *required_, uint8_t *dst_pages, size_t count_,
            const PagePiece *pieces = nullptr, const size_t *u_bounds = nullptr) {
    if (count_ == 0) return;
    std::lock_guard<std::mutex> job(job_lock);
    const size_t nr = rings.size();
    const size_t sp = slice_pages;
    static thread_local std::vector<Extent> extents;
    extents.clear();
    extents.reserve(count_);

    // Build per-ring extent ranges without crossing slice_pages boundaries so every extent stays inside its ring's
    // registered READ_FIXED slice!
    size_t r_lo[8] = {}, r_hi[8] = {};
    const bool use_parallel = (nr > 1 && count_ > 64);
    const size_t active_rings = use_parallel ? nr : 1;
    const size_t pages_per_ring = use_parallel ? std::max<size_t>(1, (count_ + nr - 1) / nr) : count_;

    for (size_t r = 0; r < active_rings; ++r) {
      r_lo[r] = extents.size();
      size_t p_lo, p_hi;
      if (!use_parallel) {
        p_lo = 0; p_hi = count_;
      } else if (count_ > sp) {
        // Large batch (> 4096 pages): align slices to [r * sp, (r+1) * sp) so every ring writes into its own
        // registered READ_FIXED slice!
        p_lo = std::min(count_, r * sp);
        p_hi = std::min(count_, (r + 1) * sp);
      } else {
        // Medium batch (65..4096 pages): split evenly across rings (falls back to prep_read if outside ring's slice).
        p_lo = std::min(count_, r * pages_per_ring);
        p_hi = std::min(count_, (r + 1) * pages_per_ring);
      }
      for (size_t j = p_lo; j < p_hi;) {
        const int fd = fds_[j];
        const int fslot = ensure_fd_locked(fd);
        const uint64_t base = offsets_[j];
        size_t k = j + 1;
        while (k < p_hi && (k - j) < kMaxExtentPages && fds_[k] == fd &&
               offsets_[k] == base + uint64_t(k - j) * kPage) {
          ++k;
        }
        const uint32_t np = uint32_t(k - j);
        const uint32_t min_req = (np - 1) * uint32_t(kPage) + required_[k - 1];
        extents.push_back({fd, fslot, base, j, np, min_req});
        j = k;
      }
      r_hi[r] = extents.size();
    }

    if (!use_parallel && caller_ring && r_hi[0] > r_lo[0]) {
      sync_ring_files(*caller_ring, target_fds, file_gen);
      if (!run_ring_slice(*caller_ring, extents.data(), r_lo[0], r_hi[0], dst_pages, pieces, u_bounds)) {
        fail("short or failed io_uring read");
      }
      return;
    }

    size_t dispatched = 0;
    for (size_t r = 0; r < active_rings; ++r) if (r_hi[r] > r_lo[r]) ++dispatched;
    if (dispatched == 0) return;

    std::atomic<bool> failed{false};
    std::atomic<size_t> done_count{dispatched};
    std::mutex done_m;
    std::condition_variable done_cv;
    for (size_t r = 0; r < active_rings; ++r) {
      if (r_hi[r] <= r_lo[r]) continue;
      Ring *ring = rings[r];
      {
        std::lock_guard<std::mutex> lk(ring->m);
        ring->sync_files_only = false;
        ring->target_fds = target_fds;
        ring->target_file_gen = file_gen;
        ring->extents = extents.data();
        ring->lo = r_lo[r];
        ring->hi = r_hi[r];
        ring->pages = dst_pages;
        ring->pieces = pieces;
        ring->u_bounds = u_bounds;
        ring->failed = &failed;
        ring->done_count = &done_count;
        ring->done_m = &done_m;
        ring->done_cv = &done_cv;
        ++ring->gen;
        ring->gen_atomic.store(ring->gen, std::memory_order_release);
      }
      ring->cv.notify_one();
    }
    if (done_count.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> dlk(done_m);
      done_cv.wait(dlk, [&] { return done_count.load(std::memory_order_acquire) == 0; });
    }
    if (failed.load(std::memory_order_relaxed)) fail("short or failed io_uring read");
  }
};

static UringPool &uring_pool() {
  static UringPool *pool = new UringPool();   // never destroyed: worker threads are detached
  return *pool;
}
#endif

static uint8_t *dispatch_direct_read(const int *fds, const uint64_t *offsets, const uint32_t *required,
                                     uint8_t *fallback_pages, size_t count,
                                     const PagePiece *pieces = nullptr, const size_t *u_bounds = nullptr,
                                     bool *scattered_out = nullptr) {
#ifdef XTIER_HAS_URING
  if (uring_pool().available && count <= kBatchPages) {
    uint8_t *buf = uring_pool().shared_buf;
    uring_pool().read(fds, offsets, required, buf, count, pieces, u_bounds);
    if (scattered_out) *scattered_out = (pieces != nullptr && u_bounds != nullptr);
    return buf;
  }
#endif
  io_pool().read(fds, offsets, required, fallback_pages, count);
  if (scattered_out) *scattered_out = false;
  return fallback_pages;
}

// Copy `length` bytes at file offset `offset` out of the consecutive read buffers from `page` on.
static void copy_pages(const Store *s, uint32_t page, uint64_t offset, uint8_t *out, size_t length) {
  size_t delta = offset & (kPage - 1);
  while (length) {
    const size_t take = std::min(length, kPage - delta);
    std::memcpy(out, s->pages + size_t(page) * kPage + delta, take);
    out += take; length -= take; delta = 0; ++page;
  }
}

static inline uint64_t mix64(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// W-TinyLFU frequency sketch: first half of s->cms is a 4-stripe u8 Count-Min Sketch;
// second half is a 4-hash 1-bit Doorkeeper Bloom filter so 1-hit prefill scans never pollute or age hot counts.
static inline void cms_observe(Store *s, uint64_t h) {
  if (!s->cms) return;
  const size_t half = s->cms_bytes >> 1;
  auto *dk = reinterpret_cast<uint64_t *>(s->cms + half);
  const size_t dk_bits = half * 8, dk_mask = dk_bits - 1;
  const uint64_t dh = mix64(h ^ 0x9e3779b97f4a7c15ull);
  bool seen_all = true;
  for (int i = 0; i < 4; ++i) {
    const size_t bit = size_t(dh >> (i * 16)) & dk_mask;
    const uint64_t m = 1ull << (bit & 63);
    if (!(dk[bit >> 6] & m)) {
      dk[bit >> 6] |= m;
      seen_all = false;
    }
  }
  if (!seen_all) {
    if (++s->dk_samples >= half * 2) {
      std::memset(dk, 0, half);
      s->dk_samples = 0;
    }
    return;
  }
  if (++s->cms_samples >= half * 2) {
    auto *w = reinterpret_cast<uint64_t *>(s->cms);
    const size_t nw = half / sizeof(uint64_t);
    for (size_t i = 0; i < nw; ++i) w[i] = (w[i] >> 1) & 0x7f7f7f7f7f7f7f7full;
    std::memset(dk, 0, half);
    s->cms_samples = 0;
    s->dk_samples = 0;
  }
  const size_t q = half >> 2, mask = q - 1;
  for (int i = 0; i < 4; ++i) {
    uint8_t &c = s->cms[i * q + (size_t(h >> (i * 16)) & mask)];
    if (c < 254) ++c;
  }
}

static inline uint16_t cms_estimate(const Store *s, uint64_t h) {
  if (!s->cms) return 1;
  const size_t half = s->cms_bytes >> 1;
  const auto *dk = reinterpret_cast<const uint64_t *>(s->cms + half);
  const size_t dk_mask = half * 8 - 1;
  const uint64_t dh = mix64(h ^ 0x9e3779b97f4a7c15ull);
  uint16_t bonus = 1;
  for (int i = 0; i < 4; ++i) {
    const size_t bit = size_t(dh >> (i * 16)) & dk_mask;
    if (!(dk[bit >> 6] & (1ull << (bit & 63)))) { bonus = 0; break; }
  }
  const size_t q = half >> 2, mask = q - 1;
  uint8_t m = 255;
  for (int i = 0; i < 4; ++i) {
    const uint8_t c = s->cms[i * q + (size_t(h >> (i * 16)) & mask)];
    if (c < m) m = c;
  }
  return uint16_t(m) + bonus;
}

static inline bool slot_pinned(const Store *s, uint64_t stamp) {
  return (stamp & kPinned) && ((s->clock - (stamp & kClockMask)) < s->slots);
}

static inline bool cache_hit(Store *s, uint64_t id, uint8_t *row, uint8_t *scales) {
  if (!s->slots) return false;
  const uint64_t h = mix64(id);
  cms_observe(s, h);
  const uint64_t base = (h % s->sets) * s->ways, key = id + 1;
  for (uint64_t w = 0; w < s->ways; ++w) {
    const uint64_t slot = base + w;
    if (s->keys[slot] == key) {
      std::memcpy(row, s->cache + slot * s->entry, s->row_bytes);
      if (s->scale_bytes) std::memcpy(scales, s->cache + slot * s->entry + s->row_bytes, s->scale_bytes);
      s->stamps[slot] = (++s->clock) & kClockMask;
      return true;
    }
  }
  return false;
}

static inline void cache_insert(Store *s, uint64_t id, const uint8_t *row, const uint8_t *scales) {
  if (!s->slots) return;
  const uint64_t h = mix64(id), base = (h % s->sets) * s->ways, key = id + 1;
  for (uint64_t w = 0; w < s->ways; ++w) {
    const uint64_t slot = base + w;
    if (s->keys[slot] == key) {
      s->stamps[slot] = (++s->clock) & kClockMask;
      return;
    }
  }
  for (uint64_t w = 0; w < s->ways; ++w) {
    const uint64_t slot = base + w;
    if (s->keys[slot] == 0) {
      std::memcpy(s->cache + slot * s->entry, row, s->row_bytes);
      if (s->scale_bytes) std::memcpy(s->cache + slot * s->entry + s->row_bytes, scales, s->scale_bytes);
      s->keys[slot] = key;
      s->stamps[slot] = (++s->clock) & kClockMask;
      return;
    }
  }
  uint64_t victim = base, best_age = UINT64_MAX;
  bool found_unpinned = false;
  for (uint64_t w = 0; w < s->ways; ++w) {
    const uint64_t slot = base + w, st = s->stamps[slot], ts = st & kClockMask;
    const bool pinned = slot_pinned(s, st);
    if (found_unpinned && pinned) continue;
    if ((!found_unpinned && !pinned) || ts < best_age) {
      victim = slot;
      best_age = ts;
      if (!pinned) found_unpinned = true;
    }
  }
  if (!found_unpinned) return;
  const uint16_t nf = cms_estimate(s, h), vf = cms_estimate(s, mix64(s->keys[victim] - 1));
  if (nf < vf || (vf >= 2 && nf == vf)) return;
  std::memcpy(s->cache + victim * s->entry, row, s->row_bytes);
  if (s->scale_bytes) std::memcpy(s->cache + victim * s->entry + s->row_bytes, scales, s->scale_bytes);
  s->keys[victim] = key;
  s->stamps[victim] = (++s->clock) & kClockMask;
}

struct LegacyMiss { uint64_t index, id, weight_offset, scale_offset; uint32_t weight_page, scale_page; };

static void lookup_direct_legacy(Work *work) {
  Store *s = work->store;
  static thread_local std::vector<int> fds(kLegacyBatchPages);
  static thread_local std::vector<uint64_t> offsets(kLegacyBatchPages);
  static thread_local std::vector<uint32_t> required(kLegacyBatchPages);
  static thread_local std::vector<LegacyMiss> misses(kLegacyBatchPages);
  const uint64_t W = s->row_bytes, SB = s->scale_bytes;
  const bool read_scales = SB && !s->scale_data;
  const size_t need = W / kPage + 2 + (read_scales ? SB / kPage + 2 : 0);
  if (need > kLegacyBatchPages) fail("row wider than a read round");
  size_t pages = 0, miss_count = 0;
  auto add_pages = [&](int fd, uint64_t offset, size_t length) {
    const uint32_t first = uint32_t(pages);
    uint64_t base = offset & ~uint64_t(kPage - 1);
    size_t left = (offset - base) + length;
    while (left) {
      const size_t take = std::min(left, kPage);
      fds[pages] = fd; offsets[pages] = base; required[pages] = uint32_t(take);
      ++pages; base += kPage; left -= take;
    }
    return first;
  };
  auto flush = [&] {
    if (pages) {
      uint8_t *rbuf = dispatch_direct_read(fds.data(), offsets.data(), required.data(), s->pages, pages);
      if (rbuf != s->pages) std::memcpy(s->pages, rbuf, pages * kPage);
      s->reads.fetch_add(pages, std::memory_order_relaxed);
      s->batches.fetch_add(1, std::memory_order_relaxed);
      if (pages > s->peak_pages.load(std::memory_order_relaxed)) s->peak_pages.store(pages, std::memory_order_relaxed);
    }
    for (size_t k = 0; k < miss_count; ++k) {
      const LegacyMiss &m = misses[k];
      uint8_t *row = work->weights + m.index * W, *scales = SB ? work->scales + m.index * SB : nullptr;
      copy_pages(s, m.weight_page, m.weight_offset, row, W);
      if (SB) {
        if (s->scale_data) std::memcpy(scales, s->scale_data + (m.id - s->scale_row_lo) * SB, SB);
        else copy_pages(s, m.scale_page, m.scale_offset, scales, SB);
      }
      cache_insert(s, m.id, row, scales);
    }
    pages = miss_count = 0;
  };
  for (uint64_t i = 0; i < work->count; ++i) {
    const int64_t id = work->ids[i];
    if (id < 0 || uint64_t(id) >= s->rows) fail("row id out of bounds");
    uint8_t *row = work->weights + i * W;
    if (uint64_t(id) < s->row_lo || uint64_t(id) >= s->row_hi) {
      std::memset(row, 0, W);
      if (SB) std::memset(work->scales + i * SB, 0, SB);
      continue;
    }
    if (cache_hit(s, uint64_t(id), row, SB ? work->scales + i * SB : nullptr)) {
      s->hits.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if (pages + need > kLegacyBatchPages || miss_count == kLegacyBatchPages) flush();
    const Segment &g = segment_of(s, uint64_t(id));
    const uint64_t r = uint64_t(id) - g.first;
    LegacyMiss m{i, uint64_t(id), g.weight_offset + r * W, g.scale_offset + r * SB, 0, 0};
    m.weight_page = add_pages(s->fds[g.file], m.weight_offset, W);
    if (read_scales) m.scale_page = add_pages(s->fds[g.file], m.scale_offset, SB);
    misses[miss_count++] = m;
    s->misses.fetch_add(1, std::memory_order_relaxed);
  }
  flush();
}

struct MissItem {
  uint64_t out_idx;
  uint64_t id;
  uint64_t w_off;
  uint64_t s_off;
  int file;
};

struct DupItem {
  uint64_t dst_idx;
  uint64_t src_idx;
};


struct SeenTable {
  std::vector<uint64_t> keys;
  std::vector<uint64_t> vals;
  std::vector<uint32_t> gens;
  uint32_t gen = 1;

  void reset(size_t max_items) {
    size_t cap = 256;
    while (cap < max_items * 2) cap <<= 1;
    if (keys.size() < cap) {
      keys.assign(cap, 0);
      vals.assign(cap, 0);
      gens.assign(cap, 0);
      gen = 1;
    } else if (++gen == 0) {
      std::fill(gens.begin(), gens.end(), 0);
      gen = 1;
    }
  }

  bool contains(uint64_t key) const {
    if (keys.empty()) return false;
    const size_t mask = keys.size() - 1;
    for (size_t h = (key * 11400714819323198485ull) & mask;; h = (h + 1) & mask) {
      if (gens[h] != gen) return false;
      if (keys[h] == key) return true;
    }
  }

  bool find_or_insert(uint64_t key, uint64_t val_new, uint64_t *existing) {
    const size_t mask = keys.size() - 1;
    size_t h = (key * 11400714819323198485ull) & mask;
    for (;;) {
      if (gens[h] != gen) {
        gens[h] = gen;
        keys[h] = key;
        vals[h] = val_new;
        return false;
      }
      if (keys[h] == key) {
        if (existing) *existing = vals[h];
        return true;
      }
      h = (h + 1) & mask;
    }
  }
};

static void emit_pieces_into(std::vector<PagePiece> &pieces, int file, uint64_t offset, size_t length, uint8_t *dst) {
  uint64_t cur_off = offset;
  size_t left = length;
  uint8_t *cur_dst = dst;
  while (left) {
    const uint64_t base = cur_off & ~uint64_t(kPage - 1);
    const size_t delta = size_t(cur_off - base);
    const size_t take = std::min(left, kPage - delta);
    const uint64_t key = (uint64_t(uint32_t(file)) << 52) | (base >> 12);
    pieces.push_back({key, cur_dst, uint16_t(delta), uint16_t(take)});
    cur_off += take;
    cur_dst += take;
    left -= take;
  }
}

static void read_sorted_pieces(Store *s, std::vector<PagePiece> &pieces) {
  if (pieces.empty()) return;
  static thread_local std::vector<int> u_fds;
  static thread_local std::vector<uint64_t> u_offsets;
  static thread_local std::vector<uint32_t> u_required;
  static thread_local std::vector<size_t> u_bounds;

  std::sort(pieces.begin(), pieces.end());

  u_fds.clear();
  u_offsets.clear();
  u_required.clear();
  u_bounds.clear();
  const size_t np = pieces.size();
  u_bounds.push_back(0);
  for (size_t p = 0; p < np;) {
    const uint64_t key = pieces[p].page_key;
    const int file = int(key >> 52);
    const uint64_t base = (key & ((1ull << 52) - 1)) << 12;
    uint32_t req = 0;
    size_t q = p;
    while (q < np && pieces[q].page_key == key) {
      const uint32_t end = uint32_t(pieces[q].delta) + uint32_t(pieces[q].take);
      if (end > req) req = end;
      ++q;
    }
    u_fds.push_back(s->fds[file]);
    u_offsets.push_back(base);
    u_required.push_back(req);
    u_bounds.push_back(q);
    p = q;
  }

  const size_t total_pages = u_fds.size();
  for (size_t u0 = 0; u0 < total_pages; u0 += kBatchPages) {
    const size_t batch_n = std::min(kBatchPages, total_pages - u0);
    bool scattered = false;
    uint8_t *rbuf = dispatch_direct_read(u_fds.data() + u0, u_offsets.data() + u0, u_required.data() + u0,
                                         s->pages, batch_n, pieces.data(), u_bounds.data() + u0, &scattered);
    s->reads.fetch_add(batch_n, std::memory_order_relaxed);
    s->batches.fetch_add(1, std::memory_order_relaxed);
    if (batch_n > s->peak_pages.load(std::memory_order_relaxed))
      s->peak_pages.store(batch_n, std::memory_order_relaxed);
    if (!scattered) {
      for (size_t b = 0; b < batch_n; ++b) {
        const uint8_t *page_ptr = rbuf + b * kPage;
        const size_t p0 = u_bounds[u0 + b], p1 = u_bounds[u0 + b + 1];
        for (size_t p = p0; p < p1; ++p) {
          std::memcpy(pieces[p].dst, page_ptr + pieces[p].delta, pieces[p].take);
        }
      }
    }
  }
}

static void lookup_direct(Work *work) {
  Store *s = work->store;
  std::lock_guard<std::mutex> guard(s->batch_lock);
  const char *leg = std::getenv("XTIER_ROWS_LEGACY");
  if (leg && std::strcmp(leg, "1") == 0) {
    lookup_direct_legacy(work);
    return;
  }
  const uint64_t W = s->row_bytes, SB = s->scale_bytes;
  const bool read_scales = SB && !s->scale_data;
  static thread_local std::vector<MissItem> miss_list;
  static thread_local std::vector<DupItem> dup_list;
  static thread_local std::vector<PagePiece> pieces;
  static thread_local SeenTable seen;

  miss_list.clear();
  dup_list.clear();
  seen.reset(work->count);
  uint64_t hits_local = 0;
  for (uint64_t i = 0; i < work->count; ++i) {
    const int64_t id = work->ids[i];
    if (id < 0 || uint64_t(id) >= s->rows) fail("row id out of bounds");
    uint8_t *row = work->weights + i * W;
    if (uint64_t(id) < s->row_lo || uint64_t(id) >= s->row_hi) {
      std::memset(row, 0, W);
      if (SB) std::memset(work->scales + i * SB, 0, SB);
      continue;
    }
    if (cache_hit(s, uint64_t(id), row, SB ? work->scales + i * SB : nullptr)) {
      ++hits_local;
      continue;
    }
    uint64_t first_idx = 0;
    if (seen.find_or_insert(uint64_t(id) + 1, i, &first_idx)) {
      dup_list.push_back({i, first_idx});
      ++hits_local;
      continue;
    }
    const Segment &g = segment_of(s, uint64_t(id));
    if (g.file >= 4096) fail("too many segment files for page key");
    const uint64_t r = uint64_t(id) - g.first;
    miss_list.push_back({i, uint64_t(id), g.weight_offset + r * W, g.scale_offset + r * SB, g.file});
  }
  if (hits_local) s->hits.fetch_add(hits_local, std::memory_order_relaxed);
  if (miss_list.empty()) return;
  s->misses.fetch_add(miss_list.size(), std::memory_order_relaxed);

  pieces.clear();
  pieces.reserve(miss_list.size() * (read_scales ? 2 : 1) + 16);
  for (const MissItem &m : miss_list) {
    emit_pieces_into(pieces, m.file, m.w_off, W, work->weights + m.out_idx * W);
    if (SB) {
      uint8_t *scales = work->scales + m.out_idx * SB;
      if (s->scale_data) std::memcpy(scales, s->scale_data + (m.id - s->scale_row_lo) * SB, SB);
      else emit_pieces_into(pieces, m.file, m.s_off, SB, scales);
    }
  }

  read_sorted_pieces(s, pieces);

  for (const DupItem &d : dup_list) {
    std::memcpy(work->weights + d.dst_idx * W, work->weights + d.src_idx * W, W);
    if (SB) std::memcpy(work->scales + d.dst_idx * SB, work->scales + d.src_idx * SB, SB);
  }

  if (s->slots) {
    for (const MissItem &m : miss_list)
      cache_insert(s, m.id, work->weights + m.out_idx * W, SB ? work->scales + m.out_idx * SB : nullptr);
  }
}

static void lookup_resident(Work *work) {
  const Store *s = work->store;
  const uint64_t W = s->row_bytes, SB = s->scale_bytes;
  for (uint64_t i = 0; i < work->count; ++i) {
    const int64_t id = work->ids[i];
    if (id < 0 || uint64_t(id) >= s->rows) fail("row id out of bounds");
    uint8_t *row = work->weights + i * W, *scales = SB ? work->scales + i * SB : nullptr;
    if (uint64_t(id) < s->row_lo || uint64_t(id) >= s->row_hi) {
      std::memset(row, 0, W);
      if (SB) std::memset(scales, 0, SB);
      continue;
    }
    const Segment &g = segment_of(s, uint64_t(id));
    const uint64_t r = uint64_t(id) - g.first;
    const uint8_t *map = s->maps[g.file];
    std::memcpy(row, map + g.weight_offset + r * W, W);
    if (SB) std::memcpy(scales, map + g.scale_offset + r * SB, SB);
  }
}

static void destroy(Store *s) {
#ifdef XTIER_HAS_URING
  if (!s->ram && !s->fds.empty() && uring_pool().available) uring_pool().unregister_fds(s->fds);
#endif
  for (size_t k = 0; k < s->fds.size(); ++k) {
    if (s->maps[k]) munmap(s->maps[k], s->sizes[k]);
    close(s->fds[k]);
  }
  if (s->cache) munmap(s->cache, s->slots * s->entry);
  if (s->keys) munmap(s->keys, s->slots * sizeof(uint64_t));
  if (s->stamps) munmap(s->stamps, s->slots * sizeof(uint64_t));
  if (s->cms) munmap(s->cms, s->cms_bytes);
  if (s->scale_data) munmap(s->scale_data, s->scale_allocation);
  std::free(s->pages);
  delete s;
}

static int open_file(Store *s, const char *path) {
  for (size_t k = 0; k < s->paths.size(); ++k)
    if (s->paths[k] == path) return int(k);
  const int fd = open(path, O_RDONLY | O_CLOEXEC | (s->ram ? 0 : O_DIRECT));
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st)) {
    const int error = errno;
    close(fd);
    errno = error;
    return -1;
  }
  s->paths.emplace_back(path);
  s->fds.push_back(fd);
  s->sizes.push_back(size_t(st.st_size));
  s->maps.push_back(nullptr);
  return int(s->fds.size() - 1);
}

static Store *give_up(Store *s, int error) {
  destroy(s);
  errno = error;
  return nullptr;
}

// One table of `nseg` segments in global row order: segment k has seg_rows[k] rows of row_bytes bytes at
// weight_offsets[k] of paths[k] and, when scale_bytes > 0, their scale bytes at scale_offsets[k]. cache_bytes bounds
// the row cache (entries plus keys). Returns nullptr with errno on failure.
XTIER_API Store *xtier_rows_open(uint64_t nseg, const char *const *paths, const uint64_t *seg_rows,
                                 const uint64_t *weight_offsets, const uint64_t *scale_offsets, uint64_t row_bytes,
                                 uint64_t scale_bytes, uint64_t cache_bytes) {
  if (!nseg || !row_bytes) {
    errno = EINVAL;
    return nullptr;
  }
  auto *s = new Store;
  const char *mode = std::getenv("XTIER_ROWS_MODE");
  s->ram = mode && std::strcmp(mode, "ram") == 0;
  s->row_bytes = row_bytes; s->scale_bytes = scale_bytes; s->entry = row_bytes + scale_bytes;
  for (uint64_t k = 0; k < nseg; ++k) {
    const int file = open_file(s, paths[k]);
    if (file < 0) return give_up(s, errno);
    const uint64_t size = s->sizes[file], n = seg_rows[k];
    const bool fits = weight_offsets[k] <= size && n <= (size - weight_offsets[k]) / row_bytes &&
                      (!scale_bytes || (scale_offsets[k] <= size && n <= (size - scale_offsets[k]) / scale_bytes));
    if (!fits) return give_up(s, ERANGE);
    s->segments.push_back({file, s->rows, n, weight_offsets[k], scale_bytes ? scale_offsets[k] : 0});
    s->rows += n;
  }
  s->uniform = s->segments[0].rows;
  for (size_t k = 0; k + 1 < s->segments.size(); ++k)
    if (s->segments[k].rows != s->uniform) s->uniform = 0;
  s->row_hi = s->rows;
  if (s->ram) {
    for (size_t k = 0; k < s->fds.size(); ++k) {
      void *map = mmap(nullptr, s->sizes[k], PROT_READ, MAP_SHARED | MAP_POPULATE, s->fds[k], 0);
      if (map == MAP_FAILED) return give_up(s, errno);
      s->maps[k] = static_cast<uint8_t *>(map);
      if (mlock(map, s->sizes[k])) return give_up(s, errno);   // needs the memlock limit and the RAM
    }
    return s;
  }
  if (posix_memalign(reinterpret_cast<void **>(&s->pages), kPage, kBatchPages * kPage)) return give_up(s, ENOMEM);
#ifdef XTIER_HAS_URING
  (void)uring_pool();
#endif
  const uint64_t per_slot = s->entry + 2 * sizeof(uint64_t);
  if (cache_bytes >= per_slot) {
    size_t hist = 4096;
    const uint64_t target_hist = std::min<uint64_t>(4u << 20, cache_bytes / 32);
    while (hist < target_hist) hist <<= 1;
    const uint64_t rem = cache_bytes > hist + per_slot ? cache_bytes - hist : cache_bytes;
    const uint64_t raw_slots = rem / per_slot;
    s->ways = raw_slots >= kWays ? kWays : 1;
    s->sets = raw_slots / s->ways;
    s->slots = s->sets * s->ways;
    if (s->slots) s->cms_bytes = hist;
  }
  if (s->slots) {
    void *cache = mmap(nullptr, s->slots * s->entry, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void *keys = mmap(nullptr, s->slots * sizeof(uint64_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void *stamps = mmap(nullptr, s->slots * sizeof(uint64_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void *cms = mmap(nullptr, s->cms_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    s->cache = cache == MAP_FAILED ? nullptr : static_cast<uint8_t *>(cache);
    s->keys = keys == MAP_FAILED ? nullptr : static_cast<uint64_t *>(keys);
    s->stamps = stamps == MAP_FAILED ? nullptr : static_cast<uint64_t *>(stamps);
    s->cms = cms == MAP_FAILED ? nullptr : static_cast<uint8_t *>(cms);
    if (!s->cache || !s->keys || !s->stamps || !s->cms) return give_up(s, ENOMEM);
    interleave(s->cache, s->slots * s->entry);
    interleave(s->keys, s->slots * sizeof(uint64_t));
    interleave(s->stamps, s->slots * sizeof(uint64_t));
    interleave(s->cms, s->cms_bytes);
  }
  return s;
}

// Time spent inside the host function (cache, reads, copies); the GPU-visible gap minus this is the dispatch latency.
XTIER_API void xtier_rows_lookup(void *opaque) {
  const uint64_t start = now_ns();
  auto *work = static_cast<Work *>(opaque);
  Store *s = work->store;
  if (s->ram) lookup_resident(work);
  else lookup_direct(work);
  const uint64_t took = now_ns() - start;
  s->lookup_ns.fetch_add(took, std::memory_order_relaxed);
  s->lookups.fetch_add(1, std::memory_order_relaxed);
  uint64_t seen = s->lookup_max_ns.load(std::memory_order_relaxed);
  while (took > seen && !s->lookup_max_ns.compare_exchange_weak(seen, took)) {}
}

static void prefetch_locked(Store *s, const int64_t *ids, uint64_t count) {
  const uint64_t W = s->row_bytes, SB = s->scale_bytes;
  static thread_local SeenTable seen_slots;
  static thread_local std::vector<std::pair<uint64_t, uint64_t>> fill_slots;   // (slot, id)
  static thread_local std::vector<PagePiece> pieces;

  seen_slots.reset(count);
  fill_slots.clear();
  pieces.clear();
  static thread_local SeenTable seen_ids;
  seen_ids.reset(count);
  for (uint64_t rev = count; rev > 0; --rev) {
    const int64_t id = ids[rev - 1];
    if (id < 0 || uint64_t(id) >= s->rows) continue;
    const uint64_t uid = uint64_t(id);
    if (uid < s->row_lo || uid >= s->row_hi) continue;
    const uint64_t h = mix64(uid), base = (h % s->sets) * s->ways, key = uid + 1;
    cms_observe(s, h);
    if (seen_ids.find_or_insert(key, 1, nullptr)) continue;
    bool present = false;
    for (uint64_t w = 0; w < s->ways; ++w) {
      if (s->keys[base + w] == key) {
        s->stamps[base + w] = ((++s->clock) & kClockMask) | kPinned;
        seen_slots.find_or_insert(base + w + 1, uid, nullptr);
        present = true;
        break;
      }
    }
    if (present) continue;
    uint64_t slot = UINT64_MAX, best_age = UINT64_MAX;
    for (uint64_t w = 0; w < s->ways; ++w) {
      const uint64_t cand = base + w;
      if (seen_slots.contains(cand + 1)) continue;
      if (s->keys[cand] == 0) { slot = cand; break; }
      const uint64_t st = s->stamps[cand];
      if (!slot_pinned(s, st) && (st & kClockMask) < best_age &&
          cms_estimate(s, h) >= cms_estimate(s, mix64(s->keys[cand] - 1))) {
        slot = cand;
        best_age = st & kClockMask;
      }
    }
    if (slot == UINT64_MAX) continue;
    seen_slots.find_or_insert(slot + 1, uid, nullptr);
    const Segment &g = segment_of(s, uid);
    if (g.file >= 4096) continue;
    const uint64_t r = uid - g.first;
    s->keys[slot] = 0;   // invalidate until read completes
    uint8_t *dst = s->cache + slot * s->entry;
    emit_pieces_into(pieces, g.file, g.weight_offset + r * W, W, dst);
    if (SB) {
      if (s->scale_data) std::memcpy(dst + W, s->scale_data + (uid - s->scale_row_lo) * SB, SB);
      else emit_pieces_into(pieces, g.file, g.scale_offset + r * SB, SB, dst + W);
    }
    fill_slots.emplace_back(slot, uid);
  }
  if (fill_slots.empty()) return;
  read_sorted_pieces(s, pieces);
  for (const auto &kv : fill_slots) {
    s->keys[kv.first] = kv.second + 1;
    s->stamps[kv.first] = ((++s->clock) & kClockMask) | kPinned;
  }
}

// Warm `s->cache` for `ids[0..count)` on a background thread without output buffers (cross-chunk Engram lookahead).
XTIER_API void xtier_rows_prefetch(Store *s, const int64_t *ids, uint64_t count) {
  if (!s || s->ram || !s->slots || count == 0) return;
  std::lock_guard<std::mutex> guard(s->batch_lock);
  prefetch_locked(s, ids, count);
}

// Non-blocking advisory prefetch for decode Draft-Time Engram hints: skips immediately if a GPU lookup holds batch_lock.
XTIER_API int xtier_rows_prefetch_try(Store *s, const int64_t *ids, uint64_t count) {
  if (!s || s->ram || !s->slots || count == 0) return 0;
  std::unique_lock<std::mutex> guard(s->batch_lock, std::try_to_lock);
  if (!guard.owns_lock()) return 0;
  prefetch_locked(s, ids, count);
  return 1;
}

XTIER_API int xtier_rows_backend(Store *s) {
  if (s && s->ram) return 2;
#ifdef XTIER_HAS_URING
  return uring_pool().available ? 1 : 0;
#else
  return 0;
#endif
}

// Reads the scales of the owned rows [row_lo, row_hi) into memory (the whole table on one GPU; a TP rank never looks
// up other rows), so a miss reads only its row. Returns 0, or -1 with errno.
XTIER_API int xtier_rows_preload_scales(Store *s) {
  std::lock_guard<std::mutex> guard(s->batch_lock);
  const uint64_t SB = s->scale_bytes, lo = s->row_lo, hi = s->row_hi;
  if (!SB || s->scale_data || s->ram) return 0;
  const size_t allocation = std::max(((hi - lo) * SB + kPage - 1) & ~(kPage - 1), kPage);
  void *memory = mmap(nullptr, allocation, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (memory == MAP_FAILED) return -1;
  interleave(memory, allocation);
  auto *data = static_cast<uint8_t *>(memory);
  uint8_t *bounce = nullptr;
  if (posix_memalign(reinterpret_cast<void **>(&bounce), kPage, kBounce)) {
    munmap(memory, allocation);
    errno = ENOMEM;
    return -1;
  }
  int error = 0;
  for (const Segment &g : s->segments) {
    const uint64_t a = std::max(lo, g.first), b = std::min(hi, g.first + g.rows);
    uint64_t offset = g.scale_offset + (a - g.first) * SB;
    size_t left = a < b ? (b - a) * SB : 0;
    uint8_t *out = data + (a - lo) * SB;
    while (left && !error) {
      const uint64_t base = offset & ~uint64_t(kPage - 1);
      const size_t delta = offset - base, take = std::min(left, kBounce - delta);
      const size_t request = (delta + take + kPage - 1) & ~(kPage - 1);
      ssize_t got;
      do { got = pread(s->fds[g.file], bounce, request, base); } while (got < 0 && errno == EINTR);
      if (got < 0 || size_t(got) < delta + take) {
        error = got < 0 ? errno : EIO;
        break;
      }
      std::memcpy(out, bounce + delta, take);
      out += take; offset += take; left -= take;
    }
    if (error) break;
  }
  std::free(bounce);
  if (error) {
    munmap(memory, allocation);
    errno = error;
    return -1;
  }
  s->scale_data = data; s->scale_allocation = allocation;
  s->scale_row_lo = lo; s->scale_row_hi = hi;
  s->scale_loaded.store((hi - lo) * SB);
  return 0;
}

XTIER_API void xtier_rows_range(Store *s, uint64_t lo, uint64_t hi) {
  std::lock_guard<std::mutex> guard(s->batch_lock);
  if (lo > hi || hi > s->rows) fail("invalid row ownership range");
  if (s->scale_data && (lo < s->scale_row_lo || hi > s->scale_row_hi))
    fail("row ownership range outside the preloaded scales");
  s->row_lo = lo; s->row_hi = hi;
}

XTIER_API void xtier_rows_stats(Store *s, uint64_t *out) {
  out[0] = s->hits.load(); out[1] = s->misses.load(); out[2] = s->reads.load();
  out[3] = s->slots * (s->entry + 2 * sizeof(uint64_t)) + s->cms_bytes;
}

XTIER_API void xtier_rows_io_stats(Store *s, uint64_t *out) {
  out[0] = s->batches.load(); out[1] = s->peak_pages.load(); out[2] = s->scale_loaded.load();
}

XTIER_API void xtier_rows_timing(Store *s, uint64_t *out) {
  out[0] = s->lookup_ns.load(); out[1] = s->lookups.load(); out[2] = s->lookup_max_ns.load();
}

// No lookup may be running or queued on a stream.
XTIER_API void xtier_rows_close(Store *s) { destroy(s); }
