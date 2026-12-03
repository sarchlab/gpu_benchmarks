package main

// Hardware ground truth from three profilers (`gpubench run --profilers`):
//
//   event  the benchmark's own cudaEvent bracket (stdout time_ms), no tool
//   nsys   Nsight Systems: CUPTI start/end of the kernels (and memory copies)
//          launched inside the benchmark's timed NVTX ranges
//   ncu    Nsight Compute: gpu__time_duration and gpc__cycles_elapsed of the
//          kernels inside the timed NVTX ranges (memory copies are not
//          profiled, so memcpy-only benchmarks have no ncu data)
//
// Every timed bracket in common_cuda/bench_timing.h is an NVTX push/pop range
// named nvtxTimedRange; kernels outside it (the clock warmer, primers, setup)
// are ignored. The GPU clock is not locked by default: the H100 PCIe locks
// at most at 1620 MHz with nvidia-smi -lgc, while under load it boosts to
// ~1755 MHz, the clock the simulator models. Instead ncu's measured clock
// (cycles / time) is checked against --expect-clock: the preflight fails
// beyond clockProbeFrac and every ncu run beyond clockWarnFrac gets a
// warning, and each run's measured clock is stored.

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	ProfEvent = "event"
	ProfNsys  = "nsys"
	ProfNcu   = "ncu"

	nvtxTimedRange = "gpubench_timed" // BENCH_NVTX_RANGE in common_cuda/bench_timing.h

	DefaultExpectClockMHz = 1755 // simulated H100 core clock
	// clockWarnFrac: ncu runs whose measured SM clock is further than this
	// from the locked clock get a warning in the run's error_message. Only
	// runs of at least clockWarnMinMs are checked: gpu__time_duration has a
	// fixed ~0.1-0.2 us part with no SM cycles, which makes cycles / time of
	// a microsecond kernel read ~10% low.
	clockWarnFrac  = 0.02
	clockWarnMinMs = 0.05
	// probeBlocks: the preflight runs empty_kernel with this many blocks
	// (about 1 ms on an H100), long enough for an exact clock reading.
	probeBlocks = 2097152
	// clockProbeFrac: the preflight probe fails beyond this deviation.
	clockProbeFrac = 0.05
)

var profilerOrder = []string{ProfEvent, ProfNsys, ProfNcu}

// parseProfilers turns "ncu,event" into the canonical run order
// [event ncu]. Empty input means legacy mode (nil).
func parseProfilers(s string) ([]string, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	want := map[string]bool{}
	for _, p := range strings.Split(s, ",") {
		p = strings.ToLower(strings.TrimSpace(p))
		if p == "" {
			continue
		}
		switch p {
		case ProfEvent, ProfNsys, ProfNcu:
			want[p] = true
		default:
			return nil, fmt.Errorf("invalid profiler %q (want event, nsys or ncu)", p)
		}
	}
	var out []string
	for _, p := range profilerOrder {
		if want[p] {
			out = append(out, p)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("--profilers %q names no profiler", s)
	}
	return out, nil
}

// profKernel is one GPU activity inside a timed range.
type profKernel struct {
	Name    string
	DurNs   float64
	Cycles  float64 // ncu only; NaN otherwise
	FreqMHz float64 // ncu only; NaN otherwise
}

// profResult is what a profiler measured in one run.
type profResult struct {
	Kernels []profKernel
}

func (r *profResult) totalMs() float64 {
	s := 0.0
	for _, k := range r.Kernels {
		s += k.DurNs
	}
	return s / 1e6
}

// totalCycles sums ncu cycles; ok is false when any kernel lacks them.
func (r *profResult) totalCycles() (float64, bool) {
	s := 0.0
	for _, k := range r.Kernels {
		if math.IsNaN(k.Cycles) {
			return 0, false
		}
		s += k.Cycles
	}
	return s, len(r.Kernels) > 0
}

// clockMHz is the measured mean SM clock (ncu: total cycles / total time), or NaN.
func (r *profResult) clockMHz() float64 {
	c, ok := r.totalCycles()
	if !ok || r.totalMs() <= 0 {
		return math.NaN()
	}
	return c / (r.totalMs() * 1e3)
}

// profilerTimeout: nsys adds start-up and export time, ncu a per-kernel cost.
func profilerTimeout(prof string, base, ncuTimeout int) int {
	switch prof {
	case ProfNsys:
		return base + 120
	case ProfNcu:
		return ncuTimeout
	}
	return base
}

// runProfiled runs one benchmark process under the given profiler. stdout
// is the benchmark's JSON protocol output with the profiler's own messages
// removed (they are appended to stderr instead).
func runProfiled(prof string, cmd, env []string, timeoutSecs int, verbose bool,
	workDir string) (ec int, stdout, stderr string, timedOut bool, res *profResult, perr error) {
	if prof == ProfEvent {
		ec, stdout, stderr, timedOut = runBenchmarkProc(cmd, env, timeoutSecs, verbose, workDir)
		return ec, stdout, stderr, timedOut, nil, nil
	}

	tmp, err := os.MkdirTemp("", "gpubench-"+prof+"-")
	if err != nil {
		return -1, "", "", false, nil, err
	}
	defer os.RemoveAll(tmp)
	rep := filepath.Join(tmp, "rep")
	ncuLog := filepath.Join(tmp, "ncu.log")

	var wrapped []string
	switch prof {
	case ProfNsys:
		wrapped = []string{"nsys", "profile", "--trace=cuda,nvtx", "--sample=none",
			"--cpuctxsw=none", "--force-overwrite=true", "--export=sqlite",
			"--output=" + rep}
	case ProfNcu:
		wrapped = []string{"ncu", "--nvtx", "--nvtx-include", nvtxTimedRange + "/",
			"--metrics", "gpu__time_duration.sum,gpc__cycles_elapsed.max",
			"--cache-control", "none", "--clock-control", "none",
			"--target-processes", "all", "--log-file", ncuLog,
			"--force-overwrite", "--export", rep}
	}
	wrapped = append(wrapped, cmd...)

	ec, stdout, stderr, timedOut = runBenchmarkProc(wrapped, env, timeoutSecs, verbose, workDir)
	stdout, chatter := splitProfilerChatter(stdout)
	if b, err := os.ReadFile(ncuLog); err == nil {
		chatter = strings.TrimSpace(chatter + "\n" + string(b))
	}
	if chatter != "" {
		stderr = strings.TrimRight(stderr, "\n") + "\n[" + prof + "] " +
			strings.ReplaceAll(chatter, "\n", "\n["+prof+"] ") + "\n"
	}
	if strings.Contains(chatter, "ERR_NVGPUCTRPERM") {
		perr = fmt.Errorf("ncu has no access to GPU performance counters (ERR_NVGPUCTRPERM); run activate-ncu")
		return ec, stdout, stderr, timedOut, nil, perr
	}
	if timedOut || ec != 0 {
		return ec, stdout, stderr, timedOut, nil, nil
	}

	switch prof {
	case ProfNsys:
		res, perr = readNsys(rep + ".sqlite")
	case ProfNcu:
		res, perr = readNcu(rep + ".ncu-rep")
	}
	return ec, stdout, stderr, timedOut, res, perr
}

// splitProfilerChatter keeps JSON lines (anything starting with '{') as the
// benchmark's stdout and returns everything else separately. Only used under
// nsys/ncu, which print their own messages to stdout; the event run of the
// same configuration still enforces the strict stdout protocol.
func splitProfilerChatter(stdout string) (string, string) {
	var keep, other []string
	for _, l := range strings.Split(stdout, "\n") {
		t := strings.TrimSpace(l)
		if t == "" {
			continue
		}
		if strings.HasPrefix(t, "{") {
			keep = append(keep, l)
		} else {
			other = append(other, t)
		}
	}
	return strings.Join(keep, "\n"), strings.Join(other, "\n")
}

// readNsys returns the kernels and memory copies/sets whose CUDA runtime or
// driver API call was made inside a timed NVTX range on the same thread.
func readNsys(path string) (*profResult, error) {
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("nsys export %s missing: %v", filepath.Base(path), err)
	}
	db, err := sql.Open("sqlite3", "file:"+path+"?mode=ro")
	if err != nil {
		return nil, err
	}
	defer db.Close()

	tables := map[string]bool{}
	rows, err := db.Query("SELECT name FROM sqlite_master WHERE type='table'")
	if err != nil {
		return nil, fmt.Errorf("nsys export: %v", err)
	}
	for rows.Next() {
		var n string
		_ = rows.Scan(&n)
		tables[n] = true
	}
	rows.Close()
	if !tables["NVTX_EVENTS"] {
		return &profResult{}, nil // no timed range at all
	}

	// API calls: runtime and (if present) driver.
	var api []string
	for _, t := range []string{"CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"} {
		if tables[t] {
			api = append(api, "SELECT correlationId, globalTid, start FROM "+t)
		}
	}
	if len(api) == 0 {
		return &profResult{}, nil
	}
	nvtxText := "n.text"
	if hasColumn(db, "NVTX_EVENTS", "textId") {
		nvtxText = "COALESCE(n.text, (SELECT value FROM StringIds WHERE id = n.textId))"
	}
	ranges := "SELECT n.start AS rs, n.end AS re, n.globalTid AS tid FROM NVTX_EVENTS n " +
		"WHERE n.end IS NOT NULL AND " + nvtxText + " = '" + nvtxTimedRange + "'"

	var acts []string
	if tables["CUPTI_ACTIVITY_KIND_KERNEL"] {
		acts = append(acts, "SELECT k.correlationId AS cid, k.start AS s, k.end AS e, "+
			"(SELECT value FROM StringIds WHERE id = k.demangledName) AS name FROM CUPTI_ACTIVITY_KIND_KERNEL k")
	}
	if tables["CUPTI_ACTIVITY_KIND_MEMCPY"] {
		acts = append(acts, "SELECT m.correlationId, m.start, m.end, '[memcpy]' FROM CUPTI_ACTIVITY_KIND_MEMCPY m")
	}
	if tables["CUPTI_ACTIVITY_KIND_MEMSET"] {
		acts = append(acts, "SELECT m.correlationId, m.start, m.end, '[memset]' FROM CUPTI_ACTIVITY_KIND_MEMSET m")
	}
	if len(acts) == 0 {
		return &profResult{}, nil
	}

	q := "WITH api AS (" + strings.Join(api, " UNION ALL ") + "), " +
		"rng AS (" + ranges + "), " +
		"act AS (" + strings.Join(acts, " UNION ALL ") + ") " +
		"SELECT act.name, act.e - act.s FROM act JOIN api ON api.correlationId = act.cid " +
		"WHERE EXISTS (SELECT 1 FROM rng WHERE rng.tid = api.globalTid " +
		"AND api.start >= rng.rs AND api.start <= rng.re) ORDER BY act.s"
	rows, err = db.Query(q)
	if err != nil {
		return nil, fmt.Errorf("nsys export query: %v", err)
	}
	defer rows.Close()
	res := &profResult{}
	for rows.Next() {
		var name sql.NullString
		var dur int64
		if err := rows.Scan(&name, &dur); err != nil {
			return nil, fmt.Errorf("nsys export row: %v", err)
		}
		res.Kernels = append(res.Kernels, profKernel{Name: name.String, DurNs: float64(dur),
			Cycles: math.NaN(), FreqMHz: math.NaN()})
	}
	return res, rows.Err()
}

func hasColumn(db *sql.DB, table, col string) bool {
	rows, err := db.Query("PRAGMA table_info(" + table + ")")
	if err != nil {
		return false
	}
	defer rows.Close()
	for rows.Next() {
		var cid, notnull, pk int
		var name, typ string
		var dflt sql.NullString
		if rows.Scan(&cid, &name, &typ, &notnull, &dflt, &pk) == nil && name == col {
			return true
		}
	}
	return false
}

// readNcu imports an ncu report as the raw CSV page (one row per profiled
// kernel, metrics in base units: ns and cycles).
func readNcu(path string) (*profResult, error) {
	if _, err := os.Stat(path); err != nil {
		// ncu writes no report when nothing matched the NVTX filter.
		return &profResult{}, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	out, err := exec.CommandContext(ctx, "ncu", "--import", path, "--csv", "--page", "raw",
		"--print-units", "base").Output()
	if err != nil {
		return nil, fmt.Errorf("ncu --import: %v", err)
	}
	return parseNcuRawCSV(out)
}

func parseNcuRawCSV(out []byte) (*profResult, error) {
	// Skip any preamble before the header row.
	if i := bytes.Index(out, []byte("\"ID\"")); i > 0 {
		out = out[i:]
	}
	r := csv.NewReader(bytes.NewReader(out))
	r.FieldsPerRecord = -1
	recs, err := r.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("ncu csv: %v", err)
	}
	res := &profResult{}
	if len(recs) == 0 {
		return res, nil
	}
	col := map[string]int{}
	for i, h := range recs[0] {
		col[h] = i
	}
	iName, okN := col["Kernel Name"]
	iDur, okD := col["gpu__time_duration.sum"]
	iCyc, okC := col["gpc__cycles_elapsed.max"]
	if !okN || !okD || !okC {
		return nil, fmt.Errorf("ncu csv: missing columns (want Kernel Name, gpu__time_duration.sum, gpc__cycles_elapsed.max)")
	}
	for _, rec := range recs[1:] {
		if len(rec) <= iCyc || len(rec) <= iDur || len(rec) <= iName {
			continue
		}
		dur, err1 := parseNcuNumber(rec[iDur])
		cyc, err2 := parseNcuNumber(rec[iCyc])
		if err1 != nil || err2 != nil {
			continue // the units row ("nsecond", "cycle")
		}
		k := profKernel{Name: rec[iName], DurNs: dur, Cycles: cyc, FreqMHz: math.NaN()}
		if dur > 0 {
			k.FreqMHz = cyc / dur * 1e3
		}
		res.Kernels = append(res.Kernels, k)
	}
	return res, nil
}

func parseNcuNumber(s string) (float64, error) {
	return strconv.ParseFloat(strings.ReplaceAll(strings.TrimSpace(s), ",", ""), 64)
}

// ── GPU clock lock ─────────────────────────────────────────────────────────

// clockLock holds the GPU core clock at a fixed frequency for a session.
type clockLock struct {
	device string
	mhz    int
	once   sync.Once
	stop   chan struct{}
}

// activeClockLock is released by the force-quit path of the interrupt
// handler, which exits without running deferred calls.
var activeClockLock struct {
	sync.Mutex
	c *clockLock
}

// lockDevice is the nvidia-smi index of the GPU the benchmarks use: the
// single entry of CUDA_VISIBLE_DEVICES, or 0.
func lockDevice() (string, error) {
	v := strings.TrimSpace(os.Getenv("CUDA_VISIBLE_DEVICES"))
	if v == "" {
		return "0", nil
	}
	if strings.Contains(v, ",") {
		return "", fmt.Errorf("CUDA_VISIBLE_DEVICES=%q lists several GPUs; set exactly one so the clock lock hits the GPU being measured", v)
	}
	if _, err := strconv.Atoi(v); err != nil {
		return "", fmt.Errorf("CUDA_VISIBLE_DEVICES=%q is not a GPU index; use the nvidia-smi index", v)
	}
	return v, nil
}

func sudoRun(args ...string) (string, error) {
	out, err := exec.Command("sudo", append([]string{"-n"}, args...)...).CombinedOutput()
	return strings.TrimSpace(string(out)), err
}

// lockClock asks for the sudo password once (sudo -v), keeps the credential
// fresh in the background for the whole session (the final reset can be
// hours away), and locks the clock.
func lockClock(device string, mhz int) (*clockLock, error) {
	eprint("Locking the GPU clock needs sudo (nvidia-smi -lgc); enter your password if asked.")
	v := exec.Command("sudo", "-v")
	v.Stdin, v.Stdout, v.Stderr = os.Stdin, os.Stderr, os.Stderr
	if err := v.Run(); err != nil {
		return nil, fmt.Errorf("sudo -v failed: %v", err)
	}
	if out, err := sudoRun("nvidia-smi", "-i", device, "-lgc",
		fmt.Sprintf("%d,%d", mhz, mhz)); err != nil {
		return nil, fmt.Errorf("nvidia-smi -i %s -lgc %d,%d failed: %v\n%s", device, mhz, mhz, err, out)
	}
	cl := &clockLock{device: device, mhz: mhz, stop: make(chan struct{})}
	activeClockLock.Lock()
	activeClockLock.c = cl
	activeClockLock.Unlock()
	go func() {
		t := time.NewTicker(4 * time.Minute)
		defer t.Stop()
		for {
			select {
			case <-cl.stop:
				return
			case <-t.C:
				_, _ = sudoRun("-v")
			}
		}
	}()
	smi, _ := exec.Command("nvidia-smi", "-i", device, "--query-gpu=clocks.sm,clocks.max.sm",
		"--format=csv,noheader").Output()
	eprintf("GPU %s core clock locked at %d MHz (nvidia-smi now: SM clock, max SM clock = %s).\n",
		device, mhz, strings.TrimSpace(string(smi)))
	return cl, nil
}

// release resets the clock (nvidia-smi -rgc). Safe to call more than once.
func (c *clockLock) release() {
	if c == nil {
		return
	}
	c.once.Do(func() {
		close(c.stop)
		if out, err := sudoRun("nvidia-smi", "-i", c.device, "-rgc"); err != nil {
			eprintf("WARNING: could not reset the GPU clock: %v\n%s\nRun by hand: sudo nvidia-smi -i %s -rgc\n",
				err, out, c.device)
		} else {
			eprintf("GPU %s clock reset (nvidia-smi -rgc).\n", c.device)
		}
	})
}

// releaseActiveClockLock is called on force quit.
func releaseActiveClockLock() {
	activeClockLock.Lock()
	c := activeClockLock.c
	activeClockLock.Unlock()
	c.release()
}

// ── Preflight ──────────────────────────────────────────────────────────────

// profilerPreflight checks, before any measured run, that every requested
// profiler works end to end on the empty_kernel benchmark. Any failure
// aborts the session: a session never silently loses one profiler.
func profilerPreflight(profilers []string, probe *BenchmarkParams, expectMHz int) error {
	need := map[string]bool{}
	for _, p := range profilers {
		need[p] = true
	}
	if need[ProfNcu] {
		b, err := os.ReadFile("/proc/driver/nvidia/params")
		if err != nil {
			return fmt.Errorf("cannot read /proc/driver/nvidia/params: %v", err)
		}
		for _, l := range strings.Split(string(b), "\n") {
			if strings.HasPrefix(l, "RmProfilingAdminOnly:") &&
				strings.TrimSpace(strings.TrimPrefix(l, "RmProfilingAdminOnly:")) != "0" {
				return fmt.Errorf("GPU performance counters are admin-only (%s); run activate-ncu first", strings.TrimSpace(l))
			}
		}
	}
	for _, p := range []string{ProfNsys, ProfNcu} {
		if !need[p] {
			continue
		}
		if _, err := exec.LookPath(p); err != nil {
			return fmt.Errorf("%s not found in PATH", p)
		}
	}
	if !need[ProfNsys] && !need[ProfNcu] {
		return nil
	}
	if probe == nil {
		return fmt.Errorf("probe benchmark tier1/empty_kernel not found")
	}
	cmd := getBenchCommand(probe)
	if _, err := os.Stat(cmd[0]); err != nil {
		return fmt.Errorf("probe binary %s missing; run `gpubench compile --benchmark empty_kernel`", cmd[0])
	}
	env := append(os.Environ(), fmt.Sprintf("BENCH_PARAM_num_blocks=%d", probeBlocks))
	for _, p := range []string{ProfNsys, ProfNcu} {
		if !need[p] {
			continue
		}
		t0 := time.Now()
		ec, _, stderr, timedOut, res, perr := runProfiled(p, cmd, env, 300, false, probe.Dir)
		switch {
		case perr != nil:
			return fmt.Errorf("%s probe: %v", p, perr)
		case timedOut:
			return fmt.Errorf("%s probe timed out", p)
		case ec != 0:
			return fmt.Errorf("%s probe exited with %d:\n%s", p, ec, lastLines(stderr, 15))
		case res == nil || len(res.Kernels) == 0:
			return fmt.Errorf("%s probe found no kernel inside the %q NVTX ranges (rebuild with the current common_cuda/bench_timing.h)\n%s",
				p, nvtxTimedRange, lastLines(stderr, 15))
		}
		msg := fmt.Sprintf("  %-5s ok: %d kernel(s), %.4f ms", p, len(res.Kernels), res.totalMs())
		if p == ProfNcu {
			f := res.clockMHz()
			if math.IsNaN(f) {
				return fmt.Errorf("ncu probe returned no cycle count")
			}
			msg += fmt.Sprintf(", SM clock %.0f MHz", f)
			if expectMHz > 0 && math.Abs(f-float64(expectMHz)) > clockProbeFrac*float64(expectMHz) {
				return fmt.Errorf("ncu probe measured SM clock %.0f MHz over a %.3f ms kernel, expected %d MHz (--expect-clock)",
					f, res.totalMs(), expectMHz)
			}
		}
		eprintf("%s  (%s)\n", msg, formatDuration(time.Since(t0).Seconds()))
	}
	return nil
}

func lastLines(s string, n int) string {
	ls := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(ls) > n {
		ls = ls[len(ls)-n:]
	}
	return strings.Join(ls, "\n")
}

// ── Resume and timing helpers ──────────────────────────────────────────────

// runKey identifies one (configuration, repetition, profiler) run.
func runKey(bench, spName, spValue, nsJSON string, rep int, prof string) string {
	return strings.Join([]string{bench, spName, spValue, nsJSON, strconv.Itoa(rep), prof}, "\x1f")
}

// loadDoneRuns returns the profiler runs already stored with a final status
// (ok or no_data), for --resume.
func loadDoneRuns(db *sql.DB) (map[string]bool, error) {
	rows, err := db.Query("SELECT benchmark, scaling_param_name, scaling_param_value, " +
		"non_scaling_params_json, repetition, profiler FROM runs " +
		"WHERE profiler IS NOT NULL AND status IN ('ok','no_data')")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	done := map[string]bool{}
	for rows.Next() {
		var b, n, v, ns, p string
		var rep int
		if err := rows.Scan(&b, &n, &v, &ns, &rep, &p); err != nil {
			return nil, err
		}
		done[runKey(b, n, v, ns, rep, p)] = true
	}
	return done, rows.Err()
}

// profTimes accumulates wall time per profiler.
type profTimes map[string]time.Duration

func (t profTimes) breakdown(profilers []string) string {
	var parts []string
	for _, p := range profilers {
		parts = append(parts, fmt.Sprintf("%s %s", p, formatDuration(t[p].Seconds())))
	}
	return strings.Join(parts, ", ")
}

func (t profTimes) sum() time.Duration {
	var s time.Duration
	for _, d := range t {
		s += d
	}
	return s
}

func nowStamp() string { return time.Now().Format("2006-01-02 15:04:05") }
