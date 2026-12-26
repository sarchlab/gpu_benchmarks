package main

import (
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/spf13/cobra"
)

func dispatchCommand() *cobra.Command {
	var tier, benchmark, output, warmer, verify string
	var reps, timeout int
	var calibration bool
	var selection dispatchSelection
	cmd := &cobra.Command{Use: "collect-dispatches", Short: "Compile ROCm benchmarks and collect independent per-dispatch kernel traces", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, args []string) error {
		if reps < 1 || timeout < 1 {
			return fmt.Errorf("reps and timeout must be positive")
		}
		if tier != "" {
			n, err := strconv.Atoi(tier)
			if err != nil || n < 1 || n > 5 {
				return fmt.Errorf("tier must be 1 through 5")
			}
		}
		if warmer != "true" && warmer != "false" {
			return fmt.Errorf("vector-add-warmup must be true or false")
		}
		if calibration && tier != "" && tier != "1" && tier != "2" {
			return errors.New("calibration covers tiers 1 and 2")
		}
		if !calibration && (selection.compact || selection.cacheLines) {
			return errors.New("MI300X selection requires --calibration")
		}
		if selection.cacheLines && (tier == "2" || (benchmark != "" && benchmark != "strided_read" && benchmark != "strided_write")) {
			return errors.New("--include-cache-lines requires strided_read or strided_write")
		}
		mode, err := dispatchVerificationMode(verify, calibration)
		if err != nil {
			return err
		}
		cmd.SilenceUsage = true
		return collectDispatches(tier, benchmark, output, warmer, reps, timeout, calibration, mode, selection)
	}}
	cmd.Flags().BoolVar(&calibration, "calibration", false, "Collect Tier 1/2 with calibration verification defaults")
	cmd.Flags().BoolVar(&selection.compact, "mi300x-compact", false, "Use the compact MI300X calibration set")
	cmd.Flags().BoolVar(&selection.cacheLines, "include-cache-lines", false, "Include the MI300X shared cache-line stride sweeps")
	cmd.Flags().IntSliceVar(&selection.caseIDs, "case-ids", nil, "Increasing comma-separated one-based plan rows for one benchmark")
	cmd.Flags().BoolVar(&selection.planOnly, "plan", false, "Print the JSON dispatch plan without running benchmarks")
	cmd.Flags().StringVar(&tier, "tier", "", "Limit collection to a tier (1–5)")
	cmd.Flags().StringVar(&benchmark, "benchmark", "", "Limit collection to a benchmark")
	cmd.Flags().StringVar(&output, "output", "dispatch-collection", "Collection directory for raw traces, plan and run log")
	cmd.Flags().StringVar(&warmer, "vector-add-warmup", "false", "Run the in-process vector-add warmer (true/false)")
	cmd.Flags().StringVar(&verify, "cpu-verify", "", "CPU result verification on or off (default off for calibration, on otherwise)")
	cmd.Flags().IntVar(&reps, "reps", 5, "Independent processes per configuration")
	cmd.Flags().IntVar(&timeout, "timeout", DefaultTraceTimeout, "Timeout in seconds for each profiled repetition")
	return cmd
}

func dispatchVerificationMode(value string, calibration bool) (string, error) {
	switch value {
	case "on", "off":
		return value, nil
	case "":
		if calibration {
			return "off", nil
		}
		return "on", nil
	default:
		return "", errors.New("cpu-verify must be on or off")
	}
}

type dispatchCase struct {
	ID         int                    `json:"case"`
	Benchmark  string                 `json:"benchmark"`
	Tier       int                    `json:"tier"`
	Axis       string                 `json:"axis"`
	X          interface{}            `json:"x"`
	Params     map[string]interface{} `json:"parameters"`
	SourceCase int                    `json:"source_case,omitempty"`
}

type dispatchRun struct {
	Case     int       `json:"case"`
	Rep      int       `json:"rep"`
	Status   string    `json:"status"`
	Started  time.Time `json:"started_at"`
	TraceDir string    `json:"trace_dir"`
	Traces   []string  `json:"traces,omitempty"`
	Error    string    `json:"error,omitempty"`
}

func writeDispatchJSON(path string, value interface{}) error {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0644)
}

func caseSubset(plan []dispatchCase, ids []int) ([]dispatchCase, error) {
	selected := make([]dispatchCase, 0, len(ids))
	last := 0
	for _, id := range ids {
		if id <= last || id > len(plan) || plan[id-1].ID != id {
			return nil, fmt.Errorf("case IDs must be strictly increasing and within the plan")
		}
		row := plan[id-1]
		row.SourceCase, row.ID = id, len(selected)+1
		selected = append(selected, row)
		last = id
	}
	return selected, nil
}

func dispatchProfiler(root string) (string, string, error) {
	switch os.Getenv("GPUBENCH_TIMER") {
	case "", "wave-clock":
		if objects := os.Getenv("GPUBENCH_CLOCK_OBJECTS"); objects != "" && !filepath.IsAbs(objects) {
			return "", "", errors.New("GPUBENCH_CLOCK_OBJECTS must be an absolute path")
		}
		return filepath.Join(root, "common_hip", "wave_clock", "collect.py"), "wave-clock", nil
	case "rocprofv3":
		return "rocprofv3", "rocprofv3 --kernel-trace", nil
	default:
		return "", "", fmt.Errorf("GPUBENCH_TIMER must be wave-clock or rocprofv3")
	}
}

func collectDispatches(tier, benchmark, output, warmer string, reps, timeout int, calibration bool, verify string, selection dispatchSelection) error {
	root := findRepoRoot()
	selected := discoverBenchmarks(root, parseTier(tier), "", benchmark, "rocm")
	if !calibration {
		selected = availableBundles(selected)
	}
	if calibration {
		native := selected[:0]
		for _, b := range selected {
			if b.Tier > 2 {
				continue
			}
			declared := false
			for _, p := range b.NonScalingParams {
				if p.Name == "vector_add_warmup" {
					declared = true
					break
				}
			}
			if !declared {
				return fmt.Errorf("%s has no in-process vector-add warmer", b.Benchmark)
			}
			native = append(native, b)
		}
		selected = native
	}
	if len(selected) == 0 {
		return errors.New("no matching ROCm benchmarks")
	}
	if verify == "off" {
		for _, b := range selected {
			if b.Tier > 2 {
				return errors.New("--cpu-verify off supports Tier 1 and Tier 2 ROCm benchmarks")
			}
		}
	}
	profiler, timer, err := dispatchProfiler(root)
	if err != nil {
		return err
	}
	arch := os.Getenv("GPUBENCH_ARCH")
	selection.emptyStreams = calibration && timer == "wave-clock" && (arch == "" || arch == "gfx942")
	cases, err := dispatchPlan(selected, warmer, selection)
	if err != nil {
		return err
	}
	if len(selection.caseIDs) > 0 {
		if len(selected) != 1 || benchmark == "" {
			return fmt.Errorf("--case-ids requires one --benchmark")
		}
		cases, err = caseSubset(cases, selection.caseIDs)
		if err != nil {
			return err
		}
	}
	if calibration && os.Getenv("GPUBENCH_ARCH") == "gfx950" {
		// Apply the full-CU endpoint after the canonical compact exclusions
		// and case subset so both architectures keep identical case IDs.
		for _, c := range cases {
			if c.Benchmark == "memory_level_bandwidth" && formatValue(c.Params["workgroups"]) == "304" {
				c.Params["workgroups"] = 256
			}
		}
	}
	if selection.planOnly {
		return json.NewEncoder(os.Stdout).Encode(cases)
	}
	if timer == "wave-clock" && reps%2 == 0 {
		return fmt.Errorf("wave-clock requires an odd repetition count")
	}
	if _, err := exec.LookPath(profiler); err != nil {
		return err
	}
	// Refuse to mix runs and to overwrite previous traces.
	dest, err := filepath.Abs(output)
	if err != nil {
		return err
	}
	benches := make(map[string]*BenchmarkParams)
	for _, b := range selected {
		benches[b.Benchmark] = b
	}
	revision, err := exec.Command("git", "-C", root, "rev-parse", "HEAD").Output()
	if err != nil {
		return err
	}
	version, err := exec.Command(profiler, "--version").CombinedOutput()
	if err != nil {
		return fmt.Errorf("%s --version: %w: %s", profiler, err, version)
	}
	if err := os.MkdirAll(dest, 0755); err != nil {
		return err
	}
	lock, err := os.Open(dest)
	if err != nil {
		return err
	}
	defer lock.Close()
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return fmt.Errorf("lock collection directory: %w", err)
	}
	metadata := map[string]interface{}{"schema_version": 1, "cpu_verification": verify, "benchmark_revision": strings.TrimSpace(string(revision)), "platform": collectPlatformInfo("rocm"), "timer": timer, "rocprof_version": strings.TrimSpace(string(version)), "repetitions": reps, "started_at": time.Now().UTC()}
	completed := make(map[[2]int]bool)
	entries, err := os.ReadDir(dest)
	if err != nil {
		return err
	}
	resume := len(entries) > 0
	if resume {
		if err := validateDispatchResume(root, dest, cases, metadata); err != nil {
			return err
		}
		completed, err = recoverDispatchLog(dest, cases, reps)
		if err != nil {
			return err
		}
		eprintf("Resuming: %d/%d repetitions already complete\n", len(completed), len(cases)*reps)
	} else {
		if err := writeDispatchJSON(filepath.Join(dest, "plan.json"), cases); err != nil {
			return err
		}
		if err := writeDispatchJSON(filepath.Join(dest, "collection.json"), metadata); err != nil {
			return err
		}
	}
	log, err := os.OpenFile(filepath.Join(dest, "runs.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	defer log.Close()
	enc := json.NewEncoder(log)
	setupInterruptHandler()
	eprintf("%d configurations, %d repetitions each; CPU verification %s; collecting in %s\n", len(cases), reps, verify, dest)
	// Build one benchmark at a time so an unavailable optional dependency does
	// not prevent collecting the rest or cause a stale binary to be profiled.
	var last string
	var compiled bool
	failed := 0
	for _, c := range cases {
		b := benches[c.Benchmark]
		for rep := 1; rep <= reps; rep++ {
			if interrupted.Load() {
				return fmt.Errorf("collection interrupted; completed runs retained in %s", dest)
			}
			if completed[[2]int{c.ID, rep}] {
				continue
			}
			if last != c.Benchmark {
				last = c.Benchmark
				compiled = cmdCompile(strconv.Itoa(b.Tier), b.Suite, b.Benchmark, "rocm", 0, false) == ExitOK
			}
			run := dispatchRun{Case: c.ID, Rep: rep, Status: "ok", Started: time.Now().UTC(), TraceDir: filepath.Join("dispatch", c.Benchmark, strconv.Itoa(c.ID), strconv.Itoa(rep))}
			if !compiled {
				run.Error = "benchmark compilation failed"
			} else {
				if resume {
					// A stopped profiler can leave partial files in its original directory.
					parent := filepath.Dir(filepath.Join(dest, run.TraceDir))
					if err := os.MkdirAll(parent, 0755); err != nil {
						return err
					}
					dir, err := os.MkdirTemp(parent, strconv.Itoa(rep)+"-retry-")
					if err != nil {
						return err
					}
					run.TraceDir, _ = filepath.Rel(dest, dir)
				}
				paths, e := profileDispatch(b, c, filepath.Join(dest, run.TraceDir), timeout, verify, root, dest)
				if e != nil {
					run.Error = e.Error()
				} else {
					run.Traces = paths
				}
			}
			if run.Error != "" {
				run.Status = "failed"
				failed++
				eprintf("case %d/%d %s rep %d: %s\n", c.ID, len(cases), b.Benchmark, rep, run.Error)
			}
			if err = enc.Encode(run); err != nil {
				return err
			}
		}
		if c.ID%100 == 0 {
			eprintf("Completed %d/%d configurations (%d failed repetitions)\n", c.ID, len(cases), failed)
		}
	}
	if failed > 0 {
		return fmt.Errorf("%d failed repetitions; see %s", failed, log.Name())
	}
	if timer == "wave-clock" {
		reduce := exec.Command("python3", filepath.Join(root, "common_hip", "wave_clock", "reduce.py"), dest)
		if out, err := reduce.CombinedOutput(); err != nil {
			return fmt.Errorf("dispatch median validation: %w: %s", err, out)
		}
	}
	return nil
}

func profileDispatch(b *BenchmarkParams, c dispatchCase, dir string, timeout int, verify, root, dest string) ([]string, error) {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, err
	}
	// Inherited BENCH_PARAM_* would silently change configurations whose
	// manifests don't declare those knobs. Only pass the explicit plan values.
	fixedStream := c.Benchmark == "empty_kernel" && c.Params["stream_index"] != nil
	env := []string{}
	for _, v := range os.Environ() {
		if fixedStream && (strings.HasPrefix(v, "AMD_OPT_FLUSH=") || strings.HasPrefix(v, "GPU_MAX_HW_QUEUES=")) {
			continue
		}
		if !strings.HasPrefix(v, "BENCH_PARAM_") && !strings.HasPrefix(v, "GPUBENCH_ROCPROF_OUTPUT=") {
			env = append(env, v)
		}
	}
	env = append(env, "BENCH_PARAM_"+c.Axis+"="+formatValue(c.X))
	for k, v := range c.Params {
		env = append(env, "BENCH_PARAM_"+k+"="+formatValue(v))
	}
	if b.Tier <= 2 {
		env = append(env, "BENCH_PARAM_verify="+strconv.FormatBool(verify == "on"))
	}
	profiler, timer, err := dispatchProfiler(root)
	if err != nil {
		return nil, err
	}
	if timer == "wave-clock" {
		env = append(env, "GPUBENCH_CLOCK_COLLECTOR="+profiler)
		if fixedStream {
			env = append(env, "GPU_MAX_HW_QUEUES=8")
		}
		if c.Benchmark == "pcie_bandwidth" {
			env = append(env, "GPUBENCH_CLOCK_HOST_TRANSFERS=1")
		}
		if os.Getenv("GPUBENCH_CLOCK_OBJECTS") == "" {
			env = append(env, "GPUBENCH_CLOCK_OBJECTS="+filepath.Join(dest, "objects"))
		}
	}
	cmd := getBenchCommand(b)
	ownTrace := b.Benchmark == "wide_memory" || b.Benchmark == "sustained_memory" || bundleVariable(b.Benchmark) != ""
	stdoutPath := filepath.Join(dir, "benchmark.jsonl")
	if ownTrace {
		env = append(env, "GPUBENCH_ROCPROF_OUTPUT="+dir)
	} else {
		// Isolate benchmark stdout from the profiler's own console output.
		cmd = append([]string{profiler, "--kernel-trace", "-f", "csv", "-d", dir, "--", "sh", "-c", `out=$1; shift; exec "$@" >"$out"`, "gpubench", stdoutPath}, cmd...)
	}
	code, out, stderr, timedOut := runBenchmarkProc(cmd, env, timeout, false, b.Dir)
	if ownTrace {
		if err := os.WriteFile(stdoutPath, []byte(out), 0644); err != nil {
			return nil, err
		}
		out = ""
	}
	if err := os.WriteFile(filepath.Join(dir, "profiler.log"), []byte(out+stderr), 0644); err != nil {
		return nil, err
	}
	if timedOut {
		return nil, fmt.Errorf("timed out after %ds", timeout)
	}
	if code != 0 {
		return nil, fmt.Errorf("exit %d; see profiler.log and benchmark.jsonl", code)
	}
	data, err := os.ReadFile(stdoutPath)
	if err != nil {
		return nil, err
	}
	if v := validateRun(parseOutput(string(data)), b.Kernels, expectedRunParams(c.Axis, c.X, c.Params)); len(v) > 0 {
		return nil, fmt.Errorf("benchmark output: %s", joinLimited(v, 8))
	}
	var paths []string
	warmerSeen := false
	err = filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || !strings.HasSuffix(d.Name(), "kernel_trace.csv") {
			return nil
		}
		seen, err := inspectDispatchCSV(path, c.Benchmark == "pcie_bandwidth")
		if err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		warmerSeen = warmerSeen || seen
		rel, err := filepath.Rel(dir, path)
		if err == nil {
			paths = append(paths, rel)
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	if len(paths) == 0 {
		return nil, errors.New("no kernel trace CSV")
	}
	if requested, declared := c.Params["vector_add_warmup"]; declared && formatValue(requested) != strconv.FormatBool(warmerSeen) {
		return nil, fmt.Errorf("requested vector_add_warmup=%v but raw trace warmer present=%v", requested, warmerSeen)
	}
	return paths, nil
}

func inspectDispatchCSV(path string, hostTransfers bool) (bool, error) {
	warmer := false
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	rdr := csv.NewReader(f)
	header, err := rdr.Read()
	if err != nil {
		return false, err
	}
	fields := map[string]int{}
	for i, k := range header {
		fields[k] = i
	}
	keys := []string{"Dispatch_Id", "Agent_Id", "Queue_Id", "Kernel_Name", "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z"}
	_, wave := fields["Duration_ns"]
	if wave != (os.Getenv("GPUBENCH_TIMER") != "rocprofv3") {
		return false, errors.New("trace timing method differs from campaign")
	}
	if wave {
		keys = append(keys, "Kernel_Symbol", "Object_SHA256", "Source_SHA256", "GPU_Arch", "Group_Segment_Size", "Private_Segment_Size", "Kernarg_Storage", "Wave_Log_Storage")
	} else {
		keys = append(keys, "Start_Timestamp", "End_Timestamp")
	}
	for _, k := range keys {
		if _, ok := fields[k]; !ok {
			return false, fmt.Errorf("missing %s", k)
		}
	}
	for n := 0; ; n++ {
		row, err := rdr.Read()
		if err == io.EOF {
			if n == 0 && !(wave && hostTransfers) {
				return false, errors.New("empty kernel trace")
			}
			return warmer, nil
		}
		if err != nil {
			return false, err
		}
		name, _, _ := strings.Cut(row[fields["Kernel_Name"]], "(")
		warmer = warmer || name == "bench_warmer_kernel"
		if wave {
			duration, err := strconv.ParseUint(row[fields["Duration_ns"]], 10, 64)
			if err != nil || duration == 0 || duration%10 != 0 || row[fields["Kernel_Symbol"]] == "" || row[fields["Kernarg_Storage"]] == "" ||
				row[fields["Wave_Log_Storage"]] != "gpu-coarse" {
				return false, fmt.Errorf("invalid clock record on row %d", n+2)
			}
			for _, column := range []string{"Object_SHA256", "Source_SHA256"} {
				digest := row[fields[column]]
				if len(digest) != 64 || strings.Trim(digest, "0123456789abcdef") != "" {
					return false, fmt.Errorf("invalid %s on row %d", column, n+2)
				}
			}
			continue
		}
		start, a := strconv.ParseUint(row[fields["Start_Timestamp"]], 10, 64)
		end, b := strconv.ParseUint(row[fields["End_Timestamp"]], 10, 64)
		if a != nil || b != nil || end <= start {
			return false, fmt.Errorf("invalid dispatch timestamps on row %d", n+2)
		}
	}
}
