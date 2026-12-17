package main

import (
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"sync/atomic"
	"syscall"

	"github.com/spf13/cobra"
)

// Exit codes matching Python version.
const (
	ExitOK         = 0
	ExitSomeFailed = 1
	ExitUsage      = 2
	ExitNoBench    = 3
	ExitDB         = 4
	ExitInt        = 130
)

// Default values.
const (
	DefaultReps         = 7
	DefaultDB           = "results.db"
	DefaultTimeout      = 60
	DefaultTraceTimeout = 3600
)

// Trace pipelines selectable with `gpubench run --tracer`.
const (
	TracerV1 = "v1"   // bb_triosim-style tracer: seekable .trace.zst per kernel
	TracerV2 = "v2.0" // Accel-Sim 2.0 tracer: .trace.xz, post-processed to .tracez
)

// Global interrupt flag. Written by the signal-handler goroutine and read by
// the execution loops, so it must be accessed atomically.
var interrupted atomic.Bool

func setupInterruptHandler() {
	c := make(chan os.Signal, 1)
	signal.Notify(c, syscall.SIGINT, syscall.SIGTERM, syscall.SIGHUP)
	go func() {
		// Single goroutine drains c, so the Load-then-Store below is race-free
		// here; the atomic exists for the readers in the run loops.
		for range c {
			if interrupted.Load() {
				// Second Ctrl+C: the graceful path is already in progress but
				// the current run may be long (up to the trace timeout) — force
				// an immediate exit instead of swallowing the signal.
				eprint("\n⚠  Force quit (second interrupt) — exiting now; current run not saved.")
				releaseActiveClockLock()
				os.Exit(ExitInt)
			}
			interrupted.Store(true)
			eprint("\n⚠  Interrupted — finishing current run, then saving partial results... (Ctrl+C again to force quit)")
		}
	}()
}

func eprint(a ...interface{}) {
	fmt.Fprintln(os.Stderr, a...)
}

func eprintf(format string, a ...interface{}) {
	fmt.Fprintf(os.Stderr, format, a...)
}

// warnIfStale warns when the gpubench binary is older than its Go sources
// (./gpubench is built by `make gpubench`; `git pull` and `gpubench compile`
// do not rebuild it, so new flags would be missing).
func warnIfStale() {
	exe, err := os.Executable()
	if err != nil {
		return
	}
	st, err := os.Stat(exe)
	if err != nil {
		return
	}
	srcs, _ := filepath.Glob(filepath.Join(filepath.Dir(exe), "cmd", "gpubench", "*.go"))
	for _, src := range srcs {
		if s, err := os.Stat(src); err == nil && s.ModTime().After(st.ModTime()) {
			eprintf("WARNING: %s is older than %s; rebuild it with `make gpubench`.\n",
				exe, filepath.Base(src))
			return
		}
	}
}

func main() {
	warnIfStale()
	rootCmd := &cobra.Command{
		Use:   "gpubench",
		Short: "GPU Benchmark Suite CLI — compile, run, and analyze GPU benchmarks",
		Run: func(cmd *cobra.Command, args []string) {
			cmd.Help()
			os.Exit(ExitUsage)
		},
	}

	// --- list command ---
	listCmd := &cobra.Command{
		Use:   "list",
		Short: "List available benchmarks",
		RunE: func(cmd *cobra.Command, args []string) error {
			tier, _ := cmd.Flags().GetString("tier")
			suite, _ := cmd.Flags().GetString("suite")
			jsonOut, _ := cmd.Flags().GetBool("json")
			os.Exit(cmdList(tier, suite, jsonOut))
			return nil
		},
	}
	listCmd.Flags().String("tier", "", "Filter by tier (1-5)")
	listCmd.Flags().String("suite", "", "Filter by suite")
	listCmd.Flags().Bool("json", false, "JSON output")

	// --- compile command ---
	compileCmd := &cobra.Command{
		Use:   "compile",
		Short: "Compile C++ benchmarks",
		RunE: func(cmd *cobra.Command, args []string) error {
			tier, _ := cmd.Flags().GetString("tier")
			suite, _ := cmd.Flags().GetString("suite")
			benchmark, _ := cmd.Flags().GetString("benchmark")
			platform, _ := cmd.Flags().GetString("platform")
			jobs, _ := cmd.Flags().GetInt("jobs")
			verbose, _ := cmd.Flags().GetBool("verbose")
			os.Exit(cmdCompile(tier, suite, benchmark, platform, jobs, verbose))
			return nil
		},
	}
	compileCmd.Flags().String("tier", "", "Filter by tier")
	compileCmd.Flags().String("suite", "", "Filter by suite")
	compileCmd.Flags().String("benchmark", "", "Filter by benchmark name")
	compileCmd.Flags().String("platform", "", "Platform: cuda, rocm")
	compileCmd.Flags().Int("jobs", 0, "Parallel jobs")
	compileCmd.Flags().Bool("verbose", false, "Verbose output")

	// --- run command ---
	runCmd := &cobra.Command{
		Use:   "run",
		Short: "Run benchmarks",
		RunE: func(cmd *cobra.Command, args []string) error {
			tier, _ := cmd.Flags().GetString("tier")
			suite, _ := cmd.Flags().GetString("suite")
			benchmark, _ := cmd.Flags().GetString("benchmark")
			reps, _ := cmd.Flags().GetString("reps")
			db, _ := cmd.Flags().GetString("db")
			platform, _ := cmd.Flags().GetString("platform")
			sweepNS, _ := cmd.Flags().GetBool("sweep-non-scaling")
			timeout, _ := cmd.Flags().GetString("timeout")
			scalingValues, _ := cmd.Flags().GetString("scaling-values")
			vectorAddWarmup, _ := cmd.Flags().GetString("vector-add-warmup")
			dryRun, _ := cmd.Flags().GetBool("dry-run")
			continueOnError, _ := cmd.Flags().GetBool("continue-on-error")
			verbose, _ := cmd.Flags().GetBool("verbose")
			collectTrace, _ := cmd.Flags().GetString("collect-trace")
			traceOutput, _ := cmd.Flags().GetString("trace-output")
			postProcess, _ := cmd.Flags().GetString("post-process")
			resumeTrace, _ := cmd.Flags().GetBool("resume-trace")
			cleanIncomplete, _ := cmd.Flags().GetBool("trace-clean-incomplete")
			traceSample, _ := cmd.Flags().GetString("trace-sample")
			traceSizes, _ := cmd.Flags().GetInt("trace-sizes")
			tracer, _ := cmd.Flags().GetString("tracer")
			params, _ := cmd.Flags().GetStringArray("param")
			profilers, _ := cmd.Flags().GetString("profilers")
			lockClock, _ := cmd.Flags().GetInt("lock-clock")
			expectClock, _ := cmd.Flags().GetInt("expect-clock")
			ncuTimeout, _ := cmd.Flags().GetString("ncu-timeout")
			resume, _ := cmd.Flags().GetBool("resume")
			paramsFile, _ := cmd.Flags().GetString("params-file")

			os.Exit(cmdRun(runArgs{
				tier:            tier,
				suite:           suite,
				benchmark:       benchmark,
				reps:            reps,
				db:              db,
				platform:        platform,
				sweepNonScaling: sweepNS,
				timeout:         timeout,
				scalingValues:   scalingValues,
				vectorAddWarmup: vectorAddWarmup,
				dryRun:          dryRun,
				continueOnError: continueOnError,
				verbose:         verbose,
				collectTrace:    collectTrace,
				traceOutput:     traceOutput,
				postProcess:     postProcess,
				resumeTrace:     resumeTrace,
				cleanIncomplete: cleanIncomplete,
				traceSample:     traceSample,
				traceSizes:      traceSizes,
				tracer:          tracer,
				params:          params,
				profilers:       profilers,
				lockClockMHz:    lockClock,
				expectClockMHz:  expectClock,
				ncuTimeout:      ncuTimeout,
				resume:          resume,
				paramsFile:      paramsFile,
			}))
			return nil
		},
	}
	runCmd.Flags().String("tier", "", "Filter by tier")
	runCmd.Flags().String("suite", "", "Filter by suite")
	runCmd.Flags().String("benchmark", "", "Filter by benchmark name")
	runCmd.Flags().String("reps", "", "Repetitions (default: 7)")
	runCmd.Flags().String("db", "", "SQLite file (default: results.db)")
	runCmd.Flags().String("platform", "", "Platform: cuda, rocm")
	runCmd.Flags().Bool("sweep-non-scaling", true, "Sweep non-scaling params (use --sweep-non-scaling=false for defaults only)")
	runCmd.Flags().String("timeout", "", "Timeout secs (default: 60)")
	runCmd.Flags().String("scaling-values", "", "Override values (csv)")
	runCmd.Flags().StringArray("param", nil, "Pin a non-scaling param to one of its declared values: name=value (repeatable; requires --benchmark)")
	runCmd.Flags().String("vector-add-warmup", "", "Override cold-cache warmer for all benchmarks: true/false (default: per-benchmark, true)")
	runCmd.Flags().Bool("dry-run", false, "Dry run")
	runCmd.Flags().Bool("continue-on-error", false, "Continue on error")
	runCmd.Flags().Bool("verbose", false, "Verbose output")
	runCmd.Flags().String("collect-trace", "", "Path to NVBit tracer_tool.so for instruction trace collection")
	runCmd.Flags().String("trace-output", "./traces", "Output directory for collected traces (default: ./traces)")
	runCmd.Flags().String("post-process", "", "Optional post-processing binary to run after trace collection")
	runCmd.Flags().Bool("resume-trace", false, "Skip trace configs that already have complete or timed-out trace outputs")
	runCmd.Flags().Bool("trace-clean-incomplete", false, "When resuming traces, delete incomplete config trace directories before retrying")
	runCmd.Flags().String("trace-sample", "", "PTRACE_SAMPLE spec for the live-sampling tracer (e.g. 'corner'); empty = full tracing")
	runCmd.Flags().Int("trace-sizes", 0, "Trace only the N smallest scaling values per benchmark (0 = all configs)")
	runCmd.Flags().String("profilers", "", "Hardware ground truth: comma list of event, nsys, ncu; each config and rep runs once per profiler (locks the GPU clock; empty = legacy event-only run)")
	runCmd.Flags().Int("lock-clock", 0, "With --profilers: lock the GPU core clock (MHz) with sudo nvidia-smi -lgc, reset with -rgc at the end; 0 = no lock (default; the H100 PCIe locks at most at 1620 MHz)")
	runCmd.Flags().Int("expect-clock", DefaultExpectClockMHz, "With --profilers: SM clock (MHz) ncu must measure; preflight fails beyond 5%, runs beyond 2% get a warning; 0 = no check")
	runCmd.Flags().String("ncu-timeout", "", "Per-run timeout secs under ncu (default: max(10 x --timeout, 600))")
	runCmd.Flags().String("params-file", "", "Sweep from this manifest next to each params.json instead (e.g. params_selected.json from simulation_run.py select); benchmarks without it or excluded are skipped")
	runCmd.Flags().Bool("resume", false, "With --profilers: skip (config, rep, profiler) runs already stored ok or n/a in --db")
	runCmd.Flags().String("tracer", TracerV1, "Trace pipeline: v1 (.trace.zst) or v2.0 (Accel-Sim 2.0 .tracez; needs --post-process)")

	// --- info command ---
	infoCmd := &cobra.Command{
		Use:   "info",
		Short: "Display platform information",
		RunE: func(cmd *cobra.Command, args []string) error {
			jsonOut, _ := cmd.Flags().GetBool("json")
			os.Exit(cmdInfo(jsonOut))
			return nil
		},
	}
	infoCmd.Flags().Bool("json", false, "JSON output")

	// --- validate command ---
	validateCmd := &cobra.Command{
		Use:   "validate",
		Short: "Validate params.json files",
		RunE: func(cmd *cobra.Command, args []string) error {
			tier, _ := cmd.Flags().GetString("tier")
			suite, _ := cmd.Flags().GetString("suite")
			benchmark, _ := cmd.Flags().GetString("benchmark")
			os.Exit(cmdValidate(tier, suite, benchmark))
			return nil
		},
	}
	validateCmd.Flags().String("tier", "", "Filter by tier")
	validateCmd.Flags().String("suite", "", "Filter by suite")
	validateCmd.Flags().String("benchmark", "", "Filter by benchmark name")

	// --- export command ---
	exportCmd := &cobra.Command{
		Use:   "export",
		Short: "Export benchmark results as JSON",
		RunE: func(cmd *cobra.Command, args []string) error {
			db, _ := cmd.Flags().GetString("db")
			format, _ := cmd.Flags().GetString("format")
			session, _ := cmd.Flags().GetString("session")
			os.Exit(cmdExport(db, format, session))
			return nil
		},
	}
	exportCmd.Flags().String("db", DefaultDB, "SQLite database file")
	exportCmd.Flags().String("format", "json", "Output format (json)")
	exportCmd.Flags().String("session", "", "Export specific session ID")

	rootCmd.AddCommand(dispatchCommand(), listCmd, compileCmd, runCmd, infoCmd, validateCmd, exportCmd)

	if err := rootCmd.Execute(); err != nil {
		os.Exit(ExitUsage)
	}
}
