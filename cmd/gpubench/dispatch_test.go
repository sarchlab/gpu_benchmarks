package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestDispatchWarmupDefaults(t *testing.T) {
	placement := discoverBenchmarks("../..", nil, "", "l2_index_placement", "rocm")
	if len(placement) != 1 {
		t.Fatal("expected the ROCm L2 index placement benchmark")
	}
	for _, tc := range []struct {
		args []string
		want string
	}{
		{nil, "false"},
		{[]string{"--calibration"}, "false"},
		{[]string{"--vector-add-warmup", "false"}, "false"},
		{[]string{"--calibration", "--vector-add-warmup", "true"}, "true"},
	} {
		cmd := dispatchCommand()
		if err := cmd.ParseFlags(tc.args); err != nil {
			t.Fatal(err)
		}
		got, err := cmd.Flags().GetString("vector-add-warmup")
		if err != nil || got != tc.want {
			t.Fatalf("warmup for %v: %q, %v", tc.args, got, err)
		}
		configs := generateConfigs(placement[0], true, nil, map[string]string{"vector_add_warmup": got})
		if len(configs) == 0 {
			t.Fatal("empty L2 index placement plan")
		}
		for _, cfg := range configs {
			env := buildEnv(placement[0].ScalingParam.Name, cfg.ScalingValue, cfg.NSDict)
			if !slices.Contains(env, "BENCH_PARAM_vector_add_warmup="+tc.want) {
				t.Fatalf("warmup for %v missing from benchmark environment", tc.args)
			}
			stored := toJSONString(cfg.NSDict)
			if !strings.Contains(stored, `"vector_add_warmup":"`+tc.want+`"`) {
				t.Fatalf("warmup for %v: unexpected stored parameters %s", tc.args, stored)
			}
		}
	}
	for _, cfg := range generateConfigs(placement[0], true, nil, nil) {
		if cfg.NSDict["vector_add_warmup"] != "false" {
			t.Fatalf("ordinary run enabled the warmer: %v", cfg.NSDict)
		}
	}
}

func TestDispatchWarmupResume(t *testing.T) {
	dir := t.TempDir()
	cases := []dispatchCase{{ID: 1, Params: map[string]interface{}{"vector_add_warmup": "true"}}}
	if err := writeDispatchJSON(filepath.Join(dir, "plan.json"), cases); err != nil {
		t.Fatal(err)
	}
	metadata := map[string]interface{}{
		"schema_version": 1, "benchmark_revision": "same", "repetitions": 7,
		"platform":        &PlatformInfo{Hostname: "host", GPUModel: "gpu"},
		"rocprof_version": "same", "cpu_verification": "off",
	}
	if err := writeDispatchJSON(filepath.Join(dir, "collection.json"), metadata); err != nil {
		t.Fatal(err)
	}
	if err := validateDispatchResume(".", dir, cases, metadata); err != nil {
		t.Fatalf("same warmup mode failed to resume: %v", err)
	}
	cases[0].Params["vector_add_warmup"] = "false"
	if err := validateDispatchResume(".", dir, cases, metadata); err == nil || !strings.Contains(err.Error(), "warmup") {
		t.Fatalf("expected warmup mismatch, got %v", err)
	}
}

func TestProfileDispatchPreservesEveryLaunch(t *testing.T) {
	t.Setenv("GPUBENCH_TIMER", "rocprofv3")
	dir := t.TempDir()
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("BENCH_PARAM_STALE", "bad")
	prof := `#!/bin/sh
set -eu
[ "$1 $2 $3 $4" = "--kernel-trace -f csv -d" ]
trace=$5; shift 6
"$@"
cat > "$trace/kernel_trace.csv" <<CSV
Dispatch_Id,Agent_Id,Queue_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Grid_Size_X,Grid_Size_Y,Grid_Size_Z,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z
0,1,1,bench_warmer_kernel(float*),7,16,64,1,1,64,1,1
1,1,1,work,20,31,64,1,1,64,1,1
2,1,1,work,55,77,64,1,1,64,1,1
CSV
echo profiler console
`
	bench := `#!/bin/sh
set -eu
[ -z "${BENCH_PARAM_STALE:-}" ]
[ "$BENCH_PARAM_size,$BENCH_PARAM_vector_add_warmup,$BENCH_PARAM_verify" = "64,true,true" ]
echo '{"type":"kernel","name":"work","time_ms":1,"params":{"size":64}}'
echo '{"type":"summary","total_time_ms":1}'
`
	for name, body := range map[string]string{"rocprofv3": prof, "example": bench} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0755); err != nil {
			t.Fatal(err)
		}
	}
	output := filepath.Join(dir, "out")
	paths, err := profileDispatch(&BenchmarkParams{Benchmark: "example", Tier: 1, Dir: dir, Kernels: []string{"work"}}, dispatchCase{Axis: "size", X: 64, Params: map[string]interface{}{"vector_add_warmup": "true"}}, output, 10, "on", dir, dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) != 1 {
		t.Fatalf("traces %v", paths)
	}
	raw, err := os.ReadFile(filepath.Join(output, paths[0]))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(string(raw), "work,") != 2 {
		t.Fatalf("lost dispatch: %s", raw)
	}
}

func TestInvalidDispatchTimes(t *testing.T) {
	t.Setenv("GPUBENCH_TIMER", "rocprofv3")
	f := filepath.Join(t.TempDir(), "kernel_trace.csv")
	err := os.WriteFile(f, []byte("Dispatch_Id,Agent_Id,Queue_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Grid_Size_X,Grid_Size_Y,Grid_Size_Z,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z\n1,1,1,x,9,2,1,1,1,1,1,1\n"), 0644)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := inspectDispatchCSV(f, false); err == nil {
		t.Fatal("accepted backwards timestamps")
	}
}

func TestSelfProfiledDispatchUsesWrapperTrace(t *testing.T) {
	t.Setenv("GPUBENCH_TIMER", "rocprofv3")
	dir := t.TempDir()
	// A nested profiler would run this sentinel and fail the test.
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	err := os.WriteFile(filepath.Join(dir, "rocprofv3"), []byte("#!/bin/sh\nexit 55\n"), 0755)
	if err != nil {
		t.Fatal(err)
	}
	body := `#!/bin/sh
set -eu
[ "$BENCH_PARAM_verify" = false ]
[ "$BENCH_PARAM_vector_add_warmup" = false ]
cat > "$GPUBENCH_ROCPROF_OUTPUT/device_kernel_trace.csv" <<CSV
Dispatch_Id,Agent_Id,Queue_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Grid_Size_X,Grid_Size_Y,Grid_Size_Z,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z
1,1,1,wide_read_x4,10,50,64,1,1,64,1,1
CSV
echo '{"type":"kernel","name":"wide_read_x4","time_ms":1,"params":{"rounds":8}}'
echo '{"type":"summary","total_time_ms":1}'
`
	if err := os.WriteFile(filepath.Join(dir, "wide_memory"), []byte(body), 0755); err != nil {
		t.Fatal(err)
	}
	b := &BenchmarkParams{Benchmark: "wide_memory", Tier: 1, Dir: dir, Kernels: []string{"wide_read_x4"}}
	out := filepath.Join(dir, "out")
	paths, err := profileDispatch(b, dispatchCase{Axis: "rounds", X: 8, Params: map[string]interface{}{"vector_add_warmup": "false"}}, out, 10, "off", dir, dir)
	if err != nil || len(paths) != 1 || paths[0] != "device_kernel_trace.csv" {
		t.Fatalf("%v: %v", paths, err)
	}
}

func TestDispatchVerificationMode(t *testing.T) {
	for _, tc := range []struct {
		flag        string
		calibration bool
		want        string
	}{
		{"", false, "on"}, {"", true, "off"},
		{"on", true, "on"}, {"off", false, "off"},
		{"invalid", true, ""},
	} {
		got, err := dispatchVerificationMode(tc.flag, tc.calibration)
		if got != tc.want || (err != nil) != (tc.want == "") {
			t.Errorf("mode(%q, calibration=%v) = %q, %v", tc.flag, tc.calibration, got, err)
		}
	}
}

func TestMI300XPlanResume(t *testing.T) {
	atomic := discoverBenchmarks("../..", nil, "", "atomic_operations", "rocm")
	full, err := dispatchPlan(atomic, "false", dispatchSelection{})
	if err != nil || len(full) != 441 {
		t.Fatalf("full plan: %d cases, %v", len(full), err)
	}
	compact, err := dispatchPlan(atomic, "false", dispatchSelection{compact: true})
	if err != nil || len(compact) != 434 {
		t.Fatalf("compact plan: %d cases, %v", len(compact), err)
	}
	dir := t.TempDir()
	if err := writeDispatchJSON(filepath.Join(dir, "plan.json"), full); err != nil {
		t.Fatal(err)
	}
	if err := validateDispatchResume(".", dir, compact, nil); err == nil || !strings.Contains(err.Error(), "plan differs") {
		t.Fatalf("expected plan mismatch before checking metadata, got %v", err)
	}
}

func TestClockedDispatchPlan(t *testing.T) {
	t.Setenv("GPUBENCH_TIMER", "")
	path, mode, err := dispatchProfiler("repo")
	if err != nil || mode != "wave-clock" || path != filepath.Join("repo", "common_hip", "wave_clock", "collect.py") {
		t.Fatalf("wrong default: %s %s %v", path, mode, err)
	}
	cmd := dispatchCommand()
	if n, err := cmd.Flags().GetInt("reps"); err != nil || n != 5 {
		t.Fatalf("wrong sample count %d %v", n, err)
	}
	plan := []dispatchCase{{ID: 1}, {ID: 2}, {ID: 3}}
	subset, err := caseSubset(plan, []int{1, 3})
	if err != nil || len(subset) != 2 || subset[1].ID != 2 || subset[1].SourceCase != 3 || plan[2].ID != 3 {
		t.Fatalf("incorrect subset: %+v %v", subset, err)
	}
	for _, bad := range [][]int{{2, 2}, {2, 1}, {0}, {1, 4}} {
		if _, err := caseSubset(plan, bad); err == nil {
			t.Errorf("accepted invalid subset %v", bad)
		}
	}
	t.Setenv("GPUBENCH_CLOCK_OBJECTS", "relative")
	if _, _, err := dispatchProfiler("repo"); err == nil {
		t.Fatal("relative object archive accepted")
	}
	t.Setenv("GPUBENCH_CLOCK_OBJECTS", t.TempDir())
	if _, _, err := dispatchProfiler("repo"); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GPUBENCH_TIMER", "unknown")
	if _, _, err := dispatchProfiler("repo"); err == nil {
		t.Fatal("unknown timer did not fail")
	}
}

func TestClockCSV(t *testing.T) {
	t.Setenv("GPUBENCH_TIMER", "wave-clock")
	header := "Dispatch_Id,Agent_Id,Queue_Id,Kernel_Name,Grid_Size_X,Grid_Size_Y,Grid_Size_Z,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z,Duration_ns,Kernel_Symbol,Object_SHA256,Source_SHA256,GPU_Arch,Private_Segment_Size,Group_Segment_Size,Kernarg_Storage,Wave_Log_Storage\n"
	sha, source := strings.Repeat("a", 64), strings.Repeat("b", 64)
	row := "1,2,3,step,64,1,1,64,1,1,190,step," + sha + "," + source + ",gfx942,0,0,gpu-coarse,gpu-coarse\n"
	f := filepath.Join(t.TempDir(), "trace.csv")
	for _, tc := range []struct {
		name, data string
		dma, ok    bool
	}{
		{"valid", header + row, false, true},
		{"zero", header + strings.Replace(row, "190", "0", 1), false, false},
		{"partial tick", header + strings.Replace(row, "190", "191", 1), false, false},
		{"bad object", header + strings.Replace(row, sha, "invalid", 1), false, false},
		{"wrong log", header + strings.Replace(row, "gpu-coarse,gpu-coarse", "gpu-coarse,cpu-fine-grained-kernarg", 1), false, false},
		{"bad source", header + strings.Replace(row, source, strings.Repeat("z", 64), 1), false, false},
		{"legacy", strings.Replace(header, "Duration_ns", "Start_Timestamp,End_Timestamp", 1), true, false},
		{"missing dispatch", header, false, false},
		{"host transfer", header, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := os.WriteFile(f, []byte(tc.data), 0644); err != nil {
				t.Fatal(err)
			}
			if _, err := inspectDispatchCSV(f, tc.dma); (err == nil) != tc.ok {
				t.Fatalf("accepted=%t, expected=%t, error=%v", err == nil, tc.ok, err)
			}
		})
	}
}
