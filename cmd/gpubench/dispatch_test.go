package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestProfileDispatchPreservesEveryLaunch(t *testing.T) {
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
1,1,1,work,20,31,64,1,1,64,1,1
2,1,1,work,55,77,64,1,1,64,1,1
CSV
echo profiler console
`
	bench := `#!/bin/sh
set -eu
[ -z "${BENCH_PARAM_STALE:-}" ]
[ "$BENCH_PARAM_size,$BENCH_PARAM_vector_add_warmup" = "64,true" ]
echo '{"type":"kernel","name":"work","time_ms":1,"params":{"size":64}}'
echo '{"type":"summary","total_time_ms":1}'
`
	for name, body := range map[string]string{"rocprofv3": prof, "example": bench} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0755); err != nil {
			t.Fatal(err)
		}
	}
	output := filepath.Join(dir, "out")
	paths, err := profileDispatch(&BenchmarkParams{Benchmark: "example", Tier: 1, Dir: dir, Kernels: []string{"work"}}, dispatchCase{Axis: "size", X: 64, Params: map[string]interface{}{"vector_add_warmup": "true"}}, output, 10)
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
	f := filepath.Join(t.TempDir(), "kernel_trace.csv")
	err := os.WriteFile(f, []byte("Dispatch_Id,Agent_Id,Queue_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Grid_Size_X,Grid_Size_Y,Grid_Size_Z,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z\n1,1,1,x,9,2,1,1,1,1,1,1\n"), 0644)
	if err != nil {
		t.Fatal(err)
	}
	if err := validateDispatchCSV(f); err == nil {
		t.Fatal("accepted backwards timestamps")
	}
}
