package main

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestDSLSweep(t *testing.T) {
	root := filepath.Join("..", "..")
	found := discoverBenchmarks(root, nil, "", "dsl", "rocm")
	if len(found) != 1 || len(discoverBenchmarks(root, nil, "", "dsl", "cuda")) != 0 {
		t.Fatal("expected one ROCm-only DSL benchmark")
	}
	p := found[0]
	raw, err := exec.Command("python3", filepath.Join(p.Dir, "cases.py")).Output()
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]bool{}
	for _, row := range bytes.Split(bytes.TrimSpace(raw), []byte("\n")) {
		var c struct {
			Size   int
			Op     string
			DSL    string
			Params map[string]interface{}
		}
		if err := json.Unmarshal(row, &c); err != nil {
			t.Fatal(err)
		}
		c.Params["size"] = c.Size
		c.Params["op"] = c.Op
		c.Params["dsl"] = c.DSL
		key, err := json.Marshal(c.Params)
		if err != nil {
			t.Fatal(err)
		}
		want[string(key)] = true
	}
	if len(want) != 2692 {
		t.Fatal(len(want))
	}
	for _, cfg := range generateConfigs(p, true, nil, nil) {
		fields := map[string]interface{}{"size": cfg.ScalingValue}
		for name, value := range cfg.NSDict {
			if !measurementParams[name] && value != float64(0) && value != "-" {
				fields[name] = value
			}
		}
		key, err := json.Marshal(fields)
		if err != nil || !want[string(key)] {
			t.Fatalf("extra config: %s", key)
		}
		delete(want, string(key))
	}
	if len(want) > 0 {
		t.Fatalf("missing %d configurations", len(want))
	}
}

func TestDSLSelfProfile(t *testing.T) {
	t.Setenv("GPUBENCH_TIMER", "rocprofv3")
	dir := t.TempDir()
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("DSL_BUNDLE", "")
	b := &BenchmarkParams{Benchmark: "dsl", Tier: 4, Language: "python", Dir: dir, Kernels: []string{"dsl_vector_add"}}
	other := &BenchmarkParams{Benchmark: "triton_vector_add"}
	if got := availableBundles([]*BenchmarkParams{b, other}); len(got) != 1 || got[0] != other {
		t.Fatal(got)
	}
	t.Setenv("DSL_BUNDLE", dir)
	if len(availableBundles([]*BenchmarkParams{b})) != 1 {
		t.Fatal("bundle was not selected")
	}
	if err := os.WriteFile(filepath.Join(dir, "rocprofv3"), []byte("#!/bin/sh\nexit 55\n"), 0755); err != nil {
		t.Fatal(err)
	}
	src := `import os,json,pathlib
p=pathlib.Path(os.environ["GPUBENCH_ROCPROF_OUTPUT"])
p.joinpath("kernel_trace.csv").write_text("Dispatch_Id,Agent_Id,Queue_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Grid_Size_X,Grid_Size_Y,Grid_Size_Z,Workgroup_Size_X,Workgroup_Size_Y,Workgroup_Size_Z\n1,1,1,vector_add,10,50,128,1,1,128,1,1\n")
print(json.dumps(dict(type="kernel",name="dsl_vector_add",time_ms=1,params={"size":1024})))
print(json.dumps(dict(type="summary",total_time_ms=1)))
`
	if err := os.WriteFile(filepath.Join(dir, "bench.py"), []byte(src), 0644); err != nil {
		t.Fatal(err)
	}
	paths, err := profileDispatch(b, dispatchCase{Axis: "size", X: 1024}, filepath.Join(dir, "out"), 10, "on", dir, dir)
	if err != nil || len(paths) != 1 {
		t.Fatal(paths, err)
	}
}
