package main

import (
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestRocBlasSweep(t *testing.T) {
	root := filepath.Join("..", "..")
	if len(discoverBenchmarks(root, nil, "", "rocblas", "cuda")) != 0 {
		t.Fatal("ROCm only")
	}
	found := discoverBenchmarks(root, nil, "", "rocblas", "rocm")
	if len(found) != 1 {
		t.Fatal("missing rocblas")
	}
	p := found[0]
	data, err := exec.Command("python3", filepath.Join(p.Dir, "cases.py")).Output()
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	want := map[string]bool{}
	for _, line := range lines[1:] {
		want[line] = true
	}
	if len(want) != 72 || lines[0] != "size\toperation\ttranspose\tbatch_count" {
		t.Fatal("unexpected manifest")
	}
	series := map[string]int{}
	for _, cfg := range generateConfigs(p, true, nil, nil) {
		ns := cfg.NSDict
		key := fmt.Sprintf("%s\t%s\t%v", ns["operation"], ns["transpose"], ns["batch_count"])
		row := fmt.Sprintf("%v\t%s", cfg.ScalingValue, key)
		if !want[row] || ns["vector_add_warmup"] != "false" {
			t.Fatal(row)
		}
		delete(want, row)
		series[key]++
	}
	if len(want) != 0 || len(series) != 6 || len(generateConfigs(p, false, nil, nil)) != 12 {
		t.Fatal("missing rocBLAS cases")
	}
	for key, count := range series {
		if count != 12 {
			t.Fatalf("%s: %d cases", key, count)
		}
	}
}
