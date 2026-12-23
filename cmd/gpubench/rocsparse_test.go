package main

import (
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestRocSparseSweep(t *testing.T) {
	root := filepath.Join("..", "..")
	if len(discoverBenchmarks(root, nil, "", "rocsparse", "cuda")) != 0 {
		t.Fatal("ROCm only")
	}
	found := discoverBenchmarks(root, nil, "", "rocsparse", "rocm")
	if len(found) != 1 {
		t.Fatal("missing rocsparse")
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
	if len(want) != 88 || lines[0] != "size\toperation\tpattern\trhs" {
		t.Fatal("unexpected manifest")
	}
	series := map[string]int{}
	for _, cfg := range generateConfigs(p, true, nil, nil) {
		ns := cfg.NSDict
		key := fmt.Sprintf("%v\t%v\t%v", ns["operation"], ns["pattern"], ns["rhs"])
		row := fmt.Sprintf("%v\t%s", cfg.ScalingValue, key)
		if !want[row] || ns["vector_add_warmup"] != "false" {
			t.Fatal(row)
		}
		delete(want, row)
		series[key]++
	}
	if len(want) != 0 || len(series) != 8 || len(generateConfigs(p, false, nil, nil)) != 12 {
		t.Fatal("missing RocSparse cases")
	}
	for key, count := range series {
		expected := 12
		if strings.HasPrefix(key, "spgemm_numeric\t") {
			expected = 8
		}
		if count != expected {
			t.Fatalf("%s: %d cases", key, count)
		}
	}
}
