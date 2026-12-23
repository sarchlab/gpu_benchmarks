package main

import (
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestRocFFTSweep(t *testing.T) {
	root := filepath.Join("..", "..")
	if len(discoverBenchmarks(root, nil, "", "rocfft", "cuda")) != 0 {
		t.Fatal("ROCm only")
	}
	found := discoverBenchmarks(root, nil, "", "rocfft", "rocm")
	if len(found) != 1 {
		t.Fatal("missing rocfft")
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
	if len(want) != 29 || lines[0] != "size\trank\tbatch_count" {
		t.Fatal("unexpected manifest")
	}
	series := map[string]int{}
	for _, cfg := range generateConfigs(p, true, nil, nil) {
		ns := cfg.NSDict
		key := fmt.Sprintf("%v\t%v", ns["rank"], ns["batch_count"])
		row := fmt.Sprintf("%v\t%s", cfg.ScalingValue, key)
		if !want[row] || ns["vector_add_warmup"] != "false" {
			t.Fatal(row)
		}
		delete(want, row)
		series[key]++
	}
	if len(want) != 0 || len(series) != 4 || len(generateConfigs(p, false, nil, nil)) != 9 {
		t.Fatal("missing RocFFT cases")
	}
	for key, count := range series {
		if count != map[string]int{"1\t1": 9, "1\t8": 9, "2\t1": 6, "3\t1": 5}[key] {
			t.Fatalf("%s: %d cases", key, count)
		}
	}
}
