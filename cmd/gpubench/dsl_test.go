package main

import (
	"bytes"
	"encoding/json"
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
