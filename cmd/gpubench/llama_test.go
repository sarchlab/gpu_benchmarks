package main

import (
	"bytes"
	"encoding/json"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestLlamaSweep(t *testing.T) {
	root := filepath.Join("..", "..")
	raw, err := exec.Command("python3", filepath.Join(root, "tier5", "llama_common", "cases.py")).Output()
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]bool{}
	for i, row := range bytes.Split(bytes.TrimSpace(raw), []byte("\n")) {
		var c map[string]interface{}
		if err := json.Unmarshal(row, &c); err != nil {
			t.Fatal(err)
		}
		if c["id"] != float64(i) {
			t.Fatalf("incorrect case ID %v", c)
		}
		delete(c, "id")
		delete(c, "vocab")
		delete(c, "generated")
		key, _ := json.Marshal(c)
		if want[string(key)] {
			t.Fatalf("duplicate case %s", key)
		}
		want[string(key)] = true
	}
	if len(want) != 264 {
		t.Fatal(len(want))
	}
	for _, name := range []string{"tinystories_inference", "smollm2_inference"} {
		found := discoverBenchmarks(root, nil, "", name, "rocm")
		if len(found) != 1 || len(discoverBenchmarks(root, nil, "", name, "cuda")) != 0 {
			t.Fatal("expected ROCm-only benchmark", name)
		}
		p := found[0]
		for _, cfg := range generateConfigs(p, true, nil, nil) {
			params := expectedRunParams(p.ScalingParam.Name, cfg.ScalingValue, cfg.NSDict)
			params["benchmark"] = name
			key, _ := json.Marshal(params)
			if !want[string(key)] {
				t.Fatalf("extra case %s", key)
			}
			delete(want, string(key))
		}
		t.Setenv("DSL_BUNDLE", t.TempDir())
		t.Setenv("LLAMA_BUNDLE", "")
		if len(availableBundles([]*BenchmarkParams{p})) != 0 {
			t.Fatal("missing bundle was selected")
		}
		t.Setenv("LLAMA_BUNDLE", t.TempDir())
		if len(availableBundles([]*BenchmarkParams{p})) != 1 {
			t.Fatal("available bundle skipped")
		}
	}
	if len(want) != 0 {
		t.Fatal("missing cases", len(want))
	}
}
