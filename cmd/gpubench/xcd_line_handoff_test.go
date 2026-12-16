package main

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"
)

func TestXCDHandoffSweep(t *testing.T) {
	const path = "../../tier1/xcd_line_handoff/hip/params.json"
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]interface{}
	if err = json.Unmarshal(data, &raw); err != nil {
		t.Fatal(err)
	}
	if errs, _ := validateParams(raw, path); len(errs) > 0 {
		t.Fatal(errs)
	}
	var b BenchmarkParams
	if err = json.Unmarshal(data, &b); err != nil {
		t.Fatal(err)
	}
	if len(generateConfigs(&b, false, nil, nil)) != 13 {
		t.Fatal("default line sweep changed")
	}
	seen := map[string]bool{}
	counts := map[any]int{}
	for _, cfg := range generateConfigs(&b, true, nil, nil) {
		p := cfg.NSDict
		key := fmt.Sprint(p, "/", cfg.ScalingValue)
		if seen[key] {
			t.Fatal("duplicate", key)
		}
		seen[key] = true
		counts[p["pattern"]]++
		switch p["pattern"] {
		case "line_handoff":
			if p["rotation"] != 0.0 || p["producer_op"] != "write" || p["bytes_per_wave"] != 4096.0 || p["consumer_op"] == "write" {
				t.Fatal("invalid line sweep", key)
			}
		case "block_handoff":
			if p["writers_per_line"] != 1.0 || (p["consumer_buffer"] == "other" && p["rotation"] != 0.0) {
				t.Fatal("invalid block sweep", key)
			}
		}
	}
	if len(seen) != 1740 || counts["line_handoff"] != 156 || counts["block_handoff"] != 1584 {
		t.Fatal(counts)
	}
}

// Opt in on a GPU host to exercise both patterns through the gpubench run gate.
func TestXCDHandoffOutput(t *testing.T) {
	binary := os.Getenv("GPUBENCH_XCD_HANDOFF_BINARY")
	if binary == "" {
		t.Skip("set GPUBENCH_XCD_HANDOFF_BINARY to the absolute path of a gfx942 binary")
	}
	data, err := os.ReadFile("../../tier1/xcd_line_handoff/hip/params.json")
	if err != nil {
		t.Fatal(err)
	}
	var b BenchmarkParams
	if err = json.Unmarshal(data, &b); err != nil {
		t.Fatal(err)
	}
	seen := map[any]bool{}
	for _, cfg := range generateConfigs(&b, true, []interface{}{512.0, 2048.0}, nil) {
		pattern := cfg.NSDict["pattern"]
		if seen[pattern] {
			continue
		}
		seen[pattern] = true
		env := buildEnv(b.ScalingParam.Name, cfg.ScalingValue, cfg.NSDict)
		code, out, stderr, timedOut := runBenchmarkProc([]string{binary}, env, 60, false, ".")
		if code != 0 || timedOut {
			t.Fatalf("%s failed: %s %s", pattern, stderr, out)
		}
		want := expectedRunParams(b.ScalingParam.Name, cfg.ScalingValue, cfg.NSDict)
		parsed := parseOutput(out)
		if errs := validateRun(parsed, b.Kernels, want); len(errs) > 0 || len(parsed.Kernels) != 2 {
			t.Errorf("%s rejected: %v\n%s", pattern, errs, out)
		}
	}
	if len(seen) != 2 {
		t.Fatal("missing line or block test case")
	}
}
