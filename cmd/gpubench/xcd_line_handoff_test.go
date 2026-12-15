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
