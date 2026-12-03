package main

import (
	"encoding/json"
	"os"
	"testing"
)

// Each wave layout sweeps 5 wave counts, 70 strides, 2 cache policies and 4
// loop counts. The warmer control is not swept.
func TestStridedStoreSweep(t *testing.T) {
	data, err := os.ReadFile("../../tier1/strided_store/hip/params.json")
	if err != nil {
		t.Fatal(err)
	}
	var manifest BenchmarkParams
	if err = json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}
	layouts := make(map[string]int)
	for _, cfg := range generateConfigs(&manifest, true, nil, nil) {
		layouts[cfg.NSDict["wave_layout"].(string)]++
	}
	if len(layouts) != 2 || layouts["shared"] != 2800 || layouts["private"] != 2800 {
		t.Fatalf("points per wave layout: %v, want 2800 shared and 2800 private", layouts)
	}
}
