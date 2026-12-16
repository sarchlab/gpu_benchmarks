package main

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"
)

func TestStridedStoreArbitrationSweep(t *testing.T) {
	data, err := os.ReadFile("../../tier1/strided_store_arbitration/hip/params.json")
	if err != nil {
		t.Fatal(err)
	}
	var manifest BenchmarkParams
	if err = json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}
	if points := generateConfigs(&manifest, false, nil, nil); len(points) != 4 {
		t.Fatalf("default series has %d points, want 4", len(points))
	}
	want := map[string]bool{}
	for _, placement := range []string{"one_group", "two_groups_one_cu", "two_groups_two_cus"} {
		for _, waves := range []int{8, 16} {
			for _, stride := range []int{128, 256, 1024} {
				for _, phase := range []int{0, 1, 2, 4} {
					if placement != "one_group" && (waves != 16 || phase == 4) {
						continue
					}
					for _, writes := range []int{1, 8, 64, 512} {
						want[fmt.Sprint(placement, "/", waves, "/", stride, "/", phase, "/", writes)] = true
					}
				}
			}
		}
	}
	for _, cfg := range generateConfigs(&manifest, true, nil, nil) {
		key := fmt.Sprint(cfg.NSDict["placement"], "/", cfg.NSDict["num_waves"], "/", cfg.NSDict["lane_stride_bytes"], "/", cfg.NSDict["phase_lines"], "/", cfg.ScalingValue)
		if !want[key] {
			t.Fatalf("unexpected or duplicate sweep point %s", key)
		}
		delete(want, key)
	}
	if len(want) > 0 {
		t.Fatalf("missing %d sweep points", len(want))
	}
}
