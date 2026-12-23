package main

import (
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestAiterOpsSweeps(t *testing.T) {
	root := filepath.Join("..", "..")
	for _, spec := range []struct {
		name, scale, axis string
		points, series    int
	}{
		{"aiter_per_token_quant", "rows", "width", 12, 6},
		{"aiter_moe_topk", "rows", "experts", 12, 2},
		{"aiter_rope", "rows", "heads", 21, 4},
		{"aiter_silu_and_mul", "rows", "width", 21, 4},
		{"aiter_flash_attention", "tokens", "kv_heads", 18, 2},
		{"aiter_paged_attention", "context", "batch", 24, 2},
	} {
		name, axis := spec.name, spec.axis
		t.Run(name, func(t *testing.T) {
			if len(discoverBenchmarks(root, nil, "", name, "cuda")) != 0 {
				t.Fatal("unexpected CUDA registration")
			}
			found := discoverBenchmarks(root, nil, "", name, "rocm")
			if len(found) != 1 {
				t.Fatal("missing AITER benchmark")
			}
			p := found[0]
			cmd := exec.Command("python3", "../aiter_common/cases.py")
			cmd.Dir = p.Dir
			data, err := cmd.Output()
			if err != nil {
				t.Fatal(err)
			}
			lines := strings.Split(strings.TrimSpace(string(data)), "\n")
			header := spec.scale + "\t" + axis
			if spec.scale == "rows" {
				header += "\tdtype"
			}
			if lines[0] != header {
				t.Fatalf("unexpected header %q", lines[0])
			}
			want := map[string]bool{}
			for _, row := range lines[1:] {
				want[row] = true
			}
			if len(want) != spec.points*spec.series || len(generateConfigs(p, false, nil, nil)) != spec.points {
				t.Fatalf("expected %d points per series and %d series", spec.points, spec.series)
			}
			for _, cfg := range generateConfigs(p, true, nil, nil) {
				ns := cfg.NSDict
				key := fmt.Sprintf("%v\t%v", cfg.ScalingValue, ns[axis])
				if spec.scale == "rows" {
					key += "\t" + ns["dtype"].(string)
				}
				if !want[key] || ns["vector_add_warmup"] != "false" {
					t.Fatalf("unexpected or unheated case %s", key)
				}
				delete(want, key)
			}
			if len(want) != 0 {
				t.Fatalf("%d cases missing from gpubench", len(want))
			}
		})
	}
}
