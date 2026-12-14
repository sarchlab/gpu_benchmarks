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
	for name, axis := range map[string]string{"aiter_rope": "heads", "aiter_silu_and_mul": "width"} {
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
			if lines[0] != "rows\t"+axis+"\tdtype" {
				t.Fatalf("unexpected header %q", lines[0])
			}
			want := map[string]bool{}
			for _, row := range lines[1:] {
				want[row] = true
			}
			if len(want) != 84 || len(generateConfigs(p, false, nil, nil)) != 21 {
				t.Fatal("expected 21 row counts for each of four settings")
			}
			for _, cfg := range generateConfigs(p, true, nil, nil) {
				ns := cfg.NSDict
				key := fmt.Sprintf("%v\t%v\t%s", cfg.ScalingValue, ns[axis], ns["dtype"])
				if !want[key] || ns["vector_add_warmup"] != "true" {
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
