package main

import (
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestAiterRMSNormSweep(t *testing.T) {
	root := filepath.Join("..", "..")
	if len(discoverBenchmarks(root, nil, "", "aiter_rmsnorm", "cuda")) != 0 {
		t.Fatal("unexpected CUDA registration")
	}
	found := discoverBenchmarks(root, nil, "", "aiter_rmsnorm", "rocm")
	if len(found) != 1 {
		t.Fatal("missing AITER RMSNorm")
	}
	p := found[0]
	data, err := exec.Command("python3", filepath.Join(p.Dir, "cases.py")).Output()
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]bool{}
	for _, row := range strings.Split(strings.TrimSpace(string(data)), "\n")[1:] {
		want[row] = true
	}
	if len(want) != 544 || len(generateConfigs(p, false, nil, nil)) != 34 {
		t.Fatal("expected 34 rows at each of 16 settings")
	}
	for _, cfg := range generateConfigs(p, true, nil, nil) {
		ns := cfg.NSDict
		key := fmt.Sprintf("%v\t%v\t%s\t%s", cfg.ScalingValue, ns["hidden"], ns["dtype"], ns["mode"])
		if !want[key] || ns["vector_add_warmup"] != "false" {
			t.Fatalf("unexpected or unheated case %s", key)
		}
		delete(want, key)
	}
	if len(want) != 0 {
		t.Fatalf("%d cases missing from gpubench", len(want))
	}
}
