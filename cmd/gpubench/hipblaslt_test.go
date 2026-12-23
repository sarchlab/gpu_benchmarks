package main

import (
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestHipblasLtSweep(t *testing.T) {
	root := filepath.Join("..", "..")
	if len(discoverBenchmarks(root, nil, "", "hipblaslt_gemm", "cuda")) != 0 {
		t.Fatal("ROCm only")
	}
	found := discoverBenchmarks(root, nil, "", "hipblaslt_gemm", "rocm")
	if len(found) != 1 {
		t.Fatal("missing hipblaslt_gemm")
	}
	p := found[0]
	data, err := exec.Command("python3", filepath.Join(p.Dir, "cases.py")).Output()
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	expected := map[string]bool{}
	for _, row := range lines[1:] {
		expected[row] = true
	}
	configs := generateConfigs(p, true, nil, nil)
	if len(configs) != 980 || len(expected) != 980 {
		t.Fatalf("CLI: %d, TSV: %d", len(configs), len(expected))
	}
	series := map[string]int{}
	dtypes := map[string]int{}
	for _, cfg := range configs {
		ns := cfg.NSDict
		if ns["vector_add_warmup"] != "false" {
			t.Fatal("expected the warmer to default to false")
		}
		k := fmt.Sprintf("%s\t%s\t%s\t%s\t%v", ns["shape"], ns["dtype"], ns["transpose"], ns["epilogue"], ns["batch_count"])
		row := fmt.Sprintf("%v\t%s", cfg.ScalingValue, k)
		if !expected[row] {
			t.Fatalf("extra or duplicate: %s", row)
		}
		delete(expected, row)
		series[k]++
		dtypes[ns["dtype"].(string)]++
	}
	if len(series) != 56 || dtypes["fp8"] != 98 || dtypes["fp32"] != 126 || dtypes["bf16"] != 378 || dtypes["fp16"] != 378 {
		t.Fatalf("%d series, %v", len(series), dtypes)
	}
	if len(generateConfigs(p, false, nil, nil)) != 18 {
		t.Fatal("expected 18 default square points")
	}
	pinned, err := pinNonScaling(p, []paramPin{{Name: "dtype", Value: "fp8"}})
	if err != nil {
		t.Fatal(err)
	}
	narrow := generateConfigs(pinned, true, []interface{}{float64(1)}, map[string]string{"vector_add_warmup": "true"})
	if len(narrow) != 4 {
		t.Fatalf("got %d FP8 LLM sizes at S=1", len(narrow))
	}
	for _, cfg := range narrow {
		if cfg.NSDict["transpose"] != "NT" || cfg.NSDict["vector_add_warmup"] != "true" {
			t.Fatal(cfg)
		}
	}
}

func TestSweepGroupsValidation(t *testing.T) {
	sp := map[string]interface{}{"name": "n", "values": []interface{}{1, 2}}
	nsp := []interface{}{map[string]interface{}{"name": "mode", "values": []interface{}{"x", "y"}}}
	for _, bad := range []interface{}{
		nil, []interface{}{}, []interface{}{nil},
		[]interface{}{map[string]interface{}{"n": []interface{}{1}}},
		[]interface{}{map[string]interface{}{"n": []interface{}{1}, "mode": "x"}},
		[]interface{}{map[string]interface{}{"n": []interface{}{1}, "mode": []interface{}{"z"}}},
		[]interface{}{map[string]interface{}{"n": []interface{}{1, 1}, "mode": []interface{}{"x"}}},
	} {
		if len(validateSweepGroups(bad, sp, nsp)) == 0 {
			t.Fatalf("accepted malformed group %v", bad)
		}
	}
}
