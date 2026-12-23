package main

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"
)

func TestAtomicOperationsCalibration(t *testing.T) {
	path := "../../tier1/atomic_operations/hip/params.json"
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var manifest BenchmarkParams
	if err = json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest.ScalingParam.Name != "ops_per_thread" {
		t.Fatal("wrong scaling axis")
	}
	want := make(map[string]bool)
	for _, blocks := range []int{1, 512, 4096} {
		layouts := []string{"shared:0:1", "private:4:1", "strided:16:1", "strided:64:1", "strided:128:1"}
		if blocks > 1 {
			layouts = append(layouts, "grouped:4:2", "grouped:4:8", "grouped:4:64")
		}
		for _, ops := range []int{8, 64, 512} {
			for _, layout := range layouts {
				for _, op := range []string{
					"atomicAdd:uint32:false", "atomicAdd:uint32:true",
					"atomicAdd:fp32:false", "atomicAdd:fp32:true",
					"atomicMin:uint32:false", "atomicMin:uint32:true",
					"atomicCAS:uint32:true",
				} {
					want[fmt.Sprintf("%d:%d:%s:%s", ops, blocks, layout, op)] = true
				}
			}
		}
	}
	for _, c := range generateConfigs(&manifest, true, nil, nil) {
		p := c.NSDict
		key := fmt.Sprintf("%v:%v:%v:%v:%v:%v:%v:%v", c.ScalingValue, p["num_blocks"],
			p["address_pattern"], p["lane_stride_bytes"], p["sharing_degree"],
			p["atomic_op"], p["datatype"], p["return_value"])
		if p["vector_add_warmup"] != "false" || p["threads_per_block"] != float64(256) || !want[key] {
			t.Fatalf("invalid or duplicate configuration: %v", c)
		}
		delete(want, key)
	}
	if len(want) != 0 {
		t.Fatalf("%d missing configurations", len(want))
	}
}
