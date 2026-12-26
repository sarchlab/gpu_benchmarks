package main

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
)

// The table names complete workload tuples. Case IDs depend on which
// benchmarks were requested, and warmup is a measurement control.
//
//go:embed mi300x_deferred.json
var mi300xDeferred []byte

type dispatchSelection struct {
	compact, cacheLines, planOnly, emptyStreams bool
	caseIDs                                     []int
}

type deferredCases struct {
	Columns []string `json:"columns"`
	Defer   [][]any  `json:"defer"`
}

// Select by parameter names, independent of manifest order. Refuse to
// match just a subset of the workload dimensions after a schema change.
func (d deferredCases) filter(b *BenchmarkParams, configs []configPair) ([]configPair, error) {
	columns := []string{b.ScalingParam.Name}
	for _, p := range b.NonScalingParams {
		if p.Name != "vector_add_warmup" {
			columns = append(columns, p.Name)
		}
	}
	slices.Sort(columns[1:])
	if !slices.Equal(columns, d.Columns) {
		return nil, fmt.Errorf("%s: changed MI300X workload dimensions", b.Benchmark)
	}
	skip := make(map[string]bool, len(d.Defer))
	for _, row := range d.Defer {
		key, err := json.Marshal(row)
		if err != nil || len(row) != len(d.Columns) || skip[string(key)] {
			return nil, fmt.Errorf("%s: invalid MI300X deferred tuple %v", b.Benchmark, row)
		}
		skip[string(key)] = true
	}
	kept := configs[:0]
	values := make([]any, len(d.Columns))
	for _, cfg := range configs {
		values[0] = cfg.ScalingValue
		for i, name := range d.Columns[1:] {
			v, ok := cfg.NSDict[name]
			if !ok {
				return nil, fmt.Errorf("%s: missing MI300X parameter %s", b.Benchmark, name)
			}
			values[i+1] = v
		}
		key, err := json.Marshal(values)
		if err != nil {
			return nil, err
		}
		if skip[string(key)] || (b.Benchmark == "strided_read" && skipSwizzledRead(cfg.NSDict)) {
			continue
		}
		kept = append(kept, cfg)
	}
	return kept, nil
}

func skipSwizzledRead(p map[string]any) bool {
	if p["load_mode"] != "buffer" || p["address_swizzle"] != "on" {
		return false
	}
	s, ok := p["lane_stride_bytes"].(float64)
	// Thin only the 4-byte scan. Keep powers of two and the three
	// series with incomplete v5.8.0 measurements.
	if !ok || s <= 8 || s >= 256 || s == 16 || s == 32 || s == 64 || s == 128 {
		return false
	}
	if p["cache_policy"] == "T" {
		w, swizzle := p["num_waves"], p["cache_swizzle"]
		if (s == 120 && w == 4.0 && swizzle == "off") ||
			(s == 232 && w == 8.0 && swizzle == "on") ||
			(s == 124 && w == 16.0 && swizzle == "on") {
			return false
		}
	}
	return true
}

// Extend shared global byte sweeps with 1..256 cache lines. Six strides
// are already measured in the byte sweep. Collect each physical case once.
func addCacheLines(b *BenchmarkParams, configs []configPair, compact bool) []configPair {
	var bytes []any
	for _, p := range b.NonScalingParams {
		if p.Name == "lane_stride_bytes" {
			bytes = p.Values
		}
	}
	for _, cfg := range configs {
		p := cfg.NSDict
		if p["lane_stride_bytes"] != 128.0 || (p["load_mode"] != "global" && p["wave_layout"] != "shared") {
			continue
		}
		for lines := 1; lines <= 256; lines++ {
			stride := float64(lines * 128)
			if slices.Contains(bytes, any(stride)) {
				continue
			}
			// Keep single-wave controls, endpoints and eight consecutive
			// residues around each multiple of 32 lines.
			if compact && p["num_waves"] != 1.0 && lines > 16 && lines < 249 && lines%32 > 4 && lines%32 < 29 {
				continue
			}
			ns := maps.Clone(p)
			ns["lane_stride_bytes"] = stride
			ns["sweep"] = "cache_lines"
			configs = append(configs, configPair{ScalingValue: cfg.ScalingValue, NSDict: ns})
		}
	}
	return configs
}

func dispatchPlan(selected []*BenchmarkParams, warmer string, selection dispatchSelection) ([]dispatchCase, error) {
	var deferred map[string]deferredCases
	if selection.compact {
		if err := json.Unmarshal(mi300xDeferred, &deferred); err != nil {
			return nil, err
		}
	}
	overrides := map[string]string{"vector_add_warmup": warmer}
	var cases []dispatchCase
	for _, b := range selected {
		configs := generateConfigs(b, true, nil, overrides)
		if selection.cacheLines && (b.Benchmark == "strided_read" || b.Benchmark == "strided_write") {
			configs = addCacheLines(b, configs, selection.compact)
		}
		if d, ok := deferred[b.Benchmark]; ok {
			var err error
			configs, err = d.filter(b, configs)
			if err != nil {
				return nil, err
			}
		}
		if selection.emptyStreams && b.Benchmark == "empty_kernel" {
			if warmer != "false" {
				if len(selected) == 1 {
					return nil, fmt.Errorf("MI300X empty_kernel stream calibration requires --vector-add-warmup false")
				}
				eprint("Skipping empty_kernel: MI300X stream calibration requires --vector-add-warmup false")
				continue
			}
			// Pair each geometry before assigning case IDs (including --case-ids).
			var paired []configPair
			for _, cfg := range configs {
				for _, index := range []int{2, 4} {
					params := maps.Clone(cfg.NSDict)
					params["stream_index"] = index
					paired = append(paired, configPair{ScalingValue: cfg.ScalingValue, NSDict: params})
				}
			}
			configs = paired
		}
		for _, cfg := range configs {
			cases = append(cases, dispatchCase{len(cases) + 1, b.Benchmark, b.Tier, b.ScalingParam.Name, cfg.ScalingValue, cfg.NSDict, 0})
		}
	}
	return cases, nil
}
