package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// ScalingParam represents the scaling parameter in params.json.
type ScalingParam struct {
	Name        string        `json:"name"`
	Description string        `json:"description"`
	Type        string        `json:"type"`
	Values      []interface{} `json:"values"`
}

// NonScalingParam represents a non-scaling parameter in params.json.
type NonScalingParam struct {
	Name        string        `json:"name"`
	Description string        `json:"description"`
	Type        string        `json:"type"`
	Default     interface{}   `json:"default"`
	Values      []interface{} `json:"values"`
}

// BenchmarkParams represents a parsed params.json.
type BenchmarkParams struct {
	Benchmark         string                     `json:"benchmark"`
	Tier              int                        `json:"tier"`
	Suite             string                     `json:"suite"`
	Description       string                     `json:"description"`
	ScalingParam      ScalingParam               `json:"scaling_param"`
	NonScalingParams  []NonScalingParam          `json:"non_scaling_params"`
	ExcludeNonScaling []map[string]interface{}   `json:"exclude_non_scaling,omitempty"`
	SweepGroups       []map[string][]interface{} `json:"sweep_groups,omitempty"`
	Kernels           []string                   `json:"kernels"`
	Language          string                     `json:"language,omitempty"`
	// Platforms lists the platforms ("cuda", "rocm") the benchmark exists
	// for. Empty means every platform.
	Platforms []string `json:"platforms,omitempty"`

	// Internal fields (not from JSON)
	Dir        string `json:"-"`
	ParamsPath string `json:"-"`
}

// getLanguage returns the benchmark language.
func getLanguage(params *BenchmarkParams) string {
	if params.Language != "" {
		return params.Language
	}
	if params.Tier >= 4 {
		return "python"
	}
	return "cpp"
}

// supportsPlatform reports whether the benchmark exists for platform. A
// manifest without a platforms list supports every platform.
func (p *BenchmarkParams) supportsPlatform(platform string) bool {
	if len(p.Platforms) == 0 {
		return true
	}
	for _, supported := range p.Platforms {
		if supported == platform {
			return true
		}
	}
	return false
}

// findRepoRoot walks up from executable location to find directory containing tier1/.
func findRepoRoot() string {
	// Start from executable location
	exe, err := os.Executable()
	if err == nil {
		d := filepath.Dir(exe)
		for i := 0; i < 10; i++ {
			if info, err := os.Stat(filepath.Join(d, "tier1")); err == nil && info.IsDir() {
				return d
			}
			parent := filepath.Dir(d)
			if parent == d {
				break
			}
			d = parent
		}
	}

	// Fall back to cwd
	cwd, err := os.Getwd()
	if err == nil {
		if info, err := os.Stat(filepath.Join(cwd, "tier1")); err == nil && info.IsDir() {
			return cwd
		}
	}

	eprint("Error: cannot locate repo root (expected directory containing tier1/)")
	os.Exit(ExitUsage)
	return ""
}

// Offline kernel images are optional for unfiltered ROCm suite runs.
// Discovery and dry runs remain independent of provisioned bundles.
func bundleVariable(name string) string {
	switch name {
	case "dsl":
		return "DSL_BUNDLE"
	case "tinystories_inference", "smollm2_inference":
		return "LLAMA_BUNDLE"
	default:
		return ""
	}
}

func availableBundles(benchmarks []*BenchmarkParams) []*BenchmarkParams {
	return slices.DeleteFunc(benchmarks, func(b *BenchmarkParams) bool {
		key := bundleVariable(b.Benchmark)
		if key != "" && os.Getenv(key) == "" {
			eprint(fmt.Sprintf("Skipping Tier %d %s: set %s to the compiled bundle directory", b.Tier, b.Benchmark, key))
			return true
		}
		return false
	})
}

// Platform source variants. A benchmark either keeps a single source tree
// (tier*/<bench>/params.json) or one tree per platform in these
// subdirectories (tier*/<bench>/hip/params.json, tier*/<bench>/cuda/params.json).
const (
	hipVariant  = "hip"
	cudaVariant = "cuda"
)

// manifestPaths returns every params.json in the repository, including both
// platform variants of a benchmark, sorted.
func manifestPaths(repoRoot string) ([]string, error) {
	var paths []string
	for _, pattern := range []string{
		filepath.Join(repoRoot, "tier*", "*", "params.json"),
		filepath.Join(repoRoot, "tier*", "*", hipVariant, "params.json"),
		filepath.Join(repoRoot, "tier*", "*", cudaVariant, "params.json"),
	} {
		matches, err := filepath.Glob(pattern)
		if err != nil {
			return nil, err
		}
		paths = append(paths, matches...)
	}
	sort.Strings(paths)
	return paths, nil
}

// manifestVariant returns the platform variant ("hip" or "cuda") a manifest
// belongs to, or "" for a single-tree benchmark.
func manifestVariant(paramsPath string) string {
	switch v := filepath.Base(filepath.Dir(paramsPath)); v {
	case hipVariant, cudaVariant:
		return v
	}
	return ""
}

// manifestBenchDir returns the benchmark directory (tier*/<bench>) that owns a
// manifest, skipping the platform-variant subdirectory when there is one.
func manifestBenchDir(paramsPath string) string {
	d := filepath.Dir(paramsPath)
	if manifestVariant(paramsPath) != "" {
		return filepath.Dir(d)
	}
	return d
}

// selectPlatformManifests keeps one manifest per benchmark directory. A
// single-tree benchmark is always kept. For a benchmark with platform
// variants, cuda prefers cuda/ and falls back to hip/ (whose Makefile also
// builds with nvcc); rocm uses hip/ only.
func selectPlatformManifests(paths []string, platform string) []string {
	variants := make(map[string]map[string]string)
	var order []string
	for _, pp := range paths {
		dir := manifestBenchDir(pp)
		if _, seen := variants[dir]; !seen {
			variants[dir] = make(map[string]string)
			order = append(order, dir)
		}
		variants[dir][manifestVariant(pp)] = pp
	}

	preference := []string{"", hipVariant}
	if platform == "cuda" {
		preference = []string{"", cudaVariant, hipVariant}
	}
	var selected []string
	for _, dir := range order {
		for _, v := range preference {
			if pp, ok := variants[dir][v]; ok {
				selected = append(selected, pp)
				break
			}
		}
	}
	return selected
}

// discoverBenchmarks finds all benchmarks matching the given filters, using
// the source variant that matches platform ("cuda" or "rocm") and skipping
// benchmarks whose manifest does not list that platform.
func discoverBenchmarks(repoRoot string, tier *int, suite, benchmark, platform string) []*BenchmarkParams {
	paths, err := manifestPaths(repoRoot)
	if err != nil {
		return nil
	}
	matches := selectPlatformManifests(paths, platform)

	var results []*BenchmarkParams
	for _, pp := range matches {
		data, err := os.ReadFile(pp)
		if err != nil {
			continue
		}

		var params BenchmarkParams
		if err := json.Unmarshal(data, &params); err != nil {
			continue
		}

		if tier != nil && params.Tier != *tier {
			continue
		}
		if suite != "" && params.Suite != suite {
			continue
		}
		if benchmark != "" && params.Benchmark != benchmark {
			continue
		}
		if !params.supportsPlatform(platform) {
			continue
		}

		// These workloads have only gfx942 code objects.
		// Match the ROCm makefiles' gfx942 default for offline plans.
		gfx942Only := params.Benchmark == "store_ack_latency" || params.Benchmark == "instruction_fetch_layout"
		if arch := os.Getenv("GPUBENCH_ARCH"); gfx942Only && arch != "" && arch != "gfx942" {
			continue
		}

		params.Dir = filepath.Dir(pp)
		params.ParamsPath = pp
		results = append(results, &params)
	}
	return results
}

// applyParamsFile replaces each benchmark's sweep with the manifest named
// name in the same directory (e.g. params_selected.json, written by
// scripts/simulation_run.py select). Benchmarks without that file, or whose
// file has no scaling values (an excluded benchmark), are dropped and listed
// in skipped.
func applyParamsFile(benchmarks []*BenchmarkParams, name string) (kept []*BenchmarkParams, skipped []string, err error) {
	for _, b := range benchmarks {
		path := filepath.Join(b.Dir, name)
		data, rerr := os.ReadFile(path)
		if os.IsNotExist(rerr) {
			skipped = append(skipped, b.Benchmark+" (no "+name+")")
			continue
		}
		if rerr != nil {
			return nil, nil, rerr
		}
		var p BenchmarkParams
		if jerr := json.Unmarshal(data, &p); jerr != nil {
			return nil, nil, fmt.Errorf("%s: %v", path, jerr)
		}
		if p.Benchmark != b.Benchmark {
			return nil, nil, fmt.Errorf("%s: benchmark %q, expected %q", path, p.Benchmark, b.Benchmark)
		}
		if len(p.ScalingParam.Values) == 0 {
			skipped = append(skipped, b.Benchmark+" (excluded)")
			continue
		}
		p.Dir = b.Dir
		p.ParamsPath = path
		kept = append(kept, &p)
	}
	return kept, skipped, nil
}

// parseTier parses a tier string to int pointer.
func parseTier(tierStr string) *int {
	if tierStr == "" {
		return nil
	}
	t, err := strconv.Atoi(tierStr)
	if err != nil {
		return nil
	}
	return &t
}

// configPair holds a scaling value and non-scaling parameter dict.
type configPair struct {
	ScalingValue interface{}
	NSDict       map[string]interface{}
}

// generateConfigs generates (scaling_value, non_scaling_dict) tuples.
// measurementParams are the harness-level measurement controls shared by every
// tier1/tier2 benchmark. They are never part of the non-scaling cartesian
// sweep: each is fixed per run session to the CLI override (if given) or the
// benchmark's declared default, and folded into every config so it is injected
// via env and recorded in the DB. See buildEnv / the --vector-add-warmup flag.
var measurementParams = map[string]bool{
	"vector_add_warmup": true,
}

// generateConfigs expands a benchmark into (scaling value × non-scaling combo)
// run configs. overrides holds CLI-provided values for the measurement params
// (keys without the BENCH_PARAM_ prefix); nil/empty means use each param's
// declared default.
func generateConfigs(params *BenchmarkParams, sweepNS bool, scalingOverride []interface{}, overrides map[string]string) []configPair {
	svList := params.ScalingParam.Values
	if scalingOverride != nil {
		svList = scalingOverride
	}

	// Split declared non-scaling params: measurement controls are fixed
	// (override-or-default, never swept); the rest sweep as before.
	var sweepable []NonScalingParam
	fixed := make(map[string]interface{})
	for _, p := range params.NonScalingParams {
		if measurementParams[p.Name] {
			if ov, ok := overrides[p.Name]; ok {
				// Coerce the CLI string to the param's declared type so the
				// value stored in non_scaling_params_json matches the type used
				// when the default is applied (e.g. a bool, not the string
				// "true") — otherwise the same param has two JSON types across
				// sessions.
				fixed[p.Name] = coerceParamValue(ov, p.Type)
			} else {
				fixed[p.Name] = p.Default
			}
		} else {
			sweepable = append(sweepable, p)
		}
	}

	// Build the sweepable-param dicts (cartesian under sweepNS, else defaults).
	var nsDicts []map[string]interface{}
	switch {
	case len(sweepable) == 0:
		nsDicts = []map[string]interface{}{{}}
	case sweepNS:
		nsDicts = params.sweepAssignments(sweepable)
	default:
		d := make(map[string]interface{})
		for _, p := range sweepable {
			d[p.Name] = p.Default
		}
		nsDicts = []map[string]interface{}{d}
	}

	// Cross svList × nsDicts, folding the fixed measurement params into each.
	var configs []configPair
	for _, sv := range svList {
		for _, d := range nsDicts {
			nsDict := make(map[string]interface{}, len(d)+len(fixed))
			for k, v := range d {
				nsDict[k] = v
			}
			for k, v := range fixed {
				nsDict[k] = v
			}
			if !params.includes(sv, nsDict) || excludedNS(nsDict, params.ExcludeNonScaling) {
				continue
			}
			configs = append(configs, configPair{
				ScalingValue: sv,
				NSDict:       nsDict,
			})
		}
	}
	return configs
}

// Each sweep group describes one rectangle of the parameter space. Filtering
// the regular expansion preserves CLI pins, ordering, and unique case keys.
func (p *BenchmarkParams) includes(sv interface{}, ns map[string]interface{}) bool {
	if p.SweepGroups == nil {
		return true
	}
groups:
	for _, group := range p.SweepGroups {
		for name, values := range group {
			v := ns[name]
			if name == p.ScalingParam.Name {
				v = sv
			}
			if !slices.Contains(values, v) {
				continue groups
			}
		}
		return true
	}
	return false
}

// A partial assignment excludes a configuration when all named values match.
func excludedNS(config map[string]interface{}, exclusions []map[string]interface{}) bool {
	for _, rule := range exclusions {
		match := true
		for name, value := range rule {
			if config[name] != value {
				match = false
				break
			}
		}
		if match {
			return true
		}
	}
	return false
}

// coerceParamValue converts a CLI-provided string to the JSON-native type a
// param declares, so the value recorded in non_scaling_params_json has the same
// type whether it came from the flag or from the declared default. Unparseable
// values (or string/enum types) are kept as the raw string.
func coerceParamValue(s, typ string) interface{} {
	switch typ {
	case "int", "float":
		if f, err := strconv.ParseFloat(s, 64); err == nil {
			return f
		}
	}
	return s
}

// Walk in manifest order, pruning partial assignments that no sweep group
// accepts. The full cartesian product can be much larger than the sweep.
// Keeping the traversal independent of group order also handles overlaps.
func (p *BenchmarkParams) sweepAssignments(params []NonScalingParam) []map[string]interface{} {
	var rows []map[string]interface{}
	current := make(map[string]interface{}, len(params))
	var visit func(int, []map[string][]interface{})
	visit = func(i int, groups []map[string][]interface{}) {
		if i == len(params) {
			row := make(map[string]interface{}, len(current))
			for k, v := range current {
				row[k] = v
			}
			rows = append(rows, row)
			return
		}
		param := params[i]
		for _, value := range param.Values {
			var matches []map[string][]interface{}
			for _, group := range groups {
				if allowed, exists := group[param.Name]; !exists || slices.Contains(allowed, value) {
					matches = append(matches, group)
				}
			}
			if groups != nil && len(matches) == 0 {
				continue
			}
			current[param.Name] = value
			visit(i+1, matches)
		}
	}
	visit(0, p.SweepGroups)
	return rows
}

// smallestScalingConfigs keeps only configs whose scaling value is among the n
// smallest distinct values (numeric order when all values parse as numbers,
// otherwise the order they were listed in params.json). Used by trace
// collection to trace a few small sizes per benchmark and let `ptrace
// scale`/`gen` extrapolate the rest. Pick sizes in the same compiled regime as
// the targets — gate with `ptrace regime` (a remainder-loop tiny size cannot
// generate an unrolled large one).
func smallestScalingConfigs(configs []configPair, n int) []configPair {
	var distinct []interface{}
	seen := map[string]bool{}
	for _, c := range configs {
		k := formatValue(c.ScalingValue)
		if !seen[k] {
			seen[k] = true
			distinct = append(distinct, c.ScalingValue)
		}
	}
	allNumeric := true
	nums := make([]float64, len(distinct))
	for i, v := range distinct {
		f, err := strconv.ParseFloat(formatValue(v), 64)
		if err != nil {
			allNumeric = false
			break
		}
		nums[i] = f
	}
	if allNumeric {
		idx := make([]int, len(distinct))
		for i := range idx {
			idx[i] = i
		}
		sort.Slice(idx, func(a, b int) bool { return nums[idx[a]] < nums[idx[b]] })
		sorted := make([]interface{}, len(distinct))
		for i, j := range idx {
			sorted[i] = distinct[j]
		}
		distinct = sorted
	}
	if n > len(distinct) {
		n = len(distinct)
	}
	keep := map[string]bool{}
	for _, v := range distinct[:n] {
		keep[formatValue(v)] = true
	}
	var out []configPair
	for _, c := range configs {
		if keep[formatValue(c.ScalingValue)] {
			out = append(out, c)
		}
	}
	return out
}

// formatValue formats an interface{} value for display.
func formatValue(v interface{}) string {
	switch val := v.(type) {
	case float64:
		if val == float64(int64(val)) {
			return strconv.FormatInt(int64(val), 10)
		}
		return strconv.FormatFloat(val, 'f', -1, 64)
	case int:
		return strconv.Itoa(val)
	case int64:
		return strconv.FormatInt(val, 10)
	case string:
		return val
	default:
		return fmt.Sprintf("%v", v)
	}
}

// sortValues sorts interface values: numbers first, then strings.
func sortValues(vals []interface{}) {
	sort.Slice(vals, func(i, j int) bool {
		vi := toFloat(vals[i])
		vj := toFloat(vals[j])
		viIsNum := vi != nil
		vjIsNum := vj != nil
		if viIsNum && vjIsNum {
			return *vi < *vj
		}
		if viIsNum && !vjIsNum {
			return true
		}
		if !viIsNum && vjIsNum {
			return false
		}
		return fmt.Sprintf("%v", vals[i]) < fmt.Sprintf("%v", vals[j])
	})
}

func toFloat(v interface{}) *float64 {
	switch val := v.(type) {
	case float64:
		return &val
	case int:
		f := float64(val)
		return &f
	case int64:
		f := float64(val)
		return &f
	default:
		return nil
	}
}

// paramPin is one --param name=value request.
type paramPin struct {
	Name  string
	Value string
}

// parseParamPins parses repeated --param name=value flags.
func parseParamPins(raw []string) ([]paramPin, error) {
	var pins []paramPin
	seen := map[string]bool{}
	for _, r := range raw {
		name, value, ok := strings.Cut(r, "=")
		name, value = strings.TrimSpace(name), strings.TrimSpace(value)
		if !ok || name == "" || value == "" {
			return nil, fmt.Errorf("invalid --param %q (want name=value)", r)
		}
		if seen[name] {
			return nil, fmt.Errorf("--param %s given more than once", name)
		}
		seen[name] = true
		pins = append(pins, paramPin{name, value})
	}
	return pins, nil
}

// pinNonScaling returns a copy of params whose pinned non-scaling params have
// exactly one value (also used as the default), so both sweep modes produce
// only that value. The value must be one of the declared values, and the
// declared value itself is kept so its JSON type stays unchanged. Measurement
// params have their own flags (e.g. --vector-add-warmup) and cannot be pinned.
func pinNonScaling(params *BenchmarkParams, pins []paramPin) (*BenchmarkParams, error) {
	out := *params
	out.NonScalingParams = append([]NonScalingParam(nil), params.NonScalingParams...)
	for _, pin := range pins {
		if measurementParams[pin.Name] {
			return nil, fmt.Errorf("--param %s: measurement param, use its own flag", pin.Name)
		}
		found := false
		for i, p := range out.NonScalingParams {
			if p.Name != pin.Name {
				continue
			}
			found = true
			var match interface{}
			ok := false
			for _, v := range p.Values {
				if formatValue(v) == pin.Value {
					match, ok = v, true
					break
				}
			}
			if !ok {
				return nil, fmt.Errorf("--param %s=%s: not a declared value", pin.Name, pin.Value)
			}
			p.Values = []interface{}{match}
			p.Default = match
			out.NonScalingParams[i] = p
		}
		if !found {
			return nil, fmt.Errorf("--param %s: no such non-scaling param", pin.Name)
		}
	}
	return &out, nil
}
