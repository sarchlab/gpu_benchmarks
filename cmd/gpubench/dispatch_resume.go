package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// A collector-only update (including an upgrade from v1.3) can resume existing measurements.
func validateDispatchResume(root, dest string, cases []dispatchCase, metadata map[string]interface{}) error {
	oldPlan, err := os.ReadFile(filepath.Join(dest, "plan.json"))
	if err != nil {
		return err
	}
	plan, err := json.MarshalIndent(cases, "", "  ")
	if err != nil {
		return err
	}
	if !bytes.Equal(bytes.TrimSpace(oldPlan), plan) {
		return fmt.Errorf("resume plan differs: use the original tier, benchmark, selection and warmup options")
	}
	var saved struct {
		Verification string       `json:"cpu_verification"`
		Revision     string       `json:"benchmark_revision"`
		Reps         int          `json:"repetitions"`
		Timer        string       `json:"timer"`
		Version      string       `json:"rocprof_version"`
		Schema       int          `json:"schema_version"`
		Platform     PlatformInfo `json:"platform"`
	}
	data, err := os.ReadFile(filepath.Join(dest, "collection.json"))
	if err != nil {
		return err
	}
	if err = json.Unmarshal(data, &saved); err != nil {
		return err
	}
	if saved.Verification == "" {
		saved.Verification = "on"
	} // Before v1.3.2, collection always used benchmark verification.
	if saved.Verification != metadata["cpu_verification"] {
		return fmt.Errorf("resume requires the original --cpu-verify %s; use a new output directory to change it", saved.Verification)
	}
	p := metadata["platform"].(*PlatformInfo)
	if (saved.Timer == "wave-clock") != (metadata["timer"] == "wave-clock") || saved.Schema != 1 || saved.Reps != metadata["repetitions"] || saved.Version != metadata["rocprof_version"] || saved.Platform.Hostname != p.Hostname || saved.Platform.GPUModel != p.GPUModel {
		return fmt.Errorf("resume requires the original host, GPU model, profiler version and repetition count")
	}
	if saved.Revision != metadata["benchmark_revision"] {
		if len(saved.Revision) != 40 || strings.Trim(saved.Revision, "0123456789abcdef") != "" {
			return fmt.Errorf("invalid saved benchmark revision")
		}
		if err := exec.Command("git", "-C", root, "diff", "--quiet", saved.Revision, "HEAD", "--", "tier1", "tier2", "tier3", "tier4", "tier5", "common_hip", "common_python", "Makefile").Run(); err != nil {
			return fmt.Errorf("cannot verify identical benchmark sources at %s: %w", saved.Revision, err)
		}
	}
	return nil
}

// Retain one complete success per case/repetition so the exporter can keep
// rejecting duplicates. Rename only after the original log has been checked.
func recoverDispatchLog(dest string, cases []dispatchCase, reps int) (map[[2]int]bool, error) {
	done := map[[2]int]bool{}
	path := filepath.Join(dest, "runs.jsonl")
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		return done, nil
	}
	if err != nil {
		return nil, err
	}
	defer f.Close()
	tmp, err := os.CreateTemp(dest, ".runs-*")
	if err != nil {
		return nil, err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	reader := bufio.NewReader(f)
	seen := map[[2]int]bool{}
	for {
		line, err := reader.ReadBytes('\n')
		if err == io.EOF {
			break
		} // Encode appends a newline after every committed run.
		if err != nil {
			return nil, err
		}
		var r dispatchRun
		if err := json.Unmarshal(line, &r); err != nil {
			return nil, fmt.Errorf("invalid run log: %w", err)
		}
		key := [2]int{r.Case, r.Rep}
		if r.Case < 1 || r.Case > len(cases) || r.Rep < 1 || r.Rep > reps || seen[key] || (r.Status != "ok" && r.Status != "failed") {
			return nil, fmt.Errorf("invalid run record for case %d rep %d", r.Case, r.Rep)
		}
		seen[key] = true
		if r.Status == "failed" {
			continue
		}
		valid := len(r.Traces) > 0
		for _, name := range append(append([]string{}, r.Traces...), "benchmark.jsonl") {
			if !filepath.IsLocal(r.TraceDir) || !filepath.IsLocal(name) {
				return nil, fmt.Errorf("invalid trace path for case %d", r.Case)
			}
			info, err := os.Stat(filepath.Join(dest, r.TraceDir, name))
			if os.IsNotExist(err) {
				valid = false
				break
			}
			if err != nil {
				return nil, err
			}
			if !info.Mode().IsRegular() || info.Size() == 0 {
				valid = false
				break
			}
		}
		if valid {
			if _, err = tmp.Write(line); err != nil {
				return nil, err
			}
			done[key] = true
		}
	}
	if err = tmp.Close(); err != nil {
		return nil, err
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return nil, err
	}
	return done, nil
}
