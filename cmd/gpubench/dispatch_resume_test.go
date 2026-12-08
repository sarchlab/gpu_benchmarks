package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestResumeInterruptedDispatchLog(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"trace.csv", "benchmark.jsonl"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("record"), 0644); err != nil {
			t.Fatal(err)
		}
	}
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	for i, status := range []string{"ok", "failed", "ok"} {
		trace := "trace.csv"
		if i == 2 {
			trace = "missing.csv"
		}
		if err := enc.Encode(dispatchRun{Case: 1, Rep: i + 1, Status: status, TraceDir: ".", Traces: []string{trace}}); err != nil {
			t.Fatal(err)
		}
	}
	first := bytes.Clone(bytes.SplitAfter(b.Bytes(), []byte("\n"))[0])
	b.WriteString(`{"case":`)
	path := filepath.Join(dir, "runs.jsonl")
	if err := os.WriteFile(path, b.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
	kept, err := recoverDispatchLog(dir, []dispatchCase{{ID: 1}}, 7)
	if err != nil || len(kept) != 1 || !kept[[2]int{1, 1}] {
		t.Fatalf("unexpected resume %v, %v", kept, err)
	}
	got, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(got, first) {
		t.Fatalf("unexpected retained log %q: %v", got, err)
	}
}
