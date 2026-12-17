package main

import (
	"database/sql"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestParseProfilers(t *testing.T) {
	got, err := parseProfilers("ncu, event,ncu")
	if err != nil || !reflect.DeepEqual(got, []string{ProfEvent, ProfNcu}) {
		t.Fatalf("got %v %v", got, err)
	}
	if got, err := parseProfilers(""); got != nil || err != nil {
		t.Fatalf("empty: %v %v", got, err)
	}
	if _, err := parseProfilers("event,rocprof"); err == nil {
		t.Fatal("want error for unknown profiler")
	}
}

func TestSplitProfilerChatter(t *testing.T) {
	out, other := splitProfilerChatter("==PROF== Connected to process 1\n{\"type\":\"kernel\"}\n\nGenerating '/tmp/x'\n{\"type\":\"summary\"}\n")
	if out != "{\"type\":\"kernel\"}\n{\"type\":\"summary\"}" {
		t.Fatalf("stdout %q", out)
	}
	if other != "==PROF== Connected to process 1\nGenerating '/tmp/x'" {
		t.Fatalf("chatter %q", other)
	}
}

func TestParseNcuRawCSV(t *testing.T) {
	csv := "==PROF== preamble\n" +
		"\"ID\",\"Process ID\",\"Kernel Name\",\"gpc__cycles_elapsed.max\",\"gpu__time_duration.sum\"\n" +
		"\"\",\"\",\"\",\"cycle\",\"nsecond\"\n" +
		"\"0\",\"7\",\"triad\",\"3,510\",\"2000\"\n" +
		"\"1\",\"7\",\"triad\",\"1755\",\"1000\"\n"
	r, err := parseNcuRawCSV([]byte(csv))
	if err != nil {
		t.Fatal(err)
	}
	if len(r.Kernels) != 2 || r.Kernels[0].Cycles != 3510 || r.Kernels[1].DurNs != 1000 {
		t.Fatalf("kernels %+v", r.Kernels)
	}
	if c, ok := r.totalCycles(); !ok || c != 5265 {
		t.Fatalf("cycles %v %v", c, ok)
	}
	if math.Abs(r.totalMs()-0.003) > 1e-12 || math.Abs(r.clockMHz()-1755) > 1e-9 {
		t.Fatalf("ms %v clock %v", r.totalMs(), r.clockMHz())
	}
}

// A minimal nsys sqlite export: two timed ranges on thread 1, one kernel
// launched outside them (the warmer), one memcpy inside, and a range on
// another thread that must not capture thread 1's launches.
func TestReadNsysKeepsOnlyTimedRanges(t *testing.T) {
	path := filepath.Join(t.TempDir(), "rep.sqlite")
	db, err := sql.Open("sqlite3", path)
	if err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{
		"CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)",
		"CREATE TABLE NVTX_EVENTS (start INT, end INT, eventType INT, text TEXT, textId INT, globalTid INT)",
		"CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, correlationId INT, globalTid INT)",
		"CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, correlationId INT, demangledName INT)",
		"CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, correlationId INT)",
		"INSERT INTO StringIds VALUES (1,'warmer'),(2,'triad'),(3,'gpubench_timed')",
		"INSERT INTO NVTX_EVENTS VALUES (100,200,59,'gpubench_timed',NULL,1),(300,400,59,NULL,3,1),(0,1000,59,'gpubench_timed',NULL,2),(50,NULL,34,'gpubench_timed',NULL,1)",
		"INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (10,12,1,1),(110,112,2,1),(310,312,3,1),(320,322,4,1)",
		"INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (20,90,1,1),(120,170,2,2),(330,360,3,2)",
		"INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (370,375,4)",
	} {
		if _, err := db.Exec(q); err != nil {
			t.Fatalf("%s: %v", q, err)
		}
	}
	db.Close()
	r, err := readNsys(path)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, k := range r.Kernels {
		names = append(names, k.Name)
	}
	if !reflect.DeepEqual(names, []string{"triad", "triad", "[memcpy]"}) {
		t.Fatalf("names %v", names)
	}
	if r.totalMs() != (50+30+5)/1e6 {
		t.Fatalf("total %v", r.totalMs())
	}
}

// Fake ncu on PATH: records the report and log, runs the benchmark command
// (everything after "--export <rep>"), and answers --import with a raw CSV.
func TestRunProfiledNcuWithFakeTool(t *testing.T) {
	bin := t.TempDir()
	script := `#!/bin/sh
if [ "$1" = "--import" ]; then
  printf '"ID","Kernel Name","gpc__cycles_elapsed.max","gpu__time_duration.sum"\n"","","cycle","nsecond"\n"0","k","17550","10000"\n'
  exit 0
fi
while [ $# -gt 0 ]; do
  case "$1" in
    --log-file) log="$2"; shift 2;;
    --export) rep="$2"; shift 2; break;;
    *) shift;;
  esac
done
echo "==PROF== Connected" > "$log"
touch "$rep.ncu-rep"
echo "==PROF== Disconnected"
exec "$@"
`
	if err := os.WriteFile(filepath.Join(bin, "ncu"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	cmd := []string{"/bin/sh", "-c", `echo '{"type":"summary","total_time_ms":1}'`}
	ec, stdout, stderr, timedOut, res, perr := runProfiled(ProfNcu, cmd, os.Environ(), 30, false, t.TempDir())
	if ec != 0 || timedOut || perr != nil {
		t.Fatalf("ec %d timedOut %v perr %v stderr %s", ec, timedOut, perr, stderr)
	}
	if stdout != `{"type":"summary","total_time_ms":1}` {
		t.Fatalf("stdout %q", stdout)
	}
	if !strings.Contains(stderr, "[ncu] ==PROF== Disconnected") || !strings.Contains(stderr, "[ncu] ==PROF== Connected") {
		t.Fatalf("stderr %q", stderr)
	}
	if res == nil || len(res.Kernels) != 1 || res.clockMHz() != 1755 {
		t.Fatalf("res %+v", res)
	}
}

func TestApplyParamsFile(t *testing.T) {
	mk := func(name, body string) *BenchmarkParams {
		dir := t.TempDir()
		if body != "" {
			if err := os.WriteFile(filepath.Join(dir, "params_selected.json"), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		return &BenchmarkParams{Benchmark: name, Dir: dir}
	}
	sel := mk("a", `{"benchmark":"a","tier":2,"suite":"s","scaling_param":{"name":"n","values":[1,2]},"non_scaling_params":[]}`)
	excl := mk("b", `{"benchmark":"b","tier":2,"suite":"s","scaling_param":{"name":"n","values":[]},"non_scaling_params":[]}`)
	none := mk("c", "")
	kept, skipped, err := applyParamsFile([]*BenchmarkParams{sel, excl, none}, "params_selected.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(kept) != 1 || kept[0].Benchmark != "a" || len(kept[0].ScalingParam.Values) != 2 || kept[0].Dir != sel.Dir {
		t.Fatalf("kept %+v", kept)
	}
	if !reflect.DeepEqual(skipped, []string{"b (excluded)", "c (no params_selected.json)"}) {
		t.Fatalf("skipped %v", skipped)
	}
}
