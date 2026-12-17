package main

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

// A cuda/ manifest may differ from hip/ only if it lists just cuda.
func TestValidateSeparatePlatformManifests(t *testing.T) {
	const body = `{"benchmark":"b","tier":1,"suite":"s","description":"d",%s
"scaling_param":{"name":"n","description":"d","type":"int","values":[%s]},
"non_scaling_params":[],"kernels":["k"]}`

	manifest := func(platforms, values string) []byte {
		return []byte(fmt.Sprintf(body, platforms, values))
	}

	for _, tc := range []struct {
		name, hip, cuda string
		want            int
	}{
		{"own platforms", `"platforms":["rocm"],`, `"platforms":["cuda"],`, ExitOK},
		{"shared", ``, ``, ExitSomeFailed},
		{"only cuda lists its platform", ``, `"platforms":["cuda"],`, ExitOK},
		{"only hip lists its platform", `"platforms":["rocm"],`, ``, ExitSomeFailed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			for variant, data := range map[string][]byte{
				hipVariant:  manifest(tc.hip, "1,2,3"),
				cudaVariant: manifest(tc.cuda, "4,5,6"),
			} {
				dir := filepath.Join(root, "tier1", "b", variant)
				if err := os.MkdirAll(dir, 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(dir, "params.json"), data, 0o644); err != nil {
					t.Fatal(err)
				}
			}
			if got := validateManifestFiles(root, nil, "", ""); got != tc.want {
				t.Errorf("exit code %d, want %d", got, tc.want)
			}
		})
	}
}
