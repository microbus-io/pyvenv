//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

/*
Copyright (c) 2023-2026 Microbus LLC and various contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

	http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package pyvenv

import (
	"os"
	"syscall"
)

// lockFile takes an exclusive lock on the file at path, creating it if needed, and holds it until the returned
// file is closed or the process ends. If the lock is taken, the error is [ErrInUse]. On a file system that
// has no locks it returns the file regardless.
func lockFile(path string) (*os.File, error) {
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return nil, err
	}
	err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
	if err == syscall.EWOULDBLOCK {
		_ = f.Close()
		return nil, ErrInUse
	}
	return f, nil
}
