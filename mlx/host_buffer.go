//go:build darwin && arm64 && cgo

package mlx

/*
#include <stdlib.h>
#include <sys/mman.h>
#include <mach/vm_inherit.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mlx/c/array.h>

typedef struct {
	void* ptr;
	size_t len;
} sinter_mapping;

// Child processes never see the mapping: fork() would otherwise copy-on-
// write map every weight page into the child, which takes seconds for a
// model-sized region, and Go starts every subprocess with fork on darwin.
static void* sinter_map_anon(size_t len) {
	void* p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
	if (p == MAP_FAILED) return NULL;
	minherit(p, len, VM_INHERIT_NONE);
	return p;
}

static int sinter_inheritance(const void* p, int* inheritance) {
	mach_vm_address_t addr = (mach_vm_address_t)p;
	mach_vm_size_t size = 0;
	vm_region_basic_info_data_64_t info;
	mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
	mach_port_t object = MACH_PORT_NULL;
	kern_return_t kr = mach_vm_region(mach_task_self(), &addr, &size, VM_REGION_BASIC_INFO_64,
		(vm_region_info_t)&info, &count, &object);
	if (kr != KERN_SUCCESS || addr > (mach_vm_address_t)p) return -1;
	*inheritance = info.inheritance;
	return 0;
}

void sinter_unmap(void* payload) {
	sinter_mapping* m = (sinter_mapping*)payload;
	munmap(m->ptr, m->len);
	free(m);
}
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"unsafe"
)

const hostPageSize = 16 << 10

// NewArrayFromFile reads n bytes at off in f into page-aligned memory and
// hands that memory to MLX, which wraps it as a Metal buffer instead of
// copying it. MLX unmaps it when the array is freed.
func NewArrayFromFile(f *os.File, off int64, n int, shape []int, dtype Dtype) (*Array, error) {
	if n <= 0 {
		return nil, errors.New("mlx: empty data buffer")
	}
	size := (n + hostPageSize - 1) &^ (hostPageSize - 1)
	ptr := C.sinter_map_anon(C.size_t(size))
	if ptr == nil {
		return nil, fmt.Errorf("mlx: map %d bytes failed", size)
	}
	m := (*C.sinter_mapping)(C.malloc(C.size_t(unsafe.Sizeof(C.sinter_mapping{}))))
	m.ptr, m.len = ptr, C.size_t(size)
	if _, err := f.ReadAt(unsafe.Slice((*byte)(ptr), n), off); err != nil {
		C.sinter_unmap(unsafe.Pointer(m))
		return nil, err
	}
	cShape := make([]C.int, len(shape))
	for i, d := range shape {
		cShape[i] = C.int(d)
	}
	h := C.mlx_array_new_data_managed_payload(ptr, (*C.int)(unsafe.Pointer(&cShape[0])), C.int(len(shape)),
		C.mlx_dtype(dtype), unsafe.Pointer(m), (*[0]byte)(C.sinter_unmap))
	return wrap(h), nil
}

// inheritedByChildren reports whether the memory backing a would be mapped
// into a forked child.
func inheritedByChildren(a *Array) (bool, error) {
	if err := a.Eval(); err != nil {
		return false, err
	}
	var inheritance C.int
	if C.sinter_inheritance(unsafe.Pointer(C.mlx_array_data_uint8(a.cHandle())), &inheritance) != 0 {
		return false, errors.New("mlx: query memory region failed")
	}
	return inheritance != C.VM_INHERIT_NONE, nil
}
