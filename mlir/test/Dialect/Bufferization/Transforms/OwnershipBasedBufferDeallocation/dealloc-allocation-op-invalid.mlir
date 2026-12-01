// RUN: not mlir-opt -ownership-based-buffer-deallocation=allocation-op=memref.unknown \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not mlir-opt -ownership-based-buffer-deallocation=allocation-op=memref.load \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=NO-INTERFACE

// The allocation operation is checked also where no function has a body.

// UNKNOWN: error: unknown allocation operation 'memref.unknown'
// NO-INTERFACE: error: allocation operation 'memref.load' does not implement AllocationOpInterface

func.func private @declaration(memref<2xf32>)
