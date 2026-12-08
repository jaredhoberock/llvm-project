// RUN: not mlir-opt -bufferization-lower-deallocations=allocation-op=memref.unknown \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not mlir-opt -ownership-based-buffer-deallocation=allocation-op=memref.unknown \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not mlir-opt -bufferization-lower-deallocations=allocation-op=memref.load \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=NO-INTERFACE
// RUN: not mlir-opt -bufferization-lower-deallocations=allocation-op=memref.alloca \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=NO-DEALLOC
// RUN: not mlir-opt -bufferization-lower-deallocations=allocation-op=memref.realloc \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=NO-CLONE

// UNKNOWN: error: unknown allocation operation 'memref.unknown'
// NO-INTERFACE: error: allocation operation 'memref.load' does not implement AllocationOpInterface
// NO-DEALLOC: error: the allocation operation builds no deallocation of a value of type 'memref<2xf32>'
// NO-CLONE: error: failed to legalize operation 'bufferization.clone' that was explicitly marked illegal

func.func @one_memref(%m: memref<2xf32>, %c: i1) {
  bufferization.dealloc (%m : memref<2xf32>) if (%c)
  return
}

func.func @clone(%m: memref<2xf32>) -> memref<2xf32> {
  %0 = bufferization.clone %m : memref<2xf32> to memref<2xf32>
  return %0 : memref<2xf32>
}
