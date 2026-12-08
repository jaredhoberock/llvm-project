// RUN: mlir-opt -bufferization-lower-deallocations=allocation-op=test.alloc_buffer \
// RUN:   -split-input-file %s | FileCheck %s

// CHECK-LABEL: func @one_memref
//  CHECK-SAME: (%[[M:.*]]: memref<2xf32>, %[[COND:.*]]: i1)
//       CHECK: scf.if %[[COND]] {
//  CHECK-NEXT:   test.dealloc_buffer %[[M]] : memref<2xf32>
//  CHECK-NEXT: }
func.func @one_memref(%m: memref<2xf32>, %c: i1) {
  bufferization.dealloc (%m : memref<2xf32>) if (%c)
  return
}

// -----

// The buffers are freed by `test.dealloc_buffer`; the lowering's own lists
// come from `memref.alloc` and are freed by `memref.dealloc`.

// CHECK-LABEL: func @two_memrefs
//  CHECK-SAME: (%[[M0:.*]]: memref<2xf32>, %[[M1:.*]]: memref<5xf32>
//       CHECK: call @dealloc_helper
//       CHECK: scf.if
//  CHECK-NEXT:   test.dealloc_buffer %[[M0]] : memref<2xf32>
//       CHECK: scf.if
//  CHECK-NEXT:   test.dealloc_buffer %[[M1]] : memref<5xf32>
//   CHECK-NOT: test.dealloc_buffer
// CHECK-COUNT-5: memref.dealloc
func.func @two_memrefs(%m0: memref<2xf32>, %m1: memref<5xf32>, %c0: i1, %c1: i1) {
  bufferization.dealloc (%m0, %m1 : memref<2xf32>, memref<5xf32>) if (%c0, %c1)
  return
}

// -----

// A clone is the copy that `test.alloc_buffer` builds.

// CHECK-LABEL: func @clone
//  CHECK-SAME: (%[[ARG:.*]]: memref<2xf32>)
//  CHECK-NEXT:   %[[COPY:.*]] = test.alloc_buffer : memref<2xf32>
//  CHECK-NEXT:   test.copy(%[[ARG]], %[[COPY]])
//  CHECK-NEXT:   return %[[COPY]]
func.func @clone(%arg: memref<2xf32>) -> memref<2xf32> {
  %0 = bufferization.clone %arg : memref<2xf32> to memref<2xf32>
  return %0 : memref<2xf32>
}

// -----

// A clone whose result type differs from the type of its input is the copy of
// a cast of the input.

// CHECK-LABEL: func @clone_of_cast
//  CHECK-SAME: (%[[ARG:.*]]: memref<?xf32>)
//  CHECK-NEXT:   %[[CAST:.*]] = memref.cast %[[ARG]] : memref<?xf32> to memref<2xf32>
//  CHECK-NEXT:   %[[COPY:.*]] = test.alloc_buffer : memref<2xf32>
//  CHECK-NEXT:   test.copy(%[[CAST]], %[[COPY]])
//  CHECK-NEXT:   return %[[COPY]]
func.func @clone_of_cast(%arg: memref<?xf32>) -> memref<2xf32> {
  %0 = bufferization.clone %arg : memref<?xf32> to memref<2xf32>
  return %0 : memref<2xf32>
}
