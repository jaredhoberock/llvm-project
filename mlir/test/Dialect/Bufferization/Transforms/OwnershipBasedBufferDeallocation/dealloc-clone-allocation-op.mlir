// RUN: mlir-opt -ownership-based-buffer-deallocation=allocation-op=test.alloc_buffer \
// RUN:   %s | FileCheck %s
// RUN: not mlir-opt -ownership-based-buffer-deallocation=allocation-op=memref.alloca \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=NO-CLONE

// The pass builds its copies with the `buildClone` of its allocation operation
// and fails where that builds nothing.

// NO-CLONE: error: the allocation operation builds no clone of a value of type 'memref<4xf32>'

// CHECK-LABEL: func @argument_returned(
//  CHECK-SAME:     %[[ARG:.*]]: memref<4xf32>)
//       CHECK:   scf.if %{{.*}} -> (memref<4xf32>) {
//  CHECK-NEXT:     scf.yield %[[ARG]]
//  CHECK-NEXT:   } else {
//  CHECK-NEXT:     %[[CLONE:.*]] = test.alloc_buffer : memref<4xf32>
//  CHECK-NEXT:     memref.copy %[[ARG]], %[[CLONE]]
//  CHECK-NEXT:     scf.yield %[[CLONE]]
func.func @argument_returned(%arg0: memref<4xf32>) -> memref<4xf32> {
  return %arg0 : memref<4xf32>
}

// A value whose ownership is not known is copied before it is returned.

// CHECK-LABEL: func @unknown_ownership_returned(
//  CHECK-SAME:     %[[ARG:.*]]: memref<4xf32>)
//       CHECK:   %[[ALLOC:.*]] = test.alloc_buffer : memref<4xf32>
//       CHECK:   %[[UNKNOWN:.*]] = builtin.unrealized_conversion_cast %[[ALLOC]], %[[ARG]]
//  CHECK-NEXT:   %[[CLONE:.*]] = test.alloc_buffer : memref<4xf32>
//  CHECK-NEXT:   memref.copy %[[UNKNOWN]], %[[CLONE]]
//   CHECK-NOT:   scf.if
//       CHECK:   return %[[CLONE]]
func.func @unknown_ownership_returned(%arg0: memref<4xf32>) -> memref<4xf32> {
  %0 = test.alloc_buffer : memref<4xf32>
  %1 = builtin.unrealized_conversion_cast %0, %arg0
    : memref<4xf32>, memref<4xf32> to memref<4xf32>
  return %1 : memref<4xf32>
}
