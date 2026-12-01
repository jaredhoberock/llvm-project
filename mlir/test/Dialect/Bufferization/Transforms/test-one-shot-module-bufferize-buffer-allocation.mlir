// RUN: mlir-opt %s -test-one-shot-module-bufferize="allocate-test-memrefs" -split-input-file | FileCheck %s
// RUN: mlir-opt %s -test-one-shot-module-bufferize -split-input-file -verify-diagnostics

// A buffer that is not a memref is allocated by `bufferAllocationFn`. Under
// allocate-test-memrefs, the function allocates a test memref as the builtin
// memref of its shape and element type. Without the option, the default
// function fails and the allocation is diagnosed.

// CHECK-LABEL: func.func @copy_static(
//  CHECK-SAME:     %[[t:.*]]: !test.test_memref<[4], f64>
//       CHECK:   %[[alloc:.*]] = memref.alloc() {{.*}}: memref<4xf64>
//       CHECK:   %[[buffer:.*]] = builtin.unrealized_conversion_cast %[[alloc]] : memref<4xf64> to !test.test_memref<[4], f64>
//       CHECK:   %[[to:.*]] = builtin.unrealized_conversion_cast %[[buffer]]
//       CHECK:   %[[from:.*]] = builtin.unrealized_conversion_cast %[[t]]
//       CHECK:   memref.copy %[[from]], %[[to]]
//       CHECK:   return %[[buffer]]
func.func @copy_static(%t: !test.test_tensor<[4], f64>)
    -> !test.test_tensor<[4], f64> {
  // expected-error @+2 {{allocating a buffer of type '!test.test_memref<[4], f64>' is not supported}}
  // expected-error @+1 {{failed to bufferize op}}
  %0 = bufferization.alloc_tensor() copy(%t) : !test.test_tensor<[4], f64>
  return %0 : !test.test_tensor<[4], f64>
}

// -----

// The allocation takes its dynamic extent from the copied buffer.

// CHECK-LABEL: func.func @copy_dynamic(
//  CHECK-SAME:     %[[t:.*]]: !test.test_memref<[-9223372036854775808], f64>
//       CHECK:   %[[like:.*]] = builtin.unrealized_conversion_cast %[[t]]
//       CHECK:   %[[dim:.*]] = memref.dim %[[like]]
//       CHECK:   %[[alloc:.*]] = memref.alloc(%[[dim]]) {{.*}}: memref<?xf64>
//       CHECK:   %[[buffer:.*]] = builtin.unrealized_conversion_cast %[[alloc]] : memref<?xf64> to !test.test_memref<[-9223372036854775808], f64>
//       CHECK:   memref.copy
//       CHECK:   return %[[buffer]]
func.func @copy_dynamic(%t: !test.test_tensor<[-9223372036854775808], f64>)
    -> !test.test_tensor<[-9223372036854775808], f64> {
  // expected-error @+2 {{allocating a buffer of type '!test.test_memref<[-9223372036854775808], f64>' is not supported}}
  // expected-error @+1 {{failed to bufferize op}}
  %0 = bufferization.alloc_tensor() copy(%t)
    : !test.test_tensor<[-9223372036854775808], f64>
  return %0 : !test.test_tensor<[-9223372036854775808], f64>
}

// -----

// CHECK-LABEL: func.func @no_copy(
//       CHECK:   %[[alloc:.*]] = memref.alloc() {{.*}}: memref<4xf64>
//       CHECK:   %[[buffer:.*]] = builtin.unrealized_conversion_cast %[[alloc]] : memref<4xf64> to !test.test_memref<[4], f64>
//   CHECK-NOT:   memref.copy
//       CHECK:   return %[[buffer]]
func.func @no_copy() -> !test.test_tensor<[4], f64> {
  // expected-error @+2 {{allocating a buffer of type '!test.test_memref<[4], f64>' is not supported}}
  // expected-error @+1 {{failed to bufferize op}}
  %0 = bufferization.alloc_tensor() : !test.test_tensor<[4], f64>
  return %0 : !test.test_tensor<[4], f64>
}
