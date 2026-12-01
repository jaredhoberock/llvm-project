// RUN: mlir-opt %s -test-one-shot-module-bufferize="test-tensor-to-memref" -verify-diagnostics

// The default copy function refuses a copy between two buffers that are not
// both memrefs and builds nothing, so the bufferization fails instead of
// building a `memref.copy` of a buffer that is not a memref.

func.func @copy_refused(%m: !test.test_memref<[4], f64>)
    -> !test.test_tensor<[4], f64> {
  %t = bufferization.to_tensor %m restrict writable
    : !test.test_memref<[4], f64> to !test.test_tensor<[4], f64>
  // expected-error @+1 {{failed to bufferize op}}
  %0 = bufferization.alloc_tensor() copy(%t) : !test.test_tensor<[4], f64>
  return %0 : !test.test_tensor<[4], f64>
}
