// RUN: mlir-opt --test-emulate-narrow-int="memref-load-bitwidth=32" --verify-diagnostics --split-input-file %s

// An atomic access cannot be emulated by an access to a wider element.

func.func @memref_load_atomic_i8(%arg0: index) -> i8 {
  %0 = memref.alloc() : memref<4xi8>
  // expected-error @+1 {{failed to legalize operation 'memref.load' that was explicitly marked illegal}}
  %1 = memref.load %0[%arg0] atomic monotonic {alignment = 1} : memref<4xi8>
  return %1 : i8
}

// -----

func.func @memref_store_atomic_i8(%arg0: index, %arg1: i8) {
  %0 = memref.alloc() : memref<4xi8>
  // expected-error @+1 {{failed to legalize operation 'memref.store' that was explicitly marked illegal}}
  memref.store %arg1, %0[%arg0] atomic monotonic {alignment = 1} : memref<4xi8>
  return
}
