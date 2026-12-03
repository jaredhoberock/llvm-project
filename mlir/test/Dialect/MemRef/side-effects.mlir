// RUN: mlir-opt %s --test-side-effects --verify-diagnostics

func.func @load_store(%m: memref<4xi64>, %i: index, %v: i64) {
  // expected-remark @below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  %0 = memref.load %m[%i] : memref<4xi64>
  // expected-remark @below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  %1 = memref.load %m[%i] atomic unordered {alignment = 8} : memref<4xi64>
  // expected-remark @below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark @below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark @below {{found an instance of 'read' on resource '<Default>'}}
  %2 = memref.load %m[%i] atomic monotonic {alignment = 8} : memref<4xi64>
  // expected-remark @below {{found an instance of 'write' on op operand 1, on resource '<Default>'}}
  memref.store %v, %m[%i] : memref<4xi64>
  // expected-remark @below {{found an instance of 'write' on op operand 1, on resource '<Default>'}}
  memref.store %v, %m[%i] atomic unordered {alignment = 8} : memref<4xi64>
  // expected-remark @below {{found an instance of 'write' on op operand 1, on resource '<Default>'}}
  // expected-remark @below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark @below {{found an instance of 'read' on resource '<Default>'}}
  memref.store %v, %m[%i] atomic release {alignment = 8} : memref<4xi64>
  return
}

func.func @atomic_rmw(%m: memref<4xi64>, %i: index, %v: i64) {
  // expected-remark @below {{found an instance of 'read' on op operand 1, on resource '<Default>'}}
  // expected-remark @below {{found an instance of 'write' on op operand 1, on resource '<Default>'}}
  // expected-remark @below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark @below {{found an instance of 'read' on resource '<Default>'}}
  %0 = memref.atomic_rmw addi %v, %m[%i] : (i64, memref<4xi64>) -> i64
  return
}
