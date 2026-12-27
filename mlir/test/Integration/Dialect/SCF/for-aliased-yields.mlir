// RUN: mlir-opt %s -one-shot-bufferize="bufferize-function-boundaries allow-return-allocs-from-loops analysis-heuristic=bottom-up" \
// RUN:   -canonicalize -convert-scf-to-cf -convert-to-llvm -reconcile-unrealized-casts | \
// RUN:   mlir-runner -e main -entry-point-result=i64 | FileCheck %s
// RUN: mlir-opt %s -one-shot-bufferize="bufferize-function-boundaries allow-return-allocs-from-loops analysis-heuristic=top-down" \
// RUN:   -canonicalize -convert-scf-to-cf -convert-to-llvm -reconcile-unrealized-casts | \
// RUN:   mlir-runner -e main -entry-point-result=i64 | FileCheck %s

// Updating one tensor must preserve the other both on the next iteration
// and after the loop. The last iteration contributes 3 + 9 + 9 and the
// two loop results contribute 9 + 3.
// CHECK: {{^33$}}
func.func @main() -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %three = arith.constant 3 : i64
  %nine = arith.constant 9 : i64
  %a = tensor.from_elements %three : tensor<1xi64>
  %b = tensor.from_elements %nine : tensor<1xi64>
  %r:3 = scf.for %i = %c0 to %c2 step %c1
      iter_args(%x = %a, %y = %b, %s = %three)
      -> (tensor<1xi64>, tensor<1xi64>, i64) {
    %updated = tensor.insert %nine into %y[%c0] : tensor<1xi64>
    %old = tensor.extract %x[%c0] : tensor<1xi64>
    %new = tensor.extract %updated[%c0] : tensor<1xi64>
    %sum = arith.addi %old, %new : i64

    // The write can force a copy of %next before the loop's conflicts
    // are resolved. Both %next and its view then use that same copy.
    %source = tensor.from_elements %three : tensor<1xi64>
    %next = tensor.extract_slice %source[0] [1] [1]
        : tensor<1xi64> to tensor<1xi64>
    %write = tensor.insert %nine into %source[%c0] : tensor<1xi64>
    %extra = tensor.extract %write[%c0] : tensor<1xi64>
    %out = arith.addi %sum, %extra : i64
    %view = tensor.extract_slice %next[0] [1] [1]
        : tensor<1xi64> to tensor<1xi64>
    scf.yield %next, %view, %out : tensor<1xi64>, tensor<1xi64>, i64
  }
  %w = tensor.insert %nine into %r#0[%c0] : tensor<1xi64>
  %after = tensor.extract %w[%c0] : tensor<1xi64>
  %before = tensor.extract %r#1[%c0] : tensor<1xi64>
  %exit = arith.addi %after, %before : i64
  %total = arith.addi %r#2, %exit : i64
  return %total : i64
}
