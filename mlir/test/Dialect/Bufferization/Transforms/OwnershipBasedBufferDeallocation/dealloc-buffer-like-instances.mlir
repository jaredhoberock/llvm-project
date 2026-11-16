// RUN: mlir-opt -ownership-based-buffer-deallocation %s | FileCheck %s

// A wrapper over a buffer-like type is a buffer, so the ownership of the
// wrapper that `scf.if` yields is yielded beside it; a wrapper over i64 is not,
// and its `scf.if` is left as it is.

// CHECK-LABEL: func @buffer_like_for_some_instances(
//       CHECK:   scf.if %{{.*}} -> (!test.buffer_like_wrapper<!test.test_memref<[4], f32>>, i1)
//       CHECK:   scf.if %{{.*}} -> (!test.buffer_like_wrapper<i64>) {
func.func @buffer_like_for_some_instances(
    %a: !test.buffer_like_wrapper<!test.test_memref<[4], f32>>,
    %b: !test.buffer_like_wrapper<!test.test_memref<[4], f32>>,
    %x: !test.buffer_like_wrapper<i64>,
    %y: !test.buffer_like_wrapper<i64>,
    %cond: i1) {
  %0 = scf.if %cond -> (!test.buffer_like_wrapper<!test.test_memref<[4], f32>>) {
    scf.yield %a : !test.buffer_like_wrapper<!test.test_memref<[4], f32>>
  } else {
    scf.yield %b : !test.buffer_like_wrapper<!test.test_memref<[4], f32>>
  }
  %1 = scf.if %cond -> (!test.buffer_like_wrapper<i64>) {
    scf.yield %x : !test.buffer_like_wrapper<i64>
  } else {
    scf.yield %y : !test.buffer_like_wrapper<i64>
  }
  return
}
