//===- TestOneShotModuleBufferzation.cpp - Bufferization Test -----*- c++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotModuleBufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/Transforms.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/Pass.h"

#include "TestAttributes.h" // TestTensorEncodingAttr, TestMemRefLayoutAttr
#include "TestDialect.h"
#include "TestOps.h"

using namespace mlir;

namespace {
MemRefLayoutAttrInterface
getMemRefLayoutForTensorEncoding(RankedTensorType tensorType) {
  if (auto encoding = dyn_cast_if_present<test::TestTensorEncodingAttr>(
          tensorType.getEncoding())) {
    return cast<MemRefLayoutAttrInterface>(test::TestMemRefLayoutAttr::get(
        tensorType.getContext(), encoding.getDummy()));
  }
  return {};
}

test::TestMemRefLayoutAttr
getLayoutFromBuffer(bufferization::BufferLikeType buffer) {
  auto layout =
      llvm::TypeSwitch<bufferization::BufferLikeType,
                       MemRefLayoutAttrInterface>(buffer)
          .Case([&](MemRefType memref) { return memref.getLayout(); })
          .Case([&](test::TestMemrefType testMemref) {
            return cast<MemRefLayoutAttrInterface>(testMemref.getLayout());
          })
          .Default([](bufferization::BufferLikeType) {
            return MemRefLayoutAttrInterface();
          });
  return dyn_cast_or_null<test::TestMemRefLayoutAttr>(layout);
}

/// Returns `buffer`, a builtin memref or a test memref, as a builtin memref: a
/// test memref is cast to the builtin memref of its shape, element type and
/// layout.
Value getAsBuiltinMemRef(OpBuilder &b, Location loc, Value buffer) {
  auto type = dyn_cast<test::TestMemrefType>(buffer.getType());
  if (!type)
    return buffer;
  auto memrefType =
      MemRefType::get(type.getShape(), type.getElementType(), type.getLayout());
  return UnrealizedConversionCastOp::create(b, loc, memrefType, buffer)
      .getResult(0);
}

/// Allocates a test memref as the builtin memref of its shape and element
/// type, with the dynamic extents of `like`.
FailureOr<Value> allocateTestMemref(OpBuilder &b, Location loc,
                                    bufferization::BufferLikeType type,
                                    Value like, unsigned alignment) {
  auto testType = dyn_cast<test::TestMemrefType>(type);
  if (!testType)
    return failure();
  auto memrefType =
      MemRefType::get(testType.getShape(), testType.getElementType());
  SmallVector<Value> dynamicDims;
  if (!memrefType.hasStaticShape()) {
    if (!like)
      return failure();
    bufferization::populateDynamicDimSizes(
        b, loc, getAsBuiltinMemRef(b, loc, like), dynamicDims);
  }
  Value alloc = memref::AllocOp::create(b, loc, memrefType, dynamicDims,
                                        b.getI64IntegerAttr(alignment));
  return UnrealizedConversionCastOp::create(b, loc, type, alloc).getResult(0);
}

/// Returns whether a `memref.cast` from `source` to `target` holds for every
/// value of `source`: the two are cast compatible, and no dynamic extent,
/// offset or stride of `source` is static in `target`.
bool memRefCastHoldsForEveryValue(MemRefType source, MemRefType target) {
  if (!memref::CastOp::areCastCompatible(source, target))
    return false;
  auto dynamicToStatic = [](int64_t a, int64_t b) {
    return ShapedType::isDynamic(a) && ShapedType::isStatic(b);
  };
  for (auto [a, b] : llvm::zip(source.getShape(), target.getShape()))
    if (dynamicToStatic(a, b))
      return false;
  int64_t sourceOffset, targetOffset;
  SmallVector<int64_t> sourceStrides, targetStrides;
  if (failed(source.getStridesAndOffset(sourceStrides, sourceOffset)) ||
      failed(target.getStridesAndOffset(targetStrides, targetOffset)) ||
      dynamicToStatic(sourceOffset, targetOffset))
    return false;
  for (auto [a, b] : llvm::zip(sourceStrides, targetStrides))
    if (dynamicToStatic(a, b))
      return false;
  return true;
}

/// Casts a test memref to another test memref as `memref.cast` of the builtin
/// memrefs they stand for, where that cast holds for every value, and two
/// builtin memrefs with `memref.cast` where they are cast compatible. Fails,
/// building nothing, for any other pair.
FailureOr<Value> castTestMemref(OpBuilder &b, Location loc, Type type,
                                Value buffer) {
  if (isa<BaseMemRefType>(type) && isa<BaseMemRefType>(buffer.getType())) {
    if (!memref::CastOp::areCastCompatible(buffer.getType(), type))
      return failure();
    return memref::CastOp::create(b, loc, type, buffer).getResult();
  }
  auto source = dyn_cast<test::TestMemrefType>(buffer.getType());
  auto target = dyn_cast<test::TestMemrefType>(type);
  if (!source || !target)
    return failure();
  auto getBuiltinType = [](test::TestMemrefType type) {
    return MemRefType::get(type.getShape(), type.getElementType(),
                           type.getLayout());
  };
  if (!memRefCastHoldsForEveryValue(getBuiltinType(source),
                                    getBuiltinType(target)))
    return failure();
  Value cast = memref::CastOp::create(b, loc, getBuiltinType(target),
                                      getAsBuiltinMemRef(b, loc, buffer));
  return UnrealizedConversionCastOp::create(b, loc, type, cast).getResult(0);
}

struct TestOneShotModuleBufferizePass
    : public PassWrapper<TestOneShotModuleBufferizePass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestOneShotModuleBufferizePass)

  TestOneShotModuleBufferizePass() = default;
  TestOneShotModuleBufferizePass(const TestOneShotModuleBufferizePass &pass)
      : PassWrapper(pass) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<test::TestDialect>();
    registry.insert<bufferization::BufferizationDialect>();
  }
  StringRef getArgument() const final {
    return "test-one-shot-module-bufferize";
  }
  StringRef getDescription() const final {
    return "Pass to test One Shot Module Bufferization";
  }

  Option<bool> allowReturnAllocsFromLoops{
      *this, "allow-return-allocs-from-loops",
      llvm::cl::desc("Allows returning/yielding new allocations from a loop."),
      llvm::cl::init(false)};
  Option<bool> testTensorToMemRef{
      *this, "test-tensor-to-memref",
      llvm::cl::desc("Convert test tensors to builtin memrefs."),
      llvm::cl::init(false)};
  Option<bool> testTensorToDynamicMemRef{
      *this, "test-tensor-to-dynamic-memref",
      llvm::cl::desc("Convert test tensors to builtin memrefs with dynamic "
                     "extents."),
      llvm::cl::init(false)};
  Option<bool> allocateTestMemrefs{
      *this, "allocate-test-memrefs",
      llvm::cl::desc("Allocate and copy test memrefs as builtin memrefs."),
      llvm::cl::init(false)};
  Option<bool> testMemrefCast{
      *this, "test-memref-cast",
      llvm::cl::desc("Cast a test memref as the builtin memref it stands for "
                     "where the cast holds for every value."),
      llvm::cl::init(false)};

  void runOnOperation() override {

    llvm::errs() << "Running TestOneShotModuleBufferize on: "
                 << getOperation()->getName() << "\n";
    bufferization::OneShotBufferizationOptions opt;

    opt.bufferizeFunctionBoundaries = true;
    opt.allowReturnAllocsFromLoops = allowReturnAllocsFromLoops;
    opt.functionArgTypeConverterFn =
        [&](bufferization::TensorLikeType tensor, Attribute memSpace,
            func::FuncOp, const bufferization::BufferizationOptions &options) {
          return options.unknownTypeConverterFn(tensor, memSpace, options);
        };
    opt.unknownTypeConverterFn =
        [&](bufferization::TensorLikeType tensor, Attribute memSpace,
            const bufferization::BufferizationOptions &options) {
          return llvm::TypeSwitch<bufferization::TensorLikeType,
                                  bufferization::BufferLikeType>(tensor)
              .Case([&](UnrankedTensorType unrankedTensorType) {
                return cast<bufferization::BufferLikeType>(
                    UnrankedMemRefType::get(unrankedTensorType.getElementType(),
                                            memSpace));
              })
              .Case([&](RankedTensorType rankedTensorType) {
                // Note: builtin ranked tensor with custom encoding to layout
                // conversion.
                auto layout =
                    getMemRefLayoutForTensorEncoding(rankedTensorType);
                return cast<bufferization::BufferLikeType>(MemRefType::get(
                    rankedTensorType.getShape(),
                    rankedTensorType.getElementType(), layout, memSpace));
              })
              .Case([&](test::TestTensorType testTensorType)
                        -> bufferization::BufferLikeType {
                if (testTensorToDynamicMemRef)
                  return cast<bufferization::BufferLikeType>(MemRefType::get(
                      SmallVector<int64_t>(testTensorType.getRank(),
                                           ShapedType::kDynamic),
                      testTensorType.getElementType(),
                      MemRefLayoutAttrInterface{}, memSpace));
                if (testTensorToMemRef)
                  return cast<bufferization::BufferLikeType>(
                      MemRefType::get(testTensorType.getShape(),
                                      testTensorType.getElementType(),
                                      MemRefLayoutAttrInterface{}, memSpace));
                assert(memSpace == nullptr &&
                       "memory space is not supported for test types");
                // Note: unknown type conversion cannot create layout because
                // test tensor does not have an encoding, this is probably
                // enough for a test.
                return test::TestMemrefType::get(
                    testTensorType.getContext(), testTensorType.getShape(),
                    testTensorType.getElementType(), /*layout=*/nullptr);
              })
              .Case([&](test::TestTensorLikeWrapperType wrapper) {
                return options.unknownTypeConverterFn(
                    cast<bufferization::TensorLikeType>(wrapper.getInner()),
                    memSpace, options);
              })
              .Default([&](bufferization::TensorLikeType tensor) {
                llvm_unreachable("unexpected tensor type");
                return bufferization::BufferLikeType{};
              });
        };
    // A simple yet distinct (from upstream) policy: compare layouts and return
    // "smaller" one.
    opt.reconcileBufferTypeMismatchFn =
        [](bufferization::BufferLikeType x, bufferization::BufferLikeType y,
           const bufferization::BufferizationOptions &)
        -> FailureOr<bufferization::BufferLikeType> {
      auto lhsLayout = getLayoutFromBuffer(x);
      auto rhsLayout = getLayoutFromBuffer(y);
      if (lhsLayout && rhsLayout) {
        return lhsLayout.getDummy().getValue() <=
                       rhsLayout.getDummy().getValue()
                   ? x
                   : y;
      }
      return rhsLayout ? y : x;
    };
    if (testMemrefCast)
      opt.castFn = castTestMemref;
    else
      opt.castFn = [&](OpBuilder &b, Location loc, Type dest, Value value) {
        return test::TestDummyCastOp::create(b, loc, dest, value).getResult();
      };
    if (allocateTestMemrefs) {
      opt.bufferAllocationFn = allocateTestMemref;
      opt.memCpyFn = [](OpBuilder &b, Location loc, Value from, Value to) {
        memref::CopyOp::create(b, loc, getAsBuiltinMemRef(b, loc, from),
                               getAsBuiltinMemRef(b, loc, to));
        return success();
      };
    }
    // Function signature update only works with memref.cast. Disable it to
    // align behaviour for upstream and user casts.
    opt.inferFunctionResultLayout = false;

    bufferization::BufferizationState bufferizationState;

    if (failed(bufferization::runOneShotModuleBufferize(getOperation(), opt,
                                                        bufferizationState)))
      signalPassFailure();
  }
};
} // namespace

namespace mlir::test {
void registerTestOneShotModuleBufferizePass() {
  PassRegistration<TestOneShotModuleBufferizePass>();
}
} // namespace mlir::test
