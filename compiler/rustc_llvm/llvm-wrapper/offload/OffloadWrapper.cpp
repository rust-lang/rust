#include "../SuppressLLVMWarnings.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Frontend/Offloading/OffloadWrapper.h"
#include "llvm/Frontend/Offloading/Utility.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <optional>
#include <string>
#include <system_error>
#include <utility>

using namespace llvm;

// Clone OldFn into NewFn, remapping its arguments to RebuiltArgs.
// Each arg of OldFn is replaced with the corresponding value in RebuiltArgs.
// For scalars, RebuiltArgs contains the value cast and/or truncated to the
// original type.
extern "C" void LLVMRustOffloadMapper(LLVMValueRef OldFn, LLVMValueRef NewFn,
                                      const LLVMValueRef *RebuiltArgs) {
  llvm::Function *oldFn = llvm::unwrap<llvm::Function>(OldFn);
  llvm::Function *newFn = llvm::unwrap<llvm::Function>(NewFn);

  // Map old arguments to new arguments. We skip the first dyn_ptr argument,
  // since it can't be used directly by user code.
  llvm::ValueToValueMapTy vmap;
  auto newArgIt = newFn->arg_begin();
  newArgIt->setName("dyn_ptr");

  unsigned i = 0;
  for (auto &oldArg : oldFn->args()) {
    vmap[&oldArg] = unwrap<Value>(RebuiltArgs[i++]);
  }

  llvm::SmallVector<llvm::ReturnInst *, 8> returns;
  llvm::CloneFunctionInto(newFn, oldFn, vmap,
                          llvm::CloneFunctionChangeType::LocalChangesOnly,
                          returns);

  BasicBlock &entry = newFn->getEntryBlock();
  BasicBlock &clonedEntry = *std::next(newFn->begin());

  if (entry.getTerminator())
    entry.getTerminator()->eraseFromParent();

  IRBuilder<> B(&entry);
  B.CreateBr(&clonedEntry);
}

static bool hasOffloadEntries(Module &M) {
  for (GlobalVariable &GV : M.globals())
    if (GV.hasSection() && GV.getSection() == "llvm_offload_entries")
      return true;
  return false;
}

static bool reportAndFailOffload(Error E, const char *What) {
  handleAllErrors(std::move(E), [&](const ErrorInfoBase &EI) {
    errs() << "rust offload backend: " << What << ": " << EI.message() << "\n";
  });
  return false;
}

/// Returns the target architecture (e.g. "sm_86") named by the `.target`
/// directive of the given PTX text. The result points into `PtxBuf`.
static Expected<StringRef> getPtxArch(MemoryBufferRef PtxBuf) {
  const Regex TargetRe("^\\.target[[:space:]]+([^,[:space:]]+)",
                       Regex::Newline);

  SmallVector<StringRef, 2> M;
  if (!TargetRe.match(PtxBuf.getBuffer(), &M))
    return createStringError("no .target directive in %s",
                             PtxBuf.getBufferIdentifier().str().c_str());

  return M[1];
}

static Expected<std::unique_ptr<MemoryBuffer>>
assembleWithPtxas(MemoryBufferRef PtxBuf) {
  Expected<StringRef> ArchOrErr = getPtxArch(PtxBuf);
  if (!ArchOrErr)
    return ArchOrErr.takeError();

  const ErrorOr<std::string> Ptxas = sys::findProgramByName("ptxas");
  if (!Ptxas)
    return createStringError(Ptxas.getError(), "ptxas not found in PATH");

  SmallString<128> CubinFilePath;
  if (std::error_code E =
          sys::fs::createTemporaryFile("rust-offload", "cubin", CubinFilePath))
    return errorCodeToError(E);

  auto Cleanup = scope_exit([&] {
    if (std::error_code E = sys::fs::remove(CubinFilePath))
      (void)reportAndFailOffload(errorCodeToError(E),
                                 "assembleWithPtxas: CubinFilePath cleanup");
  });

  const StringRef Args[] = {
      *Ptxas,     "-m64",          "-O3",         "--gpu-name",
      *ArchOrErr, "--output-file", CubinFilePath, PtxBuf.getBufferIdentifier(),
  };

  std::string ErrorMsg;
  const int Status =
      sys::ExecuteAndWait(*Ptxas, Args, std::nullopt, {}, 0, 0, &ErrorMsg);

  if (Status != 0)
    return createStringError("assembleWithPtxas: status %d: %s", Status,
                             ErrorMsg.c_str());

  ErrorOr<std::unique_ptr<MemoryBuffer>> CubinOrError =
      MemoryBuffer::getFileAsStream(CubinFilePath);
  if (!CubinOrError)
    return errorCodeToError(CubinOrError.getError());

  return std::move(*CubinOrError);
}

static Expected<std::unique_ptr<MemoryBuffer>>
loadDeviceImage(const char *DeviceImagePath) {
  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOrErr =
      MemoryBuffer::getFile(DeviceImagePath);
  if (std::error_code EC = BufOrErr.getError())
    return createFileError(DeviceImagePath, EC);
  std::unique_ptr<MemoryBuffer> Buf = std::move(*BufOrErr);

  std::unique_ptr<MemoryBuffer> DeviceImage;
  StringRef Ext = sys::path::extension(DeviceImagePath);
  if (Ext == ".ptx") {
    Expected<std::unique_ptr<MemoryBuffer>> CubinOrErr =
        assembleWithPtxas(Buf->getMemBufferRef());
    if (!CubinOrErr)
      return CubinOrErr.takeError();
    DeviceImage = std::move(*CubinOrErr);
  } else if (Ext == ".elf") {
    DeviceImage = std::move(Buf);
  } else {
    return createStringError(
        "unsupported device image %s: expected .ptx or .elf", DeviceImagePath);
  }
  return DeviceImage;
}

/// Calls the liboffload function `Name` and aborts with its error message if
/// the `ol_result_t` it returns is not null.
static void emitOlCall(IRBuilder<> &B, StringRef Name, ArrayRef<Value *> Args) {
  Module &M = *B.GetInsertBlock()->getModule();
  SmallVector<Type *> ArgTys;
  for (Value *Arg : Args)
    ArgTys.push_back(Arg->getType());
  FunctionCallee Fn = M.getOrInsertFunction(
      Name, FunctionType::get(B.getPtrTy(), ArgTys, /*isVarArg=*/false));
  B.CreateCall(
      M.getOrInsertFunction(".rust_offload.check", B.getVoidTy(), B.getPtrTy()),
      {B.CreateCall(Fn, Args)});
}

/// Defines `.rust_offload.check`, called after every `ol*` call by the
/// constructor and by the launch code rustc emits.
static void defineLibOffloadCheck(Module &M) {
  auto *Fn = cast<Function>(
      M.getOrInsertFunction(".rust_offload.check",
                            Type::getVoidTy(M.getContext()),
                            PointerType::getUnqual(M.getContext()))
          .getCallee());
  Fn->setLinkage(GlobalValue::InternalLinkage);
  Value *Result = Fn->getArg(0);

  IRBuilder<> B(BasicBlock::Create(M.getContext(), "entry", Fn));
  auto *Failed = BasicBlock::Create(M.getContext(), "failed", Fn);
  auto *Ok = BasicBlock::Create(M.getContext(), "ok", Fn);
  B.CreateCondBr(B.CreateIsNull(Result), Ok, Failed);

  // `ol_result_t` points to `{ ol_errc_t Code; const char *Details; }`.
  B.SetInsertPoint(Failed);
  auto *ErrorTy = StructType::get(B.getInt32Ty(), B.getPtrTy());
  Value *Details =
      B.CreateLoad(B.getPtrTy(), B.CreateStructGEP(ErrorTy, Result, 1));
  FunctionCallee DPrintf = M.getOrInsertFunction(
      "dprintf",
      FunctionType::get(B.getInt32Ty(), {B.getInt32Ty(), B.getPtrTy()},
                        /*isVarArg=*/true));
  B.CreateCall(DPrintf, {B.getInt32(/*stderr*/ 2),
                         B.CreateGlobalString("rust offload: %s\n"), Details});
  B.CreateCall(M.getOrInsertFunction("abort", B.getVoidTy()));
  B.CreateUnreachable();

  B.SetInsertPoint(Ok);
  B.CreateRetVoid();
}

/// Stores into `DeviceSlot` the first device that accepts the image.
static void emitSelectDevice(IRBuilder<> &B, GlobalVariable *DeviceSlot,
                             Constant *Image, Constant *ImageSize) {
  auto *FuncTy = FunctionType::get(B.getInt1Ty(), {B.getPtrTy(), B.getPtrTy()},
                                   /*isVarArg=*/false);

  auto *Fn =
      Function::Create(FuncTy, GlobalValue::InternalLinkage,
                       ".rust_offload.select_device", *DeviceSlot->getParent());
  Fn->addRetAttr(Attribute::ZExt);
  IRBuilder<> CallbackB(BasicBlock::Create(B.getContext(), "entry", Fn));
  Value *Device = Fn->getArg(0);
  Value *ValidSlot = CallbackB.CreateAlloca(CallbackB.getInt8Ty());
  emitOlCall(CallbackB, "olIsValidBinary",
             {Device, Image, ImageSize, ValidSlot});
  Value *Valid = CallbackB.CreateLoad(CallbackB.getInt8Ty(), ValidSlot);
  Value *IsValid = CallbackB.CreateIsNotNull(Valid);
  auto *Found = BasicBlock::Create(CallbackB.getContext(), "found", Fn);
  auto *Next = BasicBlock::Create(CallbackB.getContext(), "next", Fn);
  CallbackB.CreateCondBr(IsValid, Found, Next);
  CallbackB.SetInsertPoint(Found);
  CallbackB.CreateStore(Device, DeviceSlot);
  CallbackB.CreateRet(CallbackB.getFalse());
  CallbackB.SetInsertPoint(Next);
  CallbackB.CreateRet(CallbackB.getTrue());
  emitOlCall(B, "olIterateDevices",
             {Fn, ConstantPointerNull::get(B.getPtrTy())});
}

/// Resolves every kernel in `llvm_offload_entries` with `olGetSymbol` and
/// stores its handle into the entry's `region_id`.
static void emitResolveKernels(IRBuilder<> &B, Value *Program) {
  Module &M = *B.GetInsertBlock()->getModule();
  for (GlobalVariable &GV : M.globals())
    if (GV.hasSection() && GV.getSection() == "llvm_offload_entries") {
      auto *Entry = cast<ConstantStruct>(GV.getInitializer());
      auto *RegionId = Entry->getOperand(4);
      auto *Name = Entry->getOperand(5);
      auto *Kind = B.getInt32(0);
      emitOlCall(B, "olGetSymbol", {Program, Name, Kind, RegionId});
    }
}

/// Adds `.rust_offload.ctor` to `@llvm.global_ctors`. Before `main`, it fills
/// what the launch code reads: the device, the queue and each `region_id`.
static void createLibOffloadCtor(Module &M, Constant *Image,
                                 Constant *ImageSize) {
  LLVMContext &C = M.getContext();
  // rustc defines them and keeps them alive with `@llvm.compiler.used`.
  GlobalVariable *DeviceSlot = M.getNamedGlobal(".rust_offload.device");
  GlobalVariable *QueueSlot = M.getNamedGlobal(".rust_offload.queue");
  assert(DeviceSlot && QueueSlot && "rustc defines the liboffload globals");

  auto *VoidFnTy = FunctionType::get(Type::getVoidTy(C), /*isVarArg=*/false);
  auto *Ctor = Function::Create(VoidFnTy, GlobalValue::InternalLinkage,
                                ".rust_offload.ctor", M);
  IRBuilder<> B(BasicBlock::Create(C, "entry", Ctor));

  // A null `ol_init_args_t` initializes every platform with the defaults.
  emitOlCall(B, "olInit", {ConstantPointerNull::get(B.getPtrTy())});
  emitSelectDevice(B, DeviceSlot, Image, ImageSize);
  Value *Device = B.CreateLoad(B.getPtrTy(), DeviceSlot);
  Value *ProgramSlot = B.CreateAlloca(B.getPtrTy());
  emitOlCall(B, "olCreateProgram", {Device, Image, ImageSize, ProgramSlot});
  emitOlCall(B, "olCreateQueue", {Device, QueueSlot});
  emitResolveKernels(B, B.CreateLoad(B.getPtrTy(), ProgramSlot));

  // `olShutDown` also releases the program and the queue.
  auto *Cleanup = Function::Create(VoidFnTy, GlobalValue::InternalLinkage,
                                   ".rust_offload.cleanup", M);
  IRBuilder<> CleanupB(BasicBlock::Create(C, "entry", Cleanup));
  emitOlCall(CleanupB, "olShutDown", {});
  CleanupB.CreateRetVoid();
  B.CreateCall(M.getOrInsertFunction("atexit", B.getInt32Ty(), B.getPtrTy()),
               {Cleanup});
  B.CreateRetVoid();

  appendToGlobalCtors(M, Ctor, /*Priority=*/101);
}

extern "C" bool LLVMRustOffloadWrapImages(LLVMModuleRef HostMRef,
                                          const char *DeviceImagePath) {
  Module &M = *unwrap(HostMRef);
  if (!hasOffloadEntries(M))
    return true;

  Expected<std::unique_ptr<MemoryBuffer>> DeviceImage =
      loadDeviceImage(DeviceImagePath);

  if (!DeviceImage)
    return reportAndFailOffload(DeviceImage.takeError(), "device image");

  StringRef ImageBuf = (*DeviceImage)->getBuffer();
  ArrayRef<char> Image(ImageBuf.data(), ImageBuf.size());

  if (Error E = offloading::wrapOpenMPBinaries(
          M, {Image}, offloading::getOffloadEntryArray(M), /*Suffix=*/"",
          /*Relocatable=*/
          false))
    return reportAndFailOffload(std::move(E), "wrapOpenMPBinaries");
  return true;
}

extern "C" bool LLVMRustLibOffloadEmbedImage(LLVMModuleRef HostMRef,
                                             const char *DeviceImagePath) {
  Module &M = *unwrap(HostMRef);

  Expected<std::unique_ptr<MemoryBuffer>> DeviceImage =
      loadDeviceImage(DeviceImagePath);

  if (!DeviceImage)
    return reportAndFailOffload(DeviceImage.takeError(), "device image");

  StringRef ImageBuf = (*DeviceImage)->getBuffer();
  ArrayRef<char> Image(ImageBuf.data(), ImageBuf.size());

  LLVMContext &C = M.getContext();

  auto *Data = ConstantDataArray::get(C, Image);
  auto *Img = new GlobalVariable(M, Data->getType(), /*isConstant=*/true,
                                 GlobalVariable::InternalLinkage, Data,
                                 ".rust_offload.device_image");
  Img->setUnnamedAddr(GlobalVariable::UnnamedAddr::Global);

  auto *PtrTy = PointerType::getUnqual(C);
  auto *IntPtrTy = M.getDataLayout().getIntPtrType(C);

  auto *RetTy = StructType::get(C, {PtrTy, IntPtrTy});

  auto *FuncTy = FunctionType::get(RetTy, /*isVarArg*/ false);
  StringRef FuncName = "__rust_offload_device_image";
  FunctionCallee FuncC = M.getOrInsertFunction(FuncName, FuncTy);
  auto *Func = cast<Function>(FuncC.getCallee());

  IRBuilder<> Builder(BasicBlock::Create(C, "entry", Func));
  auto *Size = ConstantInt::get(IntPtrTy, Image.size());
  auto *RetStruct = ConstantStruct::get(RetTy, {Img, Size});
  Builder.CreateRet(RetStruct);

  // This is added to `@llvm.used` in order to retain it at linking.
  // This is because right now nothing uses `__rust_offload_device_image`
  // and when linking this with `--gc-sections` the section of the function
  // is discarded since it has no references.
  appendToUsed(M, Func);

  if (hasOffloadEntries(M)) {
    defineLibOffloadCheck(M);
    createLibOffloadCtor(M, Img, Size);
  }
  return true;
}
